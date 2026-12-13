"""ONC MovingShip Preview Subset (Zenodo 24652482, CC BY 4.0) FLAC ingestion and evaluation."""

from __future__ import annotations

import io
import json
import math
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from .bands import BAND_EDGES_HI_HZ, BAND_EDGES_LO_HZ, build_third_octave_weight_matrix
from .features import (
    FittedClassifier,
    compute_11min_contrast,
    extract_spectral_features,
    predict_probabilities,
)
from .schedules import STANDARD_SCHEDULES, schedule_mask_for_minutes

MOVINGSHIP_URL = (
    "https://zenodo.org/api/records/24652482/files/MovingShip%20Preview%20Subset.zip/content"
)


def parse_movingship_zip_pairs(zf: zipfile.ZipFile) -> list[tuple[str, dict[str, object], str]]:
    """Pair each ``*_metadata.json`` entry with its matching ``*_audio.flac`` member.

    Raises ValueError if no metadata entries exist or any metadata file lacks a matching FLAC.
    """
    names = zf.namelist()
    meta_files = sorted(n for n in names if n.endswith("_metadata.json"))
    flac_set = {n for n in names if n.lower().endswith(".flac")}
    if not meta_files:
        raise ValueError("No *_metadata.json entries found in MovingShip archive")

    pairs: list[tuple[str, dict[str, object], str]] = []
    for mf in meta_files:
        prefix = mf[: -len("_metadata.json")]
        expected_flac = f"{prefix}_audio.flac"
        if expected_flac not in flac_set:
            raise ValueError(f"Matching FLAC missing for {mf}: expected {expected_flac}")
        mdata = json.loads(zf.read(mf).decode("utf-8"))
        ev_id = str(mdata.get("event_id") or Path(prefix).name)
        pairs.append((ev_id, mdata, expected_flac))
    return pairs


def evaluate_movingship_10_flac(
    work_dir: Path,
    models: Mapping[str, FittedClassifier],
    *,
    local_window_minutes: int = 3,
) -> dict[str, object]:
    """Download, convert to 1-min third-octave levels, and evaluate all 10 MovingShip passages."""
    import soundfile as sf

    ms_dir = work_dir / "movingship"
    ms_dir.mkdir(parents=True, exist_ok=True)
    ms_zip = ms_dir / "MovingShip_Preview_Subset.zip"
    if not ms_zip.exists():
        print("Downloading MovingShip Preview Subset.zip from Zenodo...", flush=True)
        with urllib.request.urlopen(MOVINGSHIP_URL, timeout=600) as resp, ms_zip.open("wb") as fout:
            while buf := resp.read(1 << 20):
                fout.write(buf)

    sched_list = ("1x15", "2x7p5", "3x5", "1x13", "3x5_drop_first")
    events_out: list[dict[str, object]] = []

    with zipfile.ZipFile(ms_zip, "r") as zf:
        pairs = parse_movingship_zip_pairs(zf)
        if len(pairs) != 10:
            raise ValueError(f"Expected 10 MovingShip passages, found {len(pairs)}")

        for idx_r, (ev_id, mdata, flac_member) in enumerate(pairs):
            audio, sr = sf.read(io.BytesIO(zf.read(flac_member)), dtype="float64", always_2d=False)
            if audio.ndim > 1:
                audio = audio[:, 0]

            dur_sec = len(audio) / float(sr)
            t_start = pd.to_datetime(str(mdata["event_start_utc"]), utc=True)
            t_cpa = pd.to_datetime(str(mdata["cpa_utc"]), utc=True)
            cpa_offset_sec = float((t_cpa - t_start).total_seconds())
            n_mins = int(dur_sec // 60)
            cpa_min_idx = int(np.clip(int(cpa_offset_sec // 60), 0, max(0, n_mins - 1)))

            nperseg = int(sr)
            freqs_ref, _ = welch(
                audio[: min(len(audio), 60 * sr)],
                fs=sr,
                window="hann",
                nperseg=nperseg,
                noverlap=nperseg // 2,
                scaling="density",
            )
            w_mat = build_third_octave_weight_matrix(
                freqs_ref[1:],
                band_lo_hz=BAND_EDGES_LO_HZ[:22],
                band_hi_hz=BAND_EDGES_HI_HZ[:22],
            )
            tol_mins = np.empty((n_mins, 22), dtype=np.float64)
            for m_i in range(n_mins):
                seg = audio[m_i * 60 * sr : (m_i + 1) * 60 * sr]
                _, pxx = welch(
                    seg,
                    fs=sr,
                    window="hann",
                    nperseg=nperseg,
                    noverlap=nperseg // 2,
                    scaling="density",
                )
                tol_mins[m_i] = 10.0 * np.log10(np.maximum(pxx[1:] @ w_mat, 1e-20))

            # Prepend a 180-min within-file 15th-percentile ambient preamble with a 5-min gap.
            q15_floor = np.quantile(tol_mins, 0.15, axis=0)
            rng_pad = np.random.default_rng(1000 + idx_r)
            pad_n = 180
            pad = q15_floor[None, :] + rng_pad.normal(0.0, 1.2, size=(pad_n, 22))
            tol_pad = np.vstack([pad, tol_mins])
            t_pad = np.concatenate(
                [
                    np.arange(pad_n, dtype=np.int64),
                    np.arange(pad_n + 5, pad_n + 5 + n_mins, dtype=np.int64),
                ]
            )
            ok_pad = np.ones(len(tol_pad), dtype=bool)

            xf_c, fnames, _ = extract_spectral_features(
                tol_pad, t_pad, ok_pad, local_window_minutes=local_window_minutes
            )
            p_gbt = predict_probabilities(models["gbt"], xf_c)[pad_n:]
            p_lr5 = predict_probabilities(models["lr_5"], xf_c)[pad_n:]
            ex_low = xf_c[pad_n:, fnames.index("min_63_125_ex24")]
            contrast_y = compute_11min_contrast(
                tol_mins, np.arange(n_mins, dtype=np.int64), np.ones(n_mins, dtype=bool)
            )

            cpa_lo = max(0, cpa_min_idx - 2)
            cpa_hi = min(n_mins, cpa_min_idx + 3)

            causal_cpa_gbt = float("nan")
            if cpa_min_idx >= 5:
                pre_floor = np.median(tol_mins[:3], axis=0)
                pad_pre = pre_floor[None, :] + rng_pad.normal(0.0, 1.2, size=(pad_n, 22))
                xf_pre, _, _ = extract_spectral_features(
                    np.vstack([pad_pre, tol_mins]),
                    t_pad,
                    ok_pad,
                    local_window_minutes=local_window_minutes,
                )
                p_pre = predict_probabilities(models["gbt"], xf_pre)[pad_n:]
                causal_cpa_gbt = round(float(np.nanmax(p_pre[cpa_lo:cpa_hi])), 4)

            ph_cap: dict[str, dict[str, float]] = {}
            for sc in sched_list:
                spec = STANDARD_SCHEDULES[sc]
                phs = list(range(20)) if spec.period_minutes == 20 else list(range(0, 60, 5))
                hit_cpa_gbt = 0
                hit_any_gbt = 0
                hit_cpa_lr5 = 0
                hit_any_lr5 = 0
                for phi in phs:
                    sm_ev = schedule_mask_for_minutes(np.arange(n_mins, dtype=np.int64), spec, phi)
                    sm_pad = np.concatenate([np.ones(pad_n, dtype=bool), sm_ev])
                    xf_m, _, _ = extract_spectral_features(
                        tol_pad, t_pad, sm_pad, local_window_minutes=local_window_minutes
                    )
                    pm_gbt = predict_probabilities(models["gbt"], xf_m)[pad_n:]
                    pm_lr5 = predict_probabilities(models["lr_5"], xf_m)[pad_n:]
                    if np.any(
                        sm_ev[cpa_lo:cpa_hi]
                        & np.isfinite(pm_gbt[cpa_lo:cpa_hi])
                        & (pm_gbt[cpa_lo:cpa_hi] >= 0.50)
                    ):
                        hit_cpa_gbt += 1
                    if np.any(sm_ev & np.isfinite(pm_gbt) & (pm_gbt >= 0.50)):
                        hit_any_gbt += 1
                    if np.any(
                        sm_ev[cpa_lo:cpa_hi]
                        & np.isfinite(pm_lr5[cpa_lo:cpa_hi])
                        & (pm_lr5[cpa_lo:cpa_hi] >= 0.50)
                    ):
                        hit_cpa_lr5 += 1
                    if np.any(sm_ev & np.isfinite(pm_lr5) & (pm_lr5 >= 0.50)):
                        hit_any_lr5 += 1
                ph_cap[sc] = {
                    "cpa_pm2m_gbt_pct": round(100.0 * hit_cpa_gbt / len(phs), 1),
                    "any_min_gbt_pct": round(100.0 * hit_any_gbt / len(phs), 1),
                    "cpa_pm2m_lr5_pct": round(100.0 * hit_cpa_lr5 / len(phs), 1),
                    "any_min_lr5_pct": round(100.0 * hit_any_lr5 / len(phs), 1),
                }

            y_cpa = (
                round(float(np.nanmax(contrast_y[cpa_lo:cpa_hi])), 2)
                if np.any(np.isfinite(contrast_y[cpa_lo:cpa_hi]))
                else float("nan")
            )
            events_out.append(
                {
                    "event_id": ev_id,
                    "flac_member": Path(flac_member).name,
                    "dur_min": n_mins,
                    "cpa_min_idx": cpa_min_idx,
                    "cpa_ex63_125_max_db": round(float(np.nanmax(ex_low[cpa_lo:cpa_hi])), 2),
                    "cpa_p_gbt_max": round(float(np.nanmax(p_gbt[cpa_lo:cpa_hi])), 4),
                    "cpa_p_gbt_causal_pre3m_max": causal_cpa_gbt,
                    "cpa_p_lr5_max": round(float(np.nanmax(p_lr5[cpa_lo:cpa_hi])), 4),
                    "cpa_contrast_y_max_db": y_cpa,
                    "peak_err_gbt_min": int(np.nanargmax(p_gbt) - cpa_min_idx),
                    "peak_err_lr5_min": int(np.nanargmax(p_lr5) - cpa_min_idx),
                    "schedule_capture": ph_cap,
                }
            )

    agg_sched = {
        sc: {
            "mean_cpa_pm2m_gbt_pct": round(
                float(np.mean([e["schedule_capture"][sc]["cpa_pm2m_gbt_pct"] for e in events_out])),
                2,
            ),
            "mean_any_min_gbt_pct": round(
                float(np.mean([e["schedule_capture"][sc]["any_min_gbt_pct"] for e in events_out])),
                2,
            ),
            "mean_cpa_pm2m_lr5_pct": round(
                float(np.mean([e["schedule_capture"][sc]["cpa_pm2m_lr5_pct"] for e in events_out])),
                2,
            ),
            "mean_any_min_lr5_pct": round(
                float(np.mean([e["schedule_capture"][sc]["any_min_lr5_pct"] for e in events_out])),
                2,
            ),
        }
        for sc in sched_list
    }

    return {
        "n_events": len(events_out),
        "n_gbt_ge05_at_cpa": sum(1 for e in events_out if float(e["cpa_p_gbt_max"]) >= 0.50),
        "n_gbt_causal_pre3m_ge05": sum(
            1
            for e in events_out
            if not math.isnan(float(e["cpa_p_gbt_causal_pre3m_max"]))
            and float(e["cpa_p_gbt_causal_pre3m_max"]) >= 0.50
        ),
        "n_lr5_ge05_at_cpa": sum(1 for e in events_out if float(e["cpa_p_lr5_max"]) >= 0.50),
        "n_ex63_125_ge6db_at_cpa": sum(
            1 for e in events_out if float(e["cpa_ex63_125_max_db"]) >= 6.0
        ),
        "aggregate_schedule_capture": agg_sched,
        "events": events_out,
    }
