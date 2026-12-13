"""Held-out evaluation across US SanctSound, AccessAIS, MovingShip, and South African archives."""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import time
import zipfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from .ais import extract_ais_near_stations_for_date, summarize_ais_encounters_and_minutes
from .bands import SUPPORTED_22_BAND_COLUMNS
from .features import (
    MODEL_KEYS,
    FittedClassifier,
    compute_11min_contrast,
    extract_spectral_features,
    fit_classifiers,
    predict_probabilities,
)
from .movingship import evaluate_movingship_10_flac
from .noaa import ingest_sanctsound_deployment
from .sa_archive import (
    SITE_PARQUET_FILES,
    extract_startup_transients,
    screen_sa_site_minutes,
)
from .sa_eval import build_10_station_coastal_map, evaluate_sa_dense_deployment
from .schedules import (
    EVALUATION_SCHEDULE_PHASES,
    STANDARD_SCHEDULES,
    decompose_daily_errors,
    evaluate_daily_schedule,
    schedule_mask_for_minutes,
    timestamps_to_minutes,
    verify_schedule_mask_isolation,
)
from .stats import (
    holm_bonferroni,
    paired_block_bootstrap_auroc,
    paired_block_bootstrap_event_capture,
    paired_calendar_block_bootstrap,
    sanitize_json,
)


def prepare_sanctsound_arrays(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Sort one SanctSound minute DataFrame and extract aligned spectral and label arrays.

    Returns ``(sorted_df, tol22, ok, time_min, day_ids, minute_of_hour, y0, y4, valid)``, where
    ``valid`` requires ``effort_sec >= 55``, 22 finite bands, and at least 24 h of prior record.
    """
    ordered = df.sort_values("t_utc").reset_index(drop=True)
    tol22 = ordered[list(SUPPORTED_22_BAND_COLUMNS)].to_numpy(dtype=np.float64)
    ok = (ordered["effort_sec"] >= 55.0).to_numpy() & np.all(np.isfinite(tol22), axis=1)
    time_min = timestamps_to_minutes(ordered["t_utc"])
    day_ids = ordered["day_utc"].to_numpy(dtype=str)
    minute_of_hour = ordered["minute_of_hour"].to_numpy(dtype=np.int64)
    y0 = ordered["ship_frac_e0"].to_numpy(dtype=np.float64)
    y4 = ordered["ship_frac_e4"].to_numpy(dtype=np.float64)
    valid = ok & (time_min >= (time_min[0] + 1440))
    return ordered, tol22, ok, time_min, day_ids, minute_of_hour, y0, y4, valid


def _extract_schedule_features(
    schedule_name: str,
    phase: int,
    tol22: np.ndarray,
    time_min: np.ndarray,
    minute_of_hour: np.ndarray,
    valid_ok: np.ndarray,
    local_window_minutes: int,
) -> tuple[str, int, np.ndarray]:
    sm = (
        schedule_mask_for_minutes(minute_of_hour, STANDARD_SCHEDULES[schedule_name], phase)
        & valid_ok
    )
    xf, _, _ = extract_spectral_features(
        tol22, time_min, sm, local_window_minutes=local_window_minutes
    )
    return schedule_name, phase, xf


def evaluate_event_capture(
    te_df: pd.DataFrame,
    valid_te: np.ndarray,
    minute_of_hour: np.ndarray,
    pred_by_sched_phase: Mapping[str, Mapping[int, np.ndarray]],
    *,
    thresh: float = 0.50,
) -> dict[str, object]:
    """Compute duration-stratified core passage detection and unlabelled-minute alert rates."""
    ev_id = te_df["ship_event_id"].to_numpy(dtype=np.int32)
    ev_dur = te_df["ship_event_dur_min"].to_numpy(dtype=np.float64)
    core_m = (te_df["ship_frac_e4"].to_numpy(dtype=np.float64) >= 0.5) & valid_te
    unlab = (~(te_df["ship_frac_e0"].to_numpy(dtype=np.float64) > 0.0)) & valid_te

    uniq_evs = np.unique(ev_id[core_m])
    uniq_evs = uniq_evs[uniq_evs >= 0]
    ev_cores = [
        (int(eid), float(ev_dur[idx[0]]), idx)
        for eid in uniq_evs
        if len(idx := np.flatnonzero((ev_id == eid) & core_m)) > 0
    ]

    strata = (
        ("all", 0.0, 1e9),
        ("short_lt15m", 0.0, 15.0),
        ("med_15_45m", 15.0, 45.0),
        ("long_gt45m", 45.0, 1e9),
    )

    out: dict[str, object] = {"n_core_events": len(ev_cores), "schedules": {}}
    schedules_out: dict[str, object] = {}
    for sname, ph_dict in pred_by_sched_phase.items():
        spec = STANDARD_SCHEDULES[sname]
        stratum_opp: dict[str, list[float]] = {st[0]: [] for st in strata}
        stratum_det: dict[str, list[float]] = {st[0]: [] for st in strata}
        unlab_rates = []
        for phi, pred in ph_dict.items():
            sm = schedule_mask_for_minutes(minute_of_hour, spec, phi) & valid_te
            flagged = sm & np.isfinite(pred) & (pred >= thresh)
            if np.any(sm & unlab):
                unlab_rates.append(float(np.mean(flagged[sm & unlab])))
            for st_name, d_lo, d_hi in strata:
                sub_evs = [idx for _, d, idx in ev_cores if d_lo <= d < d_hi]
                if not sub_evs:
                    continue
                n_opp = sum(1 for idx in sub_evs if np.any(sm[idx]))
                n_det = sum(1 for idx in sub_evs if np.any(flagged[idx]))
                stratum_opp[st_name].append(100.0 * n_opp / len(sub_evs))
                stratum_det[st_name].append(100.0 * n_det / len(sub_evs))
        schedules_out[sname] = {
            "unlabelled_flag_rate_pct": (
                round(100.0 * float(np.mean(unlab_rates)), 2) if unlab_rates else float("nan")
            ),
            "strata": {
                st_name: {
                    "n_events": sum(1 for _, d, _ in ev_cores if d_lo <= d < d_hi),
                    "opportunity_pct": (
                        round(float(np.mean(stratum_opp[st_name])), 2)
                        if stratum_opp[st_name]
                        else float("nan")
                    ),
                    "detected_core_pct": (
                        round(float(np.mean(stratum_det[st_name])), 2)
                        if stratum_det[st_name]
                        else float("nan")
                    ),
                }
                for st_name, d_lo, d_hi in strata
            },
        }
    out["schedules"] = schedules_out
    return out


def evaluate_us_deployment(
    df: pd.DataFrame,
    models: Mapping[str, FittedClassifier],
    *,
    local_window_minutes: int = 3,
    max_workers: int = 8,
    export_case_day: bool = False,
    min_valid_full_day: int = 1296,
    bootstrap_block_days: int = 2,
    bootstrap_draws: int = 5000,
    bootstrap_seed: int = 20261213,
) -> tuple[dict[str, object], dict[str, dict[int, np.ndarray]]]:
    """Evaluate one held-out US SanctSound deployment across models and duty-cycle schedules."""
    df, tol22, ok, time_min, day_ids, minute_of_hour, y0, y4, valid = prepare_sanctsound_arrays(df)

    sm_iso = (
        schedule_mask_for_minutes(minute_of_hour[:4000], STANDARD_SCHEDULES["3x5"], 0) & ok[:4000]
    )
    iso_diff = verify_schedule_mask_isolation(
        tol22[:4000],
        sm_iso,
        lambda xi, mi: predict_probabilities(
            models["gbt"],
            extract_spectral_features(
                xi, time_min[:4000], mi, local_window_minutes=local_window_minutes
            )[0],
        ),
    )

    xf_60, _, bg_60 = extract_spectral_features(
        tol22, time_min, ok, local_window_minutes=local_window_minutes
    )
    contrast_y = compute_11min_contrast(tol22, time_min, ok)
    c11_ok = valid & np.isfinite(contrast_y)

    cont: dict[str, object] = {
        "n_valid_min": int(np.sum(valid)),
        "mean_ship_e0_pct": round(100.0 * float(np.mean(y0[valid])), 2),
        "mean_ship_e4_pct": round(100.0 * float(np.mean(y4[valid])), 2),
        "isolation_max_diff": iso_diff,
        "contrast_11min": {
            "eligibility_60_pct": round(100.0 * float(np.mean(c11_ok[valid])), 2),
            "eligibility_3x5_pct": 0.0,
            "auroc_e0": round(
                float(roc_auc_score((y0[c11_ok] >= 0.5).astype(int), contrast_y[c11_ok])), 4
            ),
            "ap_e0": round(
                float(average_precision_score((y0[c11_ok] >= 0.5).astype(int), contrast_y[c11_ok])),
                4,
            ),
            "auroc_e4": (
                round(float(roc_auc_score((y4[c11_ok] >= 0.5).astype(int), contrast_y[c11_ok])), 4)
                if np.any(y4[c11_ok] >= 0.5)
                else float("nan")
            ),
        },
    }
    p60_map: dict[str, np.ndarray] = {}
    for mn, clf in models.items():
        p60 = predict_probabilities(clf, xf_60)
        p60_map[mn] = p60
        okm = valid & np.isfinite(p60)
        cont[mn] = {
            "auroc_e0": round(float(roc_auc_score((y0[okm] >= 0.5).astype(int), p60[okm])), 4),
            "ap_e0": round(
                float(average_precision_score((y0[okm] >= 0.5).astype(int), p60[okm])), 4
            ),
            "auroc_e4": (
                round(float(roc_auc_score((y4[okm] >= 0.5).astype(int), p60[okm])), 4)
                if np.any(y4[okm] >= 0.5)
                else float("nan")
            ),
            "mean_pred_pct": round(100.0 * float(np.mean(p60[okm])), 2),
            "brier_e0": round(float(np.mean((p60[okm] - y0[okm]) ** 2)), 4),
        }

    common_mask = c11_ok & np.isfinite(p60_map["gbt"]) & np.isfinite(p60_map["lr_5"])
    cont["paired_auroc_vs_contrast_11min"] = {
        "n_common_min": int(np.sum(common_mask)),
        "gbt_minus_contrast_11min": paired_block_bootstrap_auroc(
            day_ids[common_mask],
            (y0[common_mask] >= 0.5).astype(int),
            p60_map["gbt"][common_mask],
            contrast_y[common_mask],
            block_days=bootstrap_block_days,
            n_draws=2000,
            seed=bootstrap_seed,
        ),
        "lr_5_minus_contrast_11min": paired_block_bootstrap_auroc(
            day_ids[common_mask],
            (y0[common_mask] >= 0.5).astype(int),
            p60_map["lr_5"][common_mask],
            contrast_y[common_mask],
            block_days=bootstrap_block_days,
            n_draws=2000,
            seed=bootstrap_seed + 1,
        ),
    }

    feat_cache: dict[tuple[str, int], np.ndarray] = {("continuous", 0): xf_60}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(
                _extract_schedule_features,
                sname,
                phi,
                tol22,
                time_min,
                minute_of_hour,
                ok,
                local_window_minutes,
            )
            for sname, phs in EVALUATION_SCHEDULE_PHASES
            if sname != "continuous"
            for phi in phs
        ]
        for fut in futs:
            sname, phi, xf = fut.result()
            feat_cache[(sname, phi)] = xf

    sched_res: dict[str, dict[str, object]] = {}
    day_arrays: dict[tuple[str, str], dict[str, object]] = {}
    pred_for_events: dict[str, dict[str, dict[int, np.ndarray]]] = {m: {} for m in ("lr_5", "gbt")}

    for sname, phs in EVALUATION_SCHEDULE_PHASES:
        sched_res[sname] = {}
        for mn in MODEL_KEYS:
            pred_ph = {
                phi: predict_probabilities(models[mn], feat_cache[(sname, phi)]) for phi in phs
            }
            if mn in pred_for_events:
                pred_for_events[mn][sname] = pred_ph
            ev = evaluate_daily_schedule(
                day_ids,
                minute_of_hour,
                valid,
                y0,
                sname,
                pred_ph,
                binary_threshold=0.50,
                min_valid_full_day=min_valid_full_day,
            )
            day_arrays[(mn, sname)] = ev
            sched_res[sname][mn] = {
                k: v for k, v in ev.items() if not isinstance(v, np.ndarray) and k != "days"
            }

    contrasts: dict[str, dict[str, object]] = {}
    for mn in ("lr_5", "gbt"):
        contrasts[mn] = {}
        for cname, sa, sb in (
            ("3x5_minus_1x15", "3x5", "1x15"),
            ("2x7p5_minus_1x15", "2x7p5", "1x15"),
            ("3x5_drop_first_minus_1x15_drop_first", "3x5_drop_first", "1x15_drop_first"),
            ("2x7p5_drop_first_minus_1x15_drop_first", "2x7p5_drop_first", "1x15_drop_first"),
        ):
            ea = day_arrays[(mn, sa)]
            eb = day_arrays[(mn, sb)]
            if ea.get("n_days", 0) == 0 or eb.get("n_days", 0) == 0:
                continue
            cdays = sorted(set(ea["days"]) & set(eb["days"]))
            ia = np.array([ea["days"].index(d) for d in cdays], dtype=np.int64)
            ib = np.array([eb["days"].index(d) for d in cdays], dtype=np.int64)
            contrasts[mn][cname] = {
                "sampling_mae": paired_calendar_block_bootstrap(
                    cdays,
                    ea["day_mae_sampling"][ia],
                    eb["day_mae_sampling"][ib],
                    block_days=bootstrap_block_days,
                    n_draws=bootstrap_draws,
                    seed=bootstrap_seed,
                ),
                "bias_removed_mae": paired_calendar_block_bootstrap(
                    cdays,
                    ea["day_mae_bias_removed"][ia],
                    eb["day_mae_bias_removed"][ib],
                    block_days=bootstrap_block_days,
                    n_draws=bootstrap_draws,
                    seed=bootstrap_seed,
                ),
                "binary_bias_removed_mae": paired_calendar_block_bootstrap(
                    cdays,
                    ea["day_binary_mae_bias_removed"][ia],
                    eb["day_binary_mae_bias_removed"][ib],
                    block_days=bootstrap_block_days,
                    n_draws=bootstrap_draws,
                    seed=bootstrap_seed,
                ),
                "total_mae": paired_calendar_block_bootstrap(
                    cdays,
                    ea["day_mae_total"][ia],
                    eb["day_mae_total"][ib],
                    block_days=bootstrap_block_days,
                    n_draws=bootstrap_draws,
                    seed=bootstrap_seed,
                ),
                "event_core_capture": paired_block_bootstrap_event_capture(
                    df,
                    valid,
                    minute_of_hour,
                    pred_for_events[mn][sa],
                    sa,
                    pred_for_events[mn][sb],
                    sb,
                    thresh=0.50,
                    block_days=bootstrap_block_days,
                    n_draws=bootstrap_draws,
                    seed=bootstrap_seed,
                ),
            }

    passage_capture = {
        mn: evaluate_event_capture(df, valid, minute_of_hour, pred_for_events[mn], thresh=0.50)
        for mn in ("lr_5", "gbt")
    }

    case_export = None
    if export_case_day:
        d_res = decompose_daily_errors(
            day_ids,
            valid,
            y0,
            np.ones(len(time_min), dtype=bool),
            p60_map["gbt"],
            min_valid_full_day=min_valid_full_day,
        )
        if d_res.get("n_days", 0) > 0:
            med_d = float(np.median(d_res["D"]))
            chosen_day = d_res["days"][int(np.argmin(np.abs(d_res["D"] - med_d)))]
            m_d = day_ids == chosen_day
            case_export = {
                "chosen_day_utc": chosen_day,
                "selection_rule": "complete_day_closest_to_median_ship_occupancy",
                "t_utc": [str(x) for x in df.loc[m_d, "t_utc"]],
                "tol22_excess_vs_bg24": np.round(tol22[m_d] - bg_60[m_d], 2).tolist(),
                "ship_frac_e0": np.round(y0[m_d], 3).tolist(),
                "ship_frac_e4": np.round(y4[m_d], 3).tolist(),
                "p_gbt_60": np.round(p60_map["gbt"][m_d], 4).tolist(),
                "p_lr5_60": np.round(p60_map["lr_5"][m_d], 4).tolist(),
                "p_lr1_60": np.round(p60_map["lr_1"][m_d], 4).tolist(),
                "contrast_11min_y_db": np.round(
                    np.where(np.isfinite(contrast_y[m_d]), contrast_y[m_d], -99.0), 2
                ).tolist(),
                "p_gbt_1x15_ph0": np.round(
                    np.where(
                        np.isfinite(pred_for_events["gbt"]["1x15"][0][m_d]),
                        pred_for_events["gbt"]["1x15"][0][m_d],
                        -1.0,
                    ),
                    4,
                ).tolist(),
                "p_gbt_3x5_ph0": np.round(
                    np.where(
                        np.isfinite(pred_for_events["gbt"]["3x5"][0][m_d]),
                        pred_for_events["gbt"]["3x5"][0][m_d],
                        -1.0,
                    ),
                    4,
                ).tolist(),
            }

    return (
        {
            "continuous": cont,
            "schedules": sched_res,
            "contrasts": contrasts,
            "event_capture": passage_capture,
            "case_export": case_export,
        },
        pred_for_events["gbt"],
    )


def evaluate_ais_for_deployment(
    df: pd.DataFrame,
    site: str,
    lat: float,
    lon: float,
    sample_dates: list[str],
    models: Mapping[str, FittedClassifier],
    masked_preds_gbt: Mapping[str, Mapping[int, np.ndarray]],
    *,
    local_window_minutes: int = 3,
) -> dict[str, object]:
    """Compare acoustic scores against geometric AccessAIS transits and day-shifted controls."""
    df, tol22, ok_all, t_all, _, _, _, _, _ = prepare_sanctsound_arrays(df)
    xf_60, fnames, _ = extract_spectral_features(
        tol22, t_all, ok_all, local_window_minutes=local_window_minutes
    )
    p_gbt_60 = predict_probabilities(models["gbt"], xf_60)
    p_lr5_60 = predict_probabilities(models["lr_5"], xf_60)
    ex_63_125 = xf_60[:, fnames.index("min_63_125_ex24")]

    pings_list = [
        extract_ais_near_stations_for_date(
            d_iso, {site: (lat, lon)}, box_deg=0.35, max_radius_km=20.0
        )[site]
        for d_iso in sample_dates
    ]
    pings = pd.concat(pings_list, ignore_index=True) if pings_list else pd.DataFrame()

    m_dates = df["day_utc"].isin(sample_dates).to_numpy()
    sub = df.loc[m_dates].reset_index(drop=True)
    if len(sub) == 0:
        return {"n_minutes": 0}
    enc_df, min_ais = summarize_ais_encounters_and_minutes(pings, sub["t_utc"], radius_km=10.0)
    merged = pd.concat([sub, min_ais.drop(columns=["t_utc"])], axis=1)
    merged["p_gbt"] = p_gbt_60[m_dates]
    merged["p_lr5"] = p_lr5_60[m_dates]
    merged["ex_63_125"] = ex_63_125[m_dates]
    merged["mod"] = (
        pd.to_datetime(merged["t_utc"]).dt.hour * 60 + pd.to_datetime(merged["t_utc"]).dt.minute
    )

    m_ais5 = merged["ais_n_vessels_5km"] > 0
    m_ais10 = merged["ais_n_vessels_10km"] > 0
    m_mov5 = merged["ais_min_dist_moving_km"] <= 5.0
    ship_e0 = merged["ship_frac_e0"] >= 0.5

    present_dates = sorted(merged["day_utc"].unique().tolist())
    rot_map = {
        present_dates[i]: present_dates[(i + 1) % len(present_dates)]
        for i in range(len(present_dates))
    }
    ais5_lut = dict(
        zip(
            zip(merged["day_utc"], merged["mod"], strict=True),
            m_ais5.to_numpy(dtype=bool),
            strict=True,
        )
    )
    ais10_lut = dict(
        zip(
            zip(merged["day_utc"], merged["mod"], strict=True),
            m_ais10.to_numpy(dtype=bool),
            strict=True,
        )
    )
    sh5 = np.array(
        [
            ais5_lut.get((rot_map[d], int(m)), False)
            for d, m in zip(merged["day_utc"], merged["mod"], strict=True)
        ],
        dtype=bool,
    )
    sh10 = np.array(
        [
            ais10_lut.get((rot_map[d], int(m)), False)
            for d, m in zip(merged["day_utc"], merged["mod"], strict=True)
        ],
        dtype=bool,
    )

    enc_sched_capture: dict[str, dict[str, float | int]] = {}
    if len(enc_df) > 0:
        mov_enc = enc_df[(enc_df["is_moving"]) & (enc_df["cpa_dist_km"] <= 5.0)].reset_index(
            drop=True
        )
        moh_sub = merged["minute_of_hour"].to_numpy(dtype=np.int64)
        t_sub = pd.to_datetime(merged["t_utc"]).to_numpy()
        for sc in ("continuous", "1x15", "2x7p5", "3x5", "3x5_drop_first"):
            if sc not in masked_preds_gbt:
                continue
            spec = STANDARD_SCHEDULES[sc]
            opp_rates, det_rates = [], []
            for phi, full_p in sorted(masked_preds_gbt[sc].items()):
                p_sub = full_p[m_dates]
                sm = schedule_mask_for_minutes(moh_sub, spec, phi)
                fl = sm & np.isfinite(p_sub) & (p_sub >= 0.50)
                if len(mov_enc) == 0:
                    continue
                n_o = 0
                n_d = 0
                for _, er in mov_enc.iterrows():
                    ts_s = pd.Timestamp(er["t_start_utc"])
                    ts_e = pd.Timestamp(er["t_end_utc"])
                    if ts_s.tzinfo is not None:
                        ts_s = ts_s.tz_convert("UTC").tz_localize(None)
                    if ts_e.tzinfo is not None:
                        ts_e = ts_e.tz_convert("UTC").tz_localize(None)
                    in_sp = (t_sub >= np.datetime64(ts_s.floor("min"))) & (
                        t_sub <= np.datetime64(ts_e.floor("min"))
                    )
                    n_o += int(np.any(in_sp & sm))
                    n_d += int(np.any(in_sp & fl))
                opp_rates.append(100.0 * n_o / len(mov_enc))
                det_rates.append(100.0 * n_d / len(mov_enc))
            enc_sched_capture[sc] = {
                "n_moving_le5km": int(len(mov_enc)),
                "opportunity_pct": round(float(np.mean(opp_rates)), 1)
                if opp_rates
                else float("nan"),
                "detected_pct": round(float(np.mean(det_rates)), 1) if det_rates else float("nan"),
            }

    return {
        "site": site,
        "sample_dates": sample_dates,
        "n_minutes": int(len(merged)),
        "n_encounters_10km": int(len(enc_df)),
        "n_moving_le5km": int(len(enc_df[(enc_df["is_moving"]) & (enc_df["cpa_dist_km"] <= 5.0)]))
        if len(enc_df)
        else 0,
        "pct_min_ais5": round(100.0 * float(m_ais5.mean()), 2),
        "pct_min_ais10": round(100.0 * float(m_ais10.mean()), 2),
        "p_ship_given_ais5": round(100.0 * float(ship_e0[m_ais5].mean()), 2)
        if m_ais5.any()
        else float("nan"),
        "p_ship_given_mov5": round(100.0 * float(ship_e0[m_mov5].mean()), 2)
        if m_mov5.any()
        else float("nan"),
        "p_ship_given_no_ais10": (
            round(100.0 * float(ship_e0[~m_ais10].mean()), 2) if (~m_ais10).any() else float("nan")
        ),
        "shifted_control_p_ship_given_ais5": (
            round(100.0 * float(ship_e0[sh5].mean()), 2) if sh5.any() else float("nan")
        ),
        "shifted_control_p_ship_given_ais10": (
            round(100.0 * float(ship_e0[sh10].mean()), 2) if sh10.any() else float("nan")
        ),
        "median_ex63_125_mov5_db": (
            round(float(np.nanmedian(merged.loc[m_mov5, "ex_63_125"])), 2)
            if m_mov5.any()
            else float("nan")
        ),
        "median_ex63_125_no_ais10_db": (
            round(float(np.nanmedian(merged.loc[~m_ais10, "ex_63_125"])), 2)
            if (~m_ais10).any()
            else float("nan")
        ),
        "mean_p_gbt_mov5": (
            round(float(np.nanmean(merged.loc[m_mov5, "p_gbt"])), 4)
            if m_mov5.any()
            else float("nan")
        ),
        "mean_p_gbt_no_ais10": (
            round(float(np.nanmean(merged.loc[~m_ais10, "p_gbt"])), 4)
            if (~m_ais10).any()
            else float("nan")
        ),
        "mean_p_lr5_mov5": (
            round(float(np.nanmean(merged.loc[m_mov5, "p_lr5"])), 4)
            if m_mov5.any()
            else float("nan")
        ),
        "mean_p_lr5_no_ais10": (
            round(float(np.nanmean(merged.loc[~m_ais10, "p_lr5"])), 4)
            if (~m_ais10).any()
            else float("nan")
        ),
        "moving_le5km_schedule_capture": enc_sched_capture,
    }


def fit_us_development_models(
    noaa_dev_dir: Path,
    *,
    local_window_minutes: int,
    seed: int,
) -> dict[str, FittedClassifier]:
    """Ingest (if not cached) and fit the five classifiers on pooled SB01_14 and SB03_14."""
    for site, dep in (("SB01", "14"), ("SB03", "14")):
        if not (noaa_dev_dir / f"sanctsound_{site}_{dep}_1min_tol25.parquet").exists():
            ingest_sanctsound_deployment(site, dep, noaa_dev_dir, max_workers=8)

    xs_tr, ys_tr, ns_tr = [], [], []
    fnames_ref: list[str] | None = None
    for site, dep in (("SB01", "14"), ("SB03", "14")):
        df_tr = pd.read_parquet(noaa_dev_dir / f"sanctsound_{site}_{dep}_1min_tol25.parquet")
        _, tol22, ok_tr, t_tr, _, _, y0_tr, _, valid_tr = prepare_sanctsound_arrays(df_tr)
        xf, fn, _ = extract_spectral_features(
            tol22, t_tr, ok_tr, local_window_minutes=local_window_minutes
        )
        fnames_ref = fn
        m = valid_tr & np.all(np.isfinite(xf), axis=1)
        xs_tr.append(xf[m])
        ys_tr.append(y0_tr[m])
        ns_tr.append(int(np.sum(m)))

    total_n = sum(ns_tr)
    sw_all = np.concatenate(
        [np.full(nm, total_n / (2.0 * float(nm)), dtype=np.float64) for nm in ns_tr]
    )
    if fnames_ref is None:
        raise RuntimeError("No US development features extracted")
    models = fit_classifiers(
        np.vstack(xs_tr), np.concatenate(ys_tr), fnames_ref, sample_weight=sw_all, seed=seed
    )
    p_chk = predict_probabilities(models["gbt"], xs_tr[0])
    if float(np.nanstd(p_chk)) <= 0.15:
        raise RuntimeError(
            f"Trained GBT predictions collapsed on development data: std={np.nanstd(p_chk)}"
        )
    print(
        f"Trained 5 classifiers on {total_n} development minutes (std={np.nanstd(p_chk):.3f}).",
        flush=True,
    )
    return models


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate US, AccessAIS, MovingShip, and South African archives."
    )
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--sa-zip", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-workers", type=int, default=8)
    args = ap.parse_args()

    if not args.config.exists():
        raise FileNotFoundError(f"Study configuration file not found: {args.config}")
    if not args.sa_zip.exists():
        raise FileNotFoundError(f"South African acoustics archive not found: {args.sa_zip}")

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    local_window = int(config["local_window_minutes"])
    seed = int(config["random_seed"])
    b_days = int(config["bootstrap_block_days"])
    b_draws = int(config["bootstrap_draws"])
    b_seed = int(config["bootstrap_seed"])
    min_full_day = int(config["min_full_day_minutes"])
    partial_day = int(config["partial_day_minutes"])

    print("Fitting classifiers on US development deployments (SB01_14, SB03_14)...", flush=True)
    models = fit_us_development_models(
        args.work_dir / "noaa_dev", local_window_minutes=local_window, seed=seed
    )

    print(
        "Evaluating held-out US SanctSound deployments (SB03_16, SB01_16, GR01_06)...", flush=True
    )
    noaa_eval_dir = args.work_dir / "noaa_eval"
    us_eval: dict[str, object] = {}
    us_dfs: dict[str, pd.DataFrame] = {}
    us_metas: dict[str, dict[str, object]] = {}
    us_masked_preds: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    us_primary_pvals: dict[str, float] = {}

    for site, dep, exp_case in (("SB03", "16", True), ("SB01", "16", False), ("GR01", "06", True)):
        t_u = time.perf_counter()
        pq_p = noaa_eval_dir / f"sanctsound_{site}_{dep}_1min_tol25.parquet"
        if not pq_p.exists():
            meta = ingest_sanctsound_deployment(site, dep, noaa_eval_dir, max_workers=8)
        else:
            meta = json.loads(
                (noaa_eval_dir / f"sanctsound_{site}_{dep}_meta.json").read_text(encoding="utf-8")
            )
        df_u = pd.read_parquet(pq_p)
        key = f"{site}_{dep}"
        us_dfs[key] = df_u
        us_metas[key] = meta
        ev_u, m_preds = evaluate_us_deployment(
            df_u,
            models,
            local_window_minutes=local_window,
            max_workers=args.max_workers,
            export_case_day=exp_case,
            min_valid_full_day=min_full_day,
            bootstrap_block_days=b_days,
            bootstrap_draws=b_draws,
            bootstrap_seed=b_seed,
        )
        us_masked_preds[key] = m_preds
        xml_meta = meta["xml_meta"]
        us_eval[key] = {
            "ingest_summary": {
                "n_minutes": meta["n_minutes_total"],
                "n_dense_days": meta["n_dense_days_ge90pct"],
                "t_min_utc": meta["t_min_utc"],
                "t_max_utc": meta["t_max_utc"],
                "ship_occupancy_e0_pct": round(float(meta["ship_occupancy_e0_pct"]), 2),
                "ship_occupancy_e4_pct": round(float(meta["ship_occupancy_e4_pct"]), 2),
                "doi": xml_meta.get("doi"),
                "lat": xml_meta.get("southBoundLatitude"),
                "lon": xml_meta.get("westBoundLongitude"),
                "hourly_agreement_med_abs_db": meta["hourly_tol_agreement"].get(
                    "overall_median_abs_diff_db"
                ),
            },
            "evaluation": {k: v for k, v in ev_u.items() if k != "case_export"},
        }
        if site in ("SB03", "SB01"):
            us_primary_pvals[f"{key}_auroc_vs_contrast_11min"] = ev_u["continuous"][
                "paired_auroc_vs_contrast_11min"
            ]["gbt_minus_contrast_11min"]["p_two_sided"]
            c_raw = ev_u["contrasts"]["gbt"].get("3x5_minus_1x15", {})
            if "event_core_capture" in c_raw:
                us_primary_pvals[f"{key}_event_cap_3x5_vs_1x15"] = c_raw["event_core_capture"][
                    "p_two_sided"
                ]
            if "sampling_mae" in c_raw:
                us_primary_pvals[f"{key}_sampling_mae_3x5_vs_1x15"] = c_raw["sampling_mae"][
                    "p_two_sided"
                ]
        if ev_u.get("case_export") is not None:
            case_path = args.out_dir / f"case_us_{key}.json"
            case_path.write_text(
                json.dumps(sanitize_json(ev_u["case_export"]), allow_nan=False), encoding="utf-8"
            )
        print(
            f"  Completed {key} in {time.perf_counter() - t_u:.1f}s "
            f"(GBT AUROC={ev_u['continuous']['gbt']['auroc_e0']})",
            flush=True,
        )

    holm_us = holm_bonferroni(us_primary_pvals)

    print("Evaluating NOAA AccessAIS transits on SB03_16 and GR01_06 dates...", flush=True)
    ais_eval: dict[str, object] = {}
    for key, site, dates in (
        ("SB03_16", "SB03", config["ais_dates"]["SB03_16"]),
        ("GR01_06", "GR01", config["ais_dates"]["GR01_06"]),
    ):
        lat = float(us_metas[key]["xml_meta"]["southBoundLatitude"])
        lon = float(us_metas[key]["xml_meta"]["westBoundLongitude"])
        ais_eval[key] = evaluate_ais_for_deployment(
            us_dfs[key],
            site,
            lat,
            lon,
            dates,
            models,
            us_masked_preds[key],
            local_window_minutes=local_window,
        )
        print(
            f"  AIS {key}: {ais_eval[key]['n_moving_le5km']} moving<=5km, "
            f"p_ship|mov5={ais_eval[key]['p_ship_given_mov5']}%",
            flush=True,
        )

    print("Evaluating 10 MovingShip FLAC passages...", flush=True)
    ms_report = evaluate_movingship_10_flac(
        args.work_dir, models, local_window_minutes=local_window
    )
    print(
        f"  MovingShip: GBT={ms_report['n_gbt_ge05_at_cpa']}/10, "
        f"LR(5)={ms_report['n_lr5_ge05_at_cpa']}/10",
        flush=True,
    )

    print("Running South African schedule and ST600 startup-transient evaluations...", flush=True)
    startup_spikes = extract_startup_transients(args.sa_zip)
    sa_targets: dict[str, tuple[str, pd.DataFrame, bool, int]] = {}
    with zipfile.ZipFile(args.sa_zip) as z:
        rb_c = screen_sa_site_minutes(
            pq.read_table(io.BytesIO(z.read(SITE_PARQUET_FILES[1]))).to_pandas(), 1
        )
        rb7 = rb_c[rb_c["recorder"] == "7005_Richards_Bay_7005.1.24000"]
        sa_targets["richards_bay_7005_jan_apr_2024"] = (
            "prospective_primary",
            rb7[
                (rb7["t_round"] >= pd.Timestamp("2024-01-01"))
                & (rb7["t_round"] < pd.Timestamp("2024-04-29"))
            ].copy(),
            True,
            min_full_day,
        )
        sa_targets["richards_bay_7005_may_2024"] = (
            "secondary_holdout",
            rb7[rb7["t_round"] >= pd.Timestamp("2024-04-30")].copy(),
            False,
            min_full_day,
        )
        db_c = screen_sa_site_minutes(
            pq.read_table(io.BytesIO(z.read(SITE_PARQUET_FILES[2]))).to_pandas(), 2
        )
        sa_targets["durban_8230_2025"] = ("secondary_holdout", db_c, True, min_full_day)
        sc_c = screen_sa_site_minutes(
            pq.read_table(io.BytesIO(z.read(SITE_PARQUET_FILES[5]))).to_pandas(), 5
        )
        sc8 = sc_c[sc_c["recorder"] == "URN_8321_8321.1.12000"]
        m_aprmay = (sc8["t_round"] >= pd.Timestamp("2024-04-20")) & (
            sc8["t_round"] <= pd.Timestamp("2024-05-31 23:59:59")
        )
        sc8_post = sc8[sc8["t_round"] >= pd.Timestamp("2024-06-02")].copy()
        sa_targets["st_croix_8321_jun_2024_plus"] = (
            "prospective_primary",
            sc8_post,
            False,
            min_full_day,
        )
        sa_targets["st_croix_8321_jun_2024_plus_45pct"] = (
            "prospective_sensitivity",
            sc8_post,
            False,
            partial_day,
        )
        sa_targets["st_croix_8321_apr_may_2024"] = (
            "secondary_holdout",
            sc8[m_aprmay].copy(),
            False,
            min_full_day,
        )

    sa_eval: dict[str, object] = {}
    pvals_prospective: dict[str, float] = {}
    pvals_secondary: dict[str, float] = {}

    for kname, (split_role, df_sa, exp_case, min_d) in sa_targets.items():
        t_s = time.perf_counter()
        res_sa = evaluate_sa_dense_deployment(
            df_sa,
            startup_spikes,
            models,
            local_window_minutes=local_window,
            max_workers=args.max_workers,
            export_case_day=exp_case,
            min_valid_full_day=min_d,
            bootstrap_block_days=b_days,
            bootstrap_draws=b_draws,
            bootstrap_seed=b_seed,
        )
        sa_eval[kname] = {
            "split_role": split_role,
            **{k: v for k, v in res_sa.items() if k != "case_export"},
        }
        if res_sa.get("case_export") is not None:
            case_path = args.out_dir / f"case_sa_{kname}.json"
            case_path.write_text(
                json.dumps(sanitize_json(res_sa["case_export"]), allow_nan=False), encoding="utf-8"
            )

        target_p = (
            pvals_prospective
            if split_role == "prospective_primary"
            else (pvals_secondary if split_role == "secondary_holdout" else None)
        )
        if target_p is not None:
            for ctag, suf in (
                ("clean_3x5_vs_1x15", "clean"),
                ("st600_raw_3x5_vs_1x15", "st600_raw"),
                ("st600_drop_first_3x5_vs_1x15", "st600_drop_first"),
            ):
                if ctag in res_sa["contrasts"]:
                    target_p[f"{kname}_{suf}"] = res_sa["contrasts"][ctag]["p_two_sided"]
        cb = res_sa["contrasts"].get("clean_3x5_vs_1x15", {})
        cu = res_sa["contrasts"].get("st600_raw_3x5_vs_1x15", {})
        print(
            f"  {kname} ({time.perf_counter() - t_s:.1f}s): "
            f"clean 3x5-1x15={cb.get('diff')} | st600 raw={cu.get('diff')}",
            flush=True,
        )

    holm_sa_prospective = holm_bonferroni(pvals_prospective)
    holm_sa_secondary = holm_bonferroni(pvals_secondary)

    rb_u = sa_eval["richards_bay_7005_jan_apr_2024"]["contrasts"]
    c1_pass = bool(
        rb_u["clean_3x5_vs_1x15"]["ci_high"] < 0.0
        and rb_u["clean_3x5_vs_1x15"]["diff"] <= -0.50
        and holm_sa_prospective["richards_bay_7005_jan_apr_2024_clean"] < 0.05
    )
    c2_pass = bool(
        rb_u["st600_raw_3x5_vs_1x15"]["ci_low"] > 3.0
        and holm_sa_prospective["richards_bay_7005_jan_apr_2024_st600_raw"] < 0.05
        and rb_u["st600_drop_first_3x5_vs_1x15"]["ci_high"] < 0.0
        and holm_sa_prospective["richards_bay_7005_jan_apr_2024_st600_drop_first"] < 0.05
    )
    c3_checks = {}
    for uk in ("SB03_16", "SB01_16"):
        ev = us_eval[uk]["evaluation"]
        da = ev["continuous"]["paired_auroc_vs_contrast_11min"]["gbt_minus_contrast_11min"]
        dc = ev["contrasts"]["gbt"]["3x5_minus_1x15"]["event_core_capture"]
        c3_checks[uk] = bool(
            da["diff"] >= 0.15
            and da["ci_low"] > 0.0
            and holm_us[f"{uk}_auroc_vs_contrast_11min"] < 0.05
            and dc["diff_pp"] >= 10.0
            and dc["ci_low"] > 0.0
            and holm_us[f"{uk}_event_cap_3x5_vs_1x15"] < 0.05
        )
    criteria = {
        "criterion_1_sa_clean_3x5_beats_1x15": c1_pass,
        "criterion_2_sa_startup_reversal_and_first_min_exclusion": c2_pass,
        "criterion_3_us_detection_and_passage_capture": all(c3_checks.values()),
        "criterion_3_per_deployment": c3_checks,
    }

    print("Computing ten-station South African coastal map and daily strips...", flush=True)
    map_data = build_10_station_coastal_map(
        args.sa_zip,
        models,
        local_window_minutes=local_window,
        bootstrap_block_days=b_days,
        bootstrap_draws=b_draws,
        bootstrap_seed=b_seed,
    )
    strips_path = args.out_dir / "sa_10station_daily_strips.json"
    strips_path.write_text(
        json.dumps(sanitize_json(map_data["daily_strips"]), allow_nan=False), encoding="utf-8"
    )

    report = sanitize_json(
        {
            "executed_at_utc": datetime.now(UTC).isoformat(),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "evaluation_criteria": criteria,
            "holm_bonferroni_us_primary": holm_us,
            "holm_bonferroni_sa_prospective": holm_sa_prospective,
            "holm_bonferroni_sa_secondary": holm_sa_secondary,
            "us_heldout": us_eval,
            "ais_verification": ais_eval,
            "movingship_10_flac": ms_report,
            "sa_heldout": sa_eval,
            "sa_10station_map": {
                "station_deployments": map_data["station_deployments"],
                "st_francis_native_1x15_vs_3x5": map_data["st_francis_native_1x15_vs_3x5"],
            },
        }
    )
    out_p = args.out_dir / "evaluation_report.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Evaluation completed in {report['elapsed_sec']}s -> {out_p}", flush=True)
    print(f"Evaluation criteria: {criteria}", flush=True)


if __name__ == "__main__":
    main()
