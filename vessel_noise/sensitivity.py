"""Development window comparisons, simulated signals, and South African threshold sensitivity."""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from .bands import SUPPORTED_22_BAND_COLUMNS
from .evaluate import evaluate_event_capture, prepare_sanctsound_arrays
from .features import (
    MODEL_KEYS,
    FittedClassifier,
    compute_11min_contrast,
    compute_causal_trailing_quantile,
    extract_spectral_features,
    fit_classifiers,
    predict_probabilities,
    smooth_hmm_probabilities,
)
from .sa_archive import SITE_PARQUET_FILES, screen_sa_site_minutes
from .schedules import (
    EVALUATION_SCHEDULE_PHASES,
    STANDARD_SCHEDULES,
    decompose_daily_errors,
    evaluate_daily_schedule,
    schedule_mask_for_minutes,
    timestamps_to_minutes,
    verify_schedule_mask_isolation,
)
from .stats import paired_calendar_block_bootstrap, sanitize_json


def run_simulated_signal_tests(
    models: Mapping[str, FittedClassifier],
    *,
    local_window_minutes: int = 3,
) -> dict[str, object]:
    """Evaluate classifiers on controlled ship, wind, broadband, impulse, and gain-offset tests."""
    rng = np.random.default_rng(20261213)
    n = 2160
    t_min = np.arange(n, dtype=np.int64)
    x0 = np.linspace(82.0, 58.0, 22)[None, :] + rng.normal(0.0, 1.2, size=(n, 22))
    mask_all = np.ones(n, dtype=bool)

    ship_prof = np.array(
        [6, 8, 9, 10, 10, 10, 10, 9, 8, 8, 7, 6, 5, 4, 3, 2, 1.5, 1.0, 0.5, 0.3, 0.2, 0.0],
        dtype=np.float64,
    )
    x_plat = x0.copy()
    x_plat[1600:1660] += ship_prof[None, :]

    x_wind = x0.copy()
    x_wind[1540:1720] += (
        np.sin(np.linspace(0, np.pi, 180))[:, None] * np.linspace(5.0, 10.0, 22)[None, :]
    )

    x_bb = x0.copy()
    x_bb[1600:1660] += 8.0

    x_imp = x0.copy()
    x_imp[1630, :12] += 30.0

    signals = {
        "ambient_stationary": x0.copy(),
        "ship_plateau_60m": x_plat,
        "wind_smooth_180m": x_wind,
        "flat_broadband_60m": x_bb,
        "impulse_1m_30db": x_imp,
    }

    offsets = rng.uniform(-20.0, 20.0, size=(1, 22))
    xf_p1, _, _ = extract_spectral_features(
        x_plat, t_min, mask_all, local_window_minutes=local_window_minutes
    )
    xf_p2, _, _ = extract_spectral_features(
        x_plat + offsets, t_min, mask_all, local_window_minutes=local_window_minutes
    )
    max_gain_drift = float(np.nanmax(np.abs(xf_p1[1500:] - xf_p2[1500:])))

    out_signals: dict[str, dict[str, dict[str, float]]] = {}
    for sname, x_arr in signals.items():
        xf, _, _ = extract_spectral_features(
            x_arr, t_min, mask_all, local_window_minutes=local_window_minutes
        )
        out_signals[sname] = {}
        for mname, clf in models.items():
            p = predict_probabilities(clf, xf)
            if sname == "impulse_1m_30db":
                out_signals[sname][mname] = {
                    "at_impulse": round(float(p[1630]), 4),
                    "adjacent_mean": round(float(0.5 * (p[1629] + p[1631])), 4),
                }
            else:
                out_signals[sname][mname] = {
                    "interior_mean_prob": round(float(np.nanmean(p[1615:1645])), 4),
                    "interior_max_prob": round(float(np.nanmax(p[1615:1645])), 4),
                }

    y_plat = compute_11min_contrast(x_plat, t_min, mask_all)
    return {
        "max_gain_shift_feature_drift": max_gain_drift,
        "contrast_11min_on_ship_plateau_interior_db": round(
            float(np.nanmean(y_plat[1615:1645])), 3
        ),
        "signals": out_signals,
    }


def run_sa_dev_sensitivity(
    sa_zip: Path,
    us_models: Mapping[str, FittedClassifier],
    *,
    local_window_minutes: int = 3,
) -> dict[str, object]:
    """Run lookback (6/24/72 h), threshold (3/6/9 dB), continuous excess, and cross-ocean checks."""
    dev_slices: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(sa_zip) as z:
        for site_id in (1, 13):
            raw_df = pq.read_table(io.BytesIO(z.read(SITE_PARQUET_FILES[site_id]))).to_pandas()
            screened = screen_sa_site_minutes(raw_df, site_id)
            ok = screened[screened["minute_ok"]].copy()
            if site_id == 1:
                dev_slices["richards_bay_2019"] = ok[
                    (ok["recorder"] == "201383949_Richards_Bay_201383949.1.24000")
                    & (ok["t_round"] >= pd.Timestamp("2019-05-01"))
                ].copy()
                dev_slices["richards_bay_7005_dev"] = ok[
                    (ok["recorder"] == "7005_Richards_Bay_7005.1.24000")
                    & (ok["t_round"] <= pd.Timestamp("2023-12-31 23:59:59"))
                ].copy()
            elif site_id == 13:
                dev_slices["saldanha_5350_2023"] = ok[ok["recorder"].str.contains("5350")].copy()

    sa_sens: dict[str, object] = {}
    for dname, ddf in dev_slices.items():
        ddf = ddf.sort_values("t_round").reset_index(drop=True)
        t_min = timestamps_to_minutes(ddf["t_round"])
        day_ids = ddf["date_str"].to_numpy(dtype=str)
        minute_of_hour = ddf["minute_of_hour"].to_numpy(dtype=np.int64)
        tol22 = ddf[list(SUPPORTED_22_BAND_COLUMNS)].to_numpy(dtype=np.float64)

        entry: dict[str, object] = {}
        for lb_h, lb_m in ((6, 360), (24, 1440), (72, 4320)):
            bg_d = compute_causal_trailing_quantile(
                tol22[:, [3, 6]],
                t_min,
                lookback_min=lb_m,
                quantile=0.25,
                min_history=30,
                exclude_recent_min=15,
            ).astype(np.float64)
            min_ex = np.minimum(tol22[:, 3] - bg_d[:, 0], tol22[:, 6] - bg_d[:, 1])
            valid = np.isfinite(min_ex) & (t_min >= t_min[0] + max(1440, lb_m))
            taus = (6.0,) if lb_h != 24 else (3.0, 6.0, 9.0)
            for tau in taus:
                ref_f = (min_ex >= tau).astype(np.float64)
                sub_s = {}
                for sc in (
                    "1x15",
                    "2x7p5",
                    "3x5",
                    "1x15_drop_first",
                    "2x7p5_drop_first",
                    "3x5_drop_first",
                    "1x13",
                ):
                    spec = STANDARD_SCHEDULES[sc]
                    phs = list(range(60 if spec.burst_windows is not None else spec.period_minutes))
                    maes = [
                        float(r["mae_sampling_pp"])
                        for phi in phs
                        if (
                            r := decompose_daily_errors(
                                day_ids,
                                valid,
                                ref_f,
                                schedule_mask_for_minutes(minute_of_hour, spec, phi),
                                ref_f,
                            )
                        )["n_days"]
                        > 0
                    ]
                    sub_s[sc] = round(float(np.mean(maes)), 3) if maes else float("nan")
                entry[f"lb{lb_h}h_tau{int(tau)}db"] = {
                    "mean_occ_pct": round(100.0 * float(np.mean(ref_f[valid])), 2),
                    "mae_pp": sub_s,
                }

            if lb_h == 24:
                cont_ex = np.maximum(0.0, min_ex) / 100.0
                sub_c = {}
                for sc in (
                    "1x15",
                    "2x7p5",
                    "3x5",
                    "1x15_drop_first",
                    "2x7p5_drop_first",
                    "3x5_drop_first",
                ):
                    spec = STANDARD_SCHEDULES[sc]
                    phs = list(range(60 if spec.burst_windows is not None else spec.period_minutes))
                    maes = [
                        float(r["mae_sampling_pp"])
                        for phi in phs
                        if (
                            r := decompose_daily_errors(
                                day_ids,
                                valid,
                                cont_ex,
                                schedule_mask_for_minutes(minute_of_hour, spec, phi),
                                cont_ex,
                            )
                        )["n_days"]
                        > 0
                    ]
                    sub_c[sc] = round(float(np.mean(maes)), 4) if maes else float("nan")
                entry["continuous_excess_db_mae"] = {
                    "mean_excess_db": round(float(np.mean(cont_ex[valid]) * 100.0), 3),
                    "mae_db": sub_c,
                }

        valid_24 = t_min >= (t_min[0] + 1440)
        xf_60, _, _ = extract_spectral_features(
            tol22,
            t_min,
            np.ones(len(t_min), dtype=bool),
            local_window_minutes=local_window_minutes,
        )
        bg24_d = compute_causal_trailing_quantile(
            tol22[:, [3, 6]],
            t_min,
            lookback_min=1440,
            quantile=0.25,
            min_history=30,
            exclude_recent_min=15,
        ).astype(np.float64)
        sa_meas_flag = (
            np.minimum(tol22[:, 3] - bg24_d[:, 0], tol22[:, 6] - bg24_d[:, 1]) >= 6.0
        ).astype(np.float64)

        cross_ocean: dict[str, object] = {}
        for mname in ("lr_5", "gbt"):
            p60 = predict_probabilities(us_models[mname], xf_60)
            ok_v = valid_24 & np.isfinite(p60) & np.isfinite(sa_meas_flag)
            r_meas = decompose_daily_errors(
                day_ids, ok_v, sa_meas_flag, np.ones(len(t_min), dtype=bool), p60
            )
            n_days = int(r_meas["n_days"])
            corr_r = (
                float(np.corrcoef(r_meas["P"], r_meas["D"])[0, 1]) if n_days >= 5 else float("nan")
            )
            corr_rho = (
                float(spearmanr(r_meas["P"], r_meas["D"]).statistic)
                if n_days >= 5
                else float("nan")
            )

            stab = {}
            for sc, phs in (
                ("1x15", range(0, 60, 5)),
                ("2x7p5", range(0, 60, 5)),
                ("3x5", range(0, 20, 2)),
                ("1x15_drop_first", range(0, 60, 5)),
                ("2x7p5_drop_first", range(0, 60, 5)),
                ("3x5_drop_first", range(0, 20, 2)),
            ):
                spec = STANDARD_SCHEDULES[sc]
                pred_ph = {
                    phi: predict_probabilities(
                        us_models[mname],
                        extract_spectral_features(
                            tol22,
                            t_min,
                            schedule_mask_for_minutes(minute_of_hour, spec, phi),
                            local_window_minutes=local_window_minutes,
                        )[0],
                    )
                    for phi in phs
                }
                ev = evaluate_daily_schedule(day_ids, minute_of_hour, ok_v, p60, sc, pred_ph)
                stab[sc] = {
                    "mae_vs_60_pp": ev.get("mae_total_pp"),
                    "sampling_pp": ev.get("mae_sampling_pp"),
                    "estimation_shift_pp": ev.get("mae_estimation_pp"),
                    "r_vs_60": ev.get("daily_pearson_r"),
                }
            cross_ocean[mname] = {
                "n_days": n_days,
                "mean_sa_meas_pct": round(float(r_meas["mean_D_pct"]), 2),
                "mean_us_model_pct": round(float(r_meas["mean_P_pct"]), 2),
                "daily_pearson_r_vs_sa_meas": round(corr_r, 4),
                "daily_spearman_rho_vs_sa_meas": round(corr_rho, 4),
                "sparse_stability_vs_60": stab,
            }
        entry["cross_ocean_us_model_on_sa"] = cross_ocean
        sa_sens[dname] = entry

    return sa_sens


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run window comparisons, simulated signals, and SA threshold sensitivity."
    )
    ap.add_argument("--sa-zip", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    if not args.sa_zip.exists():
        raise FileNotFoundError(f"South African acoustics archive not found: {args.sa_zip}")

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    noaa_dir = args.work_dir / "noaa_dev"
    sb01_df = pd.read_parquet(noaa_dir / "sanctsound_SB01_14_1min_tol25.parquet")
    sb03_df = pd.read_parquet(noaa_dir / "sanctsound_SB03_14_1min_tol25.parquet")

    print("Running cross-site window and schedule comparisons (SB01_14 <-> SB03_14)...", flush=True)
    window_comparisons: dict[str, dict[str, object]] = {}
    us_models_for_sa: dict[str, FittedClassifier] | None = None

    for local_win in (1, 3, 15):
        win_key = f"window_{local_win}min"
        window_comparisons[win_key] = {}
        for tr_name, tr_raw, te_name, te_raw in (
            ("SB01_14", sb01_df, "SB03_14", sb03_df),
            ("SB03_14", sb03_df, "SB01_14", sb01_df),
        ):
            t_dir = time.perf_counter()
            _, tr_x22, tr_ok, tr_t, _, _, tr_y, _, valid_tr = prepare_sanctsound_arrays(tr_raw)
            te_df, te_x22, te_ok, te_t, te_day, te_moh, te_y0, _, valid_te = (
                prepare_sanctsound_arrays(te_raw)
            )

            x_tr, fnames, _ = extract_spectral_features(
                tr_x22, tr_t, tr_ok, local_window_minutes=local_win
            )
            models = fit_classifiers(x_tr[valid_tr], tr_y[valid_tr], fnames, seed=101)
            if local_win == 3 and tr_name == "SB01_14":
                us_models_for_sa = models
            pi_tr = float(np.mean(tr_y[valid_tr] >= 0.5))

            sm_iso = (
                schedule_mask_for_minutes(te_moh[:4000], STANDARD_SCHEDULES["3x5"], 0)
                & te_ok[:4000]
            )
            iso_d = verify_schedule_mask_isolation(
                te_x22[:4000],
                sm_iso,
                lambda xi, mi, win=local_win, clf=models["gbt"], t_sub=te_t[:4000]: (
                    predict_probabilities(
                        clf, extract_spectral_features(xi, t_sub, mi, local_window_minutes=win)[0]
                    )
                ),
            )

            x_te60, _, _ = extract_spectral_features(
                te_x22, te_t, te_ok, local_window_minutes=local_win
            )
            cont_m: dict[str, object] = {"iso_diff": iso_d}
            for mn, clf in models.items():
                p60 = predict_probabilities(clf, x_te60)
                okm = valid_te & np.isfinite(p60)
                cont_m[mn] = {
                    "auroc": round(
                        float(roc_auc_score((te_y0[okm] >= 0.5).astype(int), p60[okm])), 4
                    ),
                    "ap": round(
                        float(average_precision_score((te_y0[okm] >= 0.5).astype(int), p60[okm])), 4
                    ),
                    "brier": round(float(np.mean((p60[okm] - te_y0[okm]) ** 2)), 4),
                }

            p60_g = predict_probabilities(models["gbt"], x_te60)
            okg = valid_te & np.isfinite(p60_g)
            p60_hmm = np.full(len(te_t), np.nan)
            ki = np.flatnonzero(okg)
            p60_hmm[ki] = smooth_hmm_probabilities(
                p60_g[ki], te_t[ki], pi_prior=pi_tr, emission_temp=0.20
            )
            cont_m["gbt_hmm"] = {
                "auroc": round(
                    float(roc_auc_score((te_y0[okg] >= 0.5).astype(int), p60_hmm[okg])), 4
                ),
                "ap": round(
                    float(average_precision_score((te_y0[okg] >= 0.5).astype(int), p60_hmm[okg])), 4
                ),
                "brier": round(float(np.mean((p60_hmm[okg] - te_y0[okg]) ** 2)), 4),
            }

            eval_models = (*MODEL_KEYS, "gbt_hmm")
            sched_res: dict[str, dict[str, object]] = {}
            day_arrays: dict[tuple[str, str], dict[str, object]] = {}
            pred_cache_events: dict[str, dict[int, np.ndarray]] = {}

            for sname, phs in EVALUATION_SCHEDULE_PHASES:
                spec = STANDARD_SCHEDULES[sname]
                feat_ph = {
                    phi: extract_spectral_features(
                        te_x22,
                        te_t,
                        schedule_mask_for_minutes(te_moh, spec, phi) & te_ok,
                        local_window_minutes=local_win,
                    )[0]
                    for phi in phs
                }
                sched_res[sname] = {}
                for mn in eval_models:
                    pred_ph: dict[int, np.ndarray] = {}
                    for phi in phs:
                        if mn == "gbt_hmm":
                            raw_p = predict_probabilities(models["gbt"], feat_ph[phi])
                            kk = np.flatnonzero(
                                schedule_mask_for_minutes(te_moh, spec, phi)
                                & te_ok
                                & np.isfinite(raw_p)
                            )
                            out_p = np.full(len(raw_p), np.nan)
                            if len(kk) > 0:
                                out_p[kk] = smooth_hmm_probabilities(
                                    raw_p[kk], te_t[kk], pi_prior=pi_tr, emission_temp=0.20
                                )
                            pred_ph[phi] = out_p
                        else:
                            pred_ph[phi] = predict_probabilities(models[mn], feat_ph[phi])
                    if mn == "gbt" and local_win == 3:
                        pred_cache_events[sname] = pred_ph
                    ev = evaluate_daily_schedule(
                        te_day, te_moh, valid_te, te_y0, sname, pred_ph, binary_threshold=0.50
                    )
                    day_arrays[(mn, sname)] = ev
                    sched_res[sname][mn] = {
                        k: v for k, v in ev.items() if not isinstance(v, np.ndarray) and k != "days"
                    }

            contrasts: dict[str, dict[str, object]] = {}
            for mn in ("lr_5", "gbt", "gbt_hmm"):
                contrasts[mn] = {}
                for cname, sa, sb in (
                    ("3x5_minus_1x15", "3x5", "1x15"),
                    ("2x7p5_minus_1x15", "2x7p5", "1x15"),
                    ("3x5_drop_first_minus_1x15_drop_first", "3x5_drop_first", "1x15_drop_first"),
                    (
                        "2x7p5_drop_first_minus_1x15_drop_first",
                        "2x7p5_drop_first",
                        "1x15_drop_first",
                    ),
                ):
                    ea, eb = day_arrays[(mn, sa)], day_arrays[(mn, sb)]
                    contrasts[mn][cname] = {
                        "total_mae": paired_calendar_block_bootstrap(
                            ea["days"], ea["day_mae_total"], eb["day_mae_total"], block_days=2
                        ),
                        "bias_removed_mae": paired_calendar_block_bootstrap(
                            ea["days"],
                            ea["day_mae_bias_removed"],
                            eb["day_mae_bias_removed"],
                            block_days=2,
                        ),
                        "binary_bias_removed_mae": paired_calendar_block_bootstrap(
                            ea["days"],
                            ea["day_binary_mae_bias_removed"],
                            eb["day_binary_mae_bias_removed"],
                            block_days=2,
                        ),
                    }

            ev_cap = (
                evaluate_event_capture(te_df, valid_te, te_moh, pred_cache_events, thresh=0.50)
                if local_win == 3
                else {}
            )
            window_comparisons[win_key][f"{tr_name}_to_{te_name}"] = {
                "elapsed_sec": round(time.perf_counter() - t_dir, 1),
                "continuous": cont_m,
                "schedules": sched_res,
                "contrasts": contrasts,
                "event_capture": ev_cap,
            }
            dt_dir = time.perf_counter() - t_dir
            print(f"  Completed {win_key} {tr_name}->{te_name} in {dt_dir:.1f}s", flush=True)

    print("Running schedule-matched training comparison (continuous vs 1x15 vs 3x5)...", flush=True)
    sched_match: dict[str, dict[str, dict[str, float]]] = {}
    _, tr_x22, tr_ok, tr_t, _, tr_moh, tr_y, _, valid_tr = prepare_sanctsound_arrays(sb01_df)
    _, te_x22, te_ok, te_t, _, te_moh, te_y0, _, valid_te = prepare_sanctsound_arrays(sb03_df)

    phase_sets: dict[str, tuple[int | None, ...]] = {
        "continuous": (None,),
        "1x15": (0, 15, 30, 45),
        "3x5": (0, 5, 10, 15),
    }
    for tr_sched, ph_list in phase_sets.items():
        xs_pool, ys_pool = [], []
        fnames_sm: list[str] = []
        for ph in ph_list:
            sm = (
                tr_ok
                if ph is None
                else (schedule_mask_for_minutes(tr_moh, STANDARD_SCHEDULES[tr_sched], ph) & tr_ok)
            )
            xf, fnames_sm, _ = extract_spectral_features(tr_x22, tr_t, sm, local_window_minutes=3)
            keep = valid_tr if ph is None else (valid_tr & sm)
            xs_pool.append(xf[keep])
            ys_pool.append(tr_y[keep])
        ms = fit_classifiers(np.vstack(xs_pool), np.concatenate(ys_pool), fnames_sm, seed=101)
        sched_match[f"train_{tr_sched}"] = {}
        for te_sc in ("continuous", "1x15", "3x5", "3x5_drop_first"):
            sm_te = schedule_mask_for_minutes(te_moh, STANDARD_SCHEDULES[te_sc], 0) & te_ok
            xf_te, _, _ = extract_spectral_features(te_x22, te_t, sm_te, local_window_minutes=3)
            p_g = predict_probabilities(ms["gbt"], xf_te)
            ok_g = valid_te & sm_te & np.isfinite(p_g)
            sched_match[f"train_{tr_sched}"][f"eval_{te_sc}"] = {
                "auroc": round(
                    float(roc_auc_score((te_y0[ok_g] >= 0.5).astype(int), p_g[ok_g])), 4
                ),
                "brier": round(float(np.mean((p_g[ok_g] - te_y0[ok_g]) ** 2)), 4),
            }

    if us_models_for_sa is None:
        raise RuntimeError("US development models were not fitted")

    print("Running simulated acoustic and wind signal evaluations...", flush=True)
    sim_signals = run_simulated_signal_tests(us_models_for_sa, local_window_minutes=3)

    print("Running South African window and threshold sensitivity sweeps...", flush=True)
    sa_sens = run_sa_dev_sensitivity(args.sa_zip, us_models_for_sa, local_window_minutes=3)

    report = sanitize_json(
        {
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "window_schedule_comparisons": window_comparisons,
            "schedule_matched_training": sched_match,
            "simulated_signals": sim_signals,
            "sa_dev_sensitivity": sa_sens,
        }
    )
    out_p = args.out_dir / "sensitivity_report.json"
    out_p.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Sensitivity analyses completed in {report['elapsed_sec']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
