"""South African dense-deployment schedule evaluation and ten-station coastal map builder."""

from __future__ import annotations

import concurrent.futures
import io
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from .bands import SUPPORTED_22_BAND_COLUMNS
from .features import (
    FittedClassifier,
    compute_causal_trailing_quantile,
    extract_spectral_features,
    predict_probabilities,
)
from .sa_archive import SITE_PARQUET_FILES, screen_sa_site_minutes, summarize_episode_durations
from .schedules import (
    SA_SCHEDULE_PHASES,
    STANDARD_SCHEDULES,
    burst_start_mask_for_minutes,
    decompose_daily_errors,
    evaluate_daily_schedule,
    schedule_mask_for_minutes,
    timestamps_to_minutes,
    verify_schedule_mask_isolation,
)
from .stats import minute_weighted_block_ci, paired_calendar_block_bootstrap


def _score_sa_phase(
    schedule_name: str,
    phase: int,
    tol63_125: np.ndarray,
    time_min: np.ndarray,
    minute_of_hour: np.ndarray,
    startup_spikes_63_125: np.ndarray,
    inject_transients: bool,
    threshold_db: float,
) -> tuple[str, int, np.ndarray, np.ndarray]:
    spec = STANDARD_SCHEDULES[schedule_name]
    sm = schedule_mask_for_minutes(minute_of_hour, spec, phase)
    kept = np.flatnonzero(sm)
    pred = np.full(len(tol63_125), np.nan, dtype=np.float64)
    cont_pred = np.full(len(tol63_125), np.nan, dtype=np.float64)
    if len(kept) > 0:
        sub_x = tol63_125[kept].copy()
        if inject_transients:
            hit = burst_start_mask_for_minutes(minute_of_hour, spec, phase)[kept]
            sub_x[hit] += startup_spikes_63_125[kept[hit]]
        bg_s = compute_causal_trailing_quantile(
            sub_x,
            time_min[kept],
            lookback_min=1440,
            quantile=0.25,
            min_history=10,
            exclude_recent_min=15,
        ).astype(np.float64)
        ex = np.minimum(sub_x[:, 0] - bg_s[:, 0], sub_x[:, 1] - bg_s[:, 1])
        pred[kept] = np.where(np.isfinite(ex), (ex >= threshold_db).astype(np.float64), np.nan)
        cont_pred[kept] = np.where(np.isfinite(ex), np.maximum(0.0, ex) / 100.0, np.nan)
    return schedule_name, phase, pred, cont_pred


def evaluate_sa_dense_deployment(
    deployment_df: pd.DataFrame,
    startup_spikes_db: np.ndarray,
    us_models: Mapping[str, FittedClassifier],
    *,
    local_window_minutes: int = 3,
    max_workers: int = 8,
    export_case_day: bool = False,
    min_valid_full_day: int = 1296,
    bootstrap_block_days: int = 2,
    bootstrap_draws: int = 5000,
    bootstrap_seed: int = 20261213,
) -> dict[str, object]:
    """Evaluate duty-cycle schedules with and without ST600 startup transients on one SA slice."""
    ok = deployment_df[deployment_df["minute_ok"]].sort_values("t_round").reset_index(drop=True)
    time_min = timestamps_to_minutes(ok["t_round"])
    day_ids = ok["date_str"].to_numpy(dtype=str)
    minute_of_hour = ok["minute_of_hour"].to_numpy(dtype=np.int64)
    tol22 = ok[list(SUPPORTED_22_BAND_COLUMNS)].to_numpy(dtype=np.float64)
    tol63_125 = tol22[:, [3, 6]]

    sm_iso = schedule_mask_for_minutes(
        minute_of_hour[: min(4000, len(minute_of_hour))], STANDARD_SCHEDULES["3x5"], 0
    )
    iso_diff = verify_schedule_mask_isolation(
        tol22[: min(4000, len(tol22))],
        sm_iso,
        lambda xi, mi: predict_probabilities(
            us_models["gbt"],
            extract_spectral_features(
                xi, time_min[: len(xi)], mi, local_window_minutes=local_window_minutes
            )[0],
        ),
    )

    bg_dense = compute_causal_trailing_quantile(
        tol63_125, time_min, lookback_min=1440, quantile=0.25, min_history=60, exclude_recent_min=15
    ).astype(np.float64)
    min_ex_dense = np.minimum(tol63_125[:, 0] - bg_dense[:, 0], tol63_125[:, 1] - bg_dense[:, 1])
    valid = np.isfinite(min_ex_dense) & (time_min >= time_min[0] + 1440)
    ref_flag = (min_ex_dense >= 6.0).astype(np.float64)
    ref_cont = np.maximum(0.0, min_ex_dense) / 100.0
    ep_stats = summarize_episode_durations(ref_flag[valid] > 0.5, time_min[valid])

    rng = np.random.default_rng(bootstrap_seed)
    spike_63_125 = startup_spikes_db[rng.integers(0, len(startup_spikes_db), size=len(tol22))][
        :, [3, 6]
    ].astype(np.float64)

    fixed_bg: dict[str, dict[str, object]] = {}
    fixed_days: dict[str, tuple[list[str], np.ndarray]] = {}
    for sname, _ in SA_SCHEDULE_PHASES:
        spec = STANDARD_SCHEDULES[sname]
        phs = list(range(60 if spec.burst_windows is not None else spec.period_minutes))
        ev = evaluate_daily_schedule(
            day_ids,
            minute_of_hour,
            valid,
            ref_flag,
            sname,
            {phi: ref_flag for phi in phs},
            min_valid_full_day=min_valid_full_day,
        )
        if ev.get("n_days", 0) > 0:
            fixed_days[sname] = (ev["days"], ev["day_mae_total"])
        fixed_bg[sname] = {
            k: v for k, v in ev.items() if not isinstance(v, np.ndarray) and k != "days"
        }

    transient_scheds = (
        "1x15",
        "2x7p5",
        "3x5",
        "1x13",
        "1x15_drop_first",
        "2x7p5_drop_first",
        "3x5_drop_first",
    )
    pred_clean: dict[str, dict[int, np.ndarray]] = {}
    cont_clean: dict[str, dict[int, np.ndarray]] = {}
    pred_trans: dict[str, dict[int, np.ndarray]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        clean_futs = [
            pool.submit(
                _score_sa_phase,
                sc,
                phi,
                tol63_125,
                time_min,
                minute_of_hour,
                spike_63_125,
                False,
                6.0,
            )
            for sc, phs in SA_SCHEDULE_PHASES
            for phi in phs
        ]
        trans_futs = [
            pool.submit(
                _score_sa_phase,
                sc,
                phi,
                tol63_125,
                time_min,
                minute_of_hour,
                spike_63_125,
                True,
                6.0,
            )
            for sc, phs in SA_SCHEDULE_PHASES
            if sc in transient_scheds
            for phi in phs
        ]
        for fut in clean_futs:
            sc, phi, pb, cb = fut.result()
            pred_clean.setdefault(sc, {})[phi] = pb
            cont_clean.setdefault(sc, {})[phi] = cb
        for fut in trans_futs:
            sc, phi, pc, _ = fut.result()
            pred_trans.setdefault(sc, {})[phi] = pc

    clean_bg, clean_days, cont_excess = {}, {}, {}
    for sc, ph_d in pred_clean.items():
        ev = evaluate_daily_schedule(
            day_ids,
            minute_of_hour,
            valid,
            ref_flag,
            sc,
            ph_d,
            min_valid_full_day=min_valid_full_day,
        )
        if ev.get("n_days", 0) > 0:
            clean_days[sc] = (ev["days"], ev["day_mae_total"])
        clean_bg[sc] = {
            k: v for k, v in ev.items() if not isinstance(v, np.ndarray) and k != "days"
        }
        evc = evaluate_daily_schedule(
            day_ids,
            minute_of_hour,
            valid,
            ref_cont,
            sc,
            cont_clean[sc],
            min_valid_full_day=min_valid_full_day,
        )
        cont_excess[sc] = {
            k: v for k, v in evc.items() if not isinstance(v, np.ndarray) and k != "days"
        }

    st600_bg, st600_days = {}, {}
    for sc, ph_d in pred_trans.items():
        ev = evaluate_daily_schedule(
            day_ids,
            minute_of_hour,
            valid,
            ref_flag,
            sc,
            ph_d,
            min_valid_full_day=min_valid_full_day,
        )
        if ev.get("n_days", 0) > 0:
            st600_days[sc] = (ev["days"], ev["day_mae_total"])
        st600_bg[sc] = {
            k: v for k, v in ev.items() if not isinstance(v, np.ndarray) and k != "days"
        }

    def _paired(
        dmap: dict[str, tuple[list[str], np.ndarray]], sa: str, sb: str, blk: int
    ) -> dict[str, float]:
        da, va = dmap[sa]
        db, vb = dmap[sb]
        cdays = sorted(set(da) & set(db))
        ia = np.array([da.index(d) for d in cdays], dtype=np.int64)
        ib = np.array([db.index(d) for d in cdays], dtype=np.int64)
        return paired_calendar_block_bootstrap(
            cdays, va[ia], vb[ib], block_days=blk, n_draws=bootstrap_draws, seed=bootstrap_seed
        )

    contrasts: dict[str, dict[str, float]] = {}
    if "3x5" in clean_days and "1x15" in clean_days:
        pairs_to_compare = (
            ("fixed_bg_3x5_vs_1x15", fixed_days, "3x5", "1x15"),
            ("fixed_bg_2x7p5_vs_1x15", fixed_days, "2x7p5", "1x15"),
            ("clean_3x5_vs_1x15", clean_days, "3x5", "1x15"),
            ("clean_2x7p5_vs_1x15", clean_days, "2x7p5", "1x15"),
            ("clean_drop_first_3x5_vs_1x15", clean_days, "3x5_drop_first", "1x15_drop_first"),
            ("clean_drop_first_2x7p5_vs_1x15", clean_days, "2x7p5_drop_first", "1x15_drop_first"),
            ("st600_raw_3x5_vs_1x15", st600_days, "3x5", "1x15"),
            ("st600_raw_2x7p5_vs_1x15", st600_days, "2x7p5", "1x15"),
            ("st600_drop_first_3x5_vs_1x15", st600_days, "3x5_drop_first", "1x15_drop_first"),
            ("st600_drop_first_2x7p5_vs_1x15", st600_days, "2x7p5_drop_first", "1x15_drop_first"),
        )
        for tag, dmap, sa, sb in pairs_to_compare:
            if sa in dmap and sb in dmap:
                contrasts[tag] = _paired(dmap, sa, sb, bootstrap_block_days)
        contrasts["clean_3x5_vs_1x15_blk24h"] = _paired(clean_days, "3x5", "1x15", 1)
        contrasts["clean_3x5_vs_1x15_blk96h"] = _paired(clean_days, "3x5", "1x15", 4)

    xf_60, _, bg_60 = extract_spectral_features(
        tol22,
        time_min,
        np.ones(len(time_min), dtype=bool),
        local_window_minutes=local_window_minutes,
    )
    p_lr5_60 = predict_probabilities(us_models["lr_5"], xf_60)
    p_gbt_60 = predict_probabilities(us_models["gbt"], xf_60)
    ok_us = valid & np.isfinite(p_lr5_60) & np.isfinite(p_gbt_60)
    all_ones = np.ones(len(time_min), dtype=bool)
    r_lr5 = decompose_daily_errors(
        day_ids, ok_us, ref_flag, all_ones, p_lr5_60, min_valid_full_day=min_valid_full_day
    )
    r_gbt = decompose_daily_errors(
        day_ids, ok_us, ref_flag, all_ones, p_gbt_60, min_valid_full_day=min_valid_full_day
    )

    n_days_lr5 = int(r_lr5.get("n_days", 0))
    n_days_gbt = int(r_gbt.get("n_days", 0))
    cross_ocean = {
        "n_days": n_days_lr5,
        "mean_sa_meas_pct": round(float(r_lr5["mean_D_pct"]), 2) if n_days_lr5 else float("nan"),
        "lr_5_mean_pct": round(float(r_lr5["mean_P_pct"]), 2) if n_days_lr5 else float("nan"),
        "lr_5_r_vs_meas": (
            round(float(np.corrcoef(r_lr5["P"], r_lr5["D"])[0, 1]), 4)
            if n_days_lr5 >= 4
            else float("nan")
        ),
        "lr_5_rho_vs_meas": (
            round(float(spearmanr(r_lr5["P"], r_lr5["D"]).statistic), 4)
            if n_days_lr5 >= 4
            else float("nan")
        ),
        "gbt_mean_pct": round(float(r_gbt["mean_P_pct"]), 2) if n_days_gbt else float("nan"),
        "gbt_r_vs_meas": (
            round(float(np.corrcoef(r_gbt["P"], r_gbt["D"])[0, 1]), 4)
            if n_days_gbt >= 4
            else float("nan")
        ),
        "gbt_rho_vs_meas": (
            round(float(spearmanr(r_gbt["P"], r_gbt["D"]).statistic), 4)
            if n_days_gbt >= 4
            else float("nan")
        ),
    }

    case_export = None
    if export_case_day and "1x15" in clean_days and "3x5" in clean_days:
        cdays = sorted(set(clean_days["1x15"][0]) & set(clean_days["3x5"][0]))
        if cdays:
            mae_1x15 = np.array(
                [clean_days["1x15"][1][clean_days["1x15"][0].index(d)] for d in cdays]
            )
            mae_3x5 = np.array([clean_days["3x5"][1][clean_days["3x5"][0].index(d)] for d in cdays])
            diff_15_5 = mae_1x15 - mae_3x5
            pick_i = int(np.argmin(np.abs(diff_15_5 - float(np.median(diff_15_5)))))
            worst_i = int(np.argmin(diff_15_5))
            pick_day = cdays[pick_i]
            worst_day = cdays[worst_i]
            m_d = day_ids == pick_day
            m_w = day_ids == worst_day
            case_export = {
                "median_effect_day": pick_day,
                "median_effect_rule": "active_day_closest_to_median_paired_mae_reduction",
                "median_effect_1x15_mae_pp": round(float(mae_1x15[pick_i]), 2),
                "median_effect_3x5_mae_pp": round(float(mae_3x5[pick_i]), 2),
                "worst_exception_day": worst_day,
                "worst_exception_rule": "active_day_with_minimum_paired_mae_reduction",
                "worst_exception_1x15_mae_pp": round(float(mae_1x15[worst_i]), 2),
                "worst_exception_3x5_mae_pp": round(float(mae_3x5[worst_i]), 2),
                "t_round": [str(x) for x in ok.loc[m_d, "t_round"]],
                "tol22_excess_vs_bg24": np.round(tol22[m_d] - bg_60[m_d], 2).tolist(),
                "min_ex63_125_db": np.round(min_ex_dense[m_d], 2).tolist(),
                "ref_flag": ref_flag[m_d].astype(int).tolist(),
                "p_lr5_60": np.round(p_lr5_60[m_d], 4).tolist(),
                "p_gbt_60": np.round(p_gbt_60[m_d], 4).tolist(),
                "pred_clean_1x15_ph0": np.where(
                    np.isfinite(pred_clean["1x15"][0][m_d]), pred_clean["1x15"][0][m_d], -1
                ).tolist(),
                "pred_clean_3x5_ph0": np.where(
                    np.isfinite(pred_clean["3x5"][0][m_d]), pred_clean["3x5"][0][m_d], -1
                ).tolist(),
                "pred_st600_3x5_raw_ph0": np.where(
                    np.isfinite(pred_trans["3x5"][0][m_d]), pred_trans["3x5"][0][m_d], -1
                ).tolist(),
                "pred_st600_3x5_drop_first_ph0": np.where(
                    np.isfinite(pred_trans["3x5_drop_first"][0][m_d]),
                    pred_trans["3x5_drop_first"][0][m_d],
                    -1,
                ).tolist(),
                "worst_exception_ref_flag": ref_flag[m_w].astype(int).tolist(),
                "worst_exception_min_ex63_125_db": np.round(min_ex_dense[m_w], 2).tolist(),
            }

    return {
        "min_valid_full_day": min_valid_full_day,
        "isolation_max_diff": iso_diff,
        "n_valid_minutes": int(np.sum(valid)),
        "mean_dense_occupancy_pct": round(100.0 * float(np.mean(ref_flag[valid])), 2),
        "episode_durations": ep_stats,
        "fixed_reference_bg": fixed_bg,
        "causal_self_bg": clean_bg,
        "continuous_excess_db": cont_excess,
        "st600_transients": st600_bg,
        "contrasts": contrasts,
        "cross_ocean_us_models": cross_ocean,
        "case_export": case_export,
    }


def build_10_station_coastal_map(
    sa_zip: Path,
    us_models: Mapping[str, FittedClassifier],
    *,
    local_window_minutes: int = 3,
    bootstrap_block_days: int = 2,
    bootstrap_draws: int = 5000,
    bootstrap_seed: int = 20261213,
) -> dict[str, object]:
    """Compute minute-weighted ten-station South African occupancy summaries and daily strips."""
    with zipfile.ZipFile(sa_zip) as z:
        stations_csv = pd.read_csv(io.BytesIO(z.read("stations.csv")))
        coord_map: dict[int, dict[str, object]] = {}
        for _, r in stations_csv.iterrows():
            site_num = int(str(r["site"]).split()[0])
            coord_map[site_num] = {k: (None if pd.isna(v) else v) for k, v in r.items()}

        station_rows: list[dict[str, object]] = []
        daily_strips: list[dict[str, object]] = []
        st_francis_regime: dict[str, dict[str, object]] = {}

        for site_id, member in sorted(SITE_PARQUET_FILES.items()):
            raw_df = pq.read_table(io.BytesIO(z.read(member))).to_pandas()
            screened = screen_sa_site_minutes(raw_df, site_id)
            ok = (
                screened[screened["minute_ok"]]
                .sort_values(["recorder", "t_round"])
                .reset_index(drop=True)
            )

            sub_groups: list[tuple[str, str, pd.DataFrame]] = []
            for rec, grp in ok.groupby("recorder", sort=True):
                if site_id == 7:
                    g1 = grp[grp["t_round"] < pd.Timestamp("2016-04-01")].copy()
                    g2 = grp[grp["t_round"] >= pd.Timestamp("2016-04-01")].copy()
                    if len(g1) > 0:
                        sub_groups.append((str(rec), "1x15_2015_2016", g1))
                    if len(g2) > 0:
                        sub_groups.append((str(rec), "3x5_2016_2018", g2))
                else:
                    sub_groups.append((str(rec), "full_recorder", grp.copy()))

            for rec, regime_tag, grp in sub_groups:
                grp = grp.sort_values("t_round").reset_index(drop=True)
                time_min = timestamps_to_minutes(grp["t_round"])
                clean_mask = ~(
                    grp["has_gap_gt70s"].to_numpy(dtype=bool)
                    | grp["rollover_flag"].to_numpy(dtype=bool)
                )
                tol22 = grp[list(SUPPORTED_22_BAND_COLUMNS)].to_numpy(dtype=np.float64)
                hr_med63 = (
                    grp.groupby("hour_start")["TOL_63.1"]
                    .transform("median")
                    .to_numpy(dtype=np.float64)
                )
                raw_spike_pct = round(100.0 * float(np.mean((tol22[:, 3] - hr_med63) > 20.0)), 2)
                filtered_spike_pct = (
                    round(100.0 * float(np.mean(((tol22[:, 3] - hr_med63) > 20.0)[clean_mask])), 2)
                    if np.any(clean_mask)
                    else float("nan")
                )

                xf, fnames, _ = extract_spectral_features(
                    tol22, time_min, clean_mask, local_window_minutes=local_window_minutes
                )
                min_ex = xf[:, fnames.index("min_63_125_ex24")]
                p_lr5 = predict_probabilities(us_models["lr_5"], xf)
                p_gbt = predict_probabilities(us_models["gbt"], xf)

                init_hours = 6 if (time_min[-1] - time_min[0]) < 6 * 1440 else 24
                scored = (
                    clean_mask
                    & np.isfinite(min_ex)
                    & np.isfinite(p_lr5)
                    & (time_min >= time_min[0] + init_hours * 60)
                )
                if not np.any(scored):
                    continue

                meas_flag = (min_ex >= 6.0).astype(np.float64)
                sdf = pd.DataFrame(
                    {
                        "day": grp.loc[scored, "date_str"].to_numpy(dtype=str),
                        "meas": meas_flag[scored],
                        "p_lr5": p_lr5[scored],
                        "p_gbt": p_gbt[scored],
                    }
                )
                d_agg = (
                    sdf.groupby("day", sort=True)
                    .agg(
                        n_min=("meas", "count"),
                        meas_sum=("meas", "sum"),
                        lr5_sum=("p_lr5", "sum"),
                        gbt_sum=("p_gbt", "sum"),
                        meas_pct=("meas", lambda s: 100.0 * float(s.mean())),
                        lr5_pct=("p_lr5", lambda s: 100.0 * float(s.mean())),
                        gbt_pct=("p_gbt", lambda s: 100.0 * float(s.mean())),
                    )
                    .reset_index()
                )

                days_list = d_agg["day"].tolist()
                n_min_arr = d_agg["n_min"].to_numpy()
                m_pt, m_lo, m_hi, n_blk = minute_weighted_block_ci(
                    days_list,
                    d_agg["meas_sum"].to_numpy(),
                    n_min_arr,
                    block_days=bootstrap_block_days,
                    n_draws=bootstrap_draws,
                    seed=bootstrap_seed,
                )
                p5_pt, p5_lo, p5_hi, _ = minute_weighted_block_ci(
                    days_list,
                    d_agg["lr5_sum"].to_numpy(),
                    n_min_arr,
                    block_days=bootstrap_block_days,
                    n_draws=bootstrap_draws,
                    seed=bootstrap_seed,
                )
                gb_pt, gb_lo, gb_hi, _ = minute_weighted_block_ci(
                    days_list,
                    d_agg["gbt_sum"].to_numpy(),
                    n_min_arr,
                    block_days=bootstrap_block_days,
                    n_draws=bootstrap_draws,
                    seed=bootstrap_seed,
                )

                d_corr = d_agg[d_agg["n_min"] >= 180]
                n_cal_days = (
                    int((pd.Timestamp(days_list[-1]) - pd.Timestamp(days_list[0])).days) + 1
                )
                total_cal_min = n_cal_days * 1440
                n_obs_clean = int(np.sum(scored))
                n_obs_flag = int(np.sum(meas_flag[scored]))

                r_lr5 = (
                    round(float(np.corrcoef(d_corr["lr5_pct"], d_corr["meas_pct"])[0, 1]), 3)
                    if len(d_corr) >= 5
                    else float("nan")
                )
                r_gbt = (
                    round(float(np.corrcoef(d_corr["gbt_pct"], d_corr["meas_pct"])[0, 1]), 3)
                    if len(d_corr) >= 5
                    else float("nan")
                )

                row_entry: dict[str, object] = {
                    "site_id": int(site_id),
                    "recorder": rec,
                    "regime": regime_tag,
                    "station_meta": coord_map.get(site_id, {}),
                    "first_day": str(days_list[0]),
                    "last_day": str(days_list[-1]),
                    "n_calendar_days": n_cal_days,
                    "n_active_days": int(len(d_agg)),
                    "n_48h_blocks": int(n_blk),
                    "n_scored_clean_min": n_obs_clean,
                    "calendar_coverage_pct": round(100.0 * n_obs_clean / total_cal_min, 2),
                    "raw_spike_gt20_pct": raw_spike_pct,
                    "filtered_spike_gt20_pct": filtered_spike_pct,
                    "measured_ge6db_pct": round(m_pt, 2),
                    "measured_48h_ci": [round(m_lo, 2), round(m_hi, 2)],
                    "measured_calendar_bounds_pct": [
                        round(100.0 * n_obs_flag / total_cal_min, 2),
                        round(
                            100.0 * (n_obs_flag + (total_cal_min - n_obs_clean)) / total_cal_min, 2
                        ),
                    ],
                    "us_lr5_pct": round(p5_pt, 2),
                    "us_lr5_48h_ci": [round(p5_lo, 2), round(p5_hi, 2)],
                    "us_gbt_pct": round(gb_pt, 2),
                    "us_gbt_48h_ci": [round(gb_lo, 2), round(gb_hi, 2)],
                    "daily_r_lr5_vs_meas": r_lr5,
                    "daily_r_gbt_vs_meas": r_gbt,
                }
                station_rows.append(row_entry)
                if site_id == 7:
                    st_francis_regime[regime_tag] = row_entry

                for _, dr in d_agg.iterrows():
                    daily_strips.append(
                        {
                            "site_id": int(site_id),
                            "recorder": rec[:22],
                            "regime": regime_tag,
                            "day": dr["day"],
                            "n_min": int(dr["n_min"]),
                            "meas_pct": round(float(dr["meas_pct"]), 2),
                            "lr5_pct": round(float(dr["lr5_pct"]), 2),
                            "gbt_pct": round(float(dr["gbt_pct"]), 2),
                        }
                    )

    return {
        "station_deployments": station_rows,
        "st_francis_native_1x15_vs_3x5": st_francis_regime,
        "daily_strips": daily_strips,
    }
