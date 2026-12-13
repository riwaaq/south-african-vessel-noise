"""Periodic duty-cycle schedules, daily occupancy error decomposition, and mask-isolation checks.

For each eligible day d and schedule policy with start offset phi in 0..59:
    D_d       : continuous full-day reference occupancy (% of valid minutes on day d)
    S_{d,phi} : reference occupancy evaluated only on retained schedule minutes
    P_{d,phi} : estimator occupancy formed solely from acoustic observations on retained minutes

These satisfy the daily algebraic identity ``P - D = (S - D) + (P - S)``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

UNIX_EPOCH = pd.Timestamp("1970-01-01")


def timestamps_to_minutes(timestamps: pd.Series) -> np.ndarray:
    """Convert a Series of timestamps to integer minutes since 1970-01-01."""
    return ((pd.to_datetime(timestamps) - UNIX_EPOCH) // pd.Timedelta(minutes=1)).to_numpy(
        dtype=np.int64
    )


@dataclass(frozen=True)
class ScheduleSpec:
    """Periodic minute-level recording schedule within each 60-minute hour."""

    name: str
    burst_minutes: int
    period_minutes: int
    drop_first_minutes: int = 0
    drop_last_minutes: int = 0
    burst_windows: tuple[tuple[int, int], ...] | None = None

    def _burst_tuples(self) -> tuple[tuple[int, int], ...]:
        if self.burst_windows is not None:
            return self.burst_windows
        return tuple(
            (k * self.period_minutes, self.burst_minutes) for k in range(60 // self.period_minutes)
        )

    @property
    def startups_per_hour(self) -> int:
        return len(self._burst_tuples())

    @property
    def usable_minutes_per_hour(self) -> int:
        return sum(
            max(0, blen - self.drop_first_minutes - self.drop_last_minutes)
            for _, blen in self._burst_tuples()
        )

    def usable_offsets(self, phase: int) -> np.ndarray:
        """Return sorted usable minute-of-hour offsets (0..59) after edge exclusion."""
        offs = {
            (bstart + phase + j) % 60
            for bstart, blen in self._burst_tuples()
            for j in range(self.drop_first_minutes, blen - self.drop_last_minutes)
        }
        return np.array(sorted(offs), dtype=np.int64)

    def burst_start_offsets(self, phase: int) -> np.ndarray:
        """Return sorted minute-of-hour offsets of the opening minute of each recording burst."""
        starts = sorted((bstart + phase) % 60 for bstart, _ in self._burst_tuples())
        return np.array(starts, dtype=np.int64)


STANDARD_SCHEDULES: dict[str, ScheduleSpec] = {
    "continuous": ScheduleSpec("continuous", burst_minutes=60, period_minutes=60),
    "1x15": ScheduleSpec("1x15", burst_minutes=15, period_minutes=60),
    "3x5": ScheduleSpec("3x5", burst_minutes=5, period_minutes=20),
    "1x13": ScheduleSpec("1x13", burst_minutes=13, period_minutes=60),
    "1x15_drop_first": ScheduleSpec(
        "1x15_drop_first", burst_minutes=15, period_minutes=60, drop_first_minutes=1
    ),
    "3x5_drop_first": ScheduleSpec(
        "3x5_drop_first", burst_minutes=5, period_minutes=20, drop_first_minutes=1
    ),
    "1x13_drop_first": ScheduleSpec(
        "1x13_drop_first", burst_minutes=13, period_minutes=60, drop_first_minutes=1
    ),
    "1x15_drop_edges": ScheduleSpec(
        "1x15_drop_edges",
        burst_minutes=15,
        period_minutes=60,
        drop_first_minutes=1,
        drop_last_minutes=1,
    ),
    "3x5_drop_edges": ScheduleSpec(
        "3x5_drop_edges",
        burst_minutes=5,
        period_minutes=20,
        drop_first_minutes=1,
        drop_last_minutes=1,
    ),
    "1x13_drop_edges": ScheduleSpec(
        "1x13_drop_edges",
        burst_minutes=13,
        period_minutes=60,
        drop_first_minutes=1,
        drop_last_minutes=1,
    ),
    "2x7p5": ScheduleSpec(
        "2x7p5", burst_minutes=8, period_minutes=60, burst_windows=((0, 8), (30, 7))
    ),
    "2x7p5_drop_first": ScheduleSpec(
        "2x7p5_drop_first",
        burst_minutes=8,
        period_minutes=60,
        drop_first_minutes=1,
        burst_windows=((0, 8), (30, 7)),
    ),
}

EVALUATION_SCHEDULE_PHASES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("continuous", (0,)),
    ("1x15", tuple(range(0, 60, 5))),
    ("2x7p5", tuple(range(0, 60, 5))),
    ("3x5", tuple(range(0, 20, 2))),
    ("1x13", tuple(range(0, 60, 5))),
    ("1x15_drop_first", tuple(range(0, 60, 5))),
    ("2x7p5_drop_first", tuple(range(0, 60, 5))),
    ("3x5_drop_first", tuple(range(0, 20, 2))),
)

SA_SCHEDULE_PHASES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("1x15", tuple(range(0, 60, 5))),
    ("2x7p5", tuple(range(0, 60, 5))),
    ("3x5", tuple(range(0, 20, 2))),
    ("1x13", tuple(range(0, 60, 5))),
    ("1x15_drop_first", tuple(range(0, 60, 5))),
    ("2x7p5_drop_first", tuple(range(0, 60, 5))),
    ("3x5_drop_first", tuple(range(0, 20, 2))),
    ("1x15_drop_edges", tuple(range(0, 60, 5))),
    ("3x5_drop_edges", tuple(range(0, 20, 2))),
)


def schedule_mask_for_minutes(
    minute_of_hour: np.ndarray,
    spec: ScheduleSpec,
    phase: int,
) -> np.ndarray:
    """Return boolean mask of retained usable minutes for ``spec`` and start offset ``phase``."""
    moh = np.asarray(minute_of_hour, dtype=np.int64) % 60
    keep = np.zeros(60, dtype=bool)
    keep[spec.usable_offsets(phase)] = True
    return keep[moh]


def burst_start_mask_for_minutes(
    minute_of_hour: np.ndarray,
    spec: ScheduleSpec,
    phase: int,
) -> np.ndarray:
    """Return boolean mask of burst-start minutes for startup-transient injection."""
    moh = np.asarray(minute_of_hour, dtype=np.int64) % 60
    starts = np.zeros(60, dtype=bool)
    starts[spec.burst_start_offsets(phase)] = True
    return starts[moh]


def decompose_daily_errors(
    day_ids: np.ndarray,
    valid_mask: np.ndarray,
    ref_minute: np.ndarray,
    sched_mask: np.ndarray,
    pred_minute: np.ndarray,
    *,
    weights_minute: np.ndarray | None = None,
    min_valid_full_day: int = 1296,
) -> dict[str, object]:
    """Compute per-day D, S, P (in percentage points) and verify ``P - D = (S - D) + (P - S)``."""
    day_arr = np.asarray(day_ids)
    valid = np.asarray(valid_mask, dtype=bool)
    ref = np.asarray(ref_minute, dtype=np.float64)
    smask = np.asarray(sched_mask, dtype=bool)
    pred = np.asarray(pred_minute, dtype=np.float64)
    if weights_minute is None:
        w = np.ones_like(ref, dtype=np.float64)
    else:
        w = np.asarray(weights_minute, dtype=np.float64)

    d_list, s_list, p_list, kept_days = [], [], [], []
    n_valid_list, n_sched_list = [], []

    for day in np.unique(day_arr):
        m_day = (day_arr == day) & valid & np.isfinite(ref)
        n_v = int(np.sum(m_day))
        if n_v < min_valid_full_day:
            continue
        m_sub = m_day & smask & np.isfinite(pred)
        n_s = int(np.sum(m_sub))
        if n_s == 0:
            continue

        w_day = w[m_day]
        w_sub = w[m_sub]
        kept_days.append(day)
        d_list.append(100.0 * float(np.sum(w_day * ref[m_day]) / np.sum(w_day)))
        s_list.append(100.0 * float(np.sum(w_sub * ref[m_sub]) / np.sum(w_sub)))
        p_list.append(100.0 * float(np.sum(w_sub * pred[m_sub]) / np.sum(w_sub)))
        n_valid_list.append(n_v)
        n_sched_list.append(n_s)

    if not kept_days:
        return {"n_days": 0}

    D = np.array(d_list, dtype=np.float64)
    S = np.array(s_list, dtype=np.float64)
    P = np.array(p_list, dtype=np.float64)

    err_total = P - D
    err_sampling = S - D
    err_estimation = P - S
    if not np.allclose(err_total, err_sampling + err_estimation, atol=1e-10):
        raise ValueError("Daily error identity P - D = (S - D) + (P - S) failed")

    mse_total = float(np.mean(err_total**2))
    mse_sampling = float(np.mean(err_sampling**2))
    mse_estimation = float(np.mean(err_estimation**2))
    cross_2cov = float(2.0 * np.mean(err_sampling * err_estimation))
    if abs(mse_total - (mse_sampling + mse_estimation + cross_2cov)) >= 1e-8:
        raise ValueError("Daily MSE decomposition identity failed")

    return {
        "n_days": len(kept_days),
        "days": [str(x) for x in kept_days],
        "D": D,
        "S": S,
        "P": P,
        "n_valid": np.array(n_valid_list, dtype=np.int64),
        "n_sched": np.array(n_sched_list, dtype=np.int64),
        "mae_total_pp": float(np.mean(np.abs(err_total))),
        "mae_sampling_pp": float(np.mean(np.abs(err_sampling))),
        "mae_estimation_pp": float(np.mean(np.abs(err_estimation))),
        "rmse_total_pp": float(np.sqrt(mse_total)),
        "rmse_sampling_pp": float(np.sqrt(mse_sampling)),
        "rmse_estimation_pp": float(np.sqrt(mse_estimation)),
        "mse_total": mse_total,
        "mse_sampling": mse_sampling,
        "mse_estimation": mse_estimation,
        "mse_cross_2cov": cross_2cov,
        "bias_total_pp": float(np.mean(err_total)),
        "bias_sampling_pp": float(np.mean(err_sampling)),
        "bias_estimation_pp": float(np.mean(err_estimation)),
        "p90_abs_total_pp": float(np.quantile(np.abs(err_total), 0.90)),
        "mean_D_pct": float(np.mean(D)),
        "mean_P_pct": float(np.mean(P)),
    }


def evaluate_daily_schedule(
    day_ids: np.ndarray,
    minute_of_hour: np.ndarray,
    valid_mask: np.ndarray,
    ref_minute: np.ndarray,
    spec_name: str,
    pred_by_phase: Mapping[int, np.ndarray],
    *,
    binary_threshold: float | None = None,
    min_valid_full_day: int = 1296,
) -> dict[str, object]:
    """Compute raw and bias-removed daily MAE/RMSE, correlations, and optional binary alerts."""
    spec = STANDARD_SCHEDULES[spec_name]
    raw_by_phi: dict[int, dict[str, object]] = {}
    bin_by_phi: dict[int, dict[str, object]] = {}
    common_day_set: set[str] | None = None

    for phi in sorted(pred_by_phase):
        sm = schedule_mask_for_minutes(minute_of_hour, spec, phi)
        p = pred_by_phase[phi]
        res = decompose_daily_errors(
            day_ids, valid_mask, ref_minute, sm, p, min_valid_full_day=min_valid_full_day
        )
        if res["n_days"] == 0:
            continue
        raw_by_phi[phi] = res
        day_set = set(res["days"])
        common_day_set = day_set if common_day_set is None else (common_day_set & day_set)
        if binary_threshold is not None:
            pb = np.where(np.isfinite(p), (p >= binary_threshold).astype(np.float64), np.nan)
            rb = decompose_daily_errors(
                day_ids, valid_mask, ref_minute, sm, pb, min_valid_full_day=min_valid_full_day
            )
            if rb["n_days"] > 0:
                bin_by_phi[phi] = rb
                common_day_set &= set(rb["days"])

    if not raw_by_phi or not common_day_set:
        return {"n_days": 0}

    days_common = sorted(common_day_set)
    tot_errs, samp_errs, est_errs, bias_rem_errs = [], [], [], []
    bin_tot_errs, bin_est_errs, bin_cross = [], [], []
    rs, rhos, top20_recall = [], [], []
    mse_t_l, cross_l = [], []

    for phi, res in sorted(raw_by_phi.items()):
        idx_map = {d: i for i, d in enumerate(res["days"])}
        idx = np.array([idx_map[d] for d in days_common], dtype=np.int64)
        D, S, P = res["D"][idx], res["S"][idx], res["P"][idx]
        et, es, er = P - D, S - D, P - S
        tot_errs.append(et)
        samp_errs.append(es)
        est_errs.append(er)
        bias_rem_errs.append((P - np.mean(P)) - (D - np.mean(D)))
        mse_t_l.append(float(np.mean(et**2)))
        cross_l.append(float(2.0 * np.mean(es * er)))

        if np.std(P) > 1e-9 and np.std(D) > 1e-9:
            rs.append(float(np.corrcoef(P, D)[0, 1]))
            rhos.append(float(spearmanr(P, D).statistic))
            k20 = max(1, int(round(0.20 * len(D))))
            top_p = set(np.argsort(-P)[:k20].tolist())
            top_d = set(np.argsort(-D)[:k20].tolist())
            top20_recall.append(len(top_p & top_d) / float(k20))

        if binary_threshold is not None and phi in bin_by_phi:
            rb = bin_by_phi[phi]
            bmap = {d: i for i, d in enumerate(rb["days"])}
            bidx = np.array([bmap[d] for d in days_common], dtype=np.int64)
            Db, Sb, Pb = rb["D"][bidx], rb["S"][bidx], rb["P"][bidx]
            bin_tot_errs.append(Pb - Db)
            bin_est_errs.append(Pb - Sb)
            bin_cross.append(float(2.0 * np.mean((Sb - Db) * (Pb - Sb))))

    mt = np.vstack(tot_errs)
    ms = np.vstack(samp_errs)
    mr = np.vstack(est_errs)
    mc = np.vstack(bias_rem_errs)

    out: dict[str, object] = {
        "n_days": len(days_common),
        "days": days_common,
        "mae_total_pp": round(float(np.mean(np.abs(mt))), 3),
        "mae_sampling_pp": round(float(np.mean(np.abs(ms))), 3),
        "mae_estimation_pp": round(float(np.mean(np.abs(mr))), 3),
        "mae_bias_removed_pp": round(float(np.mean(np.abs(mc))), 3),
        "rmse_total_pp": round(float(np.sqrt(np.mean(mse_t_l))), 3),
        "rmse_bias_removed_pp": round(float(np.sqrt(np.mean(mc**2))), 3),
        "bias_total_pp": round(float(np.mean(mt)), 3),
        "mse_cross_2cov": round(float(np.mean(cross_l)), 2),
        "daily_pearson_r": round(float(np.mean(rs)), 4) if rs else float("nan"),
        "daily_spearman_rho": round(float(np.mean(rhos)), 4) if rhos else float("nan"),
        "top20_busy_day_recall": round(float(np.mean(top20_recall)), 4)
        if top20_recall
        else float("nan"),
        "day_mae_total": np.mean(np.abs(mt), axis=0),
        "day_mae_bias_removed": np.mean(np.abs(mc), axis=0),
        "day_mae_sampling": np.mean(np.abs(ms), axis=0),
    }
    if bin_tot_errs:
        bt = np.vstack(bin_tot_errs)
        br = np.vstack(bin_est_errs)
        bc = bt - np.mean(bt, axis=1, keepdims=True)
        out["binary_mae_total_pp"] = round(float(np.mean(np.abs(bt))), 3)
        out["binary_mae_estimation_pp"] = round(float(np.mean(np.abs(br))), 3)
        out["binary_mae_bias_removed_pp"] = round(float(np.mean(np.abs(bc))), 3)
        out["binary_bias_pp"] = round(float(np.mean(bt)), 3)
        out["binary_mse_cross_2cov"] = round(float(np.mean(bin_cross)), 2)
        out["day_binary_mae_bias_removed"] = np.mean(np.abs(bc), axis=0)
    return out


def verify_schedule_mask_isolation(
    x_full: np.ndarray,
    sched_mask: np.ndarray,
    predict_from_masked_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    seed: int = 999,
) -> float:
    """Corrupt all masked-out rows and raise ValueError if any retained prediction changes."""
    rng = np.random.default_rng(seed)
    x_clean = np.asarray(x_full, dtype=np.float64).copy()
    x_corrupt = x_clean.copy()
    hidden = ~np.asarray(sched_mask, dtype=bool)
    x_corrupt[hidden] = rng.normal(loc=500.0, scale=100.0, size=x_corrupt[hidden].shape)

    p1 = np.asarray(predict_from_masked_fn(x_clean, sched_mask), dtype=np.float64)
    p2 = np.asarray(predict_from_masked_fn(x_corrupt, sched_mask), dtype=np.float64)
    kept = np.asarray(sched_mask, dtype=bool) & np.isfinite(p1)
    if not np.any(kept):
        return 0.0
    max_diff = float(np.max(np.abs(p1[kept] - p2[kept])))
    if max_diff != 0.0:
        raise ValueError(f"Schedule mask isolation violated: max_diff={max_diff}")
    return max_diff
