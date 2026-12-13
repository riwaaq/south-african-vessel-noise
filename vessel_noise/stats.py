"""Calendar-block bootstrap intervals, multiplicity correction, and JSON serialization."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .schedules import STANDARD_SCHEDULES, schedule_mask_for_minutes


def sanitize_json(obj: object) -> object:
    """Replace non-finite floats with None and NumPy scalars with built-in Python values."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Compute Holm-Bonferroni adjusted two-sided p-values across a family of tests."""
    items = sorted(
        p_values.items(),
        key=lambda kv: 1.0 if (kv[1] is None or np.isnan(kv[1])) else kv[1],
    )
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for i, (key, p_val) in enumerate(items):
        if p_val is None or np.isnan(p_val):
            adjusted[key] = float("nan")
        else:
            running_max = max(running_max, min(1.0, (m - i) * float(p_val)))
            adjusted[key] = round(running_max, 6)
    return adjusted


def paired_calendar_block_bootstrap(
    days_iso: Sequence[str],
    metric_a: np.ndarray,
    metric_b: np.ndarray,
    *,
    block_days: int = 2,
    n_draws: int = 5000,
    seed: int = 20261213,
) -> dict[str, float]:
    """Paired calendar-block bootstrap CI for ``mean(metric_a - metric_b)`` anchored by date."""
    diff = np.asarray(metric_a, dtype=np.float64) - np.asarray(metric_b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {
            "diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_blocks": 0,
        }

    dates = [dt.date.fromisoformat(str(d)[:10]) for d in days_iso]
    origin = min(dates)
    blocks: dict[int, list[float]] = {}
    for d_date, val in zip(dates, diff, strict=True):
        blocks.setdefault((d_date - origin).days // block_days, []).append(float(val))

    blk_sums = np.array([sum(v) for v in blocks.values()], dtype=np.float64)
    blk_cnts = np.array([len(v) for v in blocks.values()], dtype=np.float64)
    g = len(blk_sums)
    point = float(np.mean(diff))

    if g < 4:
        return {
            "diff": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "se": float("nan"),
            "p_two_sided": float("nan"),
            "n_blocks": int(g),
            "n_days": int(n),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_draws, g))
    draws = np.sum(blk_sums[idx], axis=1) / np.sum(blk_cnts[idx], axis=1)
    c_ge = int(np.sum(draws >= 0.0))
    c_le = int(np.sum(draws <= 0.0))
    return {
        "diff": point,
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
        "se": float(np.std(draws, ddof=1)),
        "p_two_sided": float(min(1.0, 2.0 * (1 + min(c_ge, c_le)) / float(n_draws + 1))),
        "n_blocks": int(g),
        "n_days": int(n),
    }


def paired_block_bootstrap_auroc(
    day_ids: np.ndarray,
    y_bin: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    *,
    block_days: int = 2,
    n_draws: int = 2000,
    seed: int = 20261213,
) -> dict[str, float]:
    """Paired calendar-block bootstrap CI for ``AUROC(score_a) - AUROC(score_b)`` on shared rows."""
    dates = sorted(set(day_ids.tolist()))
    if not dates:
        return {
            "diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_two_sided": float("nan"),
            "n_blocks": 0,
        }

    origin = dt.date.fromisoformat(dates[0][:10])
    blk_map: dict[int, list[int]] = {}
    for idx_row, d_str in enumerate(day_ids):
        bid = (dt.date.fromisoformat(str(d_str)[:10]) - origin).days // block_days
        blk_map.setdefault(bid, []).append(idx_row)
    blk_indices = [np.array(v, dtype=np.int64) for _, v in sorted(blk_map.items())]
    g = len(blk_indices)
    point = float(roc_auc_score(y_bin, score_a) - roc_auc_score(y_bin, score_b))
    if g < 4:
        return {
            "diff": point,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_two_sided": float("nan"),
            "n_blocks": g,
        }

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        sel = np.concatenate([blk_indices[b] for b in rng.integers(0, g, size=g)])
        yb = y_bin[sel]
        if len(np.unique(yb)) < 2:
            continue
        draws.append(float(roc_auc_score(yb, score_a[sel]) - roc_auc_score(yb, score_b[sel])))
    d_arr = np.array(draws, dtype=np.float64)
    c_ge = int(np.sum(d_arr >= 0.0))
    c_le = int(np.sum(d_arr <= 0.0))
    return {
        "diff": round(point, 4),
        "ci_low": round(float(np.quantile(d_arr, 0.025)), 4),
        "ci_high": round(float(np.quantile(d_arr, 0.975)), 4),
        "p_two_sided": round(
            float(min(1.0, 2.0 * (1 + min(c_ge, c_le)) / float(len(d_arr) + 1))), 6
        ),
        "n_blocks": int(g),
    }


def paired_block_bootstrap_event_capture(
    te_df: pd.DataFrame,
    valid_te: np.ndarray,
    minute_of_hour: np.ndarray,
    pred_a_by_phi: Mapping[int, np.ndarray],
    spec_a_name: str,
    pred_b_by_phi: Mapping[int, np.ndarray],
    spec_b_name: str,
    *,
    thresh: float = 0.50,
    block_days: int = 2,
    n_draws: int = 5000,
    seed: int = 20261213,
) -> dict[str, float]:
    """Paired calendar-block bootstrap CI for phase-averaged core passage detection (pp)."""
    ev_id = te_df["ship_event_id"].to_numpy(dtype=np.int32)
    core_m = (te_df["ship_frac_e4"].to_numpy(dtype=np.float64) >= 0.5) & valid_te
    day_arr = te_df["day_utc"].to_numpy(dtype=str)
    uniq_evs = np.unique(ev_id[core_m])
    uniq_evs = uniq_evs[uniq_evs >= 0]
    if len(uniq_evs) == 0:
        return {
            "diff_pp": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_two_sided": float("nan"),
            "n_events": 0,
            "n_blocks": 0,
        }

    spec_a = STANDARD_SCHEDULES[spec_a_name]
    spec_b = STANDARD_SCHEDULES[spec_b_name]
    fl_a = [
        schedule_mask_for_minutes(minute_of_hour, spec_a, phi)
        & valid_te
        & np.isfinite(p)
        & (p >= thresh)
        for phi, p in sorted(pred_a_by_phi.items())
    ]
    fl_b = [
        schedule_mask_for_minutes(minute_of_hour, spec_b, phi)
        & valid_te
        & np.isfinite(p)
        & (p >= thresh)
        for phi, p in sorted(pred_b_by_phi.items())
    ]

    ev_days, rate_a, rate_b = [], [], []
    for eid in uniq_evs:
        idx = np.flatnonzero((ev_id == eid) & core_m)
        ev_days.append(str(day_arr[idx[0]]))
        rate_a.append(100.0 * float(np.mean([np.any(fa[idx]) for fa in fl_a])))
        rate_b.append(100.0 * float(np.mean([np.any(fb[idx]) for fb in fl_b])))

    res = paired_calendar_block_bootstrap(
        ev_days,
        np.array(rate_a),
        np.array(rate_b),
        block_days=block_days,
        n_draws=n_draws,
        seed=seed,
    )
    return {
        "diff_pp": round(res["diff"], 2),
        "ci_low": round(res["ci_low"], 2),
        "ci_high": round(res["ci_high"], 2),
        "p_two_sided": round(res["p_two_sided"], 6),
        "n_events": int(len(uniq_evs)),
        "n_blocks": int(res["n_blocks"]),
    }


def minute_weighted_block_ci(
    days_iso: Sequence[str],
    num_per_day: np.ndarray,
    den_per_day: np.ndarray,
    *,
    block_days: int = 2,
    n_draws: int = 5000,
    seed: int = 20261213,
) -> tuple[float, float, float, int]:
    """Return minute-weighted calendar-block bootstrap ``(point, ci_low, ci_high, n_blocks)``."""
    if not days_iso or np.sum(den_per_day) <= 0:
        return float("nan"), float("nan"), float("nan"), 0

    origin = dt.date.fromisoformat(days_iso[0][:10])
    b_num: dict[int, float] = {}
    b_den: dict[int, float] = {}
    for d_s, nu, de in zip(days_iso, num_per_day, den_per_day, strict=True):
        bid = (dt.date.fromisoformat(d_s[:10]) - origin).days // block_days
        b_num[bid] = b_num.get(bid, 0.0) + float(nu)
        b_den[bid] = b_den.get(bid, 0.0) + float(de)

    nums = np.array([b_num[k] for k in sorted(b_num)], dtype=np.float64)
    dens = np.array([b_den[k] for k in sorted(b_den)], dtype=np.float64)
    point = 100.0 * float(np.sum(nums) / np.sum(dens))
    g = len(nums)
    if g < 4:
        return point, float("nan"), float("nan"), g

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_draws, g))
    draws = 100.0 * np.sum(nums[idx], axis=1) / np.sum(dens[idx], axis=1)
    return point, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), g
