"""Calibration-independent acoustic features, classifiers, and Markov probability smoothing.

Every feature uses only retained schedule minutes and subtracts a causal trailing lower-quantile
background computed over ``[t - lookback_min, t - exclude_recent_min]``, making all features
invariant to arbitrary constant per-band gain offsets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Five frequency-group partitions across SUPPORTED_22_BAND_COLUMNS (31.6 Hz to 3981.1 Hz):
IDX_31_50_HZ = (0, 1, 2)
IDX_63_125_HZ = (3, 4, 5, 6)
IDX_158_501_HZ = (7, 8, 9, 10, 11, 12)
IDX_631_1995_HZ = (13, 14, 15, 16, 17, 18)
IDX_2512_3981_HZ = (19, 20, 21)

VALID_LOCAL_WINDOWS = (1, 3, 5, 15)
MODEL_KEYS: tuple[str, ...] = ("lr_1", "lr_5", "lr_120", "gbt", "extra_trees")

ClassifierModel = Pipeline | HistGradientBoostingClassifier | ExtraTreesClassifier


@dataclass(frozen=True)
class FittedClassifier:
    """Trained binary classifier paired with its active input column indices."""

    model: ClassifierModel
    feature_indices: tuple[int, ...]


def _row_nanmean(arr: np.ndarray) -> np.ndarray:
    finite = np.isfinite(arr)
    counts = np.sum(finite, axis=1)
    sums = np.sum(np.where(finite, arr, 0.0), axis=1)
    return np.where(counts > 0, sums / np.where(counts > 0, counts, 1), np.nan)


def _row_nanstd(arr: np.ndarray) -> np.ndarray:
    finite = np.isfinite(arr)
    counts = np.sum(finite, axis=1)
    means = _row_nanmean(arr)[:, None]
    sq = np.where(finite, (arr - np.where(np.isfinite(means), means, 0.0)) ** 2, 0.0)
    var = np.where(counts > 0, np.sum(sq, axis=1) / np.where(counts > 0, counts, 1), np.nan)
    return np.sqrt(var)


def _col_nanstat(arr: np.ndarray, stat: str) -> np.ndarray:
    finite = np.isfinite(arr)
    counts = np.sum(finite, axis=0)
    if stat == "mean":
        sums = np.sum(np.where(finite, arr, 0.0), axis=0)
        return np.where(counts > 0, sums / np.where(counts > 0, counts, 1), np.nan)
    if stat == "max":
        safe = np.where(finite, arr, -np.inf)
        return np.where(counts > 0, np.max(safe, axis=0), np.nan)
    safe = np.where(finite, arr, np.inf)
    return np.where(counts > 0, np.min(safe, axis=0), np.nan)


def compute_causal_trailing_quantile(
    vals_kept: np.ndarray,
    t_kept_min: np.ndarray,
    *,
    lookback_min: int = 1440,
    quantile: float = 0.25,
    min_history: int = 10,
    exclude_recent_min: int = 0,
) -> np.ndarray:
    """Compute causal trailing quantile over ``[t - lookback_min, t - exclude_recent_min]``.

    Splits across outage gaps exceeding ``lookback_min`` so pre-outage records cannot leak across
    long gaps, and places each active segment onto a 1-minute grid with missing minutes as NaN.
    """
    k_len, n_bands = vals_kept.shape
    bg = np.full((k_len, n_bands), np.nan, dtype=np.float64)
    if k_len == 0:
        return bg.astype(np.float32)

    t_arr = np.asarray(t_kept_min, dtype=np.int64)
    lb = int(lookback_min)
    guard = max(1, int(exclude_recent_min)) if int(exclude_recent_min) > 0 else 1
    win_len = max(1, lb - guard + 1)
    min_p = max(1, int(min_history))

    is_break = np.zeros(k_len, dtype=bool)
    if k_len > 1:
        is_break[1:] = np.diff(t_arr) > lb
    breaks = np.flatnonzero(is_break)
    seg_starts = np.concatenate(([0], breaks))
    seg_ends = np.concatenate((breaks, [k_len]))

    for s, e in zip(seg_starts, seg_ends, strict=True):
        t_seg = t_arr[s:e]
        t0 = int(t_seg[0])
        span = int(t_seg[-1] - t0) + 1
        rel = (t_seg - t0).astype(np.int64)

        grid = np.full((span, n_bands), np.nan, dtype=np.float64)
        grid[rel] = vals_kept[s:e]
        roll_df = pd.DataFrame(grid).rolling(window=win_len, min_periods=min_p).quantile(quantile)
        bg[s:e] = roll_df.shift(guard).to_numpy(dtype=np.float64)[rel]

    return bg.astype(np.float32)


def compute_11min_contrast(
    tol_22: np.ndarray,
    time_min: np.ndarray,
    sched_mask: np.ndarray,
) -> np.ndarray:
    """Compute 11-minute centred rise-and-return contrast Y (dB) on 63.1 and 125.9 Hz.

    Requires 11 contiguous kept minutes ``[t - 5 .. t + 5]`` inside one burst; shorter recording
    bursts (such as 3x5 min/h) return NaN everywhere.
    """
    out = np.full(len(tol_22), np.nan, dtype=np.float64)
    kept = np.flatnonzero(sched_mask & np.isfinite(tol_22[:, 3]) & np.isfinite(tol_22[:, 6]))
    if len(kept) < 11:
        return out

    t_k = time_min[kept]
    x63 = tol_22[kept, 3]
    x125 = tol_22[kept, 6]

    def _leq3(a: float, b: float, c: float) -> float:
        m = max(a, b, c)
        lin = (10.0 ** ((a - m) / 10.0) + 10.0 ** ((b - m) / 10.0) + 10.0 ** ((c - m) / 10.0)) / 3.0
        return m + 10.0 * np.log10(lin)

    for j in range(5, len(kept) - 5):
        if t_k[j + 5] - t_k[j - 5] != 10:
            continue
        l63 = _leq3(x63[j - 5], x63[j - 4], x63[j - 3])
        c63 = _leq3(x63[j - 1], x63[j], x63[j + 1])
        r63 = _leq3(x63[j + 3], x63[j + 4], x63[j + 5])
        l125 = _leq3(x125[j - 5], x125[j - 4], x125[j - 3])
        c125 = _leq3(x125[j - 1], x125[j], x125[j + 1])
        r125 = _leq3(x125[j + 3], x125[j + 4], x125[j + 5])
        out[kept[j]] = min(c63 - max(l63, r63), c125 - max(l125, r125))
    return out


def _within_burst_window_stats(
    arr: np.ndarray,
    t_k: np.ndarray,
    win_min: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k_len = len(arr)
    if win_min <= 1 or k_len == 0:
        return arr.copy(), arr.copy(), arr.copy(), np.zeros_like(arr)

    b_mean = np.empty_like(arr)
    b_max = np.empty_like(arr)
    b_min = np.empty_like(arr)
    b_contrast = np.zeros_like(arr)

    is_new = np.zeros(k_len, dtype=bool)
    is_new[1:] = np.diff(t_k) > 1
    changes = np.flatnonzero(is_new)
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [k_len]))

    half = win_min // 2
    for s, e in zip(starts, ends, strict=True):
        blen = e - s
        if blen == 1:
            b_mean[s] = arr[s]
            b_max[s] = arr[s]
            b_min[s] = arr[s]
            b_contrast[s] = 0.0
            continue
        seg = arr[s:e]
        if blen <= win_min:
            b_mean[s:e] = _col_nanstat(seg, "mean")
            b_max[s:e] = _col_nanstat(seg, "max")
            b_min[s:e] = _col_nanstat(seg, "min")
            b_contrast[s:e] = seg - np.maximum(seg[0], seg[-1])
        else:
            df_seg = pd.DataFrame(seg)
            b_mean[s:e] = df_seg.rolling(win_min, min_periods=1, center=True).mean().to_numpy()
            b_max[s:e] = df_seg.rolling(win_min, min_periods=1, center=True).max().to_numpy()
            b_min[s:e] = df_seg.rolling(win_min, min_periods=1, center=True).min().to_numpy()
            idx_l = np.maximum(0, np.arange(blen) - half)
            idx_r = np.minimum(blen - 1, np.arange(blen) + half)
            b_contrast[s:e] = seg - np.maximum(seg[idx_l], seg[idx_r])

    return b_mean, b_max, b_min, b_contrast


def extract_spectral_features(
    tol_22: np.ndarray,
    time_min: np.ndarray,
    sched_mask: np.ndarray,
    *,
    local_window_minutes: int = 3,
    lookback_min: int = 1440,
    bg_quantile: float = 0.25,
    exclude_recent_min: int = 15,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Extract offset-invariant acoustic features from retained schedule minutes.

    ``local_window_minutes`` must be in ``(1, 3, 5, 15)``: ``1`` uses instantaneous features only
    (90 features), while ``3``, ``5``, and ``15`` add within-burst statistics across +-1, +-2, or
    +-7 minutes (120 features). Returns ``(features_full, feature_names, background_24h_full)``
    aligned to ``tol_22`` rows, with NaN at masked-out rows.
    """
    if local_window_minutes not in VALID_LOCAL_WINDOWS:
        raise ValueError(
            f"local_window_minutes must be one of {VALID_LOCAL_WINDOWS}, got {local_window_minutes}"
        )

    tol = np.asarray(tol_22, dtype=np.float64)
    if tol.ndim != 2 or tol.shape[1] != 22:
        raise ValueError(f"Expected tol_22 shape (n_minutes, 22), got {tol.shape}")
    t_arr = np.asarray(time_min, dtype=np.int64)
    smask = np.asarray(sched_mask, dtype=bool)
    n_total = tol.shape[0]

    kept_idx = np.flatnonzero(smask & np.all(np.isfinite(tol), axis=1))
    k_len = len(kept_idx)

    # Slice retained rows first so masked minutes never enter any rolling calculation.
    x_k = tol[kept_idx].copy()
    t_k = t_arr[kept_idx].copy()

    bg_24 = compute_causal_trailing_quantile(
        x_k,
        t_k,
        lookback_min=lookback_min,
        quantile=bg_quantile,
        min_history=10,
        exclude_recent_min=exclude_recent_min,
    ).astype(np.float64)
    bg_4 = compute_causal_trailing_quantile(
        x_k,
        t_k,
        lookback_min=240,
        quantile=bg_quantile,
        min_history=6,
        exclude_recent_min=exclude_recent_min,
    ).astype(np.float64)
    bg_72 = compute_causal_trailing_quantile(
        x_k,
        t_k,
        lookback_min=4320,
        quantile=bg_quantile,
        min_history=10,
        exclude_recent_min=exclude_recent_min,
    ).astype(np.float64)

    ex24 = x_k - bg_24
    ex4 = x_k - bg_4
    ex72 = x_k - bg_72

    groups = (IDX_31_50_HZ, IDX_63_125_HZ, IDX_158_501_HZ, IDX_631_1995_HZ, IDX_2512_3981_HZ)
    grp_names = ("band_31_50", "band_63_125", "band_158_501", "band_631_1995", "band_2512_3981")
    g_ex24 = np.column_stack([_row_nanmean(ex24[:, g]) for g in groups])
    g_ex4 = np.column_stack([_row_nanmean(ex4[:, g]) for g in groups])
    g_ex72 = np.column_stack([_row_nanmean(ex72[:, g]) for g in groups])

    g_bmean, g_bmax, g_bmin, g_bcont = _within_burst_window_stats(g_ex24, t_k, local_window_minutes)
    g_bdev = g_ex24 - g_bmean
    g_bspan = g_bmax - g_bmin

    prev_20m = np.zeros_like(g_ex24)
    if k_len > 0:
        j20 = np.searchsorted(t_k, t_k - 20, side="right") - 1
        ok20 = (j20 >= 0) & ((t_k - t_k[np.maximum(j20, 0)]) <= 65)
        prev_20m[ok20] = g_ex24[j20[ok20]]

    feats: list[np.ndarray] = []
    names: list[str] = []

    for b in range(22):
        feats.append(ex24[:, b])
        names.append(f"ex24_b{b:02d}")
    for b in range(22):
        feats.append(ex4[:, b])
        names.append(f"ex4_b{b:02d}")

    for gi, gn in enumerate(grp_names):
        feats.extend(
            [
                g_ex24[:, gi],
                g_ex4[:, gi],
                g_ex72[:, gi],
                g_ex24[:, gi] - g_ex4[:, gi],
                g_ex72[:, gi] - g_ex24[:, gi],
                prev_20m[:, gi],
                g_ex24[:, gi] - prev_20m[:, gi],
            ]
        )
        names.extend(
            [
                f"g_ex24_{gn}",
                f"g_ex4_{gn}",
                f"g_ex72_{gn}",
                f"g_drift4_{gn}",
                f"g_drift72_{gn}",
                f"g_prev20_{gn}",
                f"g_rise20_{gn}",
            ]
        )

    if local_window_minutes > 1:
        for gi, gn in enumerate(grp_names):
            feats.extend(
                [
                    g_bmean[:, gi],
                    g_bmax[:, gi],
                    g_bmin[:, gi],
                    g_bspan[:, gi],
                    g_bdev[:, gi],
                    g_bcont[:, gi],
                ]
            )
            names.extend(
                [
                    f"g_bmean_{gn}",
                    f"g_bmax_{gn}",
                    f"g_bmin_{gn}",
                    f"g_bspan_{gn}",
                    f"g_bdev_{gn}",
                    f"g_bcont_{gn}",
                ]
            )

    feats.extend(
        [
            np.minimum(ex24[:, 3], ex24[:, 6]),
            np.minimum(ex4[:, 3], ex4[:, 6]),
            g_ex24[:, 1] - g_ex24[:, 4],
            g_ex24[:, 1] - g_ex24[:, 3],
            g_ex24[:, 2] - g_ex24[:, 4],
            g_ex24[:, 3] - g_ex24[:, 4],
            g_ex24[:, 0] - g_ex24[:, 1],
            _row_nanstd(ex24),
            _row_nanstd(ex24[:, 3:13]),
            np.mean(ex24[:, 3:16] > 3.0, axis=1),
            np.mean(ex24[:, 3:16] > 6.0, axis=1),
        ]
    )
    names.extend(
        [
            "min_63_125_ex24",
            "min_63_125_ex4",
            "tilt_63_125_vs_high",
            "tilt_63_125_vs_mid",
            "tilt_158_501_vs_high",
            "tilt_631_1995_vs_high",
            "tilt_31_50_vs_63_125",
            "ex_std_all",
            "ex_std_low",
            "frac_bands_gt3db",
            "frac_bands_gt6db",
        ]
    )

    x_kept = (
        np.column_stack(feats).astype(np.float32)
        if k_len > 0
        else np.empty((0, len(names)), dtype=np.float32)
    )
    x_full = np.full((n_total, len(names)), np.nan, dtype=np.float32)
    bg_full = np.full((n_total, 22), np.nan, dtype=np.float32)
    if k_len > 0:
        x_full[kept_idx] = x_kept
        bg_full[kept_idx] = bg_24.astype(np.float32)
    return x_full, names, bg_full


def smooth_hmm_probabilities(
    probs_kept: np.ndarray,
    t_kept_min: np.ndarray,
    *,
    pi_prior: float = 0.50,
    mean_ship_dur_min: float = 35.0,
    mean_quiet_dur_min: float = 35.0,
    emission_temp: float = 0.25,
) -> np.ndarray:
    """Apply two-state continuous-time Markov forward-backward smoothing with tempered emissions."""
    p = np.clip(np.asarray(probs_kept, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    t = np.asarray(t_kept_min, dtype=np.int64)
    k = len(p)
    if k == 0:
        return np.array([], dtype=np.float64)

    lam10 = 1.0 / max(2.0, mean_ship_dur_min)
    lam01 = 1.0 / max(2.0, mean_quiet_dur_min)
    rate_sum = lam01 + lam10
    stat1 = lam01 / rate_sum
    stat0 = 1.0 - stat1

    e1 = np.power(p / max(1e-3, pi_prior), emission_temp)
    e0 = np.power((1.0 - p) / max(1e-3, 1.0 - pi_prior), emission_temp)
    em = np.column_stack([e0, e1])

    dts = np.diff(t) if k > 1 else np.array([], dtype=np.int64)
    decays = np.exp(-rate_sum * np.clip(dts, 0, 10000))
    p00 = stat0 + stat1 * decays
    p01 = stat1 * (1.0 - decays)
    p10 = stat0 * (1.0 - decays)
    p11 = stat1 + stat0 * decays

    alpha = np.empty((k, 2), dtype=np.float64)
    a0 = np.array([stat0, stat1]) * em[0]
    alpha[0] = a0 / np.sum(a0)
    for i in range(1, k):
        if dts[i - 1] > 1440:
            pred = np.array([stat0, stat1])
        else:
            pred = np.array(
                [
                    alpha[i - 1, 0] * p00[i - 1] + alpha[i - 1, 1] * p10[i - 1],
                    alpha[i - 1, 0] * p01[i - 1] + alpha[i - 1, 1] * p11[i - 1],
                ]
            )
        upd = pred * em[i]
        s = upd[0] + upd[1]
        alpha[i] = upd / s if s > 0 else np.array([stat0, stat1])

    beta = np.ones((k, 2), dtype=np.float64)
    for i in range(k - 2, -1, -1):
        if dts[i] > 1440:
            beta[i] = 1.0
        else:
            eb = em[i + 1] * beta[i + 1]
            b0 = p00[i] * eb[0] + p01[i] * eb[1]
            b1 = p10[i] * eb[0] + p11[i] * eb[1]
            s = b0 + b1
            beta[i] = np.array([b0 / s, b1 / s]) if s > 0 else np.ones(2)

    gamma = alpha * beta
    denom = gamma[:, 0] + gamma[:, 1]
    return np.where(denom > 0, gamma[:, 1] / denom, p)


def fit_classifiers(
    x_train: np.ndarray,
    y_train_bin: np.ndarray,
    feat_names: list[str],
    *,
    sample_weight: np.ndarray | None = None,
    seed: int = 101,
) -> dict[str, FittedClassifier]:
    """Fit LR(1), LR(5), LR(120), GBT, and ExtraTrees on finite training rows.

    Raises ValueError if ``sample_weight`` is provided and its mean on valid rows deviates from 1.0.
    """
    valid = np.all(np.isfinite(x_train), axis=1) & np.isfinite(y_train_bin)
    x_tr = x_train[valid]
    y_tr = (y_train_bin[valid] >= 0.5).astype(np.int32)
    if sample_weight is None:
        sw = None
    else:
        sw = np.asarray(sample_weight, dtype=np.float64)[valid]
        sw_mean = float(np.mean(sw))
        if not np.isfinite(sw_mean) or abs(sw_mean - 1.0) >= 1e-3:
            raise ValueError(f"sample_weight must have mean 1.0 on valid rows, got {sw_mean:.6g}")

    n2i = {n: i for i, n in enumerate(feat_names)}
    idx_all = tuple(range(len(feat_names)))

    idx1 = (n2i["min_63_125_ex24"],)
    m1 = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500))])
    m1.fit(x_tr[:, idx1], y_tr, sc__sample_weight=sw, lr__sample_weight=sw)

    idx5 = tuple(
        n2i[c]
        for c in (
            "min_63_125_ex24",
            "tilt_63_125_vs_high",
            "tilt_158_501_vs_high",
            "g_drift4_band_63_125",
            "g_prev20_band_63_125",
        )
    )
    m2 = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500))])
    m2.fit(x_tr[:, idx5], y_tr, sc__sample_weight=sw, lr__sample_weight=sw)

    m3 = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=0.05, max_iter=1000))])
    m3.fit(x_tr, y_tr, sc__sample_weight=sw, lr__sample_weight=sw)

    m4 = HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=100,
        l2_regularization=30.0,
        max_iter=200,
        learning_rate=0.05,
        random_state=seed,
    )
    m4.fit(x_tr, y_tr, sample_weight=sw)

    m5 = ExtraTreesClassifier(
        n_estimators=120,
        max_depth=10,
        min_samples_leaf=40,
        max_features=0.35,
        n_jobs=4,
        random_state=seed,
    )
    m5.fit(x_tr, y_tr, sample_weight=sw)

    return {
        "lr_1": FittedClassifier(model=m1, feature_indices=idx1),
        "lr_5": FittedClassifier(model=m2, feature_indices=idx5),
        "lr_120": FittedClassifier(model=m3, feature_indices=idx_all),
        "gbt": FittedClassifier(model=m4, feature_indices=idx_all),
        "extra_trees": FittedClassifier(model=m5, feature_indices=idx_all),
    }


def predict_probabilities(classifier: FittedClassifier, x_full: np.ndarray) -> np.ndarray:
    """Return positive-class probabilities on finite feature rows and NaN elsewhere."""
    sub = x_full[:, classifier.feature_indices]
    ok = np.all(np.isfinite(sub), axis=1)
    out = np.full(len(x_full), np.nan, dtype=np.float64)
    if np.any(ok):
        out[ok] = classifier.model.predict_proba(sub[ok])[:, 1]
    return out
