"""Core mathematical and invariance tests for vessel_noise."""

from __future__ import annotations

import numpy as np
import pytest

from vessel_noise.bands import BAND_WIDTHS_HZ, integrate_psd_to_third_octave
from vessel_noise.features import (
    compute_11min_contrast,
    compute_causal_trailing_quantile,
    extract_spectral_features,
    fit_classifiers,
    predict_probabilities,
)
from vessel_noise.schedules import (
    STANDARD_SCHEDULES,
    burst_start_mask_for_minutes,
    decompose_daily_errors,
    schedule_mask_for_minutes,
    verify_schedule_mask_isolation,
)


def test_hmd_to_tol_white_noise_exact() -> None:
    """Flat 100 dB/Hz PSD integrates to 100 + 10*log10(bandwidth_hz) across all 25 bands."""
    f_lin = np.arange(20.0, 436.0, 1.0)
    f_log = 435.5 * np.power(10.0, np.arange(0, 2000) / 1000.0)
    freq = np.concatenate([f_lin, f_log[f_log <= 24000.0]])

    psd = np.full((3, len(freq)), 100.0, dtype=np.float64)
    tol = integrate_psd_to_third_octave(psd, freq)
    assert tol.shape == (3, 25)
    np.testing.assert_allclose(tol[0], 100.0 + 10.0 * np.log10(BAND_WIDTHS_HZ), atol=1e-4)

    with pytest.raises(ValueError):
        integrate_psd_to_third_octave(psd, freq[::-1])


def test_error_decomposition_exact_algebra() -> None:
    """Daily error satisfies P - D = (S - D) + (P - S) and MSE = MSE_samp + MSE_est + 2*Cov."""
    n = 1440 * 3
    days = np.repeat(["2021-01-01", "2021-01-02", "2021-01-03"], 1440)
    moh = np.tile(np.arange(60), 24 * 3)
    rng = np.random.default_rng(42)
    ref = (rng.random(n) < 0.25).astype(np.float64)
    pred = np.clip(ref * 0.7 + rng.random(n) * 0.3, 0.0, 1.0)
    smask = schedule_mask_for_minutes(moh, STANDARD_SCHEDULES["3x5"], 0)

    res = decompose_daily_errors(days, np.ones(n, dtype=bool), ref, smask, pred)
    assert res["n_days"] == 3
    mse_sum = (
        float(res["mse_sampling"]) + float(res["mse_estimation"]) + float(res["mse_cross_2cov"])
    )
    assert abs(float(res["mse_total"]) - mse_sum) < 1e-10


def test_spectral_features_isolation_and_gain_invariance() -> None:
    """All local windows satisfy 0.0 mask isolation, <1e-4 offset invariance, and detect leaks."""
    n = 1800
    rng = np.random.default_rng(19)
    t_min = np.arange(n, dtype=np.int64)
    spec = rng.normal(72.0, 1.5, size=(n, 22))
    y = np.zeros(n, dtype=np.float64)
    for st in range(120, n, 150):
        y[st : st + 25] = 1.0
        spec[st : st + 25, :10] += 7.0

    sm = schedule_mask_for_minutes(t_min % 60, STANDARD_SCHEDULES["3x5"], 2)
    offsets = rng.uniform(-20.0, 20.0, size=(1, 22))
    for win in (1, 3, 15):
        xf1, fnames, _ = extract_spectral_features(spec, t_min, sm, local_window_minutes=win)
        xf2, _, _ = extract_spectral_features(spec + offsets, t_min, sm, local_window_minutes=win)
        ok = sm & np.all(np.isfinite(xf1), axis=1)
        assert np.max(np.abs(xf1[ok] - xf2[ok])) < 1e-4

        models = fit_classifiers(xf1[300:], y[300:], fnames, seed=19)
        max_d = verify_schedule_mask_isolation(
            spec,
            sm,
            lambda xi, mi, w=win, clf=models["gbt"]: predict_probabilities(
                clf, extract_spectral_features(xi, t_min, mi, local_window_minutes=w)[0]
            ),
        )
        assert max_d == 0.0

    with pytest.raises(ValueError):
        verify_schedule_mask_isolation(
            spec, sm, lambda xi, _mi: np.mean(xi, axis=1).mean() * np.ones(len(xi))
        )


def test_causal_quantile_outage_and_min_history() -> None:
    """Trailing quantile honours min_history, guard lag, and does not borrow across outages."""
    t_all = np.concatenate(
        [np.arange(200, dtype=np.int64), np.arange(14600, 14800, dtype=np.int64)]
    )
    vals = np.vstack([np.full((200, 2), 100.0), np.full((200, 2), 50.0)])

    bg = compute_causal_trailing_quantile(
        vals, t_all, lookback_min=1440, quantile=0.25, min_history=10, exclude_recent_min=15
    )
    assert np.all(np.isnan(bg[:24]))
    assert np.allclose(bg[24:200], 100.0)
    assert np.all(np.isnan(bg[200:224]))
    assert np.allclose(bg[224:], 50.0)


def test_schedule_counts_and_first_minute_exclusion_immunity() -> None:
    """Usable counts match schedule definitions and drop_first excludes every burst start."""
    assert STANDARD_SCHEDULES["1x15"].usable_minutes_per_hour == 15
    assert STANDARD_SCHEDULES["3x5"].usable_minutes_per_hour == 15
    assert STANDARD_SCHEDULES["1x15_drop_first"].usable_minutes_per_hour == 14
    assert STANDARD_SCHEDULES["3x5_drop_first"].usable_minutes_per_hour == 12
    assert STANDARD_SCHEDULES["1x15_drop_edges"].usable_minutes_per_hour == 13
    assert STANDARD_SCHEDULES["3x5_drop_edges"].usable_minutes_per_hour == 9

    moh = np.arange(60, dtype=np.int64)
    for name in ("2x7p5", "2x7p5_drop_first"):
        spec = STANDARD_SCHEDULES[name]
        for phi in range(60):
            bstart = burst_start_mask_for_minutes(moh, spec, phi)
            sm = schedule_mask_for_minutes(moh, spec, phi)
            assert int(np.sum(bstart)) == 2
            if name == "2x7p5":
                assert int(np.sum(sm)) == 15
                assert int(np.sum(sm & bstart)) == 2
            else:
                assert int(np.sum(sm)) == 13
                assert int(np.sum(sm & bstart)) == 0

    for spec in STANDARD_SCHEDULES.values():
        if spec.drop_first_minutes >= 1:
            for phi in range(spec.period_minutes):
                overlap = schedule_mask_for_minutes(moh, spec, phi) & burst_start_mask_for_minutes(
                    moh, spec, phi
                )
                assert int(np.sum(overlap)) == 0


def test_11min_contrast_ineligible_under_3x5() -> None:
    """Centred 11-min contrast Y is NaN under 5-min bursts and finite under continuous data."""
    n = 120
    t_min = np.arange(n, dtype=np.int64)
    spec = np.full((n, 22), 75.0, dtype=np.float64)
    spec[58:63, [3, 6]] += 10.0

    y_cont = compute_11min_contrast(spec, t_min, np.ones(n, dtype=bool))
    assert np.isfinite(y_cont[60])
    assert y_cont[60] > 9.0

    sm_3x5 = schedule_mask_for_minutes(t_min % 60, STANDARD_SCHEDULES["3x5"], 0)
    y_3x5 = compute_11min_contrast(spec, t_min, sm_3x5)
    assert np.all(np.isnan(y_3x5))
