"""IEC 61260-1 base-10 third-octave band definitions and spectral density integration."""

from __future__ import annotations

import numpy as np

THIRD_OCTAVE_25_COLUMNS: tuple[str, ...] = (
    "TOL_31.6",
    "TOL_39.8",
    "TOL_50.1",
    "TOL_63.1",
    "TOL_79.4",
    "TOL_100",
    "TOL_125.9",
    "TOL_158.5",
    "TOL_199.5",
    "TOL_251.2",
    "TOL_316.2",
    "TOL_398.1",
    "TOL_501.2",
    "TOL_631",
    "TOL_794.3",
    "TOL_1000",
    "TOL_1258.9",
    "TOL_1584.9",
    "TOL_1995.3",
    "TOL_2511.9",
    "TOL_3162.3",
    "TOL_3981.1",
    "TOL_5011.9",
    "TOL_6309.6",
    "TOL_7943.3",
)

BAND_EXPONENTS: np.ndarray = np.arange(15, 40, dtype=np.float64)
BAND_CENTERS_HZ: np.ndarray = np.power(10.0, BAND_EXPONENTS / 10.0)
BAND_EDGES_LO_HZ: np.ndarray = BAND_CENTERS_HZ * np.power(10.0, -0.05)
BAND_EDGES_HI_HZ: np.ndarray = BAND_CENTERS_HZ * np.power(10.0, 0.05)
BAND_WIDTHS_HZ: np.ndarray = BAND_EDGES_HI_HZ - BAND_EDGES_LO_HZ

# Cross-recorder supported subset from 31.6 Hz to 3981.1 Hz (22 bands).
SUPPORTED_22_BAND_COLUMNS: tuple[str, ...] = THIRD_OCTAVE_25_COLUMNS[:22]


def infer_frequency_bin_edges(freq_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return contiguous lower and upper frequency edges (Hz) for millidecade bin centres.

    Uses arithmetic midpoints across the 1 Hz linear section and geometric midpoints across
    logarithmically spaced bins. Raises ValueError if ``freq_hz`` is not 1D or strictly
    increasing with at least two bins.
    """
    f = np.asarray(freq_hz, dtype=np.float64)
    if f.ndim != 1 or len(f) < 2:
        raise ValueError(f"freq_hz must be 1D with at least 2 entries, got shape {f.shape}")
    if not np.all(np.diff(f) > 0):
        raise ValueError("freq_hz must be strictly increasing")

    edges = np.empty(len(f) + 1, dtype=np.float64)
    diffs = np.diff(f)
    is_linear = np.abs(diffs - 1.0) < 1e-3
    edges[1:-1] = np.where(is_linear, 0.5 * (f[:-1] + f[1:]), np.sqrt(f[:-1] * f[1:]))
    edges[0] = max(0.0, f[0] - 0.5) if is_linear[0] else f[0] * np.sqrt(f[0] / f[1])
    edges[-1] = f[-1] + 0.5 if is_linear[-1] else f[-1] * np.sqrt(f[-1] / f[-2])
    return edges[:-1], edges[1:]


def build_third_octave_weight_matrix(
    freq_hz: np.ndarray,
    *,
    bin_lo_hz: np.ndarray | None = None,
    bin_hi_hz: np.ndarray | None = None,
    band_lo_hz: np.ndarray = BAND_EDGES_LO_HZ,
    band_hi_hz: np.ndarray = BAND_EDGES_HI_HZ,
) -> np.ndarray:
    """Build overlap-width integration matrix of shape ``(n_freq, n_bands)`` in Hz.

    For power spectral density in dB re 1 uPa^2/Hz, linear band power is ``10^(PSD / 10) @ W``.
    """
    f = np.asarray(freq_hz, dtype=np.float64)
    if bin_lo_hz is None or bin_hi_hz is None:
        elo, ehi = infer_frequency_bin_edges(f)
    else:
        elo = np.asarray(bin_lo_hz, dtype=np.float64)
        ehi = np.asarray(bin_hi_hz, dtype=np.float64)

    ov_lo = np.maximum(elo[:, None], band_lo_hz[None, :])
    ov_hi = np.minimum(ehi[:, None], band_hi_hz[None, :])
    return np.maximum(0.0, ov_hi - ov_lo)


def integrate_psd_to_third_octave(
    psd_db: np.ndarray,
    freq_hz: np.ndarray,
    *,
    bin_lo_hz: np.ndarray | None = None,
    bin_hi_hz: np.ndarray | None = None,
    min_coverage_frac: float = 0.95,
) -> np.ndarray:
    """Integrate PSD of shape ``(n_minutes, n_freq)`` [dB re 1 uPa^2/Hz] into 25 third-octave bands.

    Bands whose finite frequency-width coverage falls below ``min_coverage_frac`` return NaN.
    """
    psd = np.asarray(psd_db, dtype=np.float64)
    if psd.ndim != 2 or psd.shape[1] != len(freq_hz):
        raise ValueError(f"Expected psd shape (n_minutes, {len(freq_hz)}), got {psd.shape}")

    w = build_third_octave_weight_matrix(freq_hz, bin_lo_hz=bin_lo_hz, bin_hi_hz=bin_hi_hz)
    finite = np.isfinite(psd)
    lin = np.where(finite, np.power(10.0, np.clip(psd, -300.0, 300.0) / 10.0), 0.0)
    covered_bw = finite.astype(np.float64) @ w
    band_power = lin @ w

    cov_frac = covered_bw / BAND_WIDTHS_HZ[None, :]
    valid_band = (cov_frac >= min_coverage_frac) & (band_power > 0.0)
    adj_power = np.where(valid_band, band_power / np.where(valid_band, cov_frac, 1.0), np.nan)
    tol_db = np.where(valid_band, 10.0 * np.log10(np.where(valid_band, adj_power, 1.0)), np.nan)
    return tol_db.astype(np.float32)


def linear_energy_mean_db(
    levels_db: np.ndarray,
    *,
    axis: int = -1,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute energy-equivalent mean in linear power: ``10 * log10(mean(10^(L / 10)))``."""
    arr = np.asarray(levels_db, dtype=np.float64)
    finite = np.isfinite(arr)
    has_any = np.any(finite, axis=axis, keepdims=True)
    safe_arr = np.where(finite, arr, -np.inf)
    max_val = np.where(has_any, np.max(safe_arr, axis=axis, keepdims=True), 0.0)
    shifted = np.where(finite, np.power(10.0, (arr - max_val) / 10.0), 0.0)

    if weights is None:
        counts = np.sum(finite, axis=axis, keepdims=True).astype(np.float64)
        avg = np.where(
            counts > 0,
            np.sum(shifted, axis=axis, keepdims=True) / np.where(counts > 0, counts, 1.0),
            np.nan,
        )
    else:
        w = np.asarray(weights, dtype=np.float64)
        valid = finite & np.isfinite(w) & (w > 0)
        num = np.sum(np.where(valid, shifted * w, 0.0), axis=axis, keepdims=True)
        den = np.sum(np.where(valid, w, 0.0), axis=axis, keepdims=True)
        avg = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)

    valid_avg = np.isfinite(avg) & (avg > 0)
    out = np.where(valid_avg, max_val + 10.0 * np.log10(np.where(valid_avg, avg, 1.0)), np.nan)
    return np.squeeze(out, axis=axis)
