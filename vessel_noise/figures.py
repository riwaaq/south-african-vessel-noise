"""Render all five publication figures (PDF and 260-DPI PNG) at native A4 text width (5.90 in)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 7.8,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_SKY = "#56B4E9"
C_YELLOW = "#E69F00"
C_PURPLE = "#CC79A7"
C_RED = "#C0392B"
C_DARK = "#222222"
C_GREY = "#666666"
C_LIGHT = "#EAEAEA"

SA_COASTLINE_LONLAT: list[tuple[float, float]] = [
    (16.45, -28.63),
    (16.85, -29.25),
    (17.07, -29.67),
    (17.28, -30.31),
    (17.56, -30.80),
    (17.80, -31.26),
    (18.18, -31.70),
    (18.33, -32.10),
    (18.32, -32.31),
    (18.17, -32.70),
    (17.89, -32.82),
    (17.95, -33.05),
    (18.08, -33.15),
    (18.31, -33.50),
    (18.42, -33.90),
    (18.35, -33.92),
    (18.34, -34.05),
    (18.47, -34.35),
    (18.49, -34.14),
    (18.82, -34.11),
    (18.82, -34.36),
    (19.25, -34.42),
    (19.35, -34.62),
    (20.00, -34.83),
    (20.22, -34.48),
    (20.85, -34.40),
    (21.42, -34.39),
    (21.92, -34.36),
    (22.15, -34.18),
    (22.58, -34.00),
    (23.05, -34.08),
    (23.38, -34.06),
    (23.85, -34.00),
    (24.40, -34.10),
    (24.84, -34.21),
    (24.95, -34.12),
    (25.25, -34.01),
    (25.70, -34.04),
    (25.63, -33.95),
    (25.72, -33.76),
    (26.15, -33.72),
    (26.68, -33.69),
    (27.14, -33.50),
    (27.91, -33.02),
    (28.42, -32.68),
    (28.92, -32.18),
    (29.55, -31.62),
    (30.18, -31.08),
    (30.46, -30.74),
    (30.80, -30.20),
    (31.05, -29.88),
    (31.30, -29.45),
    (31.78, -29.00),
    (32.09, -28.80),
    (32.42, -28.38),
    (32.68, -27.54),
    (32.89, -26.86),
]

STATION_COORDS: dict[int, dict[str, object]] = {
    1: {"name": "01 Richards Bay", "lat": -28.808731, "lon": 32.089663},
    2: {"name": "02 Durban", "lat": -29.90829, "lon": 31.05867},
    3: {"name": "03 Cape Recife", "lat": -34.049, "lon": 25.709},
    4: {"name": "04 Bird Island", "lat": -33.89823, "lon": 26.29143},
    5: {"name": "05 St Croix", "lat": -33.82657, "lon": 25.75107},
    6: {"name": "06 Riy Banks", "lat": -33.989, "lon": 25.888},
    7: {"name": "07 St Francis", "lat": -34.1245, "lon": 24.9494},
    9: {"name": "09 Fish Hoek", "lat": -34.14036, "lon": 18.44275},
    10: {"name": "10 Sea Point", "lat": -33.9195, "lon": 18.3521},
    13: {
        "name": "13 Saldanha",
        "lat": -33.0472,
        "lon": 17.9546,
        "lat_alt": -33.08636,
        "lon_alt": 17.89876,
    },
}


def _fmt_round(value: float, decimals: int) -> str:
    """Format with half-away-from-zero rounding to match paper tables."""
    eps = 1e-9 if value >= 0.0 else -1e-9
    return f"{value + eps:.{decimals}f}"


def _fmt_1dp(value: float) -> str:
    """Format to one decimal place with half-up rounding to match paper tables."""
    return _fmt_round(value, 1)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=260)
    plt.close(fig)
    print(f"  Rendered {stem}.pdf and {stem}.png", flush=True)


def _place_on_1440_grid(t_strings: list[str], arr: np.ndarray) -> np.ndarray:
    ts = pd.to_datetime(t_strings)
    mod = (ts.hour * 60 + ts.minute).to_numpy(dtype=np.int64)
    if arr.ndim == 1:
        out = np.full(1440, np.nan, dtype=np.float64)
        out[mod] = arr
    else:
        out = np.full((1440, arr.shape[1]), np.nan, dtype=np.float64)
        out[mod, :] = arr
    return out


def render_fig1_spectrogram_schedules(results_dir: Path, out_dir: Path) -> None:
    """Render Figure 1: US and South African case-day spectrograms, model scores, and ST600 zoom."""
    us = json.loads((results_dir / "case_us_SB03_16.json").read_text(encoding="utf-8"))
    sa_rb = json.loads(
        (results_dir / "case_sa_richards_bay_7005_jan_apr_2024.json").read_text(encoding="utf-8")
    )
    sa_db = json.loads((results_dir / "case_sa_durban_8230_2025.json").read_text(encoding="utf-8"))

    hrs = np.arange(1440) / 60.0
    m3x5 = (np.arange(1440) % 20) < 5
    band_ticks = [0, 3, 6, 9, 15, 21]
    band_lbls = ["32", "63", "126", "251", "1k", "4k"]

    fig = plt.figure(figsize=(5.90, 4.95))
    gs = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.18, 0.96, 1.06],
        width_ratios=[1.0, 1.0],
        hspace=0.58,
        wspace=0.45,
        left=0.09,
        right=0.89,
        top=0.95,
        bottom=0.08,
    )

    cmap_spec = plt.get_cmap("magma").copy()
    cmap_spec.set_bad(color="white")

    axA = fig.add_subplot(gs[0, 0])
    sp_us = _place_on_1440_grid(us["t_utc"], np.asarray(us["tol22_excess_vs_bg24"], dtype=float))
    ship_us = _place_on_1440_grid(us["t_utc"], np.asarray(us["ship_frac_e0"], dtype=float))
    imA = axA.imshow(
        sp_us.T,
        aspect="auto",
        origin="lower",
        extent=[0, 24, -0.5, 21.5],
        cmap=cmap_spec,
        vmin=-4.0,
        vmax=16.0,
        interpolation="nearest",
    )
    axA.axhline(3, color="white", ls=":", lw=0.5, alpha=0.55)
    axA.axhline(6, color="white", ls=":", lw=0.5, alpha=0.55)
    for h_i in range(24):
        axA.add_patch(
            mpatches.Rectangle((h_i, 23.6), 0.25, 0.90, color=C_ORANGE, lw=0, clip_on=False)
        )
        for off in (0.0, 20.0 / 60.0, 40.0 / 60.0):
            axA.add_patch(
                mpatches.Rectangle(
                    (h_i + off, 24.8), 5.0 / 60.0, 0.90, color=C_BLUE, lw=0, clip_on=False
                )
            )
    axA.plot(
        hrs, np.where(ship_us >= 0.5, 22.35, np.nan), color=C_GREEN, lw=2.8, solid_capstyle="butt"
    )
    axA.set_ylim(-0.5, 26.1)
    axA.set_xlim(0, 24)
    axA.set_yticks(band_ticks + [22.35, 24.05, 25.25])
    axA.set_yticklabels(band_lbls + ["Ship", "1×15", "3×5"], fontsize=6.2)
    axA.set_xticks([0, 4, 8, 12, 16, 20, 24])
    axA.tick_params(axis="x", labelbottom=False)
    axA.set_ylabel("Frequency (Hz)", fontsize=7.2)
    axA.set_title("A. Held-out US SB03_16 (2021-06-05)", loc="left", fontsize=7.7)

    axB = fig.add_subplot(gs[1, 0], sharex=axA)
    p4_60 = _place_on_1440_grid(us["t_utc"], np.asarray(us["p_gbt_60"], dtype=float))
    p4_3x5 = _place_on_1440_grid(
        us["t_utc"],
        np.where(np.asarray(us["p_gbt_3x5_ph0"], dtype=float) >= 0, us["p_gbt_3x5_ph0"], np.nan),
    )
    c11_y = _place_on_1440_grid(
        us["t_utc"],
        np.where(
            np.asarray(us["contrast_11min_y_db"], dtype=float) > -50,
            us["contrast_11min_y_db"],
            np.nan,
        ),
    )
    axB.fill_between(
        hrs, 0, 1, where=(ship_us >= 0.5), color=C_GREEN, alpha=0.14, lw=0, label="Reviewed ship"
    )
    axB.plot(hrs, p4_60, color=C_DARK, lw=0.75, alpha=0.70, label="GBT (continuous)")
    axB.scatter(hrs[m3x5], p4_3x5[m3x5], color=C_BLUE, s=4.0, zorder=4, label="GBT (3×5)")
    axB.axhline(0.5, color=C_GREY, ls="--", lw=0.6)
    axB.set_ylim(-0.04, 1.06)
    axB.set_ylabel("Ship probability", fontsize=7.2)
    axB.set_xlabel("UTC hour (2021-06-05)", fontsize=7.1)
    axB.set_xticks([0, 4, 8, 12, 16, 20, 24])
    axB2 = axB.twinx()
    axB2.spines["top"].set_visible(False)
    axB2.plot(hrs, c11_y, color=C_ORANGE, lw=0.60, alpha=0.82, label="11-min contrast Y")
    axB2.axhline(0.0, color=C_ORANGE, ls=":", lw=0.5, alpha=0.7)
    axB2.set_ylim(-14, 14)
    axB2.set_ylabel("11-min contrast Y (dB)", color=C_ORANGE, fontsize=6.7, labelpad=2)
    axB2.tick_params(axis="y", colors=C_ORANGE, labelsize=6.3)
    h1, l1 = axB.get_legend_handles_labels()
    h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(
        h1 + h2,
        l1 + l2,
        loc="lower left",
        ncol=2,
        frameon=True,
        framealpha=0.93,
        fontsize=5.5,
        handlelength=1.1,
        columnspacing=0.45,
        borderpad=0.22,
    )
    axB.set_title("B. Long transits suppress 11-min contrast Y", loc="left", fontsize=7.2)

    axC = fig.add_subplot(gs[0, 1])
    sp_sa = _place_on_1440_grid(
        sa_rb["t_round"], np.asarray(sa_rb["tol22_excess_vs_bg24"], dtype=float)
    )
    ref_sa = _place_on_1440_grid(sa_rb["t_round"], np.asarray(sa_rb["ref_flag"], dtype=float))
    axC.imshow(
        sp_sa.T,
        aspect="auto",
        origin="lower",
        extent=[0, 24, -0.5, 21.5],
        cmap=cmap_spec,
        vmin=-4.0,
        vmax=16.0,
        interpolation="nearest",
    )
    axC.axhline(3, color="white", ls=":", lw=0.5, alpha=0.55)
    axC.axhline(6, color="white", ls=":", lw=0.5, alpha=0.55)
    axC.plot(
        hrs, np.where(ref_sa >= 0.5, 22.35, np.nan), color=C_YELLOW, lw=2.8, solid_capstyle="butt"
    )
    for h_i in range(24):
        axC.add_patch(
            mpatches.Rectangle((h_i, 23.6), 0.25, 0.90, color=C_ORANGE, lw=0, clip_on=False)
        )
        for off in (0.0, 20.0 / 60.0, 40.0 / 60.0):
            axC.add_patch(
                mpatches.Rectangle(
                    (h_i + off, 24.8), 5.0 / 60.0, 0.90, color=C_BLUE, lw=0, clip_on=False
                )
            )
    axC.set_ylim(-0.5, 26.1)
    axC.set_xlim(0, 24)
    axC.set_yticks(band_ticks + [22.35, 24.05, 25.25])
    axC.set_yticklabels(["", "", "", "", "", "", "≥6 dB", "1×15", "3×5"], fontsize=6.2)
    axC.set_xticks([0, 4, 8, 12, 16, 20, 24])
    axC.tick_params(axis="x", labelbottom=False)
    axC.set_title("C. Richards Bay 7005 (2024-04-09; gaps in white)", loc="left", fontsize=7.3)

    posC = axC.get_position()
    cax = fig.add_axes([posC.x1 + 0.015, posC.y0, 0.016, posC.height * 0.84])
    cb = fig.colorbar(imA, cax=cax)
    cb.set_label("Excess above 24 h baseline (dB)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.2)

    axD = fig.add_subplot(gs[1, 1], sharex=axC)
    ex_rb = _place_on_1440_grid(sa_rb["t_round"], np.asarray(sa_rb["min_ex63_125_db"], dtype=float))
    ex_exc = np.asarray(sa_rb["worst_exception_min_ex63_125_db"], dtype=float)
    hrs_exc = np.linspace(0, 24, len(ex_exc), endpoint=False)
    axD.plot(
        hrs,
        np.clip(ex_rb, -4, 22),
        color=C_BLUE,
        lw=0.82,
        label="Typical 9 Apr (MAE 3×5: 0.53 vs 1×15: 0.84 pp)",
    )
    axD.plot(
        hrs_exc,
        np.clip(ex_exc, -4, 22),
        color=C_ORANGE,
        lw=0.62,
        alpha=0.75,
        label="Worst 22 Apr (MAE 3×5: 4.15 vs 1×15: 2.47 pp)",
    )
    axD.axhline(6.0, color=C_DARK, ls="--", lw=0.65)
    axD.text(
        23.6,
        6.8,
        "6 dB",
        fontsize=6.1,
        ha="right",
        color=C_DARK,
        bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.82},
    )
    axD.set_ylim(-4, 25.5)
    axD.set_ylabel(r"$\min(e_{63.1}, e_{125.9})$ (dB)", fontsize=7.0)
    axD.set_xlabel("Reported hour (RB 7005; unverified UTC)", fontsize=7.1)
    axD.set_xticks([0, 4, 8, 12, 16, 20, 24])
    axD.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.93,
        fontsize=5.5,
        borderpad=0.22,
        handlelength=1.05,
    )
    axD.set_title("D. Typical day vs worst single-day exception", loc="left", fontsize=7.5)

    axE = fig.add_subplot(gs[2, :])
    win = slice(0, 360)
    h6 = hrs[win]
    ex_db = _place_on_1440_grid(
        sa_db["t_round"], np.asarray(sa_db["min_ex63_125_db"], dtype=float)
    )[win]
    ref_db = _place_on_1440_grid(sa_db["t_round"], np.asarray(sa_db["ref_flag"], dtype=float))[win]
    pb3 = _place_on_1440_grid(
        sa_db["t_round"],
        np.where(
            np.asarray(sa_db["pred_clean_3x5_ph0"], dtype=float) >= 0,
            sa_db["pred_clean_3x5_ph0"],
            np.nan,
        ),
    )[win]
    pc3_raw = _place_on_1440_grid(
        sa_db["t_round"],
        np.where(
            np.asarray(sa_db["pred_st600_3x5_raw_ph0"], dtype=float) >= 0,
            sa_db["pred_st600_3x5_raw_ph0"],
            np.nan,
        ),
    )[win]
    pc3_drop = _place_on_1440_grid(
        sa_db["t_round"],
        np.where(
            np.asarray(sa_db["pred_st600_3x5_drop_first_ph0"], dtype=float) >= 0,
            sa_db["pred_st600_3x5_drop_first_ph0"],
            np.nan,
        ),
    )[win]

    axE.fill_between(
        h6,
        -4.5,
        19.5,
        where=(ref_db >= 0.5),
        color=C_SKY,
        alpha=0.22,
        lw=0,
        label="Continuous reference (≥6 dB)",
    )
    axE.plot(
        h6,
        np.clip(ex_db, -4, 18),
        color=C_DARK,
        lw=0.85,
        label=r"Measured $\min(e_{63.1}, e_{125.9})$ (dB)",
    )
    axE.axhline(6.0, color=C_GREY, ls="--", lw=0.6)
    axE.text(
        5.94,
        6.7,
        "6 dB",
        fontsize=5.8,
        ha="right",
        color=C_GREY,
        bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.8},
    )
    false_startup_alerts = (pc3_raw >= 0.5) & (pb3 < 0.5)
    clean_ok = pc3_drop >= 0.5
    drop_quiet = (pc3_drop < 0.5) & np.isfinite(pc3_drop)
    axE.scatter(
        h6[false_startup_alerts],
        np.full(int(np.sum(false_startup_alerts)), 16.5),
        marker="^",
        s=32,
        color=C_RED,
        edgecolor="black",
        lw=0.4,
        zorder=6,
        label="Raw 3×5 ST600 false alert (1st min: 3/h)",
    )
    axE.scatter(
        h6[clean_ok],
        np.full(int(np.sum(clean_ok)), 13.0),
        marker="o",
        s=16,
        color=C_GREEN,
        edgecolor="black",
        lw=0.35,
        zorder=5,
        label="3×5 hit after 1st-min excl. (min 2–5)",
    )
    axE.scatter(
        h6[drop_quiet],
        np.full(int(np.sum(drop_quiet)), -2.8),
        marker="|",
        s=18,
        color=C_BLUE,
        alpha=0.72,
        lw=0.8,
        label="3×5 quiet minute after 1st-min excl.",
    )
    axE.set_xlim(0, 6)
    axE.set_ylim(-4.5, 36.0)
    axE.set_yticks([0, 6, 12, 18])
    axE.set_xticks(np.arange(0, 6.5, 1.0))
    axE.set_xticklabels([f"{h:02d}:00" for h in range(7)])
    axE.set_ylabel("63/125 Hz excess (dB)", fontsize=7.1)
    axE.set_xlabel(
        "Reported time on Durban 8230 (2025-11-16, 00:00–06:00; unverified UTC)", fontsize=7.2
    )
    axE.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=5.9,
        columnspacing=0.9,
        borderpad=0.26,
    )
    axE.set_title(
        "E. ST600 startup impulses under raw 3×5 and recovery with 1st-min exclusion",
        loc="left",
        fontsize=7.6,
    )

    _save_fig(fig, out_dir, "fig1_spectrogram_schedules")


def render_fig2_sa_schedule_and_transients(report: Mapping[str, object], out_dir: Path) -> None:
    """Render Figure 2: South African schedule MAE contrasts, ST600 penalty, and hourly startups."""
    sa = report["sa_heldout"]
    order = (
        ("richards_bay_7005_jan_apr_2024", "RB '24 (64 d)*", True),
        ("st_croix_8321_jun_2024_plus", "St Croix '24+ (13 d)*", True),
        ("st_croix_8321_jun_2024_plus_45pct", "St Croix ≥45% (49 d)*", True),
        ("durban_8230_2025", "Durban '25 (30 d)†", False),
        ("st_croix_8321_apr_may_2024", "St Croix Apr–May (41 d)†", False),
        ("richards_bay_7005_may_2024", "RB May '24 (16 d)†", False),
    )

    fig = plt.figure(figsize=(5.90, 3.32))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.30, 1.02, 1.06], wspace=0.52)

    axA = fig.add_subplot(gs[0, 0])
    y_pos = [0.0, 1.0, 2.0, 3.65, 4.65, 5.65]
    for i, (k, _, _is_prospective) in enumerate(order):
        yi = y_pos[i]
        cb = sa[k]["contrasts"]["clean_3x5_vs_1x15"]
        ct = sa[k]["contrasts"]["st600_drop_first_3x5_vs_1x15"]
        c2 = sa[k]["contrasts"]["clean_2x7p5_vs_1x15"]
        axA.errorbar(
            cb["diff"],
            yi - 0.17,
            xerr=[[cb["diff"] - cb["ci_low"]], [cb["ci_high"] - cb["diff"]]],
            fmt="o",
            color=C_BLUE,
            markersize=3.9,
            elinewidth=1.2,
            capsize=2.0,
            label="3×5 − 1×15 (no trans.)" if i == 0 else None,
        )
        axA.errorbar(
            ct["diff"],
            yi + 0.17,
            xerr=[[ct["diff"] - ct["ci_low"]], [ct["ci_high"] - ct["diff"]]],
            fmt="s",
            color=C_PURPLE,
            markersize=3.3,
            elinewidth=1.0,
            capsize=1.8,
            label="3×4 − 1×14 (1st-min excl.)" if i == 0 else None,
        )
        axA.scatter(
            [c2["diff"]],
            [yi],
            marker="D",
            color=C_ORANGE,
            s=14,
            zorder=5,
            label="2×7.5 − 1×15 (no trans.)" if i == 0 else None,
        )
        axA.text(
            cb["ci_low"] - 0.04,
            yi - 0.17,
            f"{cb['diff']:+.2f}",
            va="center",
            ha="right",
            fontsize=5.9,
            color=C_BLUE,
        )

    axA.axhline(2.82, color=C_GREY, ls=":", lw=0.8)
    axA.axvline(0.0, color="black", lw=0.9, ls="--")
    axA.axvline(-0.50, color=C_BLUE, lw=0.7, ls=":", alpha=0.65)
    axA.text(
        -0.50,
        -0.52,
        "Criterion 1 (−0.5)",
        fontsize=5.2,
        color=C_BLUE,
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.88},
    )
    axA.set_yticks(y_pos)
    axA.set_yticklabels([o[1] for o in order], fontsize=6.3)
    axA.invert_yaxis()
    axA.set_xlim(-2.38, 0.25)
    axA.set_ylim(6.25, -0.78)
    axA.set_xlabel("Paired daily MAE diff. (pp, 48 h CI)", fontsize=6.9)
    axA.set_title("A. Schedule MAE contrasts", loc="left", fontsize=7.8)
    axA.grid(axis="x", alpha=0.22, ls="--")
    axA.text(-2.30, 2.70, "*Prospective (24 h buffer)", fontsize=5.4, color=C_DARK, va="bottom")
    axA.text(-2.30, 2.96, "†Secondary holdouts", fontsize=5.4, color=C_GREY, va="top")
    axA.legend(
        loc="upper left",
        bbox_to_anchor=(-0.24, -0.22),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        fontsize=5.9,
        columnspacing=0.8,
        handletextpad=0.35,
    )

    axB = fig.add_subplot(gs[0, 1])
    rb = sa["richards_bay_7005_jan_apr_2024"]
    scheds = ("1x13", "1x15", "2x7p5", "3x5")
    s_drop = ("1x13", "1x15_drop_first", "2x7p5_drop_first", "3x5_drop_first")
    x = np.arange(len(scheds))
    w = 0.27
    mae_clean = [rb["causal_self_bg"][s]["mae_total_pp"] for s in scheds]
    mae_st600 = [rb["st600_transients"][s]["mae_total_pp"] for s in scheds]
    mae_drop_first = [rb["st600_transients"][s]["mae_total_pp"] for s in s_drop]
    axB.bar(
        x - w, mae_clean, width=w, color=C_BLUE, edgecolor="black", lw=0.45, label="No transients"
    )
    b2 = axB.bar(
        x, mae_st600, width=w, color=C_RED, edgecolor="black", lw=0.45, label="ST600 (raw)"
    )
    b3 = axB.bar(
        x[1:] + w,
        mae_drop_first[1:],
        width=w,
        color=C_GREEN,
        edgecolor="black",
        lw=0.45,
        label="ST600 (1st-min excl.)",
    )
    for bar, v in zip(b2, mae_st600, strict=True):
        axB.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.35,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
            color=C_RED,
            fontweight="bold",
        )
    for bar, v in zip(b3, mae_drop_first[1:], strict=True):
        axB.text(
            bar.get_x() + bar.get_width() * 0.62,
            v + 0.35,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.3,
            color=C_GREEN,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.05", "fc": "white", "ec": "none", "alpha": 0.85},
        )
    axB.set_xticks(x)
    axB.set_xticklabels(["1×13", "1×15", "2×7.5", "3×5"], fontsize=6.0)
    axB.set_ylim(0, 23.5)
    axB.set_ylabel("Daily occupancy MAE (pp)", fontsize=7.1)
    axB.set_xlabel("Schedule (Richards Bay '24)", fontsize=7.0)
    axB.set_title("B. ST600 startup penalty", loc="left", fontsize=7.2)
    axB.grid(axis="y", alpha=0.22, ls="--")
    axB.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.94,
        fontsize=5.7,
        borderpad=0.24,
        handlelength=1.1,
    )

    axC = fig.add_subplot(gs[0, 2])
    startups_per_hour = [1, 2, 3]
    for k, lbl, col, ls in (
        ("richards_bay_7005_jan_apr_2024", "RB '24*", C_BLUE, "-"),
        ("durban_8230_2025", "Durban '25†", C_ORANGE, "-"),
        ("st_croix_8321_jun_2024_plus_45pct", "St Croix ≥45%*", C_GREEN, "--"),
    ):
        ys = [
            sa[k]["st600_transients"][s]["mae_total_pp"]
            for s in ("1x15_drop_first", "2x7p5_drop_first", "3x5_drop_first")
        ]
        axC.plot(startups_per_hour, ys, marker="o", ms=4.3, lw=1.45, color=col, ls=ls, label=lbl)
        ys_r = [sa[k]["causal_self_bg"][s]["mae_total_pp"] for s in ("1x15", "2x7p5", "3x5")]
        axC.plot(
            startups_per_hour,
            ys_r,
            marker="o",
            ms=2.9,
            mfc="white",
            lw=0.75,
            color=col,
            ls=":",
            alpha=0.72,
        )

    axC.annotate(
        "2×7.5 matches 3×5\non Richards Bay\n(1/3 fewer startups)",
        xy=(
            2,
            sa["richards_bay_7005_jan_apr_2024"]["st600_transients"]["2x7p5_drop_first"][
                "mae_total_pp"
            ],
        ),
        xytext=(2.0, 0.72),
        fontsize=5.4,
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.7, "color": C_DARK},
        bbox={"boxstyle": "round,pad=0.14", "fc": "#FFFDF5", "ec": C_GREY, "lw": 0.5},
    )
    axC.set_xticks([1, 2, 3])
    axC.set_xticklabels(["1/h\n(1×15)", "2/h\n(2×7.5)", "3/h\n(3×5)"], fontsize=6.5)
    axC.set_xlim(0.75, 3.25)
    axC.set_ylim(0.50, 3.15)
    axC.set_ylabel("Daily occupancy MAE (pp)", fontsize=7.1)
    axC.set_xlabel("Startups/h (15 min/h)", fontsize=7.1)
    axC.set_title("C. Error vs hourly startups", loc="left", fontsize=7.2)
    axC.grid(True, alpha=0.22, ls="--")
    h_c, l_c = axC.get_legend_handles_labels()
    h_style = [
        Line2D([0], [0], color=C_DARK, lw=1.35, marker="o", ms=3.5, ls="-", label="1st-min excl."),
        Line2D(
            [0],
            [0],
            color=C_DARK,
            lw=0.75,
            marker="o",
            mfc="white",
            ms=2.8,
            ls=":",
            label="No transients",
        ),
    ]
    axC.legend(
        h_c + h_style,
        l_c + ["1st-min excl.", "No transients"],
        loc="upper right",
        frameon=True,
        framealpha=0.94,
        fontsize=5.2,
        borderpad=0.22,
        handlelength=1.4,
        labelspacing=0.25,
    )

    _save_fig(fig, out_dir, "fig2_sa_schedule_and_transients")


def render_fig3_us_prospective_decomposition(report: Mapping[str, object], out_dir: Path) -> None:
    """Render Figure 3: held-out US detection AUROC, sampling vs bias, and passage capture."""
    us = report["us_heldout"]
    ais = report["ais_verification"]
    ms = report["movingship_10_flac"]

    fig = plt.figure(figsize=(5.90, 3.08))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.14, 1.15, 1.15], wspace=0.45)

    axA = fig.add_subplot(gs[0, 0])
    models = (
        ("contrast_11min", "11-min\nY"),
        ("lr_1", "LR\n(1)"),
        ("lr_5", "LR\n(5)"),
        ("lr_120", "LR\n(120)"),
        ("gbt", "GBT"),
        ("extra_trees", "Extra-\nTrees"),
    )
    x = np.arange(len(models))
    for uk, lbl, col, mk, ls in (
        ("SB01_16", "SB01_16 (44% ship)", C_BLUE, "o", "-"),
        ("SB03_16", "SB03_16 (55% ship)", C_ORANGE, "s", "-"),
        ("GR01_06", "GR01_06 reef (1.8%)", C_RED, "^", "--"),
    ):
        vals = [us[uk]["evaluation"]["continuous"][m]["auroc_e0"] for m, _ in models]
        axA.plot(x, vals, marker=mk, ms=4.2, lw=1.4, color=col, ls=ls, label=lbl)
    axA.axhline(0.5, color="black", ls=":", lw=0.8)
    axA.text(5.15, 0.506, "chance", fontsize=5.2, color=C_GREY, ha="right", va="bottom")
    axA.annotate(
        "Unseen reef:\nLR (1 & 120) > trees",
        xy=(3, us["GR01_06"]["evaluation"]["continuous"]["lr_120"]["auroc_e0"]),
        xytext=(3.95, 0.555),
        fontsize=5.3,
        color=C_RED,
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.65, "color": C_RED},
        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": C_RED, "lw": 0.45, "alpha": 0.94},
    )
    axA.set_xticks(x)
    axA.set_xticklabels([m[1] for m in models], fontsize=5.5)
    axA.set_ylim(0.32, 0.87)
    axA.set_ylabel("Minute AUROC (full intervals)", fontsize=7.1)
    axA.set_xlabel("Detector / classifier", fontsize=7.1)
    axA.set_title("A. Held-out US detection", loc="left", fontsize=7.4)
    axA.grid(axis="y", alpha=0.22, ls="--")
    axA.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.94,
        fontsize=5.4,
        borderpad=0.22,
        handlelength=1.15,
    )

    axB = fig.add_subplot(gs[0, 1])
    groups = (
        ("SB03\n1×15", us["SB03_16"]["evaluation"]["schedules"]["1x15"]["gbt"]),
        ("SB03\n3×5", us["SB03_16"]["evaluation"]["schedules"]["3x5"]["gbt"]),
        ("SB01\n1×15", us["SB01_16"]["evaluation"]["schedules"]["1x15"]["gbt"]),
        ("SB01\n3×5", us["SB01_16"]["evaluation"]["schedules"]["3x5"]["gbt"]),
        ("GR01\n3×5", us["GR01_06"]["evaluation"]["schedules"]["3x5"]["gbt"]),
    )
    xb = np.arange(len(groups))
    wb = 0.25
    samp_v = [g[1]["mae_sampling_pp"] for g in groups]
    bias_rem_v = [g[1]["mae_bias_removed_pp"] for g in groups]
    bias_v = [abs(g[1]["bias_total_pp"]) for g in groups]
    axB.bar(
        xb - wb, samp_v, width=wb, color=C_BLUE, edgecolor="black", lw=0.45, label="Sampling |S−D|"
    )
    axB.bar(
        xb,
        bias_rem_v,
        width=wb,
        color=C_ORANGE,
        edgecolor="black",
        lw=0.45,
        label="Bias-removed |P−D|",
    )
    axB.bar(
        xb + wb,
        bias_v,
        width=wb,
        color=C_LIGHT,
        edgecolor=C_DARK,
        hatch="//",
        lw=0.45,
        label="Mean |Bias|",
    )
    axB.set_ylim(0, 27.5)
    axB.annotate(
        "+58.8 pp\n(off scale)",
        xy=(4.25, 25.5),
        xytext=(3.55, 19.3),
        ha="center",
        va="center",
        fontsize=5.7,
        color=C_RED,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "lw": 0.7, "color": C_RED},
        bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": C_RED, "lw": 0.5},
    )
    for idx_s, sv in enumerate(samp_v):
        axB.text(
            idx_s - wb,
            sv + 0.35,
            f"{sv:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.5,
            color=C_BLUE,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.04", "fc": "white", "ec": "none", "alpha": 0.8},
        )
    axB.set_xticks(xb)
    axB.set_xticklabels([g[0] for g in groups], fontsize=5.5)
    axB.set_ylabel("Daily error (pp)", fontsize=7.1)
    axB.set_xlabel("Deployment & schedule", fontsize=7.1)
    axB.set_title("B. Error decomposition", loc="left", fontsize=7.4)
    axB.grid(axis="y", alpha=0.22, ls="--")
    axB.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.94,
        fontsize=5.4,
        borderpad=0.22,
        handlelength=1.05,
    )

    axC = fig.add_subplot(gs[0, 2])
    sc_keys = ("1x13", "1x15", "2x7p5", "3x5", "3x5_drop_first")
    sc_lbls = ["1×13", "1×15", "2×7.5", "3×5", "3×5\n1st-min\nexcl."]
    xc = np.arange(len(sc_keys))
    series = (
        (
            "SB03 (15–45 min, n=466)",
            [
                us["SB03_16"]["evaluation"]["event_capture"]["gbt"]["schedules"][s]["strata"][
                    "med_15_45m"
                ]["detected_core_pct"]
                for s in sc_keys
            ],
            C_BLUE,
            "o",
            "-",
        ),
        (
            "SB01 (15–45 min, n=572)",
            [
                us["SB01_16"]["evaluation"]["event_capture"]["gbt"]["schedules"][s]["strata"][
                    "med_15_45m"
                ]["detected_core_pct"]
                for s in sc_keys
            ],
            C_SKY,
            "s",
            "-",
        ),
        (
            "GR01 (15–45 min, n=37)",
            [
                us["GR01_06"]["evaluation"]["event_capture"]["gbt"]["schedules"][s]["strata"][
                    "med_15_45m"
                ]["detected_core_pct"]
                for s in sc_keys
            ],
            C_RED,
            "^",
            "--",
        ),
        (
            "MovingShip (n=10)",
            [ms["aggregate_schedule_capture"][s]["mean_any_min_gbt_pct"] for s in sc_keys],
            C_GREEN,
            "D",
            "-",
        ),
    )
    for lbl, vals, col, mk, ls in series:
        axC.plot(xc, vals, marker=mk, ms=4.0, lw=1.35, color=col, ls=ls, label=lbl)
    ais_y = [
        ais["SB03_16"]["moving_le5km_schedule_capture"][s]["detected_pct"]
        for s in ("1x15", "2x7p5", "3x5", "3x5_drop_first")
    ]
    axC.plot(
        [1, 2, 3, 4],
        ais_y,
        marker="*",
        ms=5.8,
        lw=1.3,
        color=C_ORANGE,
        ls=":",
        label="SB03 AccessAIS ≤5 km (n=24)",
    )
    axC.set_xticks(xc)
    axC.set_xticklabels(sc_lbls, fontsize=6.0)
    axC.set_ylim(18, 102)
    axC.set_ylabel("Passage detection (%)", fontsize=7.1)
    axC.set_xlabel("Duty-cycle schedule (GBT)", fontsize=7.0)
    axC.set_title("C. Passage detection", loc="left", fontsize=7.4)
    axC.grid(True, alpha=0.22, ls="--")
    axC.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.94,
        fontsize=5.2,
        borderpad=0.20,
        handlelength=1.1,
        labelspacing=0.24,
    )

    _save_fig(fig, out_dir, "fig3_us_prospective_decomposition")


def render_fig4_sa_coastal_map_and_strips(
    report: Mapping[str, object], strips_path: Path, out_dir: Path
) -> None:
    """Render Figure 4: ten-station South African coastal occupancy map and recording timelines."""
    deps = report["sa_10station_map"]["station_deployments"]
    strips = pd.DataFrame(json.loads(strips_path.read_text(encoding="utf-8")))
    strips["dt"] = pd.to_datetime(strips["day"])

    by_site: dict[int, list[dict[str, object]]] = {}
    for row in deps:
        by_site.setdefault(int(row["site_id"]), []).append(row)

    fig = plt.figure(figsize=(5.90, 6.25))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.16, 1.08], hspace=0.33)

    axM = fig.add_subplot(gs[0, 0])
    lons, lats = zip(*SA_COASTLINE_LONLAT, strict=True)
    axM.fill(
        list(lons) + [34.8, 34.8, 15.4, 15.4],
        list(lats) + [-26.5, -26.0, -26.0, -28.63],
        color="#F3EFE6",
        zorder=0,
    )
    axM.plot(lons, lats, color="#444444", lw=1.0, zorder=1)
    axM.set_facecolor("#EAF3FA")

    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(vmin=5.0, vmax=35.0)
    site_summary = {
        sid: {
            "meas": sum(r["measured_ge6db_pct"] * r["n_scored_clean_min"] for r in rows)
            / max(1, sum(r["n_scored_clean_min"] for r in rows)),
            "y0": min(r["first_day"][:4] for r in rows),
            "y1": max(r["last_day"][:4] for r in rows),
            "rows": rows,
        }
        for sid, rows in by_site.items()
    }

    ann_pos = {
        1: (24.5, -27.75, "left"),
        2: (23.0, -29.85, "left"),
        4: (27.8, -32.85, "left"),
        5: (27.6, -34.45, "left"),
        6: (26.7, -35.92, "left"),
        3: (21.5, -35.92, "left"),
        7: (22.0, -32.10, "left"),
        9: (19.0, -34.95, "left"),
        10: (19.3, -33.55, "left"),
        13: (18.4, -30.85, "left"),
    }
    markers = {1: "o", 2: "o", 3: "^", 4: "o", 5: "o", 6: "^", 7: "s", 9: "D", 10: "o", 13: "o"}

    for sid, info in STATION_COORDS.items():
        ss = site_summary[sid]
        lon = float(info["lon"])
        lat = float(info["lat"])
        col = cmap(norm(ss["meas"]))
        if sid == 13:
            axM.plot(
                [lon, float(info["lon_alt"])],
                [lat, float(info["lat_alt"])],
                color="black",
                ls="--",
                lw=0.85,
                zorder=3,
            )
            axM.scatter(
                [lon, float(info["lon_alt"])],
                [lat, float(info["lat_alt"])],
                color=[col, col],
                edgecolors="black",
                s=50,
                marker="o",
                lw=0.9,
                zorder=5,
            )
        else:
            axM.scatter(
                [lon],
                [lat],
                color=[col],
                edgecolors="black",
                s=68 if sid in (1, 2, 5, 7) else 52,
                marker=markers[sid],
                lw=0.9,
                zorder=5,
            )

        tx, ty, ha = ann_pos[sid]
        if sid == 7:
            r15 = [r for r in ss["rows"] if "1x15" in r["regime"]][0]
            r35 = [r for r in ss["rows"] if "3x5" in r["regime"]][0]
            lbl = (
                f"07 St Francis (SM2M)\n"
                f"1×15 '15–16: {_fmt_1dp(r15['measured_ge6db_pct'])}%\n"
                f"3×5 '16–18: {_fmt_1dp(r35['measured_ge6db_pct'])}%"
            )
        elif sid == 13:
            lbl = f"13 Saldanha ('22–23): {_fmt_1dp(ss['meas'])}%\n(2 candidate positions)"
        elif sid in (3, 6):
            r0 = ss["rows"][0]
            lo, hi = r0["measured_48h_ci"]
            lbl = (
                f"{info['name']} (1×13)\n{_fmt_1dp(r0['measured_ge6db_pct'])}% [{lo:.0f}–{hi:.0f}%]"
            )
        elif sid == 2:
            r0 = ss["rows"][0]
            lbl = (
                f"02 Durban ('25): {_fmt_1dp(r0['measured_ge6db_pct'])}% "
                f"[{r0['measured_48h_ci'][0]:.0f}–{r0['measured_48h_ci'][1]:.0f}%]"
            )
        elif sid == 1:
            r7 = [r for r in ss["rows"] if "7005" in r["recorder"]][0]
            lbl = (
                f"01 Richards Bay ('17–24): {_fmt_1dp(ss['meas'])}%\n"
                f"(unit 7005: {_fmt_1dp(r7['measured_ge6db_pct'])}%)"
            )
        elif sid == 5:
            r8 = [r for r in ss["rows"] if "8321" in r["recorder"]][0]
            lbl = (
                f"05 St Croix ('22–25): {_fmt_1dp(ss['meas'])}%\n"
                f"(unit 8321: {_fmt_1dp(r8['measured_ge6db_pct'])}%)"
            )
        elif sid == 4:
            r6 = [r for r in ss["rows"] if "6509" in r["recorder"]][0]
            lbl = (
                f"04 Bird Isl. ('22): {_fmt_1dp(r6['measured_ge6db_pct'])}%\n"
                f"[{r6['measured_48h_ci'][0]:.0f}–{r6['measured_48h_ci'][1]:.0f}%]"
            )
        else:
            yr = ss["y0"][2:] if ss["y0"] == ss["y1"] else f"{ss['y0'][2:]}–{ss['y1'][2:]}"
            lbl = f"{info['name']} ('{yr}): {_fmt_1dp(ss['meas'])}%"

        axM.annotate(
            lbl,
            xy=(lon, lat),
            xytext=(tx, ty),
            fontsize=6.1,
            ha=ha,
            va="center",
            arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#444444"},
            bbox={
                "boxstyle": "round,pad=0.16",
                "fc": "white",
                "ec": "#777777",
                "lw": 0.45,
                "alpha": 0.95,
            },
            zorder=7,
        )

    axM.plot([16.1, 19.35], [-36.22, -36.22], color="black", lw=1.6, zorder=6)
    axM.text(17.72, -35.98, "~300 km (34°S)", fontsize=6.3, ha="center")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axM, orientation="vertical", fraction=0.028, pad=0.02)
    cbar.set_label("63/125 Hz ≥6 dB occupancy\n(%, 1st-min excl.)", fontsize=6.7)
    cbar.ax.tick_params(labelsize=6.5)

    leg_el = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            mfc=C_BLUE,
            mec="k",
            ms=5.0,
            label="Continuous / near-cont. / partial",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            mfc=C_BLUE,
            mec="k",
            ms=5.0,
            label="Switched 1×15→3×5 (Site 07)",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            mfc=C_BLUE,
            mec="k",
            ms=5.0,
            label="Duty-cycled 1×13 ST600 (Sites 03, 06)",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="w",
            mfc=C_BLUE,
            mec="k",
            ms=4.6,
            label="5/10 min duty cycle (Site 09)",
        ),
    ]
    axM.legend(
        handles=leg_el,
        loc="upper left",
        frameon=True,
        framealpha=0.95,
        fontsize=5.6,
        borderpad=0.24,
        handletextpad=0.35,
    )
    axM.set_xlim(15.6, 35.0)
    axM.set_ylim(-36.65, -26.75)
    axM.set_xlabel(
        "Longitude (°E; reported station coordinates, no spatial interpolation)", fontsize=7.2
    )
    axM.set_ylabel("Latitude (°S)", fontsize=7.2)
    axM.set_title(
        "A. Ten-station South African low-frequency occupancy (disjoint years 2015–2025)",
        loc="left",
        fontsize=8.0,
    )

    axS = fig.add_subplot(gs[1, 0])
    row_specs = (
        (1, "201383949", "01 RB 201383949"),
        (1, "5708", "01 RB 5708"),
        (1, "7005", "01 RB 7005"),
        (2, "8230", "02 Durban 8230"),
        (3, "8210", "03 C. Recife (1×13)"),
        (4, "BirdIsland.2022_65", "04 Bird Isl 6509"),
        (5, "BirdIsland.2022_65", "05 St Croix 6509 (BI)"),
        (5, "StCroix.2022_6509", "05 St Croix 6509 (SC)"),
        (5, "8321", "05 St Croix 8321"),
        (6, "8230", "06 Riy Banks (1×13)"),
        (7, "1x15", "07 St Francis (1×15)"),
        (7, "3x5", "07 St Francis (3×5)"),
        (9, "201650217", "09 Fish Hoek (5/10 min)"),
        (10, "201650217", "10 Sea Point"),
        (13, "5344", "13 Saldanha 5344"),
        (13, "5350", "13 Saldanha 5350"),
    )
    t0_ord = pd.Timestamp("2015-01-01").toordinal()
    t1_ord = pd.Timestamp("2026-01-20").toordinal()

    for idx_r, (sid, tok, _) in enumerate(row_specs):
        if sid == 7:
            sub = strips[(strips["site_id"] == 7) & (strips["regime"].str.contains(tok))]
            dmatch = [r for r in deps if r["site_id"] == 7 and tok in r["regime"]]
        else:
            sub = strips[
                (strips["site_id"] == sid) & (strips["recorder"].str.contains(tok, regex=False))
            ]
            dmatch = [r for r in deps if r["site_id"] == sid and tok in r["recorder"]]
        axS.axhline(idx_r, color="#F2F2F2", lw=4.8, zorder=0)
        if len(sub) > 0:
            x_ord = sub["dt"].map(pd.Timestamp.toordinal).to_numpy()
            axS.scatter(
                x_ord,
                np.full(len(x_ord), idx_r),
                c=np.clip(sub["meas_pct"].to_numpy(dtype=float), 0, 50),
                cmap=cmap,
                norm=norm,
                marker="|",
                s=40,
                lw=1.1,
                zorder=3,
            )
        if len(dmatch) == 1:
            r0 = dmatch[0]
            rp, rh = r0["daily_r_lr5_vs_meas"], r0["daily_r_gbt_vs_meas"]
            r_txt = (
                f"{_fmt_round(float(rp), 2)} / {_fmt_round(float(rh), 2)}"
                if (rp is not None and rh is not None)
                else "n/a"
            )
            occ_str = _fmt_1dp(float(r0["measured_ge6db_pct"])).rjust(4)
            cov_str = _fmt_round(float(r0["calendar_coverage_pct"]), 0).rjust(2)
            axS.text(
                t1_ord + 65,
                idx_r,
                f"{occ_str}% | {cov_str}% | {r_txt}",
                va="center",
                ha="left",
                fontsize=6.0,
                color=C_DARK,
            )

    axS.annotate(
        "Fig 1C",
        xy=(pd.Timestamp("2024-04-09").toordinal(), 2),
        xytext=(pd.Timestamp("2020-02-01").toordinal(), 2.0),
        fontsize=6.2,
        color=C_RED,
        fontweight="bold",
        va="center",
        bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.85},
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_RED},
    )
    axS.annotate(
        "Fig 1E",
        xy=(pd.Timestamp("2025-11-16").toordinal(), 3),
        xytext=(pd.Timestamp("2021-01-01").toordinal(), 3.0),
        fontsize=6.2,
        color=C_RED,
        fontweight="bold",
        va="center",
        bbox={"boxstyle": "round,pad=0.08", "fc": "white", "ec": "none", "alpha": 0.85},
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": C_RED},
    )
    axS.set_yticks(np.arange(len(row_specs)))
    axS.set_yticklabels([r[2] for r in row_specs], fontsize=6.4)
    axS.invert_yaxis()
    axS.set_xticks([pd.Timestamp(f"{yr}-01-01").toordinal() for yr in range(2015, 2027)])
    axS.set_xticklabels(
        [
            f"'{str(yr)[2:]}" if yr not in (2015, 2020, 2025) else str(yr)
            for yr in range(2015, 2027)
        ],
        fontsize=6.6,
    )
    axS.set_xlim(t0_ord, t1_ord + 1950)
    axS.text(
        t1_ord + 65,
        -0.78,
        "Occ. | Cov. | Daily r (LR5/GBT)",
        fontsize=5.6,
        fontweight="bold",
        color=C_DARK,
        va="bottom",
    )
    axS.set_xlabel("Reported calendar year (blank = unrecorded outage)", fontsize=7.2)
    axS.set_title(
        "B. Daily recording timelines & daily correlation r against low-frequency occupancy",
        loc="left",
        fontsize=8.0,
        pad=11,
    )
    axS.grid(axis="x", alpha=0.22, ls="--")

    _save_fig(fig, out_dir, "fig4_sa_coastal_map_and_strips")


def render_figA1_signals_and_sensitivity(
    sensitivity_summary: Mapping[str, object], out_dir: Path
) -> None:
    """Render Appendix Figure A1: simulated acoustic signals and SA threshold/window sensitivity."""
    signals = sensitivity_summary["simulated_signals"]["signals"]
    sa_dev = sensitivity_summary["sa_dev_sensitivity"]

    fig, axes = plt.subplots(
        1, 2, figsize=(5.90, 2.75), gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.38}
    )

    axA = axes[0]
    p_keys = (
        "ambient_stationary",
        "ship_plateau_60m",
        "wind_smooth_180m",
        "flat_broadband_60m",
        "impulse_1m_30db",
    )
    p_lbls = [
        "Quiet\nambient",
        "60 min\nship",
        "180 min\nwind",
        "60 min\n+8 dB\nflat",
        "1 min\n+30 dB\nspike",
    ]
    m_keys = (
        ("lr_1", "LR (1)", C_SKY),
        ("lr_5", "LR (5)", C_ORANGE),
        ("lr_120", "LR (120)", C_GREEN),
        ("gbt", "GBT", C_BLUE),
    )
    x = np.arange(len(p_keys))
    w = 0.19
    for j, (mk, ml, col) in enumerate(m_keys):
        vals = [
            signals[pk][mk].get("interior_mean_prob", signals[pk][mk].get("at_impulse"))
            for pk in p_keys
        ]
        axA.bar(x + (j - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.4, label=ml)
    axA.axhline(0.5, color="black", ls="--", lw=0.7)
    axA.text(
        0.0,
        0.585,
        "0.5 threshold",
        fontsize=5.2,
        color=C_DARK,
        ha="center",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.05", "fc": "white", "ec": "none", "alpha": 0.9},
    )
    axA.set_xticks(x)
    axA.set_xticklabels(p_lbls, fontsize=5.9)
    axA.set_ylim(0, 1.24)
    axA.set_ylabel("Mean predicted ship probability", fontsize=7.0)
    axA.set_title("A. Simulated acoustic & wind signals", loc="left", fontsize=7.8)
    axA.grid(axis="y", alpha=0.22, ls="--")
    axA.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=6.0,
        borderpad=0.25,
        columnspacing=0.8,
    )

    axB = axes[1]
    specs = ("lb24h_tau3db", "lb24h_tau6db", "lb24h_tau9db", "lb6h_tau6db", "lb72h_tau6db")
    slbls = ["24 h\n3 dB", "24 h\n6 dB", "24 h\n9 dB", "6 h\n6 dB", "72 h\n6 dB"]
    xb = np.arange(len(specs))
    for camp, clbl, ls in (
        ("richards_bay_2019", "RB '19", "-"),
        ("saldanha_5350_2023", "Saldanha '23", "--"),
    ):
        axB.plot(
            xb,
            [sa_dev[camp][s]["mae_pp"]["1x15"] for s in specs],
            marker="o",
            ms=3.8,
            lw=1.3,
            color=C_ORANGE,
            ls=ls,
            label=f"1×15 {clbl}",
        )
        axB.plot(
            xb,
            [sa_dev[camp][s]["mae_pp"]["2x7p5"] for s in specs],
            marker="D",
            ms=3.4,
            lw=1.15,
            color=C_GREEN,
            ls=ls,
            label=f"2×7.5 {clbl}",
        )
        axB.plot(
            xb,
            [sa_dev[camp][s]["mae_pp"]["3x5"] for s in specs],
            marker="s",
            ms=3.8,
            lw=1.3,
            color=C_BLUE,
            ls=ls,
            label=f"3×5 {clbl}",
        )
    axB.axvline(2.5, color=C_GREY, ls=":", lw=0.7, alpha=0.7)
    axB.set_xticks(xb)
    axB.set_xticklabels(slbls, fontsize=6.4)
    axB.set_ylim(0.7, 4.05)
    axB.set_ylabel("Pure sampling MAE |S−D| (pp)", fontsize=7.0)
    axB.set_xlabel("Trailing window / occupancy threshold", fontsize=7.0)
    axB.set_title("B. Window & threshold sensitivity", loc="left", fontsize=7.8)
    axB.grid(True, alpha=0.22, ls="--")
    axB.legend(
        loc="upper right",
        ncol=2,
        frameon=True,
        framealpha=0.94,
        fontsize=5.5,
        borderpad=0.22,
        columnspacing=0.6,
        handlelength=2.8,
    )

    _save_fig(fig, out_dir, "figA1_signals_and_sensitivity")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render all five publication figures (PDF and PNG).")
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--sensitivity-summary", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    report = json.loads((args.results_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    sensitivity_summary = json.loads(args.sensitivity_summary.read_text(encoding="utf-8"))

    print("Rendering publication figures...", flush=True)
    render_fig1_spectrogram_schedules(args.results_dir, args.out_dir)
    render_fig2_sa_schedule_and_transients(report, args.out_dir)
    render_fig3_us_prospective_decomposition(report, args.out_dir)
    render_fig4_sa_coastal_map_and_strips(
        report, args.results_dir / "sa_10station_daily_strips.json", args.out_dir
    )
    render_figA1_signals_and_sensitivity(sensitivity_summary, args.out_dir)
    print(f"Rendered all 5 figures into {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
