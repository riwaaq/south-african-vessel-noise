"""South African hydrophone archive screening, ST600 startup transients, and episode durations."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .bands import SUPPORTED_22_BAND_COLUMNS

SITE_PARQUET_FILES: dict[int, str] = {
    1: "acoustics/01_Richards_Bay.parquet",
    2: "acoustics/02_Durban.parquet",
    3: "acoustics/03_Cape_Recife.parquet",
    4: "acoustics/04_Bird_Island.parquet",
    5: "acoustics/05_St_Croix_Island.parquet",
    6: "acoustics/06_Riy_Banks.parquet",
    7: "acoustics/07_St_Francis.parquet",
    9: "acoustics/09_Fish_Hoek.parquet",
    10: "acoustics/10_Sea_Point.parquet",
    13: "acoustics/13_Saldhana_Bay.parquet",
}


def screen_sa_site_minutes(raw_df: pd.DataFrame, site_id: int) -> pd.DataFrame:
    """Screen one South African site Parquet table at 1-minute resolution with quality flags.

    Returns a sorted copy with ``minute_ok``, ``has_gap_gt70s``, and ``rollover_flag`` columns.
    """
    df = raw_df.copy()
    t_parsed = pd.to_datetime(df["t"])
    if t_parsed.dt.tz is not None:
        t_parsed = t_parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    df["t"] = t_parsed
    df = df.sort_values(["recorder", "t", "src_file"], kind="mergesort").reset_index(drop=True)

    t_round = df["t"].dt.round("min")
    df["t_round"] = t_round
    round_err = (df["t"] - t_round).abs().dt.total_seconds()
    dup = df.duplicated(subset=["recorder", "t_round"], keep=False)

    bands_22 = df[list(SUPPORTED_22_BAND_COLUMNS)].to_numpy(dtype=np.float64)
    finite_22 = np.all(np.isfinite(bands_22), axis=1)
    spread_22 = np.ptp(bands_22, axis=1)
    not_placeholder = ~np.all(np.abs(bands_22 - (-156.5)) < 1e-3, axis=1)

    df["site_id"] = int(site_id)
    df["date_str"] = t_round.dt.strftime("%Y-%m-%d")
    df["hour_start"] = t_round.dt.floor("h")
    df["minute_of_hour"] = t_round.dt.minute.astype(np.int16)
    df["sec_offset"] = (df["t"] - df["t"].dt.floor("min")).dt.total_seconds().astype(np.float32)

    df["minute_ok"] = (
        (~dup)
        & (round_err <= 5.0)
        & (df["dur"] >= 55.0)
        & (df["dur"] <= 65.0)
        & finite_22
        & (spread_22 >= 1.0)
        & not_placeholder
    )

    same_rec = df["recorder"] == df["recorder"].shift(1)
    gap_sec = np.where(same_rec, (df["t"] - df["t"].shift(1)).dt.total_seconds(), np.nan)
    prev_dur = np.where(same_rec, df["dur"].shift(1), np.nan)
    df["preceding_gap_sec"] = gap_sec.astype(np.float64)
    df["has_gap_gt70s"] = (~same_rec) | (df["preceding_gap_sec"] > 70.0)
    df["rollover_flag"] = (same_rec & (prev_dur < 55.0) & (df["preceding_gap_sec"] <= 125.0)) | (
        (df["sec_offset"] > 0.5) & (df["dur"] < 60.0)
    )
    return df


def extract_startup_transients(zip_path: Path) -> np.ndarray:
    """Extract 22-band burst-start excess vectors (dB) from ST600 recorders at Sites 03 and 06."""
    diffs_all = []
    with zipfile.ZipFile(zip_path) as z:
        for site_id in (3, 6):
            raw_df = pq.read_table(io.BytesIO(z.read(SITE_PARQUET_FILES[site_id]))).to_pandas()
            cdf = screen_sa_site_minutes(raw_df, site_id)
            ok = cdf[cdf["minute_ok"]].copy()
            for _, hgrp in ok.groupby(["recorder", "hour_start"]):
                if len(hgrp) < 10:
                    continue
                hgrp = hgrp.sort_values("minute_of_hour")
                if int(hgrp["minute_of_hour"].iloc[0]) != 0:
                    continue
                vals = hgrp[list(SUPPORTED_22_BAND_COLUMNS)].to_numpy(dtype=np.float64)
                diffs_all.append(vals[0] - np.median(vals[1:], axis=0))
    return np.vstack(diffs_all).astype(np.float32)


def summarize_episode_durations(
    binary_flag: np.ndarray, time_min: np.ndarray
) -> dict[str, float | int]:
    """Summarize contiguous duration statistics (minutes) of elevated low-frequency episodes."""
    f = np.asarray(binary_flag, dtype=bool)
    t = np.asarray(time_min, dtype=np.int64)
    if len(f) == 0:
        return {"n_episodes": 0}

    durs = []
    i = 0
    n = len(f)
    while i < n:
        if not f[i]:
            i += 1
            continue
        j = i + 1
        while j < n and f[j] and (t[j] - t[j - 1] == 1):
            j += 1
        durs.append(j - i)
        i = j

    if not durs:
        return {"n_episodes": 0}

    arr = np.array(durs, dtype=np.float64)
    total_min = float(np.sum(arr))
    return {
        "n_episodes": int(len(arr)),
        "total_flagged_min": int(total_min),
        "p10_min": float(np.quantile(arr, 0.10)),
        "median_min": float(np.median(arr)),
        "mean_min": float(np.mean(arr)),
        "p90_min": float(np.quantile(arr, 0.90)),
        "share_minutes_in_gt11min": round(float(np.sum(arr[arr > 11]) / total_min), 4),
        "share_minutes_in_ge15min": round(float(np.sum(arr[arr >= 15]) / total_min), 4),
        "share_minutes_in_le5min": round(float(np.sum(arr[arr <= 5]) / total_min), 4),
    }
