"""Public NOAA AccessAIS daily archive streaming and geometric encounter extraction."""

from __future__ import annotations

import math
import tempfile
import urllib.request
import zipfile
from collections.abc import Mapping

import numpy as np
import pandas as pd


def haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Return great-circle distance (km) from ``(lat1, lon1)`` to arrays ``(lat2, lon2)``."""
    earth_radius_km = 6371.0088
    p1 = math.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def extract_ais_near_stations_for_date(
    date_iso: str,
    stations: Mapping[str, tuple[float, float]],
    *,
    box_deg: float = 0.35,
    max_radius_km: float = 20.0,
) -> dict[str, pd.DataFrame]:
    """Stream one daily NOAA AccessAIS archive and filter pings within ``max_radius_km``."""
    year, month, day = date_iso.split("-")
    url = f"https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{year}/AIS_{year}_{month}_{day}.zip"

    st_boxes = {
        k: (lat - box_deg, lat + box_deg, lon - box_deg, lon + box_deg, lat, lon)
        for k, (lat, lon) in stations.items()
    }
    union_lat0 = min(b[0] for b in st_boxes.values())
    union_lat1 = max(b[1] for b in st_boxes.values())
    union_lon0 = min(b[2] for b in st_boxes.values())
    union_lon1 = max(b[3] for b in st_boxes.values())
    station_dfs: dict[str, list[pd.DataFrame]] = {k: [] for k in stations}

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=True) as tmp:
        with urllib.request.urlopen(url, timeout=180) as resp:
            while chunk := resp.read(1 << 20):
                tmp.write(chunk)
        tmp.flush()

        with zipfile.ZipFile(tmp.name, "r") as zf:
            csv_members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_members:
                raise RuntimeError(f"No CSV inside {url}")
            use_cols = {"MMSI", "BaseDateTime", "LAT", "LON", "SOG", "VesselType", "Length"}
            with zf.open(csv_members[0], "r") as raw_f:
                for chunk_df in pd.read_csv(
                    raw_f,
                    usecols=lambda c: c in use_cols,
                    chunksize=500_000,
                    low_memory=False,
                ):
                    lat_v = pd.to_numeric(chunk_df["LAT"], errors="coerce").to_numpy(
                        dtype=np.float64
                    )
                    lon_v = pd.to_numeric(chunk_df["LON"], errors="coerce").to_numpy(
                        dtype=np.float64
                    )
                    in_union = (
                        (lat_v >= union_lat0)
                        & (lat_v <= union_lat1)
                        & (lon_v >= union_lon0)
                        & (lon_v <= union_lon1)
                    )
                    if not np.any(in_union):
                        continue
                    sub_u = chunk_df.loc[in_union].copy()
                    lat_u = lat_v[in_union]
                    lon_u = lon_v[in_union]
                    for k, (la0, la1, lo0, lo1, slat, slon) in st_boxes.items():
                        m_box = (lat_u >= la0) & (lat_u <= la1) & (lon_u >= lo0) & (lon_u <= lo1)
                        if not np.any(m_box):
                            continue
                        dists = haversine_km(slat, slon, lat_u[m_box], lon_u[m_box])
                        m_rad = dists <= max_radius_km
                        if not np.any(m_rad):
                            continue
                        sub_k = sub_u.loc[m_box].loc[m_rad].copy()
                        vtype = (
                            sub_k["VesselType"].astype(str).to_numpy()
                            if "VesselType" in sub_k
                            else ""
                        )
                        station_dfs[k].append(
                            pd.DataFrame(
                                {
                                    "mmsi": sub_k["MMSI"].astype(str).to_numpy(),
                                    "t_utc": sub_k["BaseDateTime"].astype(str).to_numpy(),
                                    "lat": lat_u[m_box][m_rad],
                                    "lon": lon_u[m_box][m_rad],
                                    "dist_km": dists[m_rad],
                                    "sog_kn": pd.to_numeric(
                                        sub_k.get("SOG"), errors="coerce"
                                    ).to_numpy(dtype=np.float64),
                                    "vessel_type": vtype,
                                    "length_m": pd.to_numeric(
                                        sub_k.get("Length"), errors="coerce"
                                    ).to_numpy(dtype=np.float64),
                                }
                            )
                        )

    cols = ["mmsi", "t_utc", "lat", "lon", "dist_km", "sog_kn", "vessel_type", "length_m"]
    out: dict[str, pd.DataFrame] = {}
    for k, dfs in station_dfs.items():
        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            df["t_utc"] = pd.to_datetime(df["t_utc"], utc=True, errors="coerce").dt.tz_localize(
                None
            )
            out[k] = (
                df.dropna(subset=["t_utc"]).sort_values(["mmsi", "t_utc"]).reset_index(drop=True)
            )
        else:
            out[k] = pd.DataFrame(columns=cols)
    return out


def summarize_ais_encounters_and_minutes(
    pings_df: pd.DataFrame,
    minute_grid_utc: pd.Series,
    *,
    radius_km: float = 10.0,
    gap_split_min: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group AIS pings into geometric CPA encounters and align proximity to 1-minute bins."""
    grid = pd.to_datetime(minute_grid_utc)
    epoch = pd.Timestamp("1970-01-01")
    grid_mins = ((grid - epoch) // pd.Timedelta(minutes=1)).to_numpy(dtype=np.int64)
    min_to_pos = {int(m): i for i, m in enumerate(grid_mins)}
    n = len(grid_mins)

    min_dist = np.full(n, np.inf, dtype=np.float32)
    min_dist_moving = np.full(n, np.inf, dtype=np.float32)
    n_vessels_5km = np.zeros(n, dtype=np.int16)
    n_vessels_10km = np.zeros(n, dtype=np.int16)
    encounters: list[dict[str, object]] = []

    if len(pings_df) > 0:
        sub = pings_df[pings_df["dist_km"] <= radius_km].copy()
        for mmsi, grp in sub.groupby("mmsi", sort=True):
            grp = grp.sort_values("t_utc").reset_index(drop=True)
            dt_min = grp["t_utc"].diff().dt.total_seconds().fillna(0.0) / 60.0
            for _, seg in grp.groupby((dt_min > gap_split_min).cumsum(), sort=True):
                cpa_row = seg.loc[int(seg["dist_km"].idxmin())]
                med_sog = (
                    float(seg["sog_kn"].median()) if seg["sog_kn"].notna().any() else float("nan")
                )
                is_moving = bool(np.isfinite(med_sog) and med_sog >= 2.0)
                t_start = seg["t_utc"].min()
                t_end = seg["t_utc"].max()
                length_val = (
                    float(cpa_row["length_m"]) if pd.notna(cpa_row["length_m"]) else float("nan")
                )
                encounters.append(
                    {
                        "mmsi": str(mmsi),
                        "t_start_utc": t_start,
                        "t_end_utc": t_end,
                        "cpa_utc": cpa_row["t_utc"],
                        "cpa_dist_km": float(cpa_row["dist_km"]),
                        "n_pings": int(len(seg)),
                        "span_min": float((t_end - t_start).total_seconds() / 60.0),
                        "median_sog_kn": med_sog,
                        "is_moving": is_moving,
                        "vessel_type": str(cpa_row["vessel_type"]),
                        "length_m": length_val,
                    }
                )

                p_mins = ((seg["t_utc"] - epoch) // pd.Timedelta(minutes=1)).to_numpy(
                    dtype=np.int64
                )
                p_dists = seg["dist_km"].to_numpy(dtype=np.float64)
                seen_5: set[int] = set()
                seen_10: set[int] = set()

                def _record_minute(
                    m_int: int,
                    dist: float,
                    *,
                    moving: bool = is_moving,
                    s5: set[int] = seen_5,
                    s10: set[int] = seen_10,
                ) -> None:
                    pos = min_to_pos.get(m_int)
                    if pos is None:
                        return
                    if dist < min_dist[pos]:
                        min_dist[pos] = dist
                    if moving and dist < min_dist_moving[pos]:
                        min_dist_moving[pos] = dist
                    if dist <= 5.0 and pos not in s5:
                        n_vessels_5km[pos] += 1
                        s5.add(pos)
                    if dist <= 10.0 and pos not in s10:
                        n_vessels_10km[pos] += 1
                        s10.add(pos)

                for j in range(len(p_mins)):
                    m0, d0 = int(p_mins[j]), float(p_dists[j])
                    _record_minute(m0, d0)
                    if j + 1 < len(p_mins):
                        m1, d1 = int(p_mins[j + 1]), float(p_dists[j + 1])
                        gap = m1 - m0
                        if 1 < gap <= 5:
                            for mm in range(m0 + 1, m1):
                                alpha = (mm - m0) / float(gap)
                                _record_minute(mm, (1.0 - alpha) * d0 + alpha * d1)

    enc_df = pd.DataFrame(encounters)
    if len(enc_df) > 0:
        enc_df = enc_df.sort_values("cpa_utc").reset_index(drop=True)
        s_arr = enc_df["t_start_utc"].to_numpy()
        e_arr = enc_df["t_end_utc"].to_numpy()
        overlaps = np.array(
            [
                any(
                    i != j and s_arr[j] <= e_arr[i] and e_arr[j] >= s_arr[i]
                    for j in range(len(enc_df))
                )
                for i in range(len(enc_df))
            ],
            dtype=bool,
        )
        enc_df["has_simultaneous_vessel"] = overlaps

    min_df = pd.DataFrame(
        {
            "t_utc": grid,
            "ais_min_dist_km": np.where(np.isfinite(min_dist), min_dist, np.nan),
            "ais_min_dist_moving_km": np.where(
                np.isfinite(min_dist_moving), min_dist_moving, np.nan
            ),
            "ais_n_vessels_5km": n_vessels_5km,
            "ais_n_vessels_10km": n_vessels_10km,
        }
    )
    return enc_df, min_df
