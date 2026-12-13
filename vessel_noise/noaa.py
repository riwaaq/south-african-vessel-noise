"""Public HTTPS ingestion of NOAA SanctSound hybrid millidecade spectra and ship intervals."""

from __future__ import annotations

import concurrent.futures
import csv
import io
import json
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .bands import (
    BAND_CENTERS_HZ,
    THIRD_OCTAVE_25_COLUMNS,
    integrate_psd_to_third_octave,
    linear_energy_mean_db,
)

BUCKET = "noaa-passive-bioacoustic"
GCS_HOST = "https://storage.googleapis.com/"
_HDF5_LOCK = threading.Lock()


def gcs_list_objects(prefix: str) -> list[dict[str, str]]:
    """List all objects under a public GCS bucket prefix."""
    items: list[dict[str, str]] = []
    page_token: str | None = None
    while True:
        params: dict[str, str | int] = {
            "prefix": prefix,
            "fields": "items(name,size),nextPageToken",
            "maxResults": 1000,
        }
        if page_token:
            params["pageToken"] = page_token
        url = f"{GCS_HOST}storage/v1/b/{BUCKET}/o?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        items.extend(doc.get("items", []))
        page_token = doc.get("nextPageToken")
        if not page_token:
            break
    return items


def fetch_url_bytes(url: str, *, timeout_seconds: int = 60) -> bytes:
    """Download raw bytes from an HTTP(S) URL."""
    with urllib.request.urlopen(url, timeout=timeout_seconds) as resp:
        return resp.read()


def fetch_deployment_coords_from_xml(site: str, dep: str) -> dict[str, object]:
    """Fetch receiver coordinates, DOI, and citation string from NCEI ISO 19115 XML metadata."""
    s_lo, s_up = site.lower(), site.upper()
    xml_path = (
        f"sanctsound/products/detections/{s_lo}/sanctsound_{s_lo}_{dep}_ships/"
        f"metadata/NOAA-Navy-SanctSound_{s_up}_{dep}_ships.xml"
    )
    url = f"{GCS_HOST}{BUCKET}/{xml_path}"
    raw = fetch_url_bytes(url, timeout_seconds=30)
    root = ET.fromstring(raw)
    info: dict[str, object] = {"xml_url": url}
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag in ("westBoundLongitude", "southBoundLatitude"):
            txt = " ".join("".join(elem.itertext()).split())
            if txt:
                info[tag] = float(txt)
        elif tag == "Anchor" and "doi.org" in str(
            elem.attrib.get("{http://www.w3.org/1999/xlink}href", "")
        ):
            info["doi"] = elem.attrib["{http://www.w3.org/1999/xlink}href"]
        elif tag == "otherConstraints":
            txt = " ".join("".join(elem.itertext()).split())
            if txt.startswith("Cite as:"):
                info["citation"] = txt
    return info


def _parse_cf_time(time_vals: np.ndarray, time_units: str) -> pd.DatetimeIndex:
    units_clean = time_units.strip()
    if " since " in units_clean.lower():
        lo = units_clean.lower()
        idx_s = lo.index(" since ")
        unit_tok = lo[:idx_s].strip()
        ref_ts = pd.Timestamp(units_clean[idx_s + 7 :].strip())
        if ref_ts.tzinfo is not None:
            ref_ts = ref_ts.tz_convert("UTC").tz_localize(None)
        unit_map = {"sec": "s", "min": "m", "hour": "h", "day": "D"}
        pd_unit = next((v for k, v in unit_map.items() if unit_tok.startswith(k)), None)
        if pd_unit is None:
            raise ValueError(f"Unsupported CF time unit: {units_clean}")
        ts_utc = ref_ts + pd.to_timedelta(time_vals, unit=pd_unit)
    elif float(np.nanmedian(time_vals)) > 1e9:
        ts_utc = pd.to_datetime(time_vals, unit="s", utc=True).tz_localize(None)
    else:
        raise ValueError(f"Unexpected NetCDF time units: {time_units}")
    return pd.DatetimeIndex(ts_utc).round("s")


def _read_single_hmd_nc(obj_name: str) -> tuple[pd.DataFrame, dict[str, object]]:
    import netCDF4

    raw = fetch_url_bytes(f"{GCS_HOST}{BUCKET}/{obj_name}", timeout_seconds=120)
    header_info: dict[str, object] = {"obj_name": obj_name, "bytes": len(raw)}

    with tempfile.NamedTemporaryFile(suffix=".nc", delete=True) as tmp:
        tmp.write(raw)
        tmp.flush()
        with _HDF5_LOCK, netCDF4.Dataset(tmp.name, "r") as ds:
            time_var = ds.variables["time"]
            freq_vals = np.asarray(ds.variables["frequency"][:], dtype=np.float64)
            time_vals = np.asarray(time_var[:], dtype=np.float64)
            if "effort" in ds.variables:
                effort_vals = np.asarray(ds.variables["effort"][:], dtype=np.float64)
            else:
                effort_vals = np.full(len(time_vals), np.nan, dtype=np.float64)

            psd_var = ds.variables["psd"]
            time_units = str(time_var.getncattr("units")) if "units" in time_var.ncattrs() else ""
            psd_units = str(psd_var.getncattr("units")) if "units" in psd_var.ncattrs() else ""
            psd_raw = np.ma.filled(psd_var[:], np.nan).astype(np.float64)
            if psd_raw.shape == (len(freq_vals), len(time_vals)):
                psd_raw = psd_raw.T

            header_info.update(
                {
                    "variables": list(ds.variables.keys()),
                    "global_attrs_keys": list(ds.ncattrs())[:20],
                    "time_units": time_units,
                    "n_freq": int(len(freq_vals)),
                    "freq_min_hz": float(np.nanmin(freq_vals)),
                    "freq_max_hz": float(np.nanmax(freq_vals)),
                    "psd_shape": list(psd_var.shape),
                    "psd_units": psd_units,
                }
            )

    ts_utc = _parse_cf_time(time_vals, str(header_info["time_units"]))
    tol_25 = integrate_psd_to_third_octave(psd_raw, freq_vals)
    df = pd.DataFrame(tol_25, columns=list(THIRD_OCTAVE_25_COLUMNS))
    df.insert(0, "t_utc", ts_utc)
    df.insert(1, "effort_sec", effort_vals.astype(np.float32))
    df.insert(2, "src_obj", Path(obj_name).name)
    return df, header_info


def fetch_ship_intervals(
    site: str, dep: str
) -> tuple[list[tuple[datetime, datetime]], dict[str, object]]:
    """Fetch reviewed SanctSound ship-detection UTC intervals for one deployment."""
    s_lo, s_up = site.lower(), site.upper()
    url = (
        f"{GCS_HOST}{BUCKET}/sanctsound/products/detections/{s_lo}/"
        f"sanctsound_{s_lo}_{dep}_ships/data/SanctSound_{s_up}_{dep}_ships.csv"
    )
    raw = fetch_url_bytes(url, timeout_seconds=30)
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))

    spans: list[tuple[datetime, datetime]] = []
    label_counts: dict[str, int] = {}
    for row in rows:
        lbl = (row.get("Labels") or row.get("Label") or "").strip().lower()
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
        if lbl == "ship":
            a = datetime.fromisoformat(row["ISOStartTime"].replace("Z", "+00:00"))
            b = datetime.fromisoformat(row["ISOEndTime"].replace("Z", "+00:00"))
            if a.tzinfo is not None:
                a = a.astimezone(UTC).replace(tzinfo=None)
            if b.tzinfo is not None:
                b = b.astimezone(UTC).replace(tzinfo=None)
            if b > a:
                spans.append((a, b))
    spans.sort()
    n_overlaps = sum(1 for (_, b1), (a2, _) in zip(spans, spans[1:], strict=False) if a2 < b1)
    meta: dict[str, object] = {
        "csv_url": url,
        "n_rows": len(rows),
        "label_counts": label_counts,
        "n_ship_spans": len(spans),
        "n_adjacent_overlaps": n_overlaps,
    }
    return spans, meta


def align_ship_intervals_to_minutes(
    t_utc_series: pd.Series,
    spans: list[tuple[datetime, datetime]],
    *,
    erosion_mins: tuple[int, ...] = (0, 2, 4),
) -> pd.DataFrame:
    """Intersect continuous UTC ship intervals with 1-minute bins for each edge-erosion margin."""
    epoch = pd.Timestamp("1970-01-01")
    t_min_int = ((pd.to_datetime(t_utc_series) - epoch) // pd.Timedelta(minutes=1)).to_numpy(
        dtype=np.int64
    )
    min_to_idx: dict[int, int] = {}
    for idx, m in enumerate(t_min_int):
        min_to_idx.setdefault(int(m), idx)

    n = len(t_min_int)
    out = pd.DataFrame(index=range(n))
    event_id_arr = np.full(n, -1, dtype=np.int32)
    event_dur_arr = np.full(n, 0.0, dtype=np.float32)

    for crop in erosion_mins:
        frac = np.zeros(n, dtype=np.float32)
        for ev_idx, (a, b) in enumerate(spans):
            full_dur_min = (b - a).total_seconds() / 60.0
            t = a + timedelta(minutes=crop)
            stop = b - timedelta(minutes=crop)
            while t < stop:
                t_floor = t.replace(second=0, microsecond=0)
                edge = min(stop, t_floor + timedelta(minutes=1))
                m_key = int((pd.Timestamp(t_floor) - epoch) // pd.Timedelta(minutes=1))
                row_i = min_to_idx.get(m_key)
                if row_i is not None:
                    sec = (edge - t).total_seconds()
                    frac[row_i] = min(1.0, float(frac[row_i]) + sec / 60.0)
                    if (
                        crop == 0
                        and sec > 0
                        and (event_id_arr[row_i] == -1 or full_dur_min > event_dur_arr[row_i])
                    ):
                        event_id_arr[row_i] = ev_idx
                        event_dur_arr[row_i] = full_dur_min
                t = edge
        out[f"ship_frac_e{crop}"] = frac

    out["ship_event_id"] = event_id_arr
    out["ship_event_dur_min"] = event_dur_arr
    return out


def compare_hourly_third_octave_levels(
    minute_df: pd.DataFrame, site: str, dep: str
) -> dict[str, object]:
    """Compare integrated 1-minute bands over complete hours against published TOL_1h.csv."""
    s_lo, s_up = site.lower(), site.upper()
    url = (
        f"{GCS_HOST}{BUCKET}/sanctsound/products/sound_level_metrics/{s_lo}/"
        f"sanctsound_{s_lo}_{dep}_tol_1h/data/SanctSound_{s_up}_{dep}_TOL_1h.csv"
    )
    try:
        raw = fetch_url_bytes(url, timeout_seconds=30)
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"available": False, "url": url, "error": str(exc)}

    tol_hr = pd.read_csv(io.BytesIO(raw))
    tol_hr["hour_utc"] = (
        pd.to_datetime(tol_hr[tol_hr.columns[0]], utc=True).dt.tz_localize(None).dt.floor("h")
    )

    pub_band_map: dict[str, str] = {}
    for col in tol_hr.columns[1:]:
        num_str = str(col).strip().replace("TOL_", "").replace("Hz", "").strip()
        try:
            f_val = float(num_str)
        except ValueError:
            continue
        nearest_idx = int(np.argmin(np.abs(np.log10(BAND_CENTERS_HZ) - np.log10(f_val))))
        if abs(np.log10(BAND_CENTERS_HZ[nearest_idx]) - np.log10(f_val)) < 0.02:
            pub_band_map[THIRD_OCTAVE_25_COLUMNS[nearest_idx]] = col

    mdf = minute_df.copy()
    mdf["hour_utc"] = pd.to_datetime(mdf["t_utc"]).dt.floor("h")
    hr_counts = mdf.groupby("hour_utc")["effort_sec"].transform("count")
    complete = mdf[(hr_counts == 60) & (mdf["effort_sec"] >= 59.0)]

    common_hours = sorted(set(complete["hour_utc"]) & set(tol_hr["hour_utc"]))
    if not common_hours:
        return {"available": True, "url": url, "n_common_complete_hours": 0}

    pub_sub = tol_hr.set_index("hour_utc").loc[common_hours]
    grp = complete[complete["hour_utc"].isin(common_hours)].groupby("hour_utc", sort=True)
    band_diffs: dict[str, dict[str, object]] = {}
    all_abs_errs: list[float] = []
    for sa_col, pub_col in sorted(pub_band_map.items()):
        our_hr = grp[sa_col].apply(
            lambda s: float(linear_energy_mean_db(s.to_numpy(dtype=np.float64)))
        )
        ref_hr = pd.to_numeric(pub_sub[pub_col], errors="coerce")
        valid = np.isfinite(our_hr.to_numpy()) & np.isfinite(ref_hr.to_numpy())
        if not np.any(valid):
            continue
        diff = our_hr.to_numpy()[valid] - ref_hr.to_numpy()[valid]
        all_abs_errs.extend(np.abs(diff).tolist())
        band_diffs[sa_col] = {
            "pub_col": pub_col,
            "n_hours": int(np.sum(valid)),
            "median_diff_db": round(float(np.median(diff)), 4),
            "median_abs_diff_db": round(float(np.median(np.abs(diff))), 4),
            "p95_abs_diff_db": round(float(np.quantile(np.abs(diff), 0.95)), 4),
            "pearson_r": round(
                float(np.corrcoef(our_hr.to_numpy()[valid], ref_hr.to_numpy()[valid])[0, 1]), 6
            ),
        }

    return {
        "available": True,
        "url": url,
        "n_common_complete_hours": len(common_hours),
        "n_matched_bands": len(band_diffs),
        "overall_median_abs_diff_db": (
            round(float(np.median(all_abs_errs)), 4) if all_abs_errs else float("nan")
        ),
        "overall_p95_abs_diff_db": (
            round(float(np.quantile(all_abs_errs, 0.95)), 4) if all_abs_errs else float("nan")
        ),
        "per_band": band_diffs,
    }


def ingest_sanctsound_deployment(
    site: str,
    dep: str,
    out_dir: Path,
    *,
    max_workers: int = 8,
    max_days: int | None = None,
    check_hourly_agreement: bool = True,
) -> dict[str, object]:
    """Ingest one SanctSound deployment (HMD NetCDFs and reviewed ship intervals) to Parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    s_lo, s_up = site.lower(), site.upper()
    prefix = f"sanctsound/products/sound_level_metrics/{s_lo}/sanctsound_{s_lo}_{dep}_hmd/data/"
    objs = sorted(
        (it for it in gcs_list_objects(prefix) if it["name"].endswith(".nc")),
        key=lambda x: x["name"],
    )
    if max_days is not None:
        objs = objs[:max_days]
    if not objs:
        raise RuntimeError(f"No HMD .nc objects found under {prefix}")

    dfs: list[pd.DataFrame] = []
    headers: list[dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_read_single_hmd_nc, it["name"]) for it in objs]
        for fut in concurrent.futures.as_completed(futs):
            df_day, hdr = fut.result()
            dfs.append(df_day)
            headers.append(hdr)

    full_df = (
        pd.concat(dfs, ignore_index=True)
        .sort_values("t_utc", kind="mergesort")
        .drop_duplicates(subset=["t_utc"], keep="first")
        .reset_index(drop=True)
    )

    xml_meta = fetch_deployment_coords_from_xml(site, dep)
    spans, ship_meta = fetch_ship_intervals(site, dep)
    aligned = align_ship_intervals_to_minutes(full_df["t_utc"], spans, erosion_mins=(0, 2, 4))
    full_df = pd.concat([full_df, aligned], axis=1)
    full_df["site"] = s_up
    full_df["deployment"] = dep
    full_df["day_utc"] = full_df["t_utc"].dt.strftime("%Y-%m-%d")
    full_df["minute_of_hour"] = full_df["t_utc"].dt.minute.astype(np.int16)

    agreement = (
        compare_hourly_third_octave_levels(full_df, site, dep)
        if check_hourly_agreement
        else {"skipped": True}
    )
    out_pq = out_dir / f"sanctsound_{s_up}_{dep}_1min_tol25.parquet"
    full_df.to_parquet(out_pq, index=False)

    day_counts = full_df.groupby("day_utc").size()
    summary: dict[str, object] = {
        "site": s_up,
        "deployment": dep,
        "parquet_path": str(out_pq),
        "n_nc_files": len(objs),
        "n_minutes_total": int(len(full_df)),
        "n_unique_days": int(len(day_counts)),
        "n_dense_days_ge90pct": int((day_counts >= 1296).sum()),
        "n_full_1440_days": int((day_counts == 1440).sum()),
        "t_min_utc": str(full_df["t_utc"].min()),
        "t_max_utc": str(full_df["t_utc"].max()),
        "effort_median_sec": float(full_df["effort_sec"].median()),
        "pct_effort_ge55": float(100.0 * (full_df["effort_sec"] >= 55.0).mean()),
        "ship_occupancy_e0_pct": float(100.0 * full_df["ship_frac_e0"].mean()),
        "ship_occupancy_e2_pct": float(100.0 * full_df["ship_frac_e2"].mean()),
        "ship_occupancy_e4_pct": float(100.0 * full_df["ship_frac_e4"].mean()),
        "sample_nc_header": headers[0] if headers else {},
        "xml_meta": xml_meta,
        "ship_meta": ship_meta,
        "hourly_tol_agreement": agreement,
    }
    meta_path = out_dir / f"sanctsound_{s_up}_{dep}_meta.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
