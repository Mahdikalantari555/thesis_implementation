"""
interpolate_et_from_work.py
===========================
Re-interpolate ETaDaily and CWSI_ET using valid scenes from _work directory.
Uses weather CSV for ET0.

Output:
  D:/RS/Thesis/Data/Metric/interpolation/ETaDaily/<date>_AOI_interp.tif
  D:/RS/Thesis/Data/Metric/interpolation/CWSI_ET/<date>_AOI_interp.tif
"""
import sys
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds
import xarray as xr

sys.path.insert(0, str(Path(r"D:\RS\Projects\metric")))

from metric_et.et.extrapolation import create_extrapolator

# ===== CONFIG =====
THESIS_ROOT = Path(r"D:\RS\Thesis")
WORK_DIR = THESIS_ROOT / "Data" / "Metric" / "_work"
WEATHER_CSV = THESIS_ROOT / "Data" / "Weather" / "metric_input" / "weather_combined.csv"

INTERP_DIR = THESIS_ROOT / "Data" / "Metric" / "interpolation"
OUT_ET_DIR = INTERP_DIR / "ETaDaily"
OUT_CWSI_DIR = INTERP_DIR / "CWSI_ET"

OUT_ET_DIR.mkdir(parents=True, exist_ok=True)
OUT_CWSI_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
log = logging.getLogger(__name__)


def get_et0_for_date(et0_ts: xr.DataArray, dt: datetime) -> float:
    """Get scalar ET0 value for a datetime, or NaN if unavailable."""
    date_str = dt.strftime("%Y-%m-%d")
    try:
        val = et0_ts.sel(time=date_str)
        result = float(val) if np.isscalar(val) else float(val.values)
        return result
    except Exception:
        pass
    return np.nan


def save_as_tiff(data: np.ndarray, ref_ds, out_path: Path, date_str: str, var_name: str) -> None:
    """Save array as Cloud-Optimized GeoTIFF."""
    with rasterio.open(ref_ds) as src:
        tf = src.transform
        crs = src.crs
        nodata = src.nodata

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=tf,
        nodata=nodata,
        tiled=True,
        compress="lzw",
        bigtiff="YES",
    ) as dst:
        dst.write(data, 1)

    log.info("  Saved: %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)


# ===== MAIN =====
def main():
    log.info("=" * 60)
    log.info("ET/CWSI_ET interpolation from _work (valid scenes only)")
    log.info("=" * 60)

    # --- Load ET0 ---
    log.info("Loading ET0 from weather CSV...")
    df = pd.read_csv(WEATHER_CSV, parse_dates=["time"])
    # Find ET0 column
    et0_col = None
    for col in df.columns:
        if "et0" in col.lower() or "eto" in col.lower():
            et0_col = col
            break
    if et0_col is None:
        log.error("No ET0 column found in weather CSV. Columns: %s", df.columns.tolist())
        return

    # Make time index timezone-naive and date-only for consistent matching
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    et0_ts = xr.DataArray(
        df[et0_col].values,
        dims=["time"],
        coords={"time": df["time"].values},
        attrs={"units": "mm/day"},
    )
    log.info("ET0 timeseries: %d days (%s to %s)", len(et0_ts), et0_ts.time.values[0], et0_ts.time.values[-1])

    # --- Collect valid scene dates and paths from _work ---
    log.info("Scanning _work for valid scenes...")
    scene_data = []
    excluded_scenes = []

    for date_folder in sorted(WORK_DIR.iterdir()):
        if not date_folder.is_dir() or not date_folder.name.startswith("result_"):
            continue

        # Parse date from folder name: result_YYYYMMDD
        try:
            dt = datetime.strptime(date_folder.name, "result_%Y%m%d")
        except ValueError:
            continue

        meta_files = list(date_folder.glob("metadata_*.json"))
        if not meta_files:
            continue

        with open(meta_files[0]) as f:
            m = json.load(f)

        cal_valid = m.get("calibration", {}).get("valid", None)

        if cal_valid is not True:
            excluded_scenes.append((date_folder.name, m.get("scene_id", ""), m.get("quality", {}).get("cloud_coverage", None)))
            continue

        # Find ETaDaily file
        et_files = list(date_folder.glob("ETaDaily*_AOI.tif"))
        cwsi_files = list(date_folder.glob("CWSI_ET*_AOI.tif"))  # may not exist

        if not et_files:
            continue

        scene_data.append({
            "date": dt,
            "folder": date_folder,
            "et_path": et_files[0],
            "cwsi_path": cwsi_files[0] if cwsi_files else None,
            "meta": m,
        })

    scene_data.sort(key=lambda x: x["date"])

    log.info("Valid scenes for interpolation: %d", len(scene_data))
    log.info("Excluded (invalid calibration): %d", len(excluded_scenes))
    if excluded_scenes:
        log.info("  First 5 excluded: %s", [s[0] for s in excluded_scenes[:5]])

    if len(scene_data) < 2:
        log.error("Need at least 2 valid scenes for interpolation.")
        return

    # --- Build ETrF scenes list ---
    etrf_scenes: List[Tuple[datetime, np.ndarray]] = []
    for sd in scene_data:
        with rasterio.open(sd["et_path"]) as src:
            et_data = src.read(1).astype(float)
            et0_val = get_et0_for_date(et0_ts, sd["date"])
            if np.isnan(et0_val) or et0_val <= 0:
                log.warning("  No valid ET0 for %s, skipping", sd["date"].strftime("%Y-%m-%d"))
                continue
            etrf_data = np.where(et_data > 0, et_data / et0_val, np.nan)
            mean_etrf = np.nanmean(etrf_data)
            if not np.isnan(mean_etrf) and 0 <= mean_etrf <= 1.5:
                etrf_scenes.append((sd["date"], etrf_data))

    log.info("Prepared %d ETrF scenes for interpolation", len(etrf_scenes))

    if len(etrf_scenes) < 2:
        log.error("Not enough valid ETrF scenes for interpolation.")
        return

    # --- Run interpolation ---
    extrapolator = create_extrapolator({
        "extrapolation_days": 0,
        "interpolation_method": "weighted",
        "min_et_daily": 0.0,
        "max_et_daily": 30.0,
        "etrf_min": 0.0,
        "etrf_max": 1.5,
    })

    interp_result = extrapolator.interpolate(
        etrf_scenes=etrf_scenes,
        et0_data=et0_ts,
        method="weighted",
        gap_threshold=60,
    )

    interp_dates = interp_result.get("dates", [])
    interp_eta = interp_result.get("ETa_daily")
    log.info("Interpolated %d gap days", len(interp_dates))

    if len(interp_dates) == 0 or interp_eta is None:
        log.info("Nothing to interpolate — all gaps are ≤60 days or no gaps exist.")
        return

    # --- Get reference transform from first valid scene ---
    first_et_path = scene_data[0]["et_path"]
    with rasterio.open(first_et_path) as src:
        ref_tf = src.transform
        ref_crs = src.crs
        ref_nodata = src.nodata
        ref_height, ref_width = src.shape

    # --- Write outputs ---
    written_et = 0
    written_cwsi = 0

    for i, dt in enumerate(interp_dates):
        eta_data = interp_eta[i]
        date_str = dt.strftime("%Y-%m-%d")

        # ETaDaily
        out_et_path = OUT_ET_DIR / f"ETaDaily_{date_str}_AOI_interp.tif"
        if out_et_path.exists():
            out_et_path.unlink()
        save_as_tiff(eta_data, first_et_path, out_et_path, date_str, "ETaDaily")
        written_et += 1

        # CWSI_ET — linear interpolation from adjacent scene CWSI values
        cwsi_data = np.full(eta_data.shape, ref_nodata, dtype=np.float32)
        valid_mask = eta_data != ref_nodata

        # Find previous and next valid scenes
        prev_scene = None
        next_scene = None
        for sd in scene_data:
            if sd["date"] < dt:
                prev_scene = sd
            elif sd["date"] > dt and next_scene is None:
                next_scene = sd

        if prev_scene and next_scene and prev_scene["cwsi_path"] and next_scene["cwsi_path"]:
            with rasterio.open(prev_scene["cwsi_path"]) as src:
                prev_cwsi = src.read(1).astype(float)
            with rasterio.open(next_scene["cwsi_path"]) as src:
                next_cwsi = src.read(1).astype(float)

            days_total = (next_scene["date"] - prev_scene["date"]).days
            days_elapsed = (dt - prev_scene["date"]).days
            frac = days_elapsed / days_total if days_total > 0 else 0

            cwsi_data = np.where(
                valid_mask,
                prev_cwsi * (1 - frac) + next_cwsi * frac,
                ref_nodata
            )
            # Clamp to [0, 1]
            cwsi_data = np.clip(cwsi_data, 0, 1)
            written_cwsi += 1

        if written_cwsi > 0:
            out_cwsi_path = OUT_CWSI_DIR / f"CWSI_ET_{date_str}_AOI_interp.tif"
            if out_cwsi_path.exists():
                out_cwsi_path.unlink()
            save_as_tiff(cwsi_data, first_et_path, out_cwsi_path, date_str, "CWSI_ET")

    log.info("")
    log.info("=" * 60)
    log.info("DONE")
    log.info("  ETaDaily interpolated files: %d", written_et)
    log.info("  CWSI_ET interpolated files:  %d", written_cwsi)
    log.info("  Output directory: %s", INTERP_DIR)
    log.info("=" * 60)


if __name__ == "__main__":
    main()