"""
interpolate_et_products.py
Interpolates ETaDaily and CWSI_ET between available scene dates.

Strategy:
  - For each date that has NO ETaDaily/CWSI_ET (cloudy/fail), find nearest
    before and after dates that DO have both.
  - Linearly interpolate pixel-by-pixel between the two bracketing scenes.
  - Output goes into the same date folder with suffix _interp.
"""

import sys
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.transform import from_bounds
import json

# ─── Paths ────────────────────────────────────────────────────────────────────
THESIS_ROOT   = Path(r"D:\RS\Thesis")
PRODUCTS_DIR  = THESIS_ROOT / "Data" / "Landsat" / "products"
ROI_PATH      = THESIS_ROOT / "Data" / "RoI" / "Extent.geojson"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ─── Discover dates ──────────────────────────────────────────────────────────
def get_date_folders() -> List[Tuple[str, Path]]:
    """Return sorted list of (date_str, folder_path)."""
    folders = []
    for d in PRODUCTS_DIR.iterdir():
        if d.is_dir() and len(d.name) == 10 and d.name.count("-") == 2:
            try:
                datetime.strptime(d.name, "%Y-%m-%d")
                folders.append((d.name, d))
            except ValueError:
                continue
    folders.sort(key=lambda x: x[0])
    return folders


def has_et(date_folder: Path) -> bool:
    return any("ETaDaily" in f.name for f in date_folder.glob("*.tif"))


def has_cwsi(date_folder: Path) -> bool:
    return any("CWSI_ET" in f.name for f in date_folder.glob("*.tif"))


# ─── Read a single band ───────────────────────────────────────────────────────
def read_band(folder: Path, pattern: str):
    """Read the first .tif matching pattern, return (data, transform, crs, nodata)."""
    matches = list(folder.glob(f"*{pattern}*.tif"))
    if not matches:
        return None, None, None, None
    with rasterio.open(matches[0]) as src:
        data = src.read(1).astype(np.float32)
        transform = src.transform
        crs = src.crs
        nodata = src.nodata
    return data, transform, crs, nodata


# ─── Interpolation ────────────────────────────────────────────────────────────
def interpolate_band(
    before_data, after_data,
    before_transform, after_transform,
    before_date_str: str, after_date_str: str,
    target_date_str: str,
    nodata_before, nodata_after,
) -> np.ndarray:
    """
    Linear interpolation between two raster bands.
    Handles NaN/NoData by only interpolating valid pixels.
    Returns interpolated array with same shape as inputs.
    """
    # Ensure same dtype
    before_data = before_data.astype(np.float32)
    after_data = after_data.astype(np.float32)

    # Set nodata to NaN for interpolation
    if nodata_before is not None:
        before_arr = before_data.copy()
        before_arr[before_arr == nodata_before] = np.nan
    else:
        before_arr = before_data.astype(np.float32)

    if nodata_after is not None:
        after_arr = after_data.copy()
        after_arr[after_arr == nodata_after] = np.nan
    else:
        after_arr = after_data.astype(np.float32)

    # Check transforms match
    if not np.allclose(before_transform, after_transform):
        log.warning("Transforms differ — using before_transform for output")

    # Parse dates
    d_before = datetime.strptime(before_date_str, "%Y-%m-%d")
    d_after  = datetime.strptime(after_date_str,  "%Y-%m-%d")
    d_target = datetime.strptime(target_date_str, "%Y-%m-%d")

    total_days = (d_after - d_before).days
    if total_days == 0:
        return before_arr

    days_to_target = (d_target - d_before).days
    frac = days_to_target / total_days  # 0..1

    # Linear interpolation, respecting NaN
    interp = np.where(
        np.isnan(before_arr) & np.isnan(after_arr),
        np.nan,
        np.where(
            np.isnan(before_arr),
            after_arr * frac + after_arr * (1 - frac),  # = after_arr
            np.where(
                np.isnan(after_arr),
                before_arr,  # = before_arr
                before_arr * (1 - frac) + after_arr * frac,
            ),
        ),
    )

    return interp


def write_output(
    output_path: Path,
    data: np.ndarray,
    transform,
    crs,
    nodata: float,
) -> None:
    """Write interpolated band to GeoTIFF."""
    out_nodata = -9999.0
    if nodata is not None:
        out_nodata = float(nodata)

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=out_nodata,
        tiled=True,
        compress="LZW",
    ) as dst:
        dst.write(data, 1)


# ─── Main interpolation loop ─────────────────────────────────────────────────
def main():
    folders = get_date_folders()
    log.info("Found %d date folders", len(folders))

    # Categorise
    dated_list = [(ds, fp, has_et(fp), has_cwsi(fp)) for ds, fp in folders]
    good_dates = [(ds, fp) for ds, fp, et, cw in dated_list if et and cw]
    bad_dates  = [(ds, fp) for ds, fp, et, cw in dated_list if not (et and cw)]

    log.info("Good (has ETaDaily+CWSI_ET): %d", len(good_dates))
    log.info("Missing (needs interp):      %d", len(bad_dates))

    if not good_dates:
        log.error("No scenes with ET data found — nothing to interpolate from.")
        return

    # Build a lookup for good dates by date string
    good_by_date = {ds: fp for ds, fp in good_dates}

    written = 0
    for target_date, target_folder in bad_dates:
        # Find nearest good dates before and after using lookup
        idx = next(i for i, (ds, _, _, _) in enumerate(dated_list) if ds == target_date)

        before_entry = None
        after_entry  = None

        for i in range(idx - 1, -1, -1):
            ds, fp = dated_list[i][0], dated_list[i][1]
            if ds in good_by_date:
                before_entry = (ds, good_by_date[ds])
                break

        for i in range(idx + 1, len(dated_list)):
            ds, fp = dated_list[i][0], dated_list[i][1]
            if ds in good_by_date:
                after_entry = (ds, good_by_date[ds])
                break

        if before_entry is None and after_entry is None:
            log.warning("[%s] No bracketing scenes found — skipped.", target_date)
            continue

        # Determine which bands to write
        # ETaDaily: always present in good scenes
        # CWSI_ET: always present in good scenes
        bands_to_interpolate = [
            ("ETaDaily", "ETaDaily_{date}_AOI_interp.tif"),
            ("CWSI_ET",  "CWSI_ET_{date}_AOI_interp.tif"),
        ]

        target_out = target_folder

        for band_name, out_pattern in bands_to_interpolate:
            # Read from before
            if before_entry:
                b_date, b_fp = before_entry
                b_data, b_tf, b_crs, b_nodata = read_band(b_fp, band_name)
            else:
                b_data, b_tf, b_crs, b_nodata = None, None, None, None

            # Read from after
            if after_entry:
                a_date, a_fp = after_entry
                a_data, a_tf, a_crs, a_nodata = read_band(a_fp, band_name)
            else:
                a_data, a_tf, a_crs, a_nodata = None, None, None, None

            if b_data is None and a_data is None:
                log.warning("[%s][%s] No source data found.", target_date, band_name)
                continue

            if b_data is not None and a_data is not None:
                result = interpolate_band(
                    b_data, a_data, b_tf, a_tf,
                    b_date, a_date, target_date,
                    b_nodata, a_nodata,
                )
            elif b_data is not None:
                result = b_data.copy()
            else:
                result = a_data.copy()

            # Handle NaN → nodata
            out_nodata_val = -9999.0
            if b_nodata is not None:
                out_nodata_val = float(b_nodata)
            result[np.isnan(result)] = out_nodata_val
            result = result.astype(np.float32)

            out_path = target_out / out_pattern.format(date=target_date)
            write_output(out_path, result, b_tf or a_tf, b_crs or a_crs, out_nodata_val)
            written += 1
            log.info("[%s] Wrote %s", target_date, out_path.name)

    log.info("=" * 60)
    log.info("Done. Wrote %d interpolated band(s).", written)
    log.info("Output directory: %s", PRODUCTS_DIR)


if __name__ == "__main__":
    main()
