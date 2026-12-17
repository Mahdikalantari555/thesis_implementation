import sys
import logging
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import rasterio
import xarray as xr

sys.path.insert(0, str(Path(r"D:\RS\Projects\metric")))
from metric_et.et.extrapolation import create_extrapolator

# ─── Paths ────────────────────────────────────────────────────────────────────
THESIS_ROOT       = Path(r"D:\RS\Thesis")
PRODUCTS_DIR      = THESIS_ROOT / "Data" / "Landsat" / "products"
WEATHER_CSV       = THESIS_ROOT / "Data" / "Weather" / "metric_input" / "weather_combined.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def get_date_folders():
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


def read_band(folder: Path, pattern: str):
    matches = sorted(folder.glob(f"*{pattern}*.tif"))
    if not matches:
        return None, None, None, None
    with rasterio.open(matches[0]) as src:
        data = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        return data, src.transform, src.crs, nodata


def write_geotiff(path: Path, data: np.ndarray, transform, crs, nodata):
    out_nodata = -9999.0 if nodata is None else float(nodata)
    data = np.where(np.isnan(data), out_nodata, data).astype(np.float32)
    with rasterio.open(
        path, "w", driver="GTiff",
        height=data.shape[0], width=data.shape[1],
        count=1, dtype=data.dtype, crs=crs, transform=transform,
        nodata=out_nodata, compress="LZW",
    ) as dst:
        dst.write(data, 1)


# ─── Load ET0 from weather CSV ───────────────────────────────────────────────
def load_et0_timeseries():
    df = pd.read_csv(WEATHER_CSV, parse_dates=["time"])
    df.set_index("time", inplace=True)
    df.sort_index(inplace=True)
    et0_daily = df["et0_fao_evapotranspiration"].resample("D").mean().dropna()
    dates = pd.to_datetime(et0_daily.index).tz_localize(None)
    return xr.DataArray(
        et0_daily.values.astype(np.float32),
        dims=["time"],
        coords={"time": dates},
        attrs={"units": "mm/day", "source": "weather_combined.csv"},
    )


def get_et0_for_date(et0_ts, dt: datetime):
    date_str = dt.strftime("%Y-%m-%d")
    log.debug(f"Looking up ET0 for {date_str}")
    try:
        val = et0_ts.sel(time=date_str)
        # sel on 1D DataArray returns scalar, not array
        result = float(val) if np.isscalar(val) else float(val.values)
        log.debug(f"  ET0={result}")
        return result
    except Exception as e:
        log.debug(f"  error: {e}")
    return np.nan


# ─── Discover scenes with ETaDaily ────────────────────────────────────────────
def discover_et_scenes():
    results = []
    for date_str, folder in get_date_folders():
        et_matches = sorted(folder.glob("*ETaDaily*.tif"))
        if et_matches:
            results.append((date_str, folder, et_matches[0]))
    return results


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    log.info("=" * 60)
    log.info("ET/CWSI_ET interpolation (METRIC ETExtrapolator)")
    log.info("=" * 60)

    # 1. Load ET0 timeseries
    et0_ts = load_et0_timeseries()
    t_min = str(et0_ts.time.min().values)[:10]
    t_max = str(et0_ts.time.max().values)[:10]
    log.info("ET0 timeseries: %d days (%s → %s)", len(et0_ts), t_min, t_max)

    # 2. Discover scenes with ETaDaily
    scenes = discover_et_scenes()
    log.info("Found %d scenes with ETaDaily", len(scenes))

    if len(scenes) < 2:
        log.error("Need at least 2 scenes for interpolation.")
        return

    # 3. Build ETrF scenes: (datetime, etrf_2d_array)
    # ETrF = ETaDaily / ET0
    etrf_scenes = []
    for date_str, folder, et_daily_path in scenes:
        dt = datetime.strptime(date_str, "%Y-%m-%d")
        et_daily, tf, crs, nodata = read_band(folder, "ETaDaily")
        if et_daily is None or np.isnan(et_daily).all():
            log.warning("[%s] No valid ETaDaily — skipping", date_str)
            continue

        et0_val = get_et0_for_date(et0_ts, dt)
        log.info("[%s] ET0=%.2f", date_str, et0_val)
        if np.isnan(et0_val) or et0_val <= 0:
            log.warning("[%s] ET0=%s invalid — skipping", date_str, et0_val)
            continue

        # ETrF = ETaDaily / ET0
        etrf = np.where(~np.isnan(et_daily), et_daily / et0_val, np.nan)
        etrf_scenes.append((dt, etrf))

    log.info("Prepared %d ETrF scenes for interpolation", len(etrf_scenes))

    # 4. Run interpolation via ETExtrapolator
    extrapolator = create_extrapolator({
        "extrapolation_days": 0,
        "interpolation_method": "weighted",
        "min_et_daily": 0.0,
        "max_et_daily": 15.0,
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
    interp_eta   = interp_result.get("ETa_daily")
    log.info("Interpolated %d gap days", len(interp_dates))

    if len(interp_dates) == 0 or interp_eta is None:
        log.info("Nothing to interpolate — all gaps are ≤60 days or no gaps exist.")
        return

    # 5. Write output
    _, first_folder, first_et_path = scenes[0]
    with rasterio.open(first_et_path) as src:
        ref_tf = src.transform
        ref_crs = src.crs
        ref_nodata = src.nodata

    written_et = 0
    written_cwsi = 0

    for i, dt in enumerate(interp_dates):
        eta_data = interp_eta[i]
        date_str = dt.strftime("%Y-%m-%d")
        out_folder = PRODUCTS_DIR / date_str
        out_folder.mkdir(parents=True, exist_ok=True)

        # ETaDaily
        et_out = out_folder / f"ETaDaily_{date_str}_AOI_interp.tif"
        write_geotiff(et_out, eta_data, ref_tf, ref_crs, ref_nodata)
        written_et += 1

        # CWSI_ET = 1 - (ETa / ET0)
        et0_val = get_et0_for_date(et0_ts, dt)
        if not np.isnan(et0_val) and et0_val > 0:
            cwsi = 1.0 - (eta_data / et0_val)
            cwsi = np.where(np.isfinite(cwsi), cwsi, np.nan)
            cwsi_out = out_folder / f"CWSI_ET_{date_str}_AOI_interp.tif"
            write_geotiff(cwsi_out, cwsi, ref_tf, ref_crs, ref_nodata)
            written_cwsi += 1
        else:
            log.warning("[%s] No ET0 for CWSI derivation", date_str)

    log.info("=" * 60)
    log.info("Done. ETaDaily: %d, CWSI_ET: %d interpolated files written.", written_et, written_cwsi)
    log.info("Output: %s", PRODUCTS_DIR)


if __name__ == "__main__":
    main()
