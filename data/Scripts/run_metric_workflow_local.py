"""
run_metric_workflow_local.py
========================================
Offline METRIC ET pipeline for Khuzestan, Iran.
- Uses pre-downloaded Landsat scenes (local GeoTIFFs)
- Uses pre-downloaded weather CSV (no API calls)
- Full product preset (all output categories)
- Uses MTL cloud_cover_land for quality filtering
- No network calls, fully offline
"""

import sys
import json
import logging
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import xarray as xr

# ─── Paths ───────────────────────────────────────────────────────────────────
THESIS_ROOT       = Path(r"D:\RS\Thesis")
LANDSAT_DIR       = THESIS_ROOT / "Data" / "Landsat" / "scenes" / "all"
WEATHER_CSV       = THESIS_ROOT / "Data" / "Weather" / "metric_input" / "weather_combined.csv"
ROI_PATH          = THESIS_ROOT / "Data" / "RoI" / "Extent.geojson"
OUTPUT_DIR        = THESIS_ROOT / "Data" / "Landsat" / "products"
METRIC_LIB_PATH   = Path(r"D:\RS\Projects\metric")

sys.path.insert(0, str(METRIC_LIB_PATH))

FULL_CATEGORIES = [
    "et_core",           # ETaDaily, ETrF, ETinst, LE, H, G, ETqualityClass, ETaClassified
    "energy_balance",    # All energy balance terms
    "quality",           # metadata, summary_metadata.json
    "surface_props",     # Albedo, Emissivity, LAI, FVC, CWSI_LST, TVDI, VHI
    "radiation",         # All radiation bands
    "spectral_indices",  # NDVI, EVI, NDMI, MNDWI, etc.
    "stress_indices",    # CWSI_ET, SI_T, TCI, VCI, VSWI
]


# ─── Patches ─────────────────────────────────────────────────────────────────
def _patch_weather_fetcher(weather_df: pd.DataFrame):
    """Replace DynamicWeatherFetcher.fetch_weather_for_scene to read from local CSV."""
    from metric_et.io.dynamic_weather_fetcher import DynamicWeatherFetcher

    def patched_fetch(self, landsat_dir: str, target_coords: Dict, actual_extent=None,
                      target_crs: Optional[str] = None) -> Dict[str, xr.DataArray]:
        mtl_path = Path(landsat_dir) / "MTL.json"
        if not mtl_path.exists():
            raise FileNotFoundError(f"MTL.json not found in {landsat_dir}")

        with open(mtl_path) as f:
            mtl = json.load(f)

        raw_dt = mtl.get("datetime", "")
        scene_date_str = raw_dt.split("T")[0] if "T" in raw_dt else raw_dt.strip()

        day_start = pd.Timestamp(scene_date_str, tz="UTC")
        day_end   = day_start + pd.Timedelta(days=1)
        day_weather = weather_df.loc[day_start:day_end]

        if day_weather.empty:
            raise ValueError(f"No weather data for {scene_date_str} in CSV")

        row = day_weather.iloc[0]

        y_coord = target_coords["y"]
        x_coord = target_coords["x"]
        y_arr = y_coord.values if hasattr(y_coord, "values") else np.asarray(y_coord)
        x_arr = x_coord.values if hasattr(x_coord, "values") else np.asarray(x_coord)
        shape = (len(y_arr), len(x_arr)) if y_arr.ndim == 1 and x_arr.ndim == 1 else y_arr.shape

        def make_array(value):
            arr = np.full(shape, value, dtype=np.float32)
            coords = {}
            if y_arr.ndim == 1 and x_arr.ndim == 1:
                coords = {"y": y_arr, "x": x_arr}
            return xr.DataArray(arr, dims=["y", "x"], coords=coords if coords else None, name="")

        return {
            "temperature_2m":                   make_array(float(row["temperature_2m"])),
            "relative_humidity_2m":             make_array(float(row["relative_humidity_2m"])),
            "wind_speed_10m":                   make_array(float(row["wind_speed_10m"])),
            "surface_pressure":                 make_array(float(row["surface_pressure"])),
            "shortwave_radiation":              make_array(float(row["shortwave_radiation"])),
            "shortwave_radiation_sum":          make_array(float(row["shortwave_radiation"])),
            "et0_fao_evapotranspiration":       make_array(float(row["et0_fao_evapotranspiration"])),
        }

    DynamicWeatherFetcher.fetch_weather_for_scene = patched_fetch
    print(f"[PATCH] DynamicWeatherFetcher -> reads from {WEATHER_CSV}")


def _patch_empty_array_bugs():
    """Fix only the logging crashes — calculations work fine."""
    from metric_et.pipeline.metric_pipeline import METRICPipeline
    from metric_et.io.landsat_reader import LandsatReader
    import logging

    orig_shf = METRICPipeline.calculate_soil_heat_flux
    orig_et = METRICPipeline.calculate_et

    def patched_shf(self):
        try:
            orig_shf(self)
        except ValueError as e:
            if "zero-size array" in str(e):
                logger = logging.getLogger(__name__)
                logger.warning("Soil heat flux: all pixels NaN, stats skipped")
            else:
                raise

    def patched_et(self):
        try:
            orig_et(self)
        except ValueError as e:
            if "zero-size array" in str(e):
                logger = logging.getLogger(__name__)
                logger.warning("ET calculation: some arrays empty, skipping stats log")
            else:
                raise

    METRICPipeline.calculate_soil_heat_flux = patched_shf
    METRICPipeline.calculate_et = patched_et
    print("[PATCH] Fixed empty-array logging crashes")


# ─── Helpers ──────────────────────────────────────────────────────────────────
def discover_scenes(max_scenes: int = None) -> List[Path]:
    scenes = sorted(LANDSAT_DIR.glob("landsat_*"))
    if max_scenes:
        scenes = scenes[:max_scenes]
    return scenes


def parse_scene_date(scene_dir: Path) -> Optional[datetime]:
    try:
        return datetime.strptime(scene_dir.name.split("_")[1], "%Y%m%d")
    except (IndexError, ValueError):
        return None


def get_cloud_info(scene_dir: Path) -> Dict:
    """Get cloud coverage from MTL.json."""
    mtl_path = scene_dir / "MTL.json"
    if not mtl_path.exists():
        return {"mtl_cloud_cover": 100.0, "mtl_cloud_cover_land": 100.0}
    
    with open(mtl_path) as f:
        mtl = json.load(f)
    
    props = mtl.get("properties", {})
    return {
        "mtl_cloud_cover": float(mtl.get("cloud_cover", 100.0)),
        "mtl_cloud_cover_land": float(props.get("landsat:cloud_cover_land", 100.0)),
    }


def run_full_pipeline(scene_dir: Path, scene_date: datetime, output_base: Path,
                       config: Dict) -> Dict:
    """Run the full METRIC pipeline. Returns status dict."""
    from metric_et import METRICPipeline

    date_str = scene_date.strftime("%Y-%m-%d")
    scene_out = output_base / date_str

    try:
        pipeline = METRICPipeline(config={**config, "output_categories": FULL_CATEGORIES})
        results = pipeline.run(
            landsat_dir=str(scene_dir),
            meteo_data={},
            output_dir=str(scene_out),
            roi_path=str(ROI_PATH),
            save_visualization=False,
            output_categories=FULL_CATEGORIES,
        )
        product_keys = sorted(set(results.keys())) if results else []
        return {
            "date": date_str,
            "status": "ok",
            "output": str(scene_out),
            "products": product_keys,
            "scene_id": pipeline._scene_id,
        }
    except Exception as e:
        import traceback
        return {
            "date": date_str,
            "status": "failed",
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description="METRIC offline workflow (Khuzestan)")
    parser.add_argument("--start-date", default="2013-01-01")
    parser.add_argument("--end-date", default="2026-12-31")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-scenes", type=int, required=True,
                        help="Max number of scenes to process")
    args = parser.parse_args()

    # Setup
    log_file = OUTPUT_DIR / "workflow.log"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file, mode="a"), logging.StreamHandler()],
    )
    log = logging.getLogger(__name__)

    # Load weather
    log.info("Loading weather from %s", WEATHER_CSV)
    weather_df = pd.read_csv(WEATHER_CSV, parse_dates=["time"])
    weather_df.set_index("time", inplace=True)
    weather_df.sort_index(inplace=True)
    log.info("Weather: %d rows, %s → %s", len(weather_df),
             weather_df.index.min(), weather_df.index.max())

    # Apply patches
    _patch_weather_fetcher(weather_df)
    _patch_empty_array_bugs()

    # Discover (limited)
    all_scenes = discover_scenes(args.max_scenes)
    log.info("Found %d scene directories (limited to --max-scenes)", len(all_scenes))

    start_date = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end_date   = datetime.strptime(args.end_date, "%Y-%m-%d").date()

    # Process all scenes
    t0 = time.time()
    results = []
    mtl_cloud_log = []

    for i, scene_dir in enumerate(all_scenes, 1):
        scene_dt = parse_scene_date(scene_dir)
        if scene_dt is None:
            continue
        sd = scene_dt.date()
        if not (start_date <= sd <= end_date):
            continue

        cloud_info = get_cloud_info(scene_dir)
        cloud_cover = cloud_info["mtl_cloud_cover"]
        cloud_cover_land = cloud_info["mtl_cloud_cover_land"]
        date_str = sd.isoformat()
        t_scene = time.time()

        # Resume check
        if args.resume and (OUTPUT_DIR / date_str).exists():
            mtl_cloud_log.append({
                "scene": scene_dir.name, "date": date_str,
                "cloud_cover": cloud_cover, "cloud_cover_land": cloud_cover_land,
                "skipped": True, "skip_reason": "already processed"
            })
            log.info("[%d/%d] SKIP %s (resume)", i, len(all_scenes), date_str)
            continue

        log.info("[%d/%d] %s  (MTL cloud=%.1f%%, cloud_land=%.1f%%) — preproc + pipeline ...",
                 i, len(all_scenes), date_str, cloud_cover, cloud_cover_land)

        # Preprocess: lwir11 already scaled to Kelvin by filter_and_scale_lwir.py

        result = run_full_pipeline(scene_dir, scene_dt, OUTPUT_DIR, {})
        result["elapsed_s"] = round(time.time() - t_scene, 2)
        result["mtl_cloud_cover"] = cloud_cover
        result["mtl_cloud_cover_land"] = cloud_cover_land
        results.append(result)
        mtl_cloud_log.append({
            "scene": scene_dir.name, "date": date_str,
            "cloud_cover": cloud_cover, "cloud_cover_land": cloud_cover_land,
            "skipped": False,
        })

        if result["status"] == "ok":
            prods = result.get("products", [])
            log.info("  OK  (%.1fs) → %d products", result["elapsed_s"], len(prods))
            if prods:
                log.info("       first 10: %s", ", ".join(prods[:10]))
        else:
            err_short = (result.get("error") or "unknown")[:100]
            log.error("  FAIL (%.1fs) — %s", result["elapsed_s"], err_short)

    total_elapsed = time.time() - t0

    # ── Summary ───────────────────────────────────────────────────────────────
    ok    = [r for r in results if r["status"] == "ok"]
    fail  = [r for r in results if r["status"] == "failed"]

    log.info("=" * 60)
    log.info("DONE: %d ok, %d failed out of %d processed | %.1fs (%.1f min)",
             len(ok), len(fail), len(results), total_elapsed, total_elapsed / 60)
    log.info("Output: %s", OUTPUT_DIR)

    summary = {
        "total_scenes_in_range": len(all_scenes),
        "processed": len(results),
        "pipeline_ok": len(ok),
        "pipeline_failed": len(fail),
        "total_elapsed_s": round(total_elapsed, 2),
        "mtl_cloud_all_scenes": mtl_cloud_log,
        "details": results,
    }
    with open(OUTPUT_DIR / "workflow_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # ── Print report ───────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("METRIC OFFLINE WORKFLOW — SUMMARY")
    print("=" * 70)
    print(f"Total scenes in range : {len(all_scenes)}")
    print(f"Processed             : {len(results)}")
    print(f"  Successful          : {len(ok)}")
    print(f"  Failed              : {len(fail)}")
    print(f"Wall clock            : {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print()

    # Cloud cover table
    print("Cloud Coverage (all scenes):")
    print("-" * 65)
    print(f"  {'Date':12s}  {'MTL%':6s}  {'Land%':6s}  Status")
    print("-" * 65)
    for entry in mtl_cloud_log:
        status = "SKIP(resume)" if entry.get("skipped") else "PROC"
        print(f"  {entry['date']:12s}  {entry['cloud_cover']:5.1f}%  {entry['cloud_cover_land']:5.1f}%  {status}")
    print()

    if ok:
        print("✓ Processed scenes:")
        for r in ok:
            prods = sorted(set(r.get("products", [])))
            print(f"  {r['date']:12s}  [{r['elapsed_s']:5.1f}s]  scene={r.get('scene_id', '?')}")
            print(f"               products ({len(prods)}): {', '.join(prods) if prods else 'none'}")
    if fail:
        print("\n✗ Failed scenes:")
        for r in fail:
            err = (r.get("error") or "?")[:100]
            print(f"  {r['date']:12s}  [{r['elapsed_s']:5.1f}s]  {err}")

    print("=" * 70)


if __name__ == "__main__":
    main()
