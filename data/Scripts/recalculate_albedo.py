"""
Standalone recalculation of existing Albedo products.

This script:
1. Reads raw Landsat scene bands with rasterio
2. Parses MTL.txt for Collection 2 reflectance coefficients
3. Applies physical reflectance scaling
4. Recomputes albedo via metric_et.surface.albedo.AlbedoCalculator
5. Overwrites the existing Albedo GeoTIFFs in-place

No metric source files are modified.
"""
import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import xarray as xr
import rasterio

sys.path.insert(0, r"D:\RS\Projects\metric")

from metric_et.core.datacube import DataCube
from metric_et.surface.albedo import AlbedoCalculator

THESIS_ROOT = Path(r"D:\RS\Thesis")
SCENES_DIR = THESIS_ROOT / "Data" / "Landsat" / "scenes" / "all"
ALBEDO_DIR = THESIS_ROOT / "Data" / "Landsat" / "products" / "organized" / "Albedo"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def parse_mtl_txt(mtl_txt_path: Path) -> dict:
    """Parse MTL.txt for L2SP reflectance coefficients."""
    band_map = {
        "B2": "blue",
        "B3": "green",
        "B4": "red",
        "B5": "nir08",
        "B6": "swir16",
        "B7": "swir22",
    }
    coeffs = {}
    in_level2 = False
    try:
        with open(mtl_txt_path, "r") as f:
            for line in f:
                stripped = line.strip()
                if "GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS" in stripped:
                    in_level2 = True
                    continue
                if "END_GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS" in stripped:
                    in_level2 = False
                    continue
                if "GROUP = LEVEL1_RADIOMETRIC_RESCALING" in stripped:
                    in_level2 = False
                    continue
                if not in_level2:
                    continue
                if "REFLECTANCE_MULT_BAND_" in stripped:
                    band_num = stripped.split("REFLECTANCE_MULT_BAND_")[-1].split("=")[0].strip()
                    name = band_map.get(f"B{band_num}")
                    if name:
                        coeffs.setdefault(name, {})["mult"] = float(stripped.split("=")[1].strip())
                elif "REFLECTANCE_ADD_BAND_" in stripped:
                    band_num = stripped.split("REFLECTANCE_ADD_BAND_")[-1].split("=")[0].strip()
                    name = band_map.get(f"B{band_num}")
                    if name:
                        coeffs.setdefault(name, {})["add"] = float(stripped.split("=")[1].strip())
    except Exception:
        pass
    return coeffs


def load_scene_cube(scene_dir: Path) -> DataCube:
    """Load required bands from a raw scene directory into a DataCube."""
    cube = DataCube()
    mtl_txt = scene_dir / "mtl.txt"
    coeffs = parse_mtl_txt(mtl_txt) if mtl_txt.exists() else {}

    band_files = {
        "blue": "blue.tif",
        "green": "green.tif",
        "red": "red.tif",
        "nir08": "nir08.tif",
        "swir16": "swir16.tif",
        "swir22": "swir22.tif",
        "lwir11": "lwir11.tif",
        "qa_pixel": "qa_pixel.tif",
    }

    with rasterio.open(scene_dir / "blue.tif") as src:
        profile = src.profile
        transform = src.transform
        crs = src.crs

    for band_name, filename in band_files.items():
        path = scene_dir / filename
        if not path.exists():
            continue
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
        if band_name != "qa_pixel":
            band_coeffs = coeffs.get(band_name, {})
            scale = band_coeffs.get("mult", 1.0)
            offset = band_coeffs.get("add", 0.0)
            arr = arr * scale + offset
        da = xr.DataArray(arr, dims=["y", "x"], name=band_name)
        cube.add(band_name, da)

    cube.transform = transform
    cube.crs = crs
    xoff, yoff = profile["transform"].xoff, profile["transform"].yoff
    w, h = profile["width"], profile["height"]
    a, b, c, d, e, f = profile["transform"].to_gdal()
    cube.extent = (xoff, yoff + h * e, xoff + w * a, yoff)
    return cube


def scene_dir_for_albedo_file(albedo_file: Path) -> Path:
    name = albedo_file.name
    parts = name.replace(".tif", "").split("_")
    date_str = parts[4]
    date_obj = datetime.strptime(date_str, "%Y-%m-%d")
    scene_date_prefix = date_obj.strftime("%Y%m%d")
    for candidate in SCENES_DIR.iterdir():
        if candidate.is_dir() and candidate.name.startswith(f"landsat_{scene_date_prefix}_"):
            return candidate
    raise FileNotFoundError(f"No scene directory found for {albedo_file.name}")


def recalculate(albedo_file: Path, dry_run: bool = False) -> bool:
    try:
        scene_dir = scene_dir_for_albedo_file(albedo_file)
        log.info("Scene for %s: %s", albedo_file.name, scene_dir.name)

        cube = load_scene_cube(scene_dir)
        required = ["blue", "red", "nir08", "swir16", "swir22"]
        missing = [b for b in required if b not in cube.bands()]
        if missing:
            log.error("Missing bands in %s: %s", scene_dir.name, missing)
            return False

        for band in required:
            arr = cube.get(band).values
            valid = arr[~np.isnan(arr)]
            if valid.size:
                log.info(
                    "  %s: min=%.4f max=%.4f mean=%.4f",
                    band,
                    valid.min(),
                    valid.max(),
                    valid.mean(),
                )

        cube = AlbedoCalculator(use_collection2=True, dark_pixel_correction=True).compute(cube)
        albedo = cube.get("albedo")
        if albedo is None:
            log.error("Albedo calculation failed for %s", scene_dir.name)
            return False

        values = albedo.values
        valid = values[~np.isnan(values)]
        if valid.size == 0:
            log.error("No valid albedo pixels for %s", scene_dir.name)
            return False
        log.info(
            "  Albedo: min=%.4f max=%.4f mean=%.4f",
            valid.min(),
            valid.max(),
            valid.mean(),
        )

        if dry_run:
            log.info("  [DRY RUN] Would overwrite: %s", albedo_file)
            return True

        from metric_et.output.writer import write_geotiff

        write_geotiff(
            str(albedo_file),
            albedo,
            cube,
            compression="LZW",
            nodata=np.nan,
            dtype="float32",
        )
        log.info("  Overwritten: %s", albedo_file)
        return True
    except Exception as exc:
        log.error("Failed for %s: %s", albedo_file, exc)
        import traceback

        log.error(traceback.format_exc())
        return False


def main():
    parser = argparse.ArgumentParser(description="Recalculate Albedo products from raw scenes")
    parser.add_argument("--max-scenes", type=int, default=None, help="Limit number of files")
    parser.add_argument("--dry-run", action="store_true", help="Do not write files")
    args = parser.parse_args()

    albedo_files = sorted(ALBEDO_DIR.glob("Albedo_*.tif"))
    log.info("Found %d albedo files", len(albedo_files))
    if args.max_scenes:
        albedo_files = albedo_files[: args.max_scenes]
        log.info("Limited to %d files", len(albedo_files))

    ok = 0
    failed = 0
    for albedo_file in albedo_files:
        if recalculate(albedo_file, dry_run=args.dry_run):
            ok += 1
        else:
            failed += 1

    log.info("DONE: %d ok, %d failed out of %d", ok, failed, len(albedo_files))


if __name__ == "__main__":
    main()
