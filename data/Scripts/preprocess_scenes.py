"""
Preprocess Landsat scenes: cloud-mask check + thermal scaling → preprocessed folder.

Usage:
    python preprocess_scenes.py [--max-cloud 50]

Steps:
1. Read MTL.json cloud_cover and landsat:cloud_cover_land
2. Read QA_PIXEL and compute actual masked cloud coverage
3. Skip scenes where cloud > threshold (default 50%)
4. Copy scene to preprocessed/ (bands copied as-is)
5. Scale lwir11 to Kelvin if needed (detect by range: raw DN 40k+, Kelvin 200-350K)
"""

import argparse
import json
import rasterio
import numpy as np
from pathlib import Path
import shutil
import sys

sys.path.insert(0, 'D:/RS/Projects/metric')
from metric_et.preprocess.cloud_mask import CloudMasker

SCENES_DIR   = Path('D:/RS/Thesis/Data/Landsat/scenes/all')
PREPROC_DIR  = Path('D:/RS/Thesis/Data/Landsat/scenes/preprocessed')
THERMAL_SCALE = 0.00341802
THERMAL_OFFSET = 149.0


def get_cloud_info(scene_dir):
    mtl_path = scene_dir / "MTL.json"
    if not mtl_path.exists():
        return None, None
    with open(mtl_path) as f:
        mtl = json.load(f)
    mtl_cloud = float(mtl.get("cloud_cover", 100.0))
    props = mtl.get("properties", {})
    mtl_cloud_land = float(props.get("landsat:cloud_cover_land", 100.0))
    return mtl_cloud, mtl_cloud_land


def get_masked_cloud_coverage(scene_dir):
    qa_path = scene_dir / "qa_pixel.tif"
    if not qa_path.exists():
        return None
    with rasterio.open(str(qa_path)) as src:
        qa = src.read(1)
    import xarray as xr
    qa_da = xr.DataArray(qa, dims=['y', 'x'], name='qa_pixel')
    masker = CloudMasker(cloud_confidence_threshold=CloudMasker.CONFIDENCE_HIGH)
    cloud_mask = masker.create_mask(qa_da)
    total = cloud_mask.size
    clear = int(np.sum(cloud_mask))
    cloud_pct = ((total - clear) / total) * 100
    return cloud_pct, clear, total


def preprocess_scene(scene_dir, dst_dir):
    """Copy scene files and scale lwir11 to Kelvin if needed."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy all files except lwir11
    for f in scene_dir.iterdir():
        if f.name == "lwir11.tif":
            continue
        if f.is_file():
            shutil.copy2(f, dst_dir / f.name)
    
    # Handle lwir11
    src_lwir = scene_dir / "lwir11.tif"
    dst_lwir = dst_dir / "lwir11.tif"
    
    with rasterio.open(str(src_lwir)) as src:
        dn = src.read(1).astype(np.float32)
        profile = dict(src.profile)
    
    # Detect if already scaled (Kelvin range 200-350) vs raw DN (40k+)
    if dn.min() > 200 and dn.max() < 350:
        # Already in Kelvin - just copy
        tb = dn
        action = "copy"
    else:
        # Raw DN - apply thermal scaling
        tb = dn * THERMAL_SCALE + THERMAL_OFFSET
        action = "scale"
    
    profile["dtype"] = "float32"
    profile["nodata"] = np.nan
    
    with rasterio.open(str(dst_lwir), "w", **profile) as dst:
        dst.write(np.asarray(tb, dtype=np.float32), 1)
    
    return float(tb.min()), float(tb.max()), action


def main():
    parser = argparse.ArgumentParser(description="Preprocess Landsat scenes")
    parser.add_argument("--max-cloud", type=float, default=50.0,
                        help="Max cloud coverage % to include (default: 50)")
    args = parser.parse_args()
    
    PREPROC_DIR.mkdir(parents=True, exist_ok=True)
    
    scenes = sorted(SCENES_DIR.glob("landsat_*"))
    print(f"Found {len(scenes)} scenes\n")
    print(f"{'Scene':40s} {'MTL%':>6s} {'Land%':>6s} {'Masked%':>8s}  Action")
    print("-" * 75)
    
    processed = 0
    skipped_cloudy = 0
    skipped_error = 0
    
    for scene_dir in scenes:
        mtl_cloud, mtl_cloud_land = get_cloud_info(scene_dir)
        
        if mtl_cloud is None:
            print(f"{scene_dir.name:40s}  SKIP (no MTL)")
            skipped_error += 1
            continue
        
        actual_cloud, clear, total = get_masked_cloud_coverage(scene_dir)
        
        if actual_cloud is None:
            print(f"{scene_dir.name:40s}  SKIP (no QA)")
            skipped_error += 1
            continue
        
        status = "COPY+SCALE" if actual_cloud <= args.max_cloud else "SKIP"
        print(f"{scene_dir.name:40s}  {mtl_cloud:5.1f}%  {mtl_cloud_land:5.1f}%  {actual_cloud:5.1f}%  {status}")
        
        if actual_cloud <= args.max_cloud:
            try:
                tb_min, tb_max, action = preprocess_scene(scene_dir, PREPROC_DIR / scene_dir.name)
                print(f"  → {action}: {tb_min:.1f}K - {tb_max:.1f}K")
                processed += 1
            except Exception as e:
                print(f"  ✗ Error: {e}")
                skipped_error += 1
        else:
            skipped_cloudy += 1
    
    print("\n" + "=" * 75)
    print(f"Included:     {processed}")
    print(f"Skipped (cloudy >{int(args.max_cloud)}%): {skipped_cloudy}")
    print(f"Skipped (error): {skipped_error}")
    print(f"Total:        {len(scenes)}")
    print(f"Output:       {PREPROC_DIR}")


if __name__ == "__main__":
    main()
