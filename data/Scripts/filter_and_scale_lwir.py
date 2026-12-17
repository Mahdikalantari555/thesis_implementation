"""
Filter Landsat scenes by cloud cover and scale thermal bands to Kelvin.

Usage:
    python filter_and_scale_lwir.py [--max-cloud 50] [--dry-run]

Steps:
1. Read MTL.json cloud_cover and landsat:cloud_cover_land
2. Read QA_PIXEL band and compute actual cloud coverage (mask clear pixels)
3. Skip scenes where masked cloud cover > threshold (default 50%)
4. Scale lwir11 DN to Kelvin using: TB_K = DN * 0.00341802 + 149.0
5. Write scaled float32 back to lwir11.tif (overwrites original)
"""

import argparse
import json
import rasterio
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, 'D:/RS/Projects/metric')
from metric_et.preprocess.cloud_mask import CloudMasker

LANDSAT_DIR = Path('D:/RS/Thesis/Data/Landsat/scenes/all')
SCALE = 0.00341802
OFFSET = 149.0


def get_cloud_info(scene_dir):
    """Get cloud coverage from MTL.json."""
    mtl_path = scene_dir / "MTL.json"
    if not mtl_path.exists():
        return None, None
    
    with open(mtl_path) as f:
        mtl = json.load(f)
    
    mtl_cloud = float(mtl.get("cloud_cover", 100.0))
    props = mtl.get("properties", {})
    mtl_cloud_land = float(props.get("landsat:cloud_cover_land", 100.0))
    
    return mtl_cloud, mtl_cloud_land


def get_actual_cloud_coverage(scene_dir):
    """Compute actual cloud coverage from QA_PIXEL band after masking."""
    qa_path = scene_dir / "qa_pixel.tif"
    if not qa_path.exists():
        return None
    
    with rasterio.open(str(qa_path)) as src:
        qa = src.read(1)
    
    # Create DataArray for cloud mask
    import xarray as xr
    qa_da = xr.DataArray(qa, dims=['y', 'x'], name='qa_pixel')
    
    masker = CloudMasker(cloud_confidence_threshold=CloudMasker.CONFIDENCE_HIGH)
    cloud_mask = masker.create_mask(qa_da)
    
    total = cloud_mask.size
    clear = np.sum(cloud_mask)
    cloud_pct = ((total - clear) / total) * 100
    
    return cloud_pct, clear, total


def scale_lwir(scene_dir):
    """Scale lwir11 DN to Kelvin and write back."""
    lwir_path = scene_dir / "lwir11.tif"
    if not lwir_path.exists():
        return False, 0, 0
    
    with rasterio.open(str(lwir_path)) as src:
        dn = src.read(1).astype(np.float32)
        profile = dict(src.profile)
    
    tb = dn * SCALE + OFFSET
    
    profile["dtype"] = "float32"
    profile["nodata"] = np.nan
    
    with rasterio.open(str(lwir_path), "w", **profile) as dst:
        dst.write(np.asarray(tb, dtype=np.float32), 1)
    
    return True, float(tb.min()), float(tb.max())


def main():
    parser = argparse.ArgumentParser(description="Filter and scale Landsat thermal bands")
    parser.add_argument("--max-cloud", type=float, default=50.0,
                        help="Max cloud coverage % to process (default: 50)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without modifying files")
    args = parser.parse_args()
    
    scenes = sorted(LANDSAT_DIR.glob("landsat_*"))
    print(f"Found {len(scenes)} scenes\n")
    print(f"{'Scene':40s} {'MTL%':>6s} {'Land%':>6s} {'Masked%':>8s}  Action")
    print("-" * 75)
    
    processed = 0
    skipped_cloudy = 0
    skipped_other = 0
    
    for scene_dir in scenes:
        mtl_cloud, mtl_cloud_land = get_cloud_info(scene_dir)
        
        if mtl_cloud is None:
            print(f"{scene_dir.name:40s}  {'N/A':>6s}  SKIP (no MTL)")
            skipped_other += 1
            continue
        
        actual_cloud, clear, total = get_actual_cloud_coverage(scene_dir)
        
        if actual_cloud is None:
            print(f"{scene_dir.name:40s}  {mtl_cloud:5.1f}%  {mtl_cloud_land:5.1f}%  SKIP (no QA)")
            skipped_other += 1
            continue
        
        status = "SCALE" if actual_cloud <= args.max_cloud else "SKIP"
        print(f"{scene_dir.name:40s}  {mtl_cloud:5.1f}%  {mtl_cloud_land:5.1f}%  {actual_cloud:5.1f}%  {status}")
        
        if actual_cloud <= args.max_cloud:
            processed += 1
            if not args.dry_run:
                success, tb_min, tb_max = scale_lwir(scene_dir)
                if success:
                    print(f"  → Scaled to Kelvin: {tb_min:.1f}K - {tb_max:.1f}K")
                else:
                    print(f"  ✗ Failed to scale")
        else:
            skipped_cloudy += 1
    
    print("\n" + "=" * 75)
    print(f"Processed:  {processed}")
    print(f"Skipped (cloudy): {skipped_cloudy}")
    print(f"Skipped (other): {skipped_other}")
    print(f"Total: {len(scenes)}")


if __name__ == "__main__":
    main()
