import sys
sys.path.insert(0, r"D:\RS\Projects\metric")

from metric_et.io import LandsatReader
from metric_et.preprocess.cloud_mask import CloudMasker
import geopandas as gpd
import numpy as np
from pathlib import Path

scene_dir = Path(r"D:\RS\Thesis\Data\Landsat\scenes\landsat_20130518_165_039")
roi_path = Path(r"D:\RS\Thesis\Data\RoI\Extent.geojson")

print(f"Scene: {scene_dir.name}")
print()

# Load scene
reader = LandsatReader()
cube = reader.load(str(scene_dir))
print(f"Bands: {list(cube.bands())}")
print(f"Shape: {cube.get('blue').shape}")
print()

# Load ROI
roi_gdf = gpd.read_file(roi_path)
print(f"ROI CRS: {roi_gdf.crs}")
print(f"ROI bounds: {list(roi_gdf.total_bounds)}")
print()

# Check qa_pixel before clipping
qa = cube.get('qa_pixel')
print(f"QA Pixel shape: {qa.shape}")
print(f"QA values range: {int(qa.min())} - {int(qa.max())}")
print(f"QA unique values (first 20): {np.unique(qa.values)[:20]}")
print()

# Create mask WITHOUT clipping
masker = CloudMasker(
    cloud_confidence_threshold=CloudMasker.CONFIDENCE_HIGH,
    dilate_pixels=3,
    include_snow=False,
    include_water=True,
)
full_mask = masker.create_mask(qa)
total = full_mask.size
masked = int(np.sum(full_mask))
print(f"FULL scene (no clip):")
print(f"  Total pixels: {total}")
print(f"  Masked (cloud/water): {masked} ({masked/total*100:.1f}%)")
print()

# Now clip to ROI
roi_geom = roi_gdf.geometry.iloc[0]
clipped_qa = qa.rio.clip([roi_geom], crs=qa.rio.crs, drop=False)
print(f"Clipped QA shape: {clipped_qa.shape}")
print(f"Clipped QA valid (non-nan): {np.sum(~np.isnan(clipped_qa.values))}")

# Apply mask to clipped
clipped_mask = masker.create_mask(clipped_qa)
total_clip = clipped_mask.size
masked_clip = int(np.sum(clipped_mask))
print(f"\nCLIPPED scene:")
print(f"  Total pixels: {total_clip}")
print(f"  Masked: {masked_clip} ({masked_clip/total_clip*100:.1f}%)")
print()

# Check what the mask actually marks
unique_vals = np.unique(full_mask)
print(f"Full mask unique values: {unique_vals}")
print(f"Mask True count in full: {np.sum(full_mask)}")
