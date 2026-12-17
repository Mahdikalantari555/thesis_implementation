# Design: Interactive Sentinel-2 L2A Download

## Workflow

1. Load and validate the ROI, dissolve its geometries, and transform it to EPSG:4326.
2. Search MPC `sentinel-2-l2a` through GeoDataEngine with STAC cloud metadata filtering effectively disabled.
3. Require the scene footprint to cover the full ROI geometry.
4. Sign each candidate item and read only its SCL COG window. Rasterize the ROI on the SCL grid and calculate statistics only for ROI pixel centres.
5. Qualify a scene when SCL cloud/shadow/cirrus/snow classes occupy no more than the configured threshold (default 20%), and SCL nodata (0) and defective/saturated (1) fractions are both zero.
6. Display qualifying scene rows and wait for an explicit selection and confirmation.
7. Download selected items through GeoDataEngine's native multi-band downloader. Sentinel-2 asset-window reads run concurrently by default (four workers, configurable through `download_workers`); output writing and shared metadata updates remain deterministic in the caller thread. The fetcher explicitly selects the red array for valid-pixel coverage checks without using NumPy arrays as booleans. Use a unique directory per acquisition date, MGRS tile, and item suffix to avoid same-date tile collisions.

## SCL Interpretation

- Cloud/shadow/snow flags: classes 3 (cloud shadow), 8 (medium-probability cloud), 9 (high-probability cloud), 10 (thin cirrus), and 11 (snow/ice).
- Nodata: class 0.
- Defective/saturated: class 1.
- Classes 2, 4, 5, 6, and 7 are not counted as cloud flags in this screening policy.
- The reported cloud fraction is derived from SCL pixels inside the ROI, not STAC `eo:cloud_cover`.

The 20% threshold is an operational scene-selection rule, not a physical or agronomic stress threshold. SCL is a categorical QA product and its commission/omission errors remain possible.

## Outputs

- `screening_report.csv`: all fully covering candidates, including rejected scenes and screening errors.
- `download_manifest.csv`: selected-scene download status and output paths.
- `run_summary.json`: counts, selected dates, QA policy, and output references.
- Each downloaded scene contains GeoDataEngine band GeoTIFFs, `MTL.json`, and ROI sidecar.

## Safety and Failure Handling

- No reflectance bands are read during screening.
- Existing complete outputs are skipped; incomplete non-empty output directories are preserved and cause an explicit error.
- A failed download is recorded and its newly created scene directory is removed to avoid leaving misleading partial scenes.
- STAC cloud cover is informational only.
