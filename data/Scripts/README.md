# Data/Scripts — legacy data-preparation utilities (index)

These 22 scripts + notebooks are the **original data-preparation pipeline** that
produced `Data/Metric/` and `Data/Processed/` (Landsat downloads, METRIC runs,
scene organization, ET interpolation). They are **one-shot, historical** tools:
the live implementation lives in `thesis_implementation/` (see
`thesis_implementation/scripts/README` entries in AGENTS.md §4 and the
`ssl_anomaly` package).

Reorganization of this folder was **deferred** (openspec change
`train-and-finalize-main-architecture`, task 5b.5). Until it happens, use this
index.

## Index

| File | Purpose (one line) |
|---|---|
| `check_qa.py` | QA checks on downloaded scenes |
| `cleanup_bad_dates.py` | Fix mis-dated scene folders |
| `compute_means.py` | Per-scene aggregate statistics |
| `create_visualizations.py` | Static figures for data QA |
| `debug_cloud_mask.py` | Cloud-mask debugging helper |
| `download_landsat_pc.py` | Landsat 8/9 downloads (Planet Compute / AWS) |
| `download_sentinel2_pc.py` | Sentinel-2 downloads |
| `filter_and_scale_lwir.py` | LWIR band filtering + scaling to LST |
| `find_clear_scenes.py` | Scene shortlist by cloud coverage |
| `interpolate_et_clean.py` | Daily ETa/CWSI interpolation (clean rebuild) |
| `interpolate_et_from_work.py` | Daily interpolation from working dir |
| `interpolate_et_full_range.py` | Full-range interpolation pass |
| `interpolate_et_products.py` | ET product interpolation (v1) |
| `interpolate_et_products_v2.py` | ET product interpolation (v2, current artifacts) |
| `landsat_to_hf.ipynb` | Landsat → HuggingFace-style arrays (exploratory) |
| `organize_by_index.py` | Sort scene rasters by band index |
| `organize_products.py` | Product folder organization |
| `preprocess_scenes.py` | Scene preprocessing before METRIC |
| `recalculate_albedo.py` | Albedo recomputation |
| `reorganize_sentinel2_by_year.ipynb` | Sentinel-2 per-year organization |
| `run_metric_workflow_local.py` | Local METRIC end-to-end driver |
| `sentinel2_to_hf.ipynb` | Sentinel-2 → arrays (exploratory) |

## Current Sentinel-2 downloader

The legacy `download_sentinel2_pc.py` remains a historical utility. The current GeoDataEngine-based interactive Sentinel-2 L2A downloader is maintained at [`scripts/download_sentinel2_interactive.py`](../../scripts/download_sentinel2_interactive.py); it screens ROI pixels from SCL before presenting a terminal selection list.

## Notes

- Nothing in here is imported by `thesis_implementation/`; treat as archived
  pipeline code.
- The canonical processed outputs consumed by training are
  `Data/Processed/satellite/stats.zarr`, `Data/Metric/products/` (+ `interpolation/`),
  and `Data/RoI/Farms.geojson` — see `Data/README.md` and `DATA_SUMMARY.md`.
