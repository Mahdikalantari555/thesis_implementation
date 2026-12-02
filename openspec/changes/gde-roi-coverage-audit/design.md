# Design — gde-roi-coverage-audit

Status: proposed (2026-12-02). Facts below were verified on this machine by
directory counts, `rasterio` inspection and `sha256sum`; they are not estimates.

## 1. Verified archive state

| Item | Verified value |
|---|---|
| ROI | `/home/mahdi/RS/Thesis/Data/RoI/Extent.geojson`, 1 polygon, WGS84, sha256 `660eb13e…` |
| GeoDataEngine root | `/home/mahdi/RS/Thesis/Data/Processed/cropstress_scenes` (from `cropstress_agent/.env`) |
| GDE scenes | 5 directories, all 2013 (`2013-03-30` … `2013-06-03`), symlinked band rasters |
| GDE manifest | `n_scenes: 5`, sha256 `61d5bb03…`; no products directory |
| Raw METRIC archive | `/home/mahdi/RS/Thesis/Data/Metric/scenes`, 606 scene directories |
| Raw scenes 2015+ | 543 by directory-year count (2015:29, 2016:38, …, 2026:48) |
| QA raster probe | `landsat_20160126_166_038/qa_pixel.tif`: 496×472, EPSG:32639, float64, values 21824 (clear, 233,063 px), 21952 (clear water), 22080, 23888, 30048 (snow) |

Both archives are read-only inputs. The GDE root is a symlink bridge over a
five-scene subset of the raw archive; it is **not** a complete download. The
audit therefore reports each source separately and never implies that 543 raw
scenes are available through the adapter.

## 2. CLI contract

```
scripts/audit_gde_coverage.py \
  --roi /home/mahdi/RS/Thesis/Data/RoI/Extent.geojson \
  --source gde|raw \
  --start-date 2015-01-01 [--end-date 2026-12-31] \
  [--dry-run] [--weather] [--smoke] [--limit N] \
  --out-dir reports/audits/gde_roi_coverage
```

- Defaults: `--source gde`, `--start-date 2015-01-01`, `--end-date` open ended,
  GDE root from `GEO_DATA_ENGINE_ROOT` / `cropstress_agent/.env`, raw root
  fixed to `Data/Metric/scenes`.
- `--dry-run` writes only `dry_run_plan.json` and prints counts; no
  `rasterio.read()` on pixel data.
- `--smoke` forces `--limit 3` and a deterministic scene order (sorted by id).
- Exit codes: 0 complete (including zero coverage), 2 bad input/missing ROI,
  3 smoke assertion failure, 4 write failure. Network failure is not an audit
  failure; it only nulls the weather block.

## 3. Date and scene discovery

1. Enumerate immediate subdirectories of `<root>/scenes`.
2. Prefer `MTL*.json` `datetime[:10]`; then a `YYYY-MM-DD` directory name; then
   a compact `YYYYMMDD` segment (raw names `landsat_YYYYMMDD_PP_RRR`).
3. Store `date_status` = `mtl` | `dirname` | `name_segment` | `unparseable`.
   Unparseable scenes are listed but excluded from the date-filtered set.
4. Filter by `start_date <= date <= end_date`; sort by date then scene id.

## 4. ROI geometry and pixel accounting

- Load ROI with `geopandas.read_file`; require exactly one non-empty polygon,
  record its sha256 and WGS84 bounds.
- For each candidate scene, resolve the QA raster path (`qa_pixel.tif` for
  raw/GDE Landsat C2 L2; alias `qa.tif` accepted). Open with `rasterio`,
  transform the ROI to the raster CRS, test polygon/bounds intersection.
- For intersecting scenes, compute the integer window from the ROI bounds,
  read QA once with `rasterio.read(1, window=..., masked=False)`, and build an
  in-window ROI mask with `rasterio.features.geometry_mask`.
- Decode clear mask as `(qa.astype(uint32) & 0b111111) == 0` (bits 0–5 all
  clear). Bit 7 (water) is intentionally not excluded. Confidence bits 8–13
  are recorded as a diagnostic histogram but do not override the condition
  bits; this matches the standard C2 `QA_PIXEL` convention and the observed
  clear value 21824.
- Counts per scene: `roi_pixels`, `clear_pixels`, `cloud_or_invalid_pixels`,
  `clear_fraction` (null when `roi_pixels == 0`), `qa_values_top`, `status`.
  Pixel area is derived from the affine transform; no hard-coded 30 m.
- Non-intersecting scenes are recorded with `status: outside_roi` and zero ROI
  pixels; they are counted in inventory but never in clear totals.

## 5. Reports

`dry_run_plan.json`: ROI sha, source/root, date filter, scene list with
date/date_status/raster path/intersects flag, counts, wall time.

`per_scene.csv`: one row per scene with all per-scene fields above.

`summary.json`: `data_source`, root, ROI sha, manifest sha, git sha, script
sha, date range, QA rule string, `n_scenes_in_range`, `n_intersecting_roi`,
`n_with_clear_pixels`, `total_clear_pixels`, `clear_fraction_by_year`,
`n_unmaskable`, wall time, generated_at, output paths, `absence_reason` when
zero. A companion `report.md` restates the same numbers in prose for the
owner; it is generated from `summary.json`, not typed by hand.

## 6. Weather (optional, online)

The audit calls `https://archive-api.open-meteo.com/v1/archive` with the ROI
centroid, requested date range, daily `temperature_2m_max`,
`temperature_2m_min`, `precipitation_sum`, `et0_fao56` and
`timezone=Asia/Tehran`. A small `requests` call is used directly in the audit
script; the canonical CropStress provider (`app.weather.openmeteo`) remains
the production path and is not modified by this change. This avoids coupling
a root-level audit script to the backend package.

Every response is cached by normalized request key under
`reports/audits/gde_roi_coverage/.weather_cache/` with the original retrieval
timestamp. Provenance fields: endpoint, coordinates, dates, timezone, model,
variables with units, retrieval timestamp, `source_kind: reanalysis`,
`derived` flags for any computed quantity. On HTTP error or timeout, weather
is `null` with `reason` and the satellite audit still completes. No
interpolation, forecast fallback or fabricated weather values.

## 7. Tests and gates

- Unit tests (`tests/unit/test_audit_gde_coverage.py`): date parsing from MTL
  and three name forms; QA bit decode on a small synthetic array (21824 clear,
  30048 invalid, 21952 clear water); ROI window creation on a tiny GeoTIFF;
  summary aggregation with zero coverage; weather provenance/failure with a
  stubbed HTTP function.
- Gates before any handover: unit tests pass; `--smoke` passes with finite
  non-negative counts; `--dry-run` output read and compared with the verified
  five-scene inventory; full audit output read and checked against summary.
- Long-job rule: the full 543-scene raw-source audit is bounded and streamed;
  if measured beyond ~2 minutes it is handed to the owner with the exact
  command rather than launched as an unattended run.

## 8. Out of scope

- No GEE/`ee` Python dependency (not installed on this machine); GeoDataEngine
  here means the filesystem archive consumed by the existing adapter.
- No cloud masking of reflectance bands, no compositing, no new processed
  data products, no training or model claims.
- No modification of `Data/`, `src/ssl_anomaly/`, the platform or the backend.
- No claim above data-availability provenance (L0); cloud-free availability is
  not evidence of absence of stress or of scene usability for a given model.
