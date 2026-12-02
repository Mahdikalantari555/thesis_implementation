# Change: gde-roi-coverage-audit

**Change ID:** `gde-roi-coverage-audit`
**Project:** Thesis Implementation
**Status:** Proposed
**Priority:** High — blocks the next data-acquisition decision
**Research context:** Label-free SSL anomaly detection for sugarcane water-and-salinity
stress; ROI = `/home/mahdi/RS/Thesis/Data/RoI/Extent.geojson` (Khuzestan,
EPSG:4326), Landsat 8/9 C2 L2 archive 2013–2026.
**Base:** `main` @ `06512d3`
**Evidence date:** 2026-12-02

---

## Why

The owner needs a defensible answer to one question before acquiring new data:
**how many real satellite observations do we already have inside the study
extent from 2015 onward, and how many of them are cloud-free?** A quick shell
count is not enough: the GeoDataEngine adapter root currently exposes five 2013
scenes, while the raw METRIC scene archive holds 606 scenes, 543 of them from
2015 onward. Those numbers describe different archives and must never be
silently merged or presented as ROI coverage. The audit has to be repeatable,
ROI-scoped, QA-based, and explicit about provenance.

Weather is deliberately kept on a different path: the owner wants it fetched
online from Open-Meteo (small payload, fast), labelled as reanalysis, and never
mixed into satellite scene counts.

## What Changes

- Add a read-only CLI `scripts/audit_gde_coverage.py` with `--dry-run` (scene
  inventory + ROI footprint plan, **no raster reads**), `--source {gde,raw}`,
  `--roi`, `--start-date`, `--end-date`, weather option, and `--smoke`.
- Count cloud-free pixels inside the ROI from Landsat C2 `QA_PIXEL` bits
  0–5 (fill, dilated cloud, cirrus, cloud, cloud shadow, snow invalid; water
  remains valid). The exact rule is recorded in every report.
- Write per-scene and per-year summaries under `reports/audits/gde_roi_coverage/`:
  scene id, date, source, raster path, ROI pixel count, clear pixel count,
  clear fraction, status, plus a summary with date range, n scenes, n
  intersecting ROI, n with clear pixels, and wall time.
- Record provenance: ROI sha256, archive root + manifest sha256, git SHA,
  script SHA, QA rule, data source, generated-at. Zero coverage is reported as
  zero; absence is never replaced by an estimate.
- Add optional Open-Meteo archive retrieval for the ROI centroid with local
  cache, explicit units/model/timestamp/`source_kind: reanalysis`, and
  `weather: null` + machine-readable reason on network failure.
- Add unit tests for date parsing, QA decoding, ROI overlap, summary logic and
  weather provenance; a `--smoke` mode proves the raster chain end to end.
- Register this change in `openspec/changes/INDEX.md` and `todo.md`.

## Capabilities

### New Capabilities

- `roi-data-coverage-audit`: read-only, reproducible inventory and cloud-free
  coverage accounting for satellite scenes over a user-supplied ROI, with
  honest source separation and optional online weather provenance.

### Modified Capabilities

None. Existing `data-readiness` covers method readiness and phenology gates,
not scene-level ROI coverage; it is untouched.

## Impact

- **Affected code:** new `scripts/audit_gde_coverage.py` and
  `tests/unit/test_audit_gde_coverage.py` only. No changes to `src/ssl_anomaly/`,
  the platform, or the CropStress backend.
- **Data:** read-only on `Data/RoI/Extent.geojson`,
  `Data/Processed/cropstress_scenes/` (GeoDataEngine adapter root), and
  `Data/Metric/scenes/` (raw METRIC source). No writes under `Data/`.
- **Reports:** new JSON/CSV artifacts under `reports/audits/gde_roi_coverage/`.
- **Dependencies:** existing `geo` env only (`rasterio`, `geopandas`,
  `shapely`, `requests`, `tqdm` already installed). No new package.
- **Compute:** bounded, streaming per-scene windowed reads; no training, no
  full-scene rasters held in memory. The audit is expected to complete well
  within the 2-minute local-job limit; if measured otherwise it is handed to
  the owner as an exact command per AGENTS.md §7.
- **Claims:** this is data availability evidence (L0 provenance), not a model
  result and not stress ground truth.
