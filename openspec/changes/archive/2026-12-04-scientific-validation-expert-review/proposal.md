# Change: scientific-validation-expert-review

**Change ID:** `scientific-validation-expert-review`
**Project:** CropStress Agent (`cropstress_agent/`)
**Status:** Proposed — implementation in progress (Phase 1 first)
**Priority:** High (scientific validity of the platform's core claims)
**Created:** 2026-12-02
**Full owner request:** `source-request.md` in this change folder (verbatim, binding).

## Why

The CropStress Agent platform currently violates several of the repository's
prime directives (AGENTS.md §1) in ways a thesis committee would reject:

1. **Pixel export fabricates ground truth.** `/api/export/pixels` converts a
   scene-level NDVI-deviation percentile into `healthy / low_stress /
   high_stress / uncertain` labels (`backend/app/api/__init__.py` ≈ L560–615).
   No expert ever asserted these classes; the export presents an algorithmic
   score as a verified crop-stress label — exactly what §14 of the request
   prohibits.
2. **QA is treated as a categorical demo convention.** The real Landsat
   Collection 2 `QA_PIXEL` band is a **bitmask** (fill, dilated cloud, cirrus,
   cloud, shadow, snow, clear, water + 2-bit confidence fields). The provider
   exports the raw bitmask but nothing decodes it; invalid observations are
   not excluded from statistics or exports.
3. **Calibration is implicit.** `read_band` unconditionally applies
   `arr * scale + offset`, with no unit-awareness, no double-scaling guard,
   no Collection 2 constants (SR: 2.75e-5 / −0.2; ST: 0.00341802 / +149.0 K),
   and no physical-range validation. Missing SWIR bands are silently replaced
   with zeros inside the export endpoint.
4. **Pixel coordinates are linearly interpolated from bounds**
   (`lon = west + (c+0.5)/W*(east-west)`) instead of using the affine
   transform — wrong for any projected/rotated grid, and `/api/inspect`
   inverts the same approximation for click → row/col.
5. **GeoMemory hardcodes `synthetic=True`** for every investigation
   (`agent/runner.py` L161) and the report generator hardcodes
   `"synthetic": True` (`agent/report.py` L182/193) — real-data
   investigations would be mislabeled, violating honest provenance.
6. **No meteorological context.** Crop-response interpretation without
   antecedent weather (precipitation, ET0, VPD over 3/7/14/30-day windows)
   is not defensible; there is no weather provider at all.
7. **No expert annotation channel.** The platform has no way for an
   authorized reviewer to record an observational interpretation (pixel or
   field, dated scope, revision history) independent of detection output.

## What Changes

Five incremental phases (per `source-request.md` §15 — explicitly **not** one
big refactor):

- **Phase 1 — Scientific integrity** (new `backend/app/science/` package):
  sensor-aware QA decoders (Landsat C2 `QA_PIXEL` bitwise with configurable
  masking; demo categorical and Sentinel-2 SCL conventions handled by their
  own decoders, never Landsat rules); explicit scale/offset calibration with
  double-scaling guard and physical-range validation; a versioned spectral
  index registry (NDVI, SAVI with configurable L, NDMI, NDWI-McFeeters, EVI,
  MSI) with NaN semantics — no fabricated zeros; affine-correct spatial
  helpers used by `/api/inspect` and exports; **pixel export redesign**:
  `label` is null unless an expert annotation exists, decoded QA columns,
  true pixel-center coordinates, windowed chunking, explicit truncation
  reporting, and a provenance sidecar.
- **Phase 2 — Weather**: `backend/app/weather/` Open-Meteo provider
  (Historical/Archive API primary, Forecast API only when explicitly needed),
  daily + hourly variables, unit normalization, disk cache, retries and
  rate-limit awareness, full retrieval provenance, graceful offline
  degradation, acquisition-date alignment with configurable antecedent
  windows (0/3/7/14/30 days), derived VPD marked as derived. Reanalysis
  values are never presented as field measurements.
- **Phase 3 — Expert inspection**: temporal inspection APIs
  (`/api/inspect/pixel/history`, `/api/inspect/field/history`) returning every
  observation with validity/QA flags plus aligned weather and detection
  evidence (patch granularity declared), and a frontend **Expert Inspection**
  workspace (map click → pixel or field → multi-variable time-series charts,
  weather comparison, anomaly evidence, annotation controls). Missing
  observations are shown as gaps, never interpolated.
- **Phase 4 — Annotations**: `backend/app/annotations/` SQLite store
  (append-only revisions, temporal + spatial scope, configurable
  observational label taxonomy, optional cause kept separate from label,
  confidence, annotator, dataset/feature version, status), REST CRUD,
  CSV/GeoJSON export, filtering, and QC fields. Field annotations never
  auto-propagate to pixels and vice versa.
- **Phase 5 — Reproducibility**: GeoMemory synthetic flag reflects the actual
  provider; investigations record dataset provenance; every export carries a
  provenance record (dataset, calibration, QA config, index versions,
  detection method/version, weather source, timestamp); validation workflow
  (`scripts/validate_real_dataset.py`) for the owner's METRIC archive
  (20–30 dates) producing machine-readable + human-readable reports.

Detection stays clustering-free (already true — the six methods are robust
statistics / IF / LOF / deviation paths) and this change adds an explicit
guard test that no clustering-based labeling exists or is introduced.

## Impact

- **Affected specs (new capabilities):** `cropstress-scientific-integrity`,
  `cropstress-weather-integration`, `cropstress-expert-inspection`,
  `cropstress-annotation-management`, `cropstress-provenance-reproducibility`
  (delta specs in this folder).
- **Affected code:** `cropstress_agent/backend/app/{science,weather,annotations}/`
  (new); `providers/geodataengine.py`, `providers/models.py`,
  `detection/indices.py` (becomes a compatibility re-export),
  `api/__init__.py` (inspect + export redesign, weather/annotation/inspection
  routes), `agent/runner.py`, `agent/report.py`, `memory/__init__.py`
  (dataset column), `config.py` (weather/QA settings); frontend
  `routes/expert/`, `routes/annotations/`, `lib/api.ts`, `lib/components/`.
- **Breaking changes (documented):** `/api/export/pixels` response drops
  `classes`/`thresholds` (fabricated labels) and gains `truncation`,
  `provenance`, `annotated_pixels`; the CSV schema changes; investigations
  gain a `dataset_json` column (additive SQLite migration).
- **Environment limits (reported verbatim):** the Arena sandbox has no METRIC
  archive and no network egress to `open-meteo.com`, so real-dataset
  validation (§10.3) and live weather smoke tests are **owner-gated**; they
  ship as runnable scripts + tasks, not as passed gates.
- **NOT affected:** detection method mathematics (scores unchanged), tile
  rendering pipeline, agent planner/tools semantics, `src/ssl_anomaly`
  thesis pipeline, locked splits/checkpoints.
