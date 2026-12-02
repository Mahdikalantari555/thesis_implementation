# Design — scientific-validation-expert-review

Constraints from `source-request.md` (binding) and AGENTS.md: CPU-only,
no deep learning, no clustering in detection/labeling, NaN over fabrication,
honest provenance, modular providers, windowed raster access.

## D1 — `app/science/` package layout

```
backend/app/science/
  __init__.py
  qa.py           # QA conventions + decoders + configurable masking
  calibration.py  # scale/offset, unit-aware validation, C2 constants
  indices.py      # versioned index registry (single source of truth)
  spatial.py      # affine <-> lon/lat, grid validation helpers
```

`detection/indices.py` is kept as a thin compatibility re-export so the
detection engine, tile renderer, and provider computed-bands keep working
without a big-bang refactor.

### D1.1 QA is convention-based, never sensor-guessed per band

A `QAConvention` registry maps a convention id → decoder:

| id | data | semantics |
|---|---|---|
| `landsat_c2_qa_pixel` | Landsat Collection 2 Level-2 `QA_PIXEL` (uint16 bitmask) | bitwise decode (below) |
| `demo_categorical` | synthetic demo generator (`qa` uint8) | 0=clear, 1=cloud, 2=missing, 3=water/road |
| `sentinel2_scl` | Sentinel-2 `SCL` (uint8 categorical) | class codes; **never** bitwise Landsat rules |
| `none` | no QA band | everything valid except NaN/nodata |

The convention is resolved per scene, in order: explicit manifest/metadata
(`qa_convention`), provider configuration (`QA_CONVENTION` env / Settings),
then a declared default per provider class (`mock` → `demo_categorical`,
`geodataengine` → `landsat_c2_qa_pixel` when a `QA_PIXEL`-style band with
unit `qa_bitmask` or filename `QA_PIXEL`/`qa_pixel` is present, else `none`).
Resolution result + parameters are recorded in `SceneQuality.qa` metadata so
every consumer and export can cite it.

### D1.2 Landsat C2 QA_PIXEL bit layout (implemented in `qa.py`)

Bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow,
6 clear, 7 water; confidence pairs (2-bit each, 00=none 01=low 10=medium
11=high): 8–9 cloud, 10–11 shadow, 12–13 snow, 14–15 cirrus.
`decode_qa_pixel(arr)` returns a dict of boolean arrays + 4 confidence-level
arrays; `QAMaskConfig` selects which conditions invalidate a pixel
(default: fill, dilated_cloud, cirrus, cloud, cloud_shadow, snow + confidence
threshold `>= medium` for cloud/shadow/cirrus). Water is **not** invalid by
default (it is a valid observation of a non-field surface; field masks handle
exclusion) but is configurable. `valid_mask()` returns the boolean array and
`mask_metadata()` returns the decision record for provenance.

### D1.3 Calibration: never scale twice, never scale floats silently

`apply_calibration(arr, band_info, source_dtype)`:

- nodata → NaN **first** (on raw DN values, before scaling).
- scale/offset are applied only when the *source* dtype is integer (DN
  storage) **or** metadata explicitly declares `calibrated: false`. Float
  rasters are assumed physically calibrated; if they carry a non-unit
  scale tag the mismatch is recorded as a validation problem, not applied.
- Landsat C2 defaults when no tags/manifest are present and the scene is
  declared `landsat_c2_level2`: SR bands `scale=2.75e-5, offset=-0.2`,
  ST band `scale=0.00341802, offset=149.0` (Kelvin). QA bands are never
  scaled.
- `validate_band(arr, unit)` range checks (reflectance ∈ [−0.2, 1.6] with
  out-of-range fraction reported; index ∈ [−1, 1] (SAVI/EVI wider, per
  definition); LST ∈ [150, 400] K) → list of problems; problems surface in
  scene metadata and provenance, they do not raise on read (fail-soft for
  browsing, fail-hard exports record them).

### D1.4 Index registry v2

Each entry: `name, version, formula, required_bands, optional_bands,
valid_range, assumptions, missing_data, fn`. Semantics: any NaN input or
denominator < eps → NaN (never 0, never clip-fill). Finite results are
clipped only to the definition's mathematical range. Registry: NDVI v1.0,
SAVI v1.1 (`L` parameter, default 0.5, formula `(1+L)(NIR−R)/(NIR+R+L)`),
NDMI v1.0, NDWI v1.0 = **McFeeters** `(G−NIR)/(G+NIR)` (documented choice;
Gao `(NIR−SWIR1)/(NIR+SWIR1)` ships as `ndwi_gao`), EVI v1.0
(`2.5(NIR−R)/(NIR+6R−7.5B+1)`, requires blue), MSI v1.0 (`SWIR1/NIR`).
Unit tests pin exact numeric values.

### D1.5 Spatial correctness

`spatial.py` provides `pixel_center(transform, row, col)` (affine
`(col+0.5, row+0.5)` — the true pixel center, not bounds interpolation),
`lonlat_to_pixel(transform, crs, lon, lat)` (inverse transform, floor, bounds
check), and `reproject_lonlat(...)` via pyproj when the scene CRS ≠ EPSG:4326.
`/api/inspect`, the pixel export, and the new history endpoints all use these;
the old bounds-interpolation math is deleted. Field rasterization already
reprojects geometry to the scene CRS (kept); a regression test pins that
field mask numbering is stable (sorted field ids, not GeoJSON feature order —
the adapter switches to sorting `list_fields()` by id before numbering).

## D2 — Weather provider (`app/weather/`)

```
backend/app/weather/
  base.py         # WeatherProvider ABC + WeatherSeries/Provenance models
  openmeteo.py    # Open-Meteo implementation (httpx), disk cache, retries
  aggregation.py  # acquisition-date alignment + antecedent windows + VPD
```

- Endpoints: Archive API `https://archive-api.open-meteo.com/v1/archive`
  (historical, default; `ERA5` etc. via `models` parameter recorded in
  provenance) and Forecast API `https://api.open-meteo.com/v1/forecast`
  (only for dates within the recent forecast window, flagged
  `source_kind="forecast"` vs `"reanalysis"`).
- Daily variables (default set): `temperature_2m_min/max/mean,
  precipitation_sum, relative_humidity_2m_mean, dew_point_2m_mean,
  wind_speed_10m_max, shortwave_radiation_sum,
  et0_fao_evapotranspiration`. Hourly RH/dewpoint are aggregated to daily
  means client-side when the daily variable is unavailable for the chosen
  model; aggregation is recorded (`aggregation: hourly→daily mean`).
- VPD is derived (Tetens/Magnus saturation vapour pressure + RH), marked
  `derived: true`, never labeled observed.
- Cache: JSON files under `settings.cache_dir/weather/`, key =
  sha256(normalized request incl. rounded coordinates, variable list, model,
  timezone, endpoint). Cache-first with `max_age_days` (default 7 for
  reanalysis, which is stable); on network failure serve stale cache with
  `stale: true`; with no cache → raise `WeatherUnavailableError`, which the
  API converts into `weather: null + reason` (never a 5xx that blocks the
  app).
- Retries: exponential backoff (3 tries), 429/5xx retry-aware, total timeout
  from Settings. Tests inject `httpx.MockTransport` — the suite never
  touches the network.

## D3 — Annotation store (`app/annotations/`)

SQLite in the same `settings.db_path` (single GeoMemory file, new tables;
additive migration guarded by `CREATE TABLE IF NOT EXISTS`):

- `annotations`: id (`ANN-YYYYMMDD-XXXXXX`), entity_type (`pixel|field`),
  field_id, pixel_row, pixel_col, lon, lat, date_start, date_end (null =
  whole history), label, cause (null), confidence, notes,
  evidence_refs_json, annotator, status (`draft|submitted|reviewed|revoked`),
  reviewer, review_comment, dataset_version, feature_version, created_at,
  updated_at, current_revision.
- `annotation_revisions`: append-only (annotation_id, revision_no,
  payload_json snapshot, editor, comment, created_at). Every create/update
  writes a revision; nothing is overwritten.
- Taxonomy lives in code + Settings override (`ANNOTATION_LABELS`):
  default observational labels `normal, growth_anomaly,
  possible_vegetation_stress, severe_growth_anomaly, uncertain,
  not_assessable`; optional causes `water_related, salinity_related,
  nutrient_related, disease_related, pest_related,
  mechanical_management_related, unknown`. Cause is never required; labels
  are observational interpretations, not causal diagnoses (enforced by copy
  and by keeping `cause` a separate column).
- Matching for export/inspection: pixel annotations match on exact
  (field_id?, row, col, date scope); field annotations match on (field_id,
  date scope) and are reported with `scope="field"` so consumers can see a
  pixel row's label did **not** come from a pixel-level judgment. No
  automatic propagation in either direction.

## D4 — Expert inspection APIs

- `GET /api/inspect/pixel/history?lon=&lat=&variables=...` → for every scene
  date: row/col (affine), per-band calibrated values, index values (computed
  on the fly when sources exist), LST, QA decode summary (valid, cloud,
  shadow, …), field_id, plus `evidence` (detection region/tracklet
  overlapping the pixel, and the containing 8-px patch's method ranks with
  `granularity: "patch"` declared) and optional `weather` windows.
- `GET /api/inspect/field/history?field_id=&variables=...` → per-date
  aggregates over valid field pixels only (n_valid, mean/min/max/p10/p90 per
  variable, cloud fraction), field-level anomaly regions/tracklets,
  annotations for the field, optional weather at the field centroid (or
  configured representative point).
- Values are never interpolated across missing dates; the series carries an
  explicit `observations[]` list with `null`s and `valid` flags so the UI can
  render gaps and cloud markers.

## D5 — Pixel export redesign

`GET /api/export/pixels?date=&field_id=&max_pixels=&include_unannotated=`

- Vectorized per row-block (chunked windows, no full-scene Python loops,
  bounded memory), exact affine pixel-center coordinates (lon/lat + scene-CRS
  x/y + CRS string + row/col + field_id + date).
- Columns: calibrated bands (`blue..swir2` explicit names, `lst_kelvin`),
  derived indices with version suffix in provenance (`ndvi, savi, ndmi,
  ndwi, evi, msi` — present only when source bands exist), QA raw value +
  decoded flags + `observation_valid`, anomaly score columns **only from the
  detection engine** (patch-level method ranks intersecting the pixel,
  `detection_method` recorded; null when unavailable — never a fabricated
  scene-level z), `label` (expert annotation or **null**),
  `label_source` (`expert_pixel|expert_field|null`), `label_confidence`,
  `annotation_id`.
- Truncation: `truncated: bool`, exact exported row range/extent, and
  `max_pixels` echoed — no silent omission.
- Provenance sidecar `<fname>.provenance.json` (dataset id, scene, provider,
  calibration records, QA convention + mask config, index versions, detection
  method/version or null, weather none, annotation store version, timestamp,
  code version) referenced in the response.

## D6 — GeoMemory / investigation provenance fixes

- `AgentRunner.run`: `synthetic=ctx.provider.provider_info().synthetic`
  (was hardcoded `True`).
- `ReportGenerator`: `"synthetic"` fields derived from the persisted
  investigation / provider info (was hardcoded `True`); disclaimer text
  branches real vs synthetic (real data gets the statistical-deviation
  disclaimer without the synthetic-demo sentence).
- `investigations` gains `dataset_json` (provider name, root, dataset_id,
  synthetic flag, scene count at run time) — links investigation → dataset;
  memory_records already link field/date/region/source refs.
- Vision prompt text stops asserting "SYNTHETIC demo imagery" when the
  provider is real (template parameterized by the provider flag).

## D7 — Validation workflow (owner-gated)

`cropstress_agent/scripts/validate_real_dataset.py --root <GeoDataEngine>
--fields <geojson> --dates N --out reports/validation/`: runs scene
discovery → band read → calibration ranges → alignment → QA mask fractions →
index ranges → field aggregation → pixel selection round-trip → export
correctness on a sample, plus timing/RAM (`resource.getrusage`) → writes
`validation_report.json` + `validation_summary.md`. Sandbox-runnable against
the synthetic demo tree as a *self-test* (marked `dataset_kind: synthetic`),
and against the METRIC archive only on the owner's machine. Passing software
tests is never reported as scientific validation (§10.3 of the request).

## D8 — Frontend (Phase 3/4 UI)

New SvelteKit routes: `expert/` (primary manual-review workspace: MapLibre
map with pixel/field click modes, layer switcher incl. NDVI/NDMI/LST/anomaly
tiles, right-hand panel with variable-toggled SVG time-series charts,
weather comparison strip, evidence list, annotation form + entity annotation
history) and `annotations/` (management table: filters, status/review
actions, CSV/GeoJSON export links). Nav extended in `+layout.svelte`.
No chart library added — a small dependency-free SVG chart component keeps
the bundle light and CPU-friendly. All data via the typed `lib/api.ts`
client; UI copy states anomaly scores are not labels and weather is
reanalysis (not field measurements).

## D9 — Testing strategy

- Unit: QA bit decoding (known bitmasks), mask config, convention routing
  (SCL never gets Landsat rules), calibration (C2 constants, double-scale
  guard, nodata-first, float passthrough), indices (pinned numeric examples,
  NaN propagation, EVI/MSI/SAVI-L), spatial (affine round-trip vs the old
  interpolation on a rotated grid), weather aggregation/windows/VPD/cache/
  degradation (MockTransport), annotations (CRUD, revisions, scope matching,
  exports), no-clustering guard (grep-level + engine method audit).
- API/integration: export contract (null labels, truncation, provenance
  sidecar, annotated join), inspect history endpoints, weather endpoints
  degraded mode, runner synthetic flag with a non-synthetic fake provider.
- Real-data integration + §10.3 validation: owner-gated scripts (sandbox has
  neither the archive nor open-meteo egress; reported verbatim, not faked).
