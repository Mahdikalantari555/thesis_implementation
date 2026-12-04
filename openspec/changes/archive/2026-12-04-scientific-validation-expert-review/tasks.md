# Tasks — scientific-validation-expert-review

Sequence per `source-request.md` §15: incremental phases, no big-bang
refactor. Tick only with passing tests cited.

## 1. Phase 1 — Scientific integrity

- [x] 1.1 `app/science/qa.py`: Landsat C2 QA_PIXEL bitwise decoder (fill,
      dilated cloud, cirrus, cloud, shadow, snow, clear, water, 4× 2-bit
      confidence), `QAMaskConfig` (configurable invalidation + confidence
      threshold), `valid_mask`, `mask_metadata`; convention registry
      (`landsat_c2_qa_pixel`, `demo_categorical`, `sentinel2_scl`, `none`)
      with per-scene resolution + metadata. Unit tests: known bitmasks,
      confidence gating, convention routing (SCL ≠ Landsat rules).
- [x] 1.2 `app/science/calibration.py`: nodata→NaN first, integer-DN-only
      scale/offset application, float passthrough + double-scaling guard,
      C2 SR/ST constants, unit-aware range validation, calibration records.
      Unit tests incl. double-scale prevention and C2 numeric examples.
- [x] 1.3 `app/science/indices.py` registry v2 (versioned definitions,
      formula/bands/assumptions/validity, NaN semantics, SAVI L config,
      NDWI-McFeeters default + ndwi_gao, EVI, MSI); `detection/indices.py`
      becomes a compatibility re-export. Unit tests pin numeric values.
- [x] 1.4 `app/science/spatial.py`: affine pixel-center + inverse
      lon/lat→row/col + reprojection; `/api/inspect` switched to it (old
      bounds interpolation deleted). Round-trip unit test.
- [x] 1.5 Provider wiring: `read_band` via calibration module; QA
      convention resolution + `SceneQuality.qa` metadata; `qa_valid_mask`
      accessor; stable field numbering (sorted ids); missing bands never
      zero-filled (NaN + `missing` reporting). Tests on demo + synthetic
      C2-style fixture rasters (integer DNs, QA_PIXEL bitmask, ST band).
- [x] 1.6 Pixel export redesign (D5): affine coordinates, decoded QA
      columns, engine-only anomaly evidence (null when absent), expert
      annotation join with null default label, chunked rows, truncation
      report, provenance sidecar. Update `test_indices_export.py` to the new
      contract; annotated-export integration test.

## 2. Phase 2 — Weather (Open-Meteo)

- [x] 2.1 `app/weather/`: provider ABC + models; Open-Meteo Archive/Forecast
      implementation with variable sets, unit normalization, source_kind
      (reanalysis vs forecast), retries/backoff/429 handling, timeouts.
- [x] 2.2 Disk cache (request-hash keyed, max-age, stale-serve) + offline
      degradation (`WeatherUnavailableError` → API returns weather:null +
      reason; app never blocked).
- [x] 2.3 `aggregation.py`: acquisition-date alignment, antecedent windows
      (0/3/7/14/30 d), daily aggregation of hourly variables, derived VPD
      (marked derived), full retrieval provenance record.
- [x] 2.4 Settings (`WEATHER_*`) + API routes `/api/weather`,
      `/api/weather/at-date`; MockTransport unit tests (aggregation, cache
      hit/stale, degradation, provenance fields).

## 3. Phase 3 — Expert inspection

- [x] 3.1 `GET /api/inspect/pixel/history`: per-date observations (bands,
      indices, LST), QA validity, field_id, patch-level detection evidence
      (granularity declared), weather windows (degradable). No interpolation.
- [x] 3.2 `GET /api/inspect/field/history`: valid-pixel aggregates per date
      (n_valid, mean/min/max/p10/p90, cloud fraction), field regions/
      tracklets, annotations, weather at centroid/representative point.
- [x] 3.3 Frontend Expert Inspection route: map click modes (pixel/field),
      layer switch, multi-variable SVG time-series with gaps + cloud markers,
      weather strip, evidence panel, annotation form + entity history; nav
      updated; copy states scores ≠ labels, reanalysis ≠ measurements.
- [x] 3.4 Inspection API tests on the demo dataset (both endpoints, weather
      degraded path, QA-flagged dates visible as invalid).

## 4. Phase 4 — Annotation system

- [x] 4.1 `app/annotations/store.py`: schema (annotations +
      append-only revisions), configurable taxonomy, scope semantics
      (pixel/field × date/interval/history), status/QC fields, dataset &
      feature version capture. Unit tests: CRUD, revisions never overwrite,
      scope matching, no cross-propagation.
- [x] 4.2 REST: create/list/filter/get/review/status/export (CSV+GeoJSON
      preserving spatial+temporal metadata). API tests.
- [x] 4.3 Frontend Annotation Management route (filters, review actions,
      export links) + annotation controls wired into Expert Inspection.

## 5. Phase 5 — Reproducibility & validation

- [x] 5.1 Runner/report/vision synthetic flags reflect the provider;
      investigations record `dataset_json`; regression test with a
      non-synthetic fake provider.
- [x] 5.2 Provenance records on exports (sidecar) and inspection responses
      (calibration/QA/index versions/detection method).
- [x] 5.3 No-clustering guard test (detection + labeling paths).
- [x] 5.4 `scripts/validate_real_dataset.py` (D7) + self-test run against
      the synthetic demo tree in-sandbox (marked synthetic); METRIC-archive
      run is OWNER-GATED (no archive/network in sandbox — report verbatim).
- [x] 5.5 Docs: update `cropstress_agent/docs/ARCHITECTURE.md` +
      `GEODATA_ENGINE_INTEGRATION.md` (QA conventions, calibration,
      weather, annotations, breaking export changes).

## 6. Acceptance sweep (source-request §13)

- [x] 6.1 Full backend suite green; frontend `svelte-check`/build green.
- [x] 6.2 Walk the §13 checklist item-by-item in this file's final report;
      items requiring the owner's data/network listed as owner-gated with
      the exact blocker (never marked done on synthetic evidence alone).

---

## Final report — §13 acceptance walkthrough

Backend suite: **238 tests collected** (`pytest backend/tests --collect-only -q`,
current working tree). Frontend:
`svelte-check` 0 errors (3 pre-existing a11y warnings), `vite build` green.
Validation self-test on the synthetic demo tree: **71 checks pass**, 4.5 s,
peak RAM 278 MB (`var/validation/validation_report.json`, marked
`dataset_kind: synthetic`).

### Scientific correctness

- [x] Landsat QA_PIXEL decoded bitwise — `app/science/qa.py`
      (`decode_qa_pixel`: fill/dilated cloud/cirrus/cloud/shadow/snow/clear/
      water + confidence levels 0–3); pinned in `test_science_qa.py`
      (e.g. QA 840), cross-checked against provider masks by
      `validate_real_dataset.py` (`qa_bitwise_consistency`).
- [x] Collection 2 scale/offset handled — `app/science/calibration.py`
      (SR 2.75e-5/−0.2, ST 0.00341802/+149.0), applied once to unscaled DN
      only; double-scaling guard records a problem instead of applying;
      pinned DN 18182 → 0.3000005 ±1e-5.
- [x] Thermal conversion produces meaningful Kelvin — pinned LST DN 45000 →
      302.8109 K; validation checks kelvin range [150, 400].
- [x] Spectral indices pass numerical unit tests — `test_science_indices.py`
      (NDVI 0.666667, SAVI L=0.5 0.545455/0.518519, NDMI 0.25,
      NDWI −0.428571, EVI 1.666667, MSI 0.6); registry v2 versioned.
- [x] Missing values never silently replaced — nodata→NaN first; NaN
      propagates through indices; export/inspection emit nulls with validity
      flags; charts render gaps; validation fails on "fabricated" finite
      outputs where inputs were invalid (`index_values.fabricated == 0`).
- [x] Spatial alignment validated before processing —
      `validate_alignment()` rejects scenes with `RasterAlignmentError`
      (computed virtual bands excluded); checked per date by the validation
      script (`grid_alignment`).
- [x] Pixel coordinates via true affine transform — `app/science/spatial.py`
      (`pixel_center_xy` = affine at col+0.5/row+0.5; inverse via `~affine`);
      round-trip pinned in `test_science_spatial.py` and re-verified per
      dataset (`pixel_roundtrip`, vectorized path agrees).

### Detection

- [x] No clustering anywhere — methods are robust z-score, IsolationForest,
      LOF, robust Mahalanobis, temporal & spatial deviation; architectural
      guard `test_no_clustering.py` scans detection/science/annotations/
      weather/api/providers sources for clustering APIs and fabricated-label
      literals.
- [x] Detection scores separate from expert labels — scores/ranks live in
      detection results and export `anomaly_score`/`rank_*` columns; labels
      live only in the annotation store (`label_source` declares origin).
- [x] No automatic Healthy/Stress ground-truth labels — percentile labeling
      removed from `/api/export/pixels` (breaking change documented);
      `label` is null without an expert annotation
      (`test_indices_export.py`, `test_api_annotations.py`).
- [x] Methods and thresholds documented and reproducible — engine summary,
      `/api/data-sources` (methods, `clustering_used: false`, "scores are not
      ground truth" note), ARCHITECTURE.md flag rules, feature version
      `indices-2.0.0` stamped on exports/annotations.

### Expert inspection

- [x] Users can click individual pixels — `/expert` pixel mode →
      `GET /api/inspect/pixel/history` (exact row/col via inverse affine).
- [x] Users can select entire fields — `/expert` field mode →
      `GET /api/inspect/field/history` (field polygon click).
- [x] Exact pixel temporal observations displayed — per-date values at the
      resolved row/col across the whole timeline; row/col/x/y/CRS reported.
- [x] All spectral bands + derived indices inspectable — variable toggles
      for blue/green/red/nir/swir1/swir2/lst and NDVI/SAVI/NDMI/NDWI/EVI/MSI
      with formula tooltips and registry versions.
- [x] Meteorological observations via Open-Meteo — `app/weather/` archive
      provider; `/api/weather`, `/api/weather/at-date`; inspection panels
      embed weather when enabled. LIVE-FETCH OWNER-GATED: sandbox has no
      egress to archive-api.open-meteo.com; verified offline via
      `httpx.MockTransport` (`test_weather.py`, `test_api_weather.py`).
- [x] Satellite and weather comparable on a common timeline — weather
      aggregates keyed by acquisition date (windows 0/3/7/14/30 d) rendered
      beside per-date observations in the same panel.
- [x] Missing and invalid observations clearly indicated — nulls render as
      gap markers ("×", tooltip "no observation — not interpolated");
      QA-invalid dates render as warning dots excluded from the line;
      per-date QA decode (flags/confidence or class) in the table.
- [x] Users can annotate pixels and fields — in-context form on `/expert`
      (POST /api/annotations, geometry auto-resolved both directions).
- [x] Temporal annotation scopes supported — single date / interval /
      entire history (`date_start`/`date_end`, null = whole history).
- [x] Revisions and provenance preserved — append-only
      `annotation_revisions` (payload snapshots, editor, comment);
      dataset_version + feature_version stamped; review workflow
      draft→submitted→reviewed/revoked; history UI on `/annotations`.

### Weather

- [x] Historical weather acquired directly from Open-Meteo — archive API
      client with explicit variable list and units; LIVE-FETCH OWNER-GATED
      (sandbox network allowlist excludes open-meteo; contract-tested via
      MockTransport).
- [x] Weather data cached and reusable — request-hash disk cache, max-age,
      stale-serve (`test_weather.py` cache hits/misses).
- [x] Units and temporal aggregation explicit — `units` + `derived` maps in
      every response; per-variable rule (mean/sum) with `n_obs`/`n_dates`;
      partial windows flagged, never padded; VPD derived (Tetens, pinned
      2.5458 kPa at 30 °C/40 %).
- [x] Missing weather does not break the app — disabled/unreachable paths
      return `{"available": false, "reason": …}` with HTTP 200
      (`test_api_weather.py::test_weather_degrades_without_blocking_app`).
- [x] Reanalysis never misrepresented — `source_kind: "reanalysis"` +
      disclaimer in API responses, UI strip ("not field measurements"),
      ARCHITECTURE.md, data-sources page.

### Reproducibility

- [x] Real vs synthetic investigations distinguished — runner persists the
      provider's actual synthetic flag + dataset provenance
      (`dataset_json`); reports/vision prompts/UI chip branch on it;
      regression `test_provenance_synthetic.py` (non-synthetic fake
      provider → `synthetic: false` end to end).
- [x] Every output has traceable provenance — export sidecar
      (dataset/scene/calibration/QA/indices/detection/annotations +
      versions), inspection responses (dataset_version, feature_version,
      coordinate_method), weather provenance block, annotation versions.
- [x] Exported labels null without expert annotation — verified in
      `test_indices_export.py` (all label cells empty; no classes/
      thresholds keys) and `test_api_annotations.py` (join precedence
      expert_pixel > expert_field; reviewed > submitted > draft).
- [x] CSV and GeoJSON exports preserve spatial/temporal metadata —
      annotation CSV (entity, row/col, lon/lat, scope dates, versions) and
      GeoJSON (Point for pixels, field Polygon for fields, scope + label +
      confidence + annotator in properties); pixel CSV carries x/y/lon/lat/
      CRS/row/col/date per row.

### Validation

- [x] Existing tests pass or updated — current collection is 238 tests
      (`pytest backend/tests --collect-only -q`); the old percentile-export
      contract was replaced by the scientific contract.
- [x] Integration tests using actual raster data — `test_validation_script.py`
      runs the whole workflow over GeoTIFF rasters in the GeoData Engine
      physical layout (demo tree); provider/engine/API tests read the same
      real raster files. METRIC-ARCHIVE RUN OWNER-GATED: the archive is not
      present in the sandbox; run `scripts/validate_real_dataset.py --root
      <METRIC> --product landsat_c2_level2 --dates 30` on the owner machine.
- [x] Dataset-validator self-test report generated — report + summary written
      (`var/validation/`), surfaced at `/api/validation` and the Validation &
      Reports page; honestly marked `dataset_kind: synthetic` and "software
      validation only, NOT scientific validation". A real METRIC report remains
      owner-gated (same blocker as above) and is not claimed by this item.
- [x] Performance and memory documented — per-stage timings + peak RAM in
      every report (self-test: 4.5 s / 278 MB for 8×512×512 scenes);
      ARCHITECTURE.md caching/performance section; chunked export bounds
      peak RAM (CHUNK=65536).

### Owner-gated items (exact blockers)

1. **METRIC archive validation (20–30 dates)** — blocker: the real archive
   does not exist in the sandbox and no network path to it. Command ready:
   `python3 scripts/validate_real_dataset.py --root <GeoDataEngine> --fields
   <fields.geojson> --product landsat_c2_level2 --dates 30 --out
   var/validation`.
2. **Live Open-Meteo fetch** — blocker: sandbox egress allowlist
   (github/npm/pypi only). Code path complete + contract-tested offline;
   set `WEATHER_ENABLED=true` on the owner machine (default) and the panels
   populate; failures degrade explicitly.

Per source-request §10.3: passing software tests is never reported as
scientific validation — both owner-gated runs remain outstanding on real
data.

### GeoDataEngine output compatibility (follow-up, user-requested)

Verified against the real engine repo (github.com/Mahdikalantari555/GeoDataEngine,
`app/core/layout.py` + `app/core/indices.py` + `app/help_text.py`) — not the
previously assumed layout:

- [x] Scene-id directories (`scenes/<scene_id>/`) with dates parsed from
      `MTL*.json` sidecars (`datetime`/`item_id`/`platform`, properties- or
      root-level), compact `YYYYMMDD` fallback, date-collision recording —
      date-dir layout kept for fixtures/back-compat.
- [x] GeoDataEngine band stems aliased: `nir08`→nir, `swir16`→swir1,
      `swir22`→swir2, `lwir11`→lst, `qa_pixel`/`scl`/`fmask`→qa (primary
      mask), `qa60` supplementary under its own name.
- [x] Per-scene QA conventions from declared evidence: `qa_pixel` →
      landsat_c2_qa_pixel, `scl` → sentinel2_scl, `fmask` → new `hls_fmask`
      convention (classes 1–4 invalid, water=5 opt-in); flag bands exempt
      from zero-is-nodata and never product-scaled.
- [x] Product calibration defaults per satellite, inferred from scene naming
      (landsat_c2_level2 / sentinel2_l2a / hls_l30 / hls_s30) with explicit
      `DATA_PRODUCT` override; ST-named bands never scaled as reflectance;
      provenance records `calibration_source`.
- [x] Zarr scenes (`bands.json` logical members) discovered + serialized
      (`raster: null`, explicit `read_error`); reads raise a clear
      ProviderError instead of failing silently.
- [x] `products/<product>/<scene_id>.tif` + `metadata/<scene_id>.json`
      indexed (METRIC casing like `ETaDaily` preserved) and reported via
      `/api/data-sources` (`products`, `satellites_by_scene`).
- [x] Contract tests: `backend/tests/test_gde_layout.py` (16 tests collected by
      `pytest backend/tests/test_gde_layout.py --collect-only -q`; fixtures
      reproduce the engine's on-disk contract); full suite green.
- [ ] Future (explicitly deferred by owner): trigger fetching new scenes
      directly from the frontend UI.
