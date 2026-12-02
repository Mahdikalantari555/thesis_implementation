# CropStress Agent — Architecture

```
┌────────────────────────────────────────────────────────────────────────────┐
│  Frontend  (SvelteKit · TypeScript · Tailwind · MapLibre GL JS)            │
│  Overview │ Interactive Map │ Expert Inspection │ Anomaly Detection │       │
│  Annotation Management │ Investigations │ Data Sources │ Validation        │
│  (secondary: Agent Console · Spatial Memory · Settings)                    │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │ REST + XYZ tiles (same origin)
┌────────────────────────────────▼───────────────────────────────────────────┐
│  API  (FastAPI)                                                            │
│  /api/health /overview /fields /scenes /tiles/… /inspect                   │
│  /api/inspect/pixel/history /inspect/field/history   (expert inspection)   │
│  /api/weather /weather/at-date                       (Open-Meteo overlay)  │
│  /api/annotations … /review /export/csv /export/geojson (expert labels)    │
│  /api/anomalies /anomaly-tracks /detection/run                             │
│  /api/export/pixels (+ .provenance.json sidecar) /api/data-sources         │
│  /api/validation /api/agent/investigate /agent/jobs/{id}                   │
│  /api/investigations /memory /settings                                     │
└────────────────────────────────┬───────────────────────────────────────────┘
                                 │
   ┌──────────────┬──────────────┼──────────────┬─────────────────┐
   │              │              │              │                 │
┌──▼──────────┐ ┌─▼────────────┐ ┌▼───────────┐ ┌▼──────────────┐ ┌▼───────────────┐
│ Agent       │ │ Detection    │ │ Perception │ │ Annotations   │ │ Weather        │
│  Planner    │ │  engine      │ │  evidence  │ │  expert store │ │  Open-Meteo    │
│  13 tools   │─▶ 6 unsuper-  │─▶ bundles   │ │  SQLite,      │ │  archive API   │
│  Executor   │ │  vised stats │ │  RGB/CIR/  │ │  append-only  │ │  disk cache    │
│  Evaluator  │ │  + ranks     │ │  NDVI/…    │ │  revisions    │ │  antecedent    │
│  Report gen │ │  regions +   │ │  (PIL)     │ │  CSV/GeoJSON  │ │  windows       │
└──┬──────────┘ │  tracklets   │ └─┬──────────┘ └─┬─────────────┘ └─┬──────────────┘
   │            └─┬────────────┘   │              │                 │
   │              │        ┌───────▼──────────────▼─────────────────▼───────┐
   │              │        │  app/science — the scientific core             │
   │              │        │  qa.py          Landsat C2 QA_PIXEL bitwise    │
   │              │        │                 decoder + conventions + masks  │
   │              │        │  calibration.py nodata→NaN first, scale/offset │
   │              │        │                 exactly once, range checks     │
   │              │        │  indices.py     registry v2 (NDVI SAVI NDMI    │
   │              │        │                 NDWI EVI MSI), versioned, NaN  │
   │              │        │  spatial.py     true-affine pixel↔lon/lat      │
   │              │        └───────┬────────────────────────────────────────┘
   │              │                │
┌──▼──────────────▼────────────────▼────────────────────────────────────────┐
│  Providers (GeoDataProvider ABC)                                          │
│   MockGeoDataProvider  →  demo_data/ manifest.json (synthetic, seeded)    │
│   GeoDataEngineAdapter →  real archive (drop-in; convention-aware QA,     │
│                           calibrated reads, alignment validation)         │
│   windowed lazy reads · band aliases · QA valid/water masks per scene     │
└───────────────────────────────────────────────────────────────────────────┘
        │
┌───────▼───────────────────────┐   ┌────────────────────────────────────┐
│ GeoMemory (SQLite)            │   │ LLM (optional, OpenAI/Gemini/      │
│  investigations (+ dataset    │   │ OpenRouter) — planning/tool select/│
│  provenance, real synthetic   │   │ report polish ONLY. Never sees     │
│  flag) · trace · report ·     │   │ rasters, never fabricates results. │
│  memory_records · feedback    │   │ Prompt wording follows the actual  │
│                               │   │ data provenance (real vs demo).    │
└───────────────────────────────┘   └────────────────────────────────────┘
```

## Control flow of one investigation

1. **Request** → `Planner` classifies intent (offline keyword planner covering the five
   example intents; an LLM may propose tool order when configured — arguments are then
   validated against real scene dates/field ids and invalid ones are dropped).
2. **Execution controller** (`AgentRunner`) walks the plan with hard limits
   (`MAX_AGENT_STEPS`, no LLM-call dependency offline). Each step:
   pydantic input validation → tool handler → result digest → **trace entry**
   (`kind, tool, args, ok, result, duration_ms, reasoning_summary`).
3. **Observation collector** accumulates the trace; region results are written to
   **GeoMemory** immediately (field, geometry, date, type, score, confidence, sources).
   The investigation record persists the **dataset provenance** (provider, root,
   dataset_id, scene count, real synthetic flag) at creation time.
4. **Evidence evaluator** reports `trace_completeness` for the required execution
   classes (detection / regions / temporal / spatial / visual / memory). Re-reading
   the provider or anomaly engine never counts as corroboration: without an explicit
   independent agronomic source the verdict remains `partial_evidence` and names the
   independence gap.
5. **Report generator** assembles the structured report from the *persisted* trace —
   numbers only ever come from local tool results — plus Markdown export.
   Disclaimers and narratives branch on the recorded provenance (synthetic demo vs
   real observation data). Optional LLM polish rewrites narrative text only.
6. Status → `completed`; the UI polls `/api/agent/jobs/{id}` for progress.

## Scientific core (`app/science/`)

All physically-meaningful transformations live here and nowhere else:

- **QA** — `qa.py` resolves a per-scene convention (`landsat_c2_qa_pixel` bitwise with
  fill/dilated-cloud/cirrus/cloud/shadow/snow/clear/water flags **and confidence
  levels**; `sentinel2_scl` class-based; `demo_categorical`; `none`) and produces valid
  and water masks from an explicit, configurable `QAMaskConfig`. Bit rules are never
  applied across sensors.
- **Calibration** — `calibration.py` converts nodata→NaN *first* (on raw DN), then
  applies scale/offset **exactly once** and only to unscaled integer DN sources
  (float rasters are assumed calibrated on disk; a non-unit scale tag on a float source
  is recorded as a problem, not applied — double-scaling guard). Landsat C2 Level-2
  defaults: SR `scale=2.75e-5, offset=-0.2`; ST `scale=0.00341802, offset=+149.0` K.
  Every read produces a calibration **record** (parameters, nodata handling, unit,
  out-of-range fraction, problems) used by exports and provenance sidecars.
- **Indices** — `indices.py` registry v2: NDVI, SAVI (L=0.5), NDMI, NDWI (McFeeters),
  EVI, MSI — each with formula, version id, required bands and valid range. Invalid
  inputs propagate to NaN; values are never fabricated. `REGISTRY_VERSION` is part of
  every feature-version stamp.
- **Spatial** — `spatial.py`: pixel centers and inverse pixel lookup via the **true
  affine transform** (scalar + vectorized, CRS-aware). Clicked coordinates always
  resolve to the exact clicked pixel; field masks are exact rasterizations.

## Detection pipeline

```
scene bands (windowed, calibrated, QA-masked per convention)
  → 8 px patch grid (median/quantiles, valid/qa/field fractions)
  → per-field robust normalization (median/MAD) for spectral features
  → methods: robust_zscore · isolation_forest · lof · robust_mahalanobis
             temporal_deviation (causal expanding past-only median/MAD;
             QA-clear prior dates only) · spatial_deviation (ring z)
  → percentile ranks → agreement voting (z-gate + spectral agreement, temporal path)
  → connected components → regions (area, score, support, geometry)
  → tracklets across dates (IoU matching) → persistence, trend slope
  → anomaly TYPES: persistent / NDVI trend deviation / spatial / spectral / uncertain
    (`temporal_growth_anomaly` remains a deprecated read alias for old reports)
  → confidence = f(method agreement, score, persistence)
  → disk cache keyed on manifest fingerprint
```

**No clustering anywhere.** K-Means / DBSCAN / hierarchical / GMM are prohibited in
detection and labeling paths; `tests/test_no_clustering.py` is an architectural guard
that fails the build if any clustering API or fabricated label literal
(`"healthy"`, `"low_stress"`, `"high_stress"`, causal-class strings) reappears in
detection/science/annotation/API/provider sources.

Detection outputs are **continuous anomaly scores + evidence only** — never
Healthy/Stress classes and never causal diagnoses. Ground-truth labels exist only as
**expert annotations** (dedicated store, append-only revisions, explicit temporal
scope, optional cause kept separate, CSV/GeoJSON export, `label_source` always
declared; field annotations never propagate to pixels).

Design rules that are load-bearing (do not regress):

- QA validity comes from the **provider's convention-aware masks and summary**
  (`qa_valid_mask`, `qa_water_mask`, `qa_summary`) — never raw QA-value equality
  checks or manifest-default 0% cloud in the engine; missing QA is `unknown` and
  excluded from temporal scoring;
- field coverage gate uses a **boolean** field mask (`field_frac ≥ 0.95`) — block-means
  over index-valued masks admit edge/background mixtures;
- spectral methods run on **per-field normalized** features;
- temporal context is causal: date D uses only QA-clear dates before D, excludes D
  from its own baseline, and reports an absent score until historical spread is estimable;
- NDVI track slopes are fitted only inside regions already selected as anomalous and
  are disclosed as post-selection descriptive statistics, never independent evidence,
  a phenological-phase estimate, or a crop-stress diagnosis;
- the standalone spatial path is *reported* but not used for flagging (texture FPs);
- flag rule: `z ≥ 4.5 & spectral agreement ≥ 2`, or temporal rank ≥ 0.975 with z-gate.

## Weather overlay (`app/weather/`)

Open-Meteo **historical (reanalysis)** daily series: min/max/mean temperature,
precipitation, relative humidity, dew point, wind, shortwave radiation, ET0
(FAO), plus derived VPD (Tetens). Antecedent windows 0/3/7/14/30 days before each
acquisition; aggregation rules per variable (mean vs sum) with `n_obs` reported —
partial windows are flagged, never padded. Disk cache keyed by request hash with
max-age + stale-serve; retries with backoff; offline mode degrades to
`{"available": false, "reason": …}` and never blocks observation panels. The UI and
API always mark weather as **reanalysis, not field measurements**.

## Pixel export (scientific contract)

`GET /api/export/pixels` writes CSV + a `.provenance.json` sidecar. Its ordered
schema is:

1. `field_id, date, row, col, x, y, lon, lat, crs` (`x`/`y` are in the source CRS;
   `lon`/`lat` are WGS84);
2. calibrated bands `blue, green, red, nir, swir1, swir2, lst`;
3. registry indices `ndvi, savi, ndmi, ndwi, evi, msi`;
4. `qa_raw, observation_valid`, followed by convention-specific decoded QA fields;
5. optional patch-granularity detection evidence (ensemble/support and per-method
   rank columns); and
6. `label, label_source, label_confidence, annotation_id`.

The sidecar repeats the exact realized list in `provenance.export.columns`.
Coordinates come from the exact affine transform. Index provenance distinguishes
computed from file-backed values, and decoded QA includes Landsat C2 flags and
confidence fields (or the categorical class for the applicable convention).
`label` and `label_source` are **empty unless an expert annotation exists**. Pixel
annotations take precedence over field annotations
(`label_source = expert_pixel | expert_field`), ranked reviewed > submitted > draft;
the API never derives labels from detection scores or NDVI percentiles. The old
percentile-based healthy/low_stress/high_stress labeling is removed. The exporter
uses chunked windowed reads (65 536 rows, row-major) and reports `max_pixels`,
`truncated`, and the exported extent explicitly. Its provenance blocks cover the
dataset, scene, calibration, QA, indices, detection, annotations, and dataset/feature
versions.

## Safety properties

| Property | Enforcement |
|---|---|
| No whole-raster LLM uploads | LLM client only receives plan-level text; tools never pass arrays to it |
| No fabricated results | Trace entries are written only by local tool execution; LLM tool args validated against real ids/dates; failures recorded as failures |
| No clustering / no fabricated labels | Guard test scans sources for clustering APIs and label literals; export label column is expert-only |
| No causal claims | Reports use *hypotheses only* wording; vision output includes limitations; banned-phrase test in suite; cause attribution optional and expert-only |
| Honest provenance | Synthetic flag flows from the actual provider into memory, reports, vision prompts, UI chip/footer and export sidecars — never hardcoded |
| Calibration integrity | nodata→NaN before scaling; scale/offset once (double-scaling guard); records attached to every read |
| No silent interpolation | Missing observations are explicit nulls with validity flags (charts render gaps); partial weather windows flagged |
| Credentials | env / `.env` only; `public_dict` redacts keys; settings API rejects unknown keys |
| CPU-only | numpy/scipy/sklearn; MinCovDet capped; windowed reads; no GPU paths |

## Caching & performance

- anomaly regions cached on disk keyed by manifest sha256 (+ warm on startup);
- XYZ tiles: per-tile PNG LRU (384) + per-scene layer PNG LRU (24);
- evidence bundles rendered once, referenced by `bundle_id`;
- weather: request-hash disk cache with max-age and stale-serve;
- exports: chunked windowed reads keep peak RAM bounded (see validation report for
  measured timing/RAM on the reference hardware);
- investigations run in worker threads (`JobManager`) with progress polling;
- `scripts/validate_real_dataset.py` runs the full integrity workflow (discovery →
  calibration → alignment → QA → indices → field aggregation → pixel round-trip →
  export correctness → timing/RAM) against any GeoData Engine-compatible archive and
  writes a machine-readable `validation_report.json` + `validation_summary.md`.
  Passing these software checks is never reported as scientific validation.

## Frontend

SvelteKit SPA (`ssr=false`), dark scientific theme (bg `#070b10`, accent `#35d0a5`),
MapLibre GL with CARTO dark basemap + our XYZ overlay, anomaly colours:
spectral `#fbbf24`, temporal `#f472b6`, spatial `#a78bfa`, persistent `#fb7185`,
uncertain `#94a3b8`.

Main navigation follows the expert-review workflow: **Expert Inspection** (`/expert`)
is the primary workspace — pixel/field click modes, variable-toggled dependency-free
SVG time-series charts with explicit gaps and QA markers, weather strip with
antecedent-window aggregates, detection evidence at declared granularity, and the
in-context annotation form. `/annotations` manages the expert label store (filters,
append-only revision history, review workflow, CSV/GeoJSON export). `/map` is the
layer browser, `/workspace` the anomaly-detection view, `/data-sources` the
provenance overview, `/validation` the validation & reports page. The header chip and
footer disclaimer render from the **actual provider** (`synthetic demo data` vs
`real observation data`) — never hardcoded.

In production the FastAPI app serves `frontend/build/` (SPA fallback);
in development `npm run dev` proxies `/api` → `:8000`.

### Scene extents (WGS84) and map framing

Every scene's metadata carries two representations of the same raster extent:

| field | meaning |
| --- | --- |
| `raster.bounds` | source-CRS `[west, south, east, north]`, unchanged (e.g. UTM metres) |
| `raster.crs` | source CRS string, unchanged (`EPSG:32639`, …) |
| `raster.bounds_wgs84` | the same extent as `[west, south, east, north]` in EPSG:4326, or `null` |
| `raster.bounds_wgs84_crs` | always `EPSG:4326` |
| `raster.bounds_wgs84_error` | machine-readable reason when the extent is `null` |

`app/science/spatial.py::wgs84_bounds()` transforms **all four** raster corners with
`pyproj.Transformer.from_crs(..., always_xy=True)` and folds them into an axis-aligned
min/max. This is an *extent*, not a reprojected raster. When the CRS is missing,
unparseable, or the result leaves lon/lat limits, the function returns
`(None, reason)` — callers never fall back to "assume already lon/lat". Geographic
scenes return their bounds unchanged. The extent is exposed by `/api/scenes`,
`/api/scenes/{date}`, and per-scene summaries in `/api/overview.scene_summaries`.

The frontend obeys one rule: **MapLibre only ever receives WGS84.** `MapView.svelte`
takes `sceneBounds` (validated lon/lat) and uses it for both `fitBounds` and the raster
source `bounds`; projected metres are shown as provenance text only. With no valid
scene extent it falls back to the fields' footprint, then anomalies, then a neutral
world view, and states that scene bounds are absent. The camera is derived from the
data extent — there is no fixed default centre. Tiles fully outside a scene return a
fully transparent PNG (never an opaque frame), so the basemap shows through and a
basemap outage cannot hide the data overlay. `_render_tile()` resizes the intersected
full-resolution scene crop back to its XYZ tile-pixel dimensions before pasting; edge
tiles retain transparent pixels outside the scene extent. The tile endpoint remains
256×256 PNG at every supported zoom.

### Cross-date review and map boundaries

Every `MapView` includes an EN/FA field-boundary button, initially visible. A
locale-independent Svelte store carries its state across mounted map routes for the
current browser session; only `field-fill` and `field-line` visibility changes, not
raster, anomaly, or basemap rendering.

Expert Inspection starts with an acquisition-date table sourced from `/api/scenes`
(scene QA/cloud metadata) and `/api/anomalies` (date counts), even before a pixel or
field is selected. Anomaly Detection keeps its date-filtered map while also listing
all returned anomaly regions grouped by acquisition date. Clicking a date/region
updates the single-date view. Missing QA/cloud values remain explicit gaps, and a
zero count means no region was returned for that scene; neither panel assigns an
agronomic diagnosis.

### Bilingual interface (EN / FA)

- `frontend/src/lib/i18n/en.ts` defines the key set; `fa.ts` is typed as
  `Messages`, so a missing/extra Persian key is a `svelte-check` error.
- `frontend/src/lib/i18n/index.ts` exposes the `locale` store, `$t(key, vars)`
  (markup, reactive), `msg()` (event handlers), `hydrateLocale()` and
  `LOCALE_STORAGE_KEY = 'cropstress.locale'`.
- `+layout.svelte` sets `<html lang dir>` reactively; `app.html` applies the stored
  locale in a pre-paint script so a returning Persian reader never sees an LTR flash.
  `app.html` itself stays English-safe for first paint.
- Layout mirrors with Tailwind logical utilities (`ps/pe/ms/me`, `start/end`,
  `text-start/end`); the MapLibre canvas stays LTR by design, with localized control
  strings. Vazirmatn is served from `static/fonts/vazirmatn/` (SIL OFL) — no online
  font dependency.
- Numeric API values are interpolated verbatim; expert/LLM prose and backend
  exception text are shown verbatim, never machine-translated. Provenance and
  uncertainty wording is authored in both dictionaries and asserted by tests.

Checks: `npm run test:i18n` (key parity, empty values, placeholders, Persian
orthography, provenance wording) and `npm run test:prose` (no hardcoded prose in
route markup). Browser evidence (screenshots + console/page-error JSON for `en`
and `fa`) is produced by `scripts/browser_map_evidence.py` and written to
`reports/cropstress-agent/bilingual-map/`.
