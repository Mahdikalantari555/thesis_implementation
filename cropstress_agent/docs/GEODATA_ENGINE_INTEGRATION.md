# GeoDataEngine Integration Guide

The platform is **independent of any real thesis dataset**. Real data is integrated later
by activating the existing adapter — no redesign required.

## 1. Activate

```bash
# .env
DATA_PROVIDER=geodataengine
GEO_DATA_ENGINE_ROOT=/path/to/GeoDataEngine
# optional but recommended for Landsat Collection 2 Level-2 archives:
DATA_PRODUCT=landsat_c2_level2
# optional explicit QA convention override (default: manifest/auto-detect):
# QA_CONVENTION=landsat_c2_qa_pixel
```

or at runtime: **Settings → Runtime keys → `data_provider` = `geodataengine`,
`geo_data_engine_root` = archive path → Save → restart backend.**

Nothing else changes: the same detection engine, agent, memory and UI consume the provider
through the `GeoDataProvider` abstraction.

## 2. Archive layout (GeoDataEngine output, verified against the engine repo)

The adapter reads the on-disk contract of
[GeoDataEngine](https://github.com/Mahdikalantari555/GeoDataEngine)
(`app/core/layout.py`, `app/core/indices.py`, `app/help_text.py`):

```
<output>/
  scenes/
    LC09_L2SP_193024_20250704_20250705_02_T1/     # Landsat C2 L2 scene id
      blue.tif green.tif red.tif nir08.tif
      swir16.tif swir22.tif lwir11.tif qa_pixel.tif
      MTL.xml.json                                 # datetime / item_id / platform
    S2A_MSIL2A_20250701T104021_…/                  # Sentinel-2 L2A
      blue.tif green.tif red.tif nir08.tif
      swir16.tif swir22.tif scl.tif qa60.tif
      MTL.json
    HLS.L30.T193024.v2.0/                          # HLS (fmask QA)
      blue.tif green.tif red.tif nir08.tif
      swir16.tif swir22.tif lwir11.tif fmask.tif
      MTL.json
    S2B_MSIL2A_…_zarr/                             # zarr-format scene
      scene.zarr/…  bands.json  MTL.json
  products/
    ndvi/<scene_id>.tif  ndvi/metadata/<scene_id>.json
    evi/ savi/ ndwi/ optram/                       # basic indices (lowercase)
    ETaDaily/<scene_id>_ETaDaily.tif               # METRIC products keep casing
  fields.geojson                                   # optional field boundaries
  manifest.json                                    # optional metadata/quality
```

- **Scene directories** are GeoDataEngine scene ids. The provider date comes from
  the `MTL*.json` sidecar (`datetime[:10]`, matching the engine's own reader);
  fallbacks: an embedded `YYYY-MM-DD`, a compact Landsat `YYYYMMDD` segment, then
  the sanitized directory name as an opaque key. Two scenes on one date keep the
  richer one and record the collision (`extra.date_collisions`) — never silently.
- **Band stems** are the engine's internal names and are normalized through
  `BAND_FILE_ALIASES` (`backend/app/providers/models.py`): `nir08`→nir,
  `swir16`→swir1, `swir22`→swir2, `lwir11`→lst, `qa_pixel`/`scl`/`fmask`→qa
  (primary validity mask), plus Sentinel band codes (`B02`…`B12`) and Landsat
  `SR_B*` names. `qa60` (Sentinel-2 cirrus/cloud probability bits) is kept as a
  **supplementary** band under its own name — it never replaces `scl` as the mask.
- **Satellite/product inference** per scene (folder prefix, then MTL `platform`):
  Landsat → `landsat_c2_level2`, Sentinel-2 → `sentinel2_l2a`, HLS →
  `hls_l30`/`hls_s30`, Sentinel-1 → `sentinel1_grd` (no optical calibration).
  An explicit `DATA_PRODUCT` overrides inference for every scene.
- **Zarr scenes** (`bands.json` index of logical members) are discovered and
  listed in scene metadata, but reads raise a clear `ProviderError` unless the
  zarr stack is installed — they are never mistaken for readable GeoTIFFs.
- **Products** (`products/<product>/<scene_id>.tif` + `metadata/<scene_id>.json`)
  are indexed and reported by `GET /api/data-sources` (`products` block: scene
  count, dates from metadata sidecars). They are provenance/future-use for now;
  the engine's own index products are not yet consumed as bands — indices are
  recomputed from calibrated scene bands via the versioned registry instead.
- **Date directories** `YYYY-MM-DD` (older convention / synthetic fixtures) are
  still supported; without MTL evidence no product calibration is inferred and
  DN values are returned raw (declared-evidence-only rule).
- **Indices** may be omitted: the adapter registers them as computed virtual bands and
  derives NDVI/SAVI/NDMI/NDWI/EVI/MSI on the fly from calibrated reflectance bands via
  the versioned registry (`app/science/indices.py`). A physical index file takes
  precedence; the export provenance records `computed` vs `file` per index.
- **Fields** (`fields.geojson`, Property `id`/`field_id`) are optional; without them the
  UI still works scene-wide and the agent falls back to scene-level analysis.
- **manifest.json** (optional): per-scene quality (`flag`, `cloud_fraction`,
  `missing_fields`), dataset-level `product` (enables calibration defaults),
  `qa_convention`, and `synthetic` (honest-provenance flag —
  real archives must NOT set it).

## 3. Radiometric calibration (applied on every read)

| Concern | Behaviour |
|---|---|
| **Order of operations** | nodata → NaN **first** (compared on raw DN), then scale/offset — a scaled NoData sentinel would be unrecoverable |
| **Once-only rule** | scale/offset are applied only to **unscaled integer DN** sources, or when metadata explicitly declares `"calibrated": "false"`; float rasters are assumed calibrated on disk and a non-unit scale tag on them is recorded as a validation problem, **never applied** (double-scaling guard) |
| **Product defaults** | with a declared or inferred product and no explicit tags: `landsat_c2_level2` → SR `scale = 2.75e-5`, `offset = −0.2`; ST `scale = 0.00341802`, `offset = +149.0` K. `sentinel2_l2a` → SR `scale = 1e-4` (no thermal). `hls_l30`/`hls_s30` → SR `scale = 1e-4`, ST (`lwir11`) `scale = 0.01` K. ST-named bands are never scaled as reflectance (name beats unit) |
| **Metadata sources** | per-band `SCALE`/`OFFSET`/`UNIT`/`CALIBRATED` raster tags or manifest band entries (`scale`, `offset`, `nodata`, `unit`, `calibrated`) |
| **Records** | every read can fill a calibration record (parameters applied, source dtype, nodata handling, unit, out-of-range fraction, problems) — surfaced in `/api/export/pixels` provenance sidecars and the validation report |
| **QA bands** | never scaled; units normalize to `flag` |

## 4. QA conventions (sensor-aware, never bit-guessed)

| Convention | Decoding |
|---|---|
| `landsat_c2_qa_pixel` | **Bitwise** decode of Collection 2 `QA_PIXEL`: fill, dilated cloud, cirrus, cloud, cloud shadow, snow, clear, water + per-condition **confidence levels** (0 none … 3 high). Masking is configurable (`QAMaskConfig`: which flags invalidate, max accepted confidence, water handling) |
| `sentinel2_scl` | Class-based (Sentinel-2 SCL categories); default invalid = 0, 1, 3, 8, 9, 10, 11; water = class 6. Landsat bit rules are never applied to it |
| `hls_fmask` | Class-based (HLS Fmask 4+: 0 valid · 1 invalid · 2 cloud · 3 cloud shadow · 4 snow · 5 water); default invalid = 1–4, water valid unless `invalidate_water` adds class 5 |
| `demo_categorical` | Synthetic demo classes (0 clear · 1 cloud · 2 nodata · 3 water/road) |
| `none` | No QA band → all pixels valid, explicitly reported as unmaskable |

Resolution order: explicit scene manifest entry → dataset manifest → band-name
detection (`qa_pixel` → Landsat C2, `scl` → Sentinel-2 SCL, `fmask` → HLS
Fmask) → discovery inference from the scene's QA stems → synthetic/legacy
default. Never inferred from raster values. Flag bands are exempt from the
implicit zero-is-nodata DN rule (Fmask class 0 = valid). The engine consumes
convention-aware masks (`qa_valid_mask` / `qa_water_mask`) — raw QA equality checks
are prohibited. Per-scene resolved conventions are visible at `/api/data-sources`,
per-pixel decodes at `/api/inspect` and in the pixel-history endpoint.

## 5. What the adapter guarantees

| Concern | Behaviour |
|---|---|
| **Metadata** | CRS, geotransform (GDAL order), resolution, nodata, scale/offset, dtype per band → normalized `SceneMetadata` |
| **Alignment** | Anchor band (red → nir → first) defines the grid; every other **physical** band must match CRS/transform/size or the scene is rejected with `RasterAlignmentError` — **misaligned rasters are never silently combined** |
| **Lazy reads** | `read_band(date, band, window=(row, col, h, w))` reads only the window; no full-scene loads in RAM paths used by tiles/inspection; exports stream in row-major chunks |
| **Coordinates** | pixel ↔ lon/lat via the **true affine transform** (`app/science/spatial.py`) — clicked pixels resolve exactly; no centroid approximations |
| **Availability** | `list_scenes()` reports which optional bands exist per date; missing optional bands degrade gracefully (`has_band` → false, LST panels show explicit nulls — never zeros or interpolation) |
| **Fields** | `list_fields()/get_field()/field_mask()` — mask rasterized on the anchor grid; stable field ids from the GeoJSON |

## 6. Optional overlays

- **Weather** (`WEATHER_ENABLED=true`, Open-Meteo historical/archive API): daily
  reanalysis series + antecedent-window aggregates (0/3/7/14/30 d) aligned to
  acquisition dates, disk-cached, retrying, offline-tolerant. Requires outbound
  network on the host; when unavailable the inspection panels say so explicitly.
  Weather is always labelled **reanalysis, not field measurements**.
- **Expert annotations**: dedicated tables (`annotations`, `annotation_revisions`)
  inside the platform SQLite file (`DATABASE_PATH`, default `var/cropstress.db`) —
  independent of detection outputs, which are never written there. Pixel/field
  entities with explicit temporal scope; observational labels (never causal
  diagnoses — the cause field is optional and separate); append-only revisions +
  review workflow; CSV/GeoJSON export. The label/cause taxonomy can be overridden
  with `ANNOTATION_LABELS` / `ANNOTATION_CAUSES` (comma-separated).

## 7. Breaking changes (openspec `scientific-validation-expert-review`)

- `GET /api/export/pixels` **no longer emits percentile-based
  `healthy/low_stress/high_stress` labels**. The `label` column is null unless an
  expert annotation exists (`label_source = expert_pixel | expert_field`); the CSV
  schema changed (explicit band/index/QA/coordinate/provenance columns) and each
  export writes a `.provenance.json` sidecar. Downstream consumers of the old
  label column must migrate to expert annotations.
- QA handling is convention-aware; code that compared raw QA values (`qa == 0`)
  must use `provider.qa_valid_mask()` / `app.science.qa`.
- Calibration is applied exactly once at read time; consumers must not rescale
  provider output.

## 8. Validation checklist (before first real run)

```bash
# 1. full integrity workflow over 20–30 dates, machine-readable report:
python3 scripts/validate_real_dataset.py \
    --root /path/to/GeoDataEngine \
    --fields /path/to/fields.geojson \
    --product landsat_c2_level2 \
    --dates 30 --out var/validation
# -> var/validation/validation_report.json + validation_summary.md
#    (also visible in the UI: Validation & Reports)

# 2. does the adapter see the archive?
DATA_PROVIDER=geodataengine GEO_DATA_ENGINE_ROOT=/path \
  PYTHONPATH=backend python3 -c "
from app.config import load_settings
from app.providers.factory import create_provider
p = create_provider(load_settings())
print(p.provider_info())
for d in p.scene_dates():
    s = p.get_scene(d)
    print(d, sorted(s.bands), s.raster.crs, s.raster.res)
    print('  alignment:', p.validate_alignment(d))
    print('  qa:', p.qa_metadata(d))
"

# 3. run the standard test-suite against it (mock is default; adapter tests reuse the same contracts)
./scripts/run_tests.sh

# 4. warm detection + launch
./scripts/start.sh
```

The validation script checks scene discovery, grid alignment, once-only calibration
(with raw-vs-returned spot checks), QA mask fractions, index ranges and NaN
propagation (no fabricated values), field aggregation over valid pixels only,
pixel-coordinate round-trips, chunked-export equality, and records timing/peak RAM.
**Passing these software checks is never reported as scientific validation** —
scientific conclusions require expert review of real observations.

## 9. Contract tests already covering the adapter

`backend/tests/test_provider.py` exercises scene discovery, band discovery, raster
metadata, windowed reads, alignment consistency and field masks through the
**abstraction** — running them with `DATA_PROVIDER=geodataengine` validates a real
archive. Science-layer contracts (bitwise QA decode against known bitmasks,
calibration constants and the double-scaling guard, index values against known
inputs, affine round-trips) are pinned in `backend/tests/test_science_*.py`;
`backend/tests/test_validation_script.py` runs the validation workflow end-to-end
against the demo tree. **`backend/tests/test_gde_layout.py` pins the real
GeoDataEngine output contract** with faithful fixtures (scene-id directories +
`MTL*.json` dates, `nir08`/`swir16`/`swir22`/`lwir11` stems, per-sensor QA
conventions and masks, Landsat C2 / Sentinel-2 L2A / HLS product calibration,
zarr `bands.json` scenes with graceful read errors, `products/` indexing
including METRIC `ETaDaily` casing, date-collision handling, and backward
compatibility with the date-directory layout). Additional adapter-specific
behaviour (alias resolution, on-the-fly index computation,
`RasterAlignmentError` on mismatched grids) lives in
`backend/app/providers/geodataengine.py` and is exercised by the mock, which
inherits the same code path.

## 10. Non-goals / safety

- The repo never references, hardcodes or assumes a real data directory.
- Whole scenes are never sent to an LLM; the agent's tools expose only summaries,
  statistics and region metadata.
- No clustering in detection or labeling; anomaly scores are never presented as
  verified labels; causes are never asserted automatically.
- If the archive is absent or misconfigured the API returns a clear validation error
  (`ConfigError` / `SceneNotFoundError`) instead of failing silently —
  the demo default (`DATA_PROVIDER=mock`) always works.
