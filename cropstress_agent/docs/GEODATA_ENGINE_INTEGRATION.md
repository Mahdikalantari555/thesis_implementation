# GeoDataEngine Integration Guide

The platform is **independent of any real thesis dataset**. Real data is integrated later
by activating the existing adapter — no redesign required.

## 1. Activate

```bash
# .env
DATA_PROVIDER=geodataengine
GEO_DATA_ENGINE_ROOT=/path/to/GeoDataEngine
```

or at runtime: **Settings → Runtime keys → `data_provider` = `geodataengine`,
`geo_data_engine_root` = archive path → Save → restart backend.**

Nothing else changes: the same detection engine, agent, memory and UI consume the provider
through the `GeoDataProvider` abstraction.

## 2. Expected archive layout

```
GeoDataEngine/
  scenes/
    2025-04-12/
      blue.tif  green.tif  red.tif  nir.tif  swir1.tif  swir2.tif
      ndvi.tif  ndmi.tif   lst.tif  qa.tif          # indices optional except ndvi
    2025-04-26/
      …
  fields.geojson                                    # optional field boundaries
  manifest.json                                     # optional metadata/quality
```

- **Date directories** `YYYY-MM-DD` define scene dates (parsed with a strict regex;
  non-conforming directories are ignored and reported).
- **Band files**: core = `blue green red nir` (+ `ndvi`); optional = `swir1 swir2 ndmi lst qa`.
  Common aliases are normalized (`nir08`, `B08`, `rededge`, … → canonical names; see
  `BAND_FILE_ALIASES` in `backend/app/providers/models.py`).
- **Indices** may be omitted: the adapter computes NDVI (and NDMI when swir1 exists)
  on the fly from reflectance bands if the files are absent.
- **Fields** (`fields.geojson`, Property `id`/`field_id`) are optional; without them the
  UI still works scene-wide and the agent falls back to scene-level analysis.
- **manifest.json** (optional): per-scene quality (`flag`, `cloud_fraction`,
  `missing_fields`), injection/ground-truth catalogue — used only for demo parity and tests.

## 3. What the adapter guarantees

| Concern | Behaviour |
|---|---|
| **Metadata** | CRS, geotransform (GDAL order), resolution, nodata, scale/offset, dtype per band → normalized `SceneMetadata` |
| **Alignment** | Anchor band (red → nir → first) defines the grid; every other band must match CRS/transform/size or the scene is rejected with `RasterAlignmentError` — **misaligned rasters are never silently combined** |
| **Lazy reads** | `read_band(date, band, window=(row, col, h, w))` reads only the window; no full-scene loads in RAM paths used by tiles/inspection |
| **Scale/nodata** | SCALE/OFFSET tags applied; nodata → NaN; integer rasters without nodata tag treat 0 as nodata (except `qa`) |
| **Availability** | `list_scenes()` reports which optional bands exist per date; missing optional bands degrade gracefully (`has_band` → false, LST panels skipped) |
| **Quality** | `qa` conventions: 0 clear · 1 cloud · 2 nodata · 3 water/road — detection excludes non-clear patches |
| **Fields** | `list_fields()/get_field()/field_mask()` — mask rasterized on the anchor grid |

## 4. Validation checklist (before first real run)

```bash
# 1. does the adapter see the archive?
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
"

# 2. run the standard test-suite against it (mock is default; adapter tests reuse the same contracts)
./scripts/run_tests.sh

# 3. warm detection + launch
./scripts/start.sh
```

## 5. Contract tests already covering the adapter

`backend/tests/test_provider.py` exercises scene discovery, band discovery, raster
metadata, windowed reads, alignment consistency and field masks through the
**abstraction** — running them with `DATA_PROVIDER=geodataengine` validates a real
archive. Additional adapter-specific behaviour (alias resolution, on-the-fly index
computation, `RasterAlignmentError` on mismatched grids) lives in
`backend/app/providers/geodataengine.py` and is exercised by the mock, which inherits
the same code path.

## 6. Non-goals / safety

- The repo never references, hardcodes or assumes a real data directory.
- Whole scenes are never sent to an LLM; the agent's tools expose only summaries,
  statistics and region metadata.
- If the archive is absent or misconfigured the API returns a clear validation error
  (`ConfigError` / `SceneNotFoundError`) instead of failing silently —
  the demo default (`DATA_PROVIDER=mock`) always works.
