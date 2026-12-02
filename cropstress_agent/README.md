# CropStress Agent

**Lightweight agentic GeoAI platform for unsupervised crop anomaly discovery.**

Local-first CPU geospatial processing + a transparent tool-calling agent for planning,
evidence collection and reporting. Fully functional **without any API key, GPU, or real
satellite data** — a deterministic synthetic demo dataset ships with the repo.

> **Synthetic demo data:** every metric, anomaly and image in this application is generated
> by a seeded simulator. Nothing here represents real crop stress observations, and the
> agent never attributes causes without independent evidence.

---

## Quick start (minimal commands)

```bash
# 1. Python deps (Python ≥ 3.11)
pip install -r requirements.txt

# 2. Frontend deps + build (one time, Node ≥ 20)
cd frontend && npm install && npm run build && cd ..

# 3. Launch — generates demo data, inits DB, warms detection cache, serves everything
./scripts/start.sh
```

Open **http://localhost:8000** — the FastAPI backend serves the built UI, REST API and map tiles.

<details>
<summary>Manual / development launch</summary>

```bash
# demo dataset (deterministic, regenerable)
PYTHONPATH=backend python3 -m app.demo.generate --root demo_data

# database
PYTHONPATH=backend python3 -m app.memory.init_db

# API only  → http://localhost:8000/api/health
PYTHONPATH=backend python3 backend/run.py

# UI dev server (hot reload, proxies /api → :8000)
cd frontend && npm run dev        # → http://localhost:5173
```

Optional: seed demo investigations into history:

```bash
PYTHONPATH=backend python3 scripts/seed_demo.py
```

Tests (CPU-only, offline):

```bash
./scripts/run_all.sh --checks-only   # backend pytest + dataset validation (+ var/validation/)
cd frontend && npm run check && npm test && npm run build
```
</details>

## Real thesis data (raw Landsat scenes)

The app reads **raw Landsat scene rasters** (`Data/Metric/scenes/landsat_YYYYMMDD_*` —
blue/green/red/nir08/swir16/swir22/lwir11/qa_pixel), not METRIC product rasters.
A bridge script builds a GeoDataEngine archive via **symlinks** (no data duplication):

```bash
# build archive for N scenes (default: Data/Processed/cropstress_scenes)
/home/mahdi/micromamba/envs/geo/bin/python scripts/build_raw_scene_archive.py --max-dates 20

# .env
DATA_PROVIDER=geodataengine
GEO_DATA_ENGINE_ROOT=/home/mahdi/RS/Thesis/Data/Processed/cropstress_scenes
```

Spectral indices (NDVI, SAVI, NDMI, NDWI) are computed from the raw bands via the
registry in `backend/app/detection/indices.py` — add a new index by appending an
entry to `INDEX_REGISTRY`.

**Pixel export for training** (`GET /api/export/pixels`):

```bash
curl "http://localhost:8000/api/export/pixels?date=2013-03-30&field_id=1&max_pixels=2000"
# -> JSON export metadata with download_url and the complete provenance record
curl -o pixels.csv "http://localhost:8000/api/exports/pixels_<...>.csv"
```

The ordered CSV schema starts with
`field_id, date, row, col, x, y, lon, lat, crs`; `x`/`y` retain the scene CRS and
`lon`/`lat` are WGS84 coordinates derived from the exact affine transform. They are
followed by calibrated bands (`blue, green, red, nir, swir1, swir2, lst`), registry
indices (`ndvi, savi, ndmi, ndwi, evi, msi`), `qa_raw, observation_valid`,
provider-specific decoded QA columns, optional patch-level detection-rank columns,
and finally `label, label_source, label_confidence, annotation_id`. The complete
column list for a particular export is also recorded in
`provenance.export.columns`.

`label` and `label_source` are empty unless an expert annotation matches the pixel;
when present, `label_source` is `expert_pixel` or `expert_field`. Detection scores
never create a class or label, and the endpoint does not emit percentile-derived
`healthy`, `low_stress`, `high_stress`, or `uncertain` classes.

---

## What's inside

| Area | Details |
|---|---|
| **Discovery Workspace** | MapLibre GL map · RGB / false-colour / NDVI / NDMI / LST / anomaly layers · date selector · field boundaries · pixel inspector · before/after NDVI · run investigation per field |
| **Agent Console** | 5 example natural-language intents · visible plan → tool trace → evidence evaluation → report · 13 typed tools · offline keyword planner (default) or optional LLM tool-selection |
| **Detection engine** | Robust z-score · Isolation Forest · LOF · Robust Mahalanobis · temporal deviation · spatial neighbourhood deviation · patch/region aggregation · persistence & confidence · five anomaly types |
| **Visual evidence** | RGB, false colour, NDVI/NDMI/LST, anomaly overlay, before/after bundles · structured vision observations (API optional, local heuristic fallback) · hypotheses only |
| **GeoMemory** | SQLite spatial-temporal memory · retrieve by field / bbox intersection / time range · history comparison · user feedback · survives restarts |
| **Reports** | Structured JSON + Markdown export: dataset refs, methods, regions, statistics, temporal/spatial/visual evidence, uncertainty, possible explanations (hypotheses), recommendations |
| **Reliability** | CPU-only · windowed lazy raster reads · disk caches · async investigations with progress · graceful API failures · credentials only via env/.env |

## Configuration

Copy `.env.example` → `.env` (optional — defaults run the demo with **zero keys**):

| Key | Default | Purpose |
|---|---|---|
| `DATA_PROVIDER` | `mock` | `mock` = synthetic demo · `geodataengine` = real adapter |
| `GEO_DATA_ENGINE_ROOT` | — | Root of a future GeoDataEngine archive (see docs) |
| `LLM_PROVIDER` | `none` | `none` · `openai` · `openrouter` · `gemini` · `openai_compatible` |
| `LLM_API_KEY` / `LLM_MODEL` | — | Credentials stay in env, never in source |
| `VISION_ENABLED` | `false` | Optional structured visual inspection API |

The LLM is used **only** for planning / tool selection / report polish. It never receives
raster data, and every argument it proposes is validated against real scenes and fields —
it cannot invent results, scores or dates.

## Map extents and bilingual UI

`GET /api/scenes` (and `/api/scenes/{date}`, plus `scene_summaries` in
`/api/overview`) report each scene's extent twice:

```json
"raster": {
  "bounds":        [233010, 3428850, 247890, 3443010],
  "crs":           "EPSG:32639",
  "bounds_wgs84":  [48.201173, 30.962968, 48.360538, 31.093875],
  "bounds_wgs84_crs": "EPSG:4326"
}
```

The WGS84 extent is derived from all four raster corners (`pyproj`, `always_xy=True`).
If the CRS is missing or unreadable, `bounds_wgs84` is `null` and
`bounds_wgs84_error` carries the reason — projected metres are never relabelled as
degrees. The map uses **only** the WGS84 extent for its camera and raster source,
derives the initial view from the data (no fixed default centre), falls back to the
field footprint and then a neutral world view, and keeps the projected CRS/bounds
visible as provenance.

**Languages.** The interface is available in English and Persian. Pick the language in
the header (or Settings); the choice is stored in `localStorage`
(`cropstress.locale`) and survives reloads. Persian renders right-to-left with the
bundled Vazirmatn font and logical CSS. Scientific wording — synthetic vs real data,
"anomaly ≠ diagnosis", reanalysis caveats, units — is authored in both dictionaries;
expert and LLM prose is shown verbatim, never machine-translated. API numbers are
never rounded or replaced for presentation, and switching language does not reload
tiles or reset the date/layer/viewport.

```bash
cd frontend
npm run test        # locale key parity, Persian orthography, provenance wording,
                    # and a scan for hardcoded prose in route markup
```

Browser evidence for both locales (screenshots plus console/page-error JSON) is
regenerated with:

```bash
# 1. backend + frontend running (see scripts/run_all.sh and frontend/README notes)
# 2. headless Chromium available to Playwright
python3 scripts/browser_map_evidence.py --chromium /path/to/chromium \
    --base-url http://127.0.0.1:5173
# -> reports/cropstress-agent/bilingual-map/{en,fa}-map.png, fa-map-narrow.png,
#    fa-expert.png, console-{en,fa,fa-expert}.json, summary.json
```

The script exits non-zero if a page error, console error, failed same-origin request
or missing WGS84 extent is recorded; offline basemap fetches are recorded separately
(scene raster, fields and anomalies stay visible without OSM).

## Architecture (one paragraph)

`frontend/` (SvelteKit + TypeScript + Tailwind + MapLibre GL) talks to a `FastAPI` backend
(`backend/app/`) that composes: **providers** (GeoDataProvider abstraction → Mock demo /
GeoDataEngine adapter), **detection** (six-method unsupervised ensemble with region
tracking), **perception** (PIL evidence rendering + optional vision), **memory**
(GeoSQLite GeoMemory), and a **transparent agent** (planner → 13 typed tools → execution
controller → observation collector → evidence evaluator → report generator) — no heavy
agent framework. See `docs/ARCHITECTURE.md` and `docs/GEODATA_ENGINE_INTEGRATION.md`.

## Repository layout

```
backend/app/
  config.py            # env + .env settings, validation (no secrets in source)
  providers/           # GeoDataProvider ABC, mock demo, GeoDataEngine adapter
  detection/           # features, six methods, regions, tracklets, classification
  perception/          # evidence bundles (RGB/NDVI/anomaly/before-after)
  memory/              # GeoMemory SQLite (investigations + memory records)
  agent/               # planner, 13 tools, runner, evaluator, vision, report
  llm/                 # OpenAI-compatible + Gemini client (optional)
  api/                 # FastAPI routes, XYZ tiles, SPA serving
frontend/src/          # routes: Overview · Workspace · Console · Memory · History · Settings
demo_data/             # generated synthetic dataset (regenerable)
scripts/               # start.sh · generate_demo.sh · run_tests.sh · seed_demo.py
docs/                  # architecture + GeoDataEngine integration guide
```

## Acceptance highlights

- 🟢 Launches with no real data and no API keys (`./scripts/start.sh`)
- 🟢 Explorable map with layers, fields, dates, pixel inspection, before/after
- 🟢 All detection runs locally on CPU (no full-raster RAM loads)
- 🟢 Console-driven multi-tool investigation ends in an evidence-based report
- 🟢 Visual evidence bundles work without any vision API
- 🟢 History & memory persist in SQLite across restarts
- 🟢 GeoMemory queries by field / spatial intersection / time range
- 🟢 `DATA_PROVIDER=geodataengine` activates the real adapter without redesign
- 🟢 Dark scientific workspace UI, synthetic data clearly labelled everywhere
- 🟢 Map framed from WGS84 scene bounds; no projected-metre camera errors
- 🟢 English + Persian (RTL) interface with identical scientific wording
