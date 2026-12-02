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
./scripts/run_tests.sh            # 54 tests: provider, dataset, detection, agent, memory, report, API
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
# -> JSON with class counts + download_url
curl -o pixels.csv "http://localhost:8000/api/exports/pixels_<...>.csv"
```

Columns: `field_id, date, row, col, easting, northing, crs, blue, green, red, nir,
swir1, swir2, thermal, qa, ndvi, savi, ndmi, ndwi, anomaly_score, confidence, label`.
Labels (`healthy / low_stress / high_stress / uncertain`) are **heuristic**
(scene NDVI-deviation percentiles p50/p90; non-finite → `uncertain`), not ground truth.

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
