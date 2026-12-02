#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# CropStress Agent — one-command launch (no API keys, no real satellite data)
#   ./scripts/start.sh
# Then open http://localhost:8000
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> Checking Python dependencies…"
python3 -c "import fastapi, uvicorn, rasterio, numpy, scipy, sklearn, shapely, geopandas, PIL, httpx, pydantic" 2>/dev/null \
  || pip install -r requirements.txt

echo "==> Generating synthetic demo dataset (deterministic, ~10 s)…"
if [ ! -f demo_data/manifest.json ] || [ "${FORCE_DEMO:-0}" = "1" ]; then
  PYTHONPATH=backend python3 -m app.demo.generate --root demo_data ${FORCE_DEMO:+--force}
fi

echo "==> Initializing database…"
PYTHONPATH=backend python3 -m app.memory.init_db

echo "==> Warming detection cache…"
PYTHONPATH=backend python3 - <<'PY'
from app.config import load_settings
from app.providers.factory import create_provider
from app.detection.engine import AnomalyEngine
s = load_settings()
eng = AnomalyEngine(create_provider(s), cache_dir=s.cache_dir)
eng.warm()
print("   ", eng.summary()["total_regions"], "regions cached")
PY

if [ "${SERVE_FRONTEND:-1}" = "1" ] && [ ! -f frontend/build/index.html ]; then
  echo "==> Building frontend (one time)…"
  (cd frontend && npm install --no-audit --no-fund && npm run build)
fi

echo "==> Starting CropStress Agent on http://localhost:${PORT:-8000}"
PYTHONPATH=backend python3 backend/run.py
