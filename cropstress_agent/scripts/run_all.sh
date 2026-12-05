#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# CropStress Agent — one command to run everything.
#
#   ./scripts/run_all.sh                 # full run: verify + launch
#   ./scripts/run_all.sh --checks-only   # tests + dataset validation, no server
#   PORT=8001 ./scripts/run_all.sh       # launch on another port
#   FR_PORT=5174 ./scripts/run_all.sh   # frontend dev server on another port
#
# Uses the geo micromamba environment explicitly (no system Python, no keys).
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

GEO_ENV="${GEO_ENV:-/home/mahdi/micromamba/envs/geo}"
PY="$GEO_ENV/bin/python"
MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/home/mahdi/micromamba}"
export MAMBA_ROOT_PREFIX

RUN_TESTS=1 RUN_VALIDATION=1 RUN_WARM=1 RUN_FRONTEND=1 RUN_SERVER=1 RUN_DEV_UI=1
FORCE_DEMO=0
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
FR_PORT="${FR_PORT:-5173}"
VALIDATE_DATES="${VALIDATE_DATES:-5}"
VALIDATE_ROOT="${VALIDATE_ROOT:-}"
PRODUCT="${PRODUCT:-}"
VALIDATE_OUT="${VALIDATE_OUT:-var/validation}"

usage() {
  cat <<'USAGE'
Usage: ./scripts/run_all.sh [options]

Options:
  --checks-only        Run backend tests + dataset validation only (no server).
  --no-tests           Skip the backend pytest suite.
  --no-validate        Skip scripts/validate_real_dataset.py.
  --no-warm            Skip detection-cache warming.
  --no-frontend        Skip the frontend build (still serves an existing build).
  --no-dev-ui          Do not start the Vite dev server (UI only on the API port).
  --no-server          Run all checks/setup but do not start the API server.
  --force-demo         Regenerate the synthetic demo dataset.
  --port N             Server port (default 8000; honours $PORT).
  --fr-port N          Frontend dev-server port (default 5173; honours $FR_PORT).
  --host ADDR          Server bind address (default 0.0.0.0).
  --dates N            Max scene dates in dataset validation (default 5).
  --validate-root PATH Override the dataset root used by validation.
  --product NAME       Declared source product for calibration defaults
                       (default: landsat_c2_level2 for the real archive).
  -h, --help           Show this help.

Environment: GEO_ENV, PORT, FR_PORT, HOST, VALIDATE_DATES, VALIDATE_ROOT, PRODUCT,
             VALIDATE_OUT, DATA_PROVIDER, PRODUCT.
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --checks-only) RUN_WARM=0; RUN_FRONTEND=0; RUN_SERVER=0; RUN_DEV_UI=0 ;;
    --no-tests) RUN_TESTS=0 ;;
    --no-validate) RUN_VALIDATION=0 ;;
    --no-warm) RUN_WARM=0 ;;
    --no-frontend) RUN_FRONTEND=0 ;;
    --no-dev-ui) RUN_DEV_UI=0 ;;
    --fr-port) FR_PORT="${2:?--fr-port needs a value}"; shift ;;
    --no-server) RUN_SERVER=0 ;;
    --force-demo) FORCE_DEMO=1 ;;
    --port) PORT="${2:?--port needs a value}"; shift ;;
    --host) HOST="${2:?--host needs a value}"; shift ;;
    --dates) VALIDATE_DATES="${2:?--dates needs a value}"; shift ;;
    --validate-root) VALIDATE_ROOT="${2:?--validate-root needs a value}"; shift ;;
    --product) PRODUCT="${2:?--product needs a value}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

fail() { echo "[run_all] ERROR: $*" >&2; exit 1; }

# Everything this script starts dies with it, including on Ctrl+C. Children run
# in the background and are waited for, so a child that ignores SIGINT cannot
# keep the launcher (or itself) alive.
CHILD_PIDS=()
cleanup() {
  for p in ${FRONTEND_PID:-} ${SERVER_PID:-} "${CHILD_PIDS[@]}"; do
    [ -n "$p" ] && kill -TERM -- "-$p" "$p" 2>/dev/null || true
  done
  # Give graceful shutdowns (uvicorn) a few seconds, then force.
  for _ in 1 2 3 4 5; do
    alive=0
    for p in "${CHILD_PIDS[@]}" ${SERVER_PID:-}; do
      kill -0 "$p" 2>/dev/null && alive=1
    done
    [ "$alive" -eq 1 ] || break
    sleep 1
  done
  for p in ${FRONTEND_PID:-} ${SERVER_PID:-} "${CHILD_PIDS[@]}"; do
    [ -n "$p" ] && kill -KILL -- "-$p" "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

# Run a foreground command under the cleanup guarantee.
run_child() { "$@" & CHILD_PIDS+=("$!"); wait "$!"; }
step() { echo; echo "[run_all] ==> $*"; }

# --- Activate the geo environment -----------------------------------------
if [ ! -x "$PY" ]; then
  fail "geo Python not found at $PY (set GEO_ENV to the environment root)."
fi
if command -v micromamba >/dev/null 2>&1; then
  eval "$(micromamba shell hook --shell=bash)"
  micromamba activate geo || fail "micromamba activate geo failed."
fi
export PATH="$GEO_ENV/bin:$PATH"
export PYTHONPATH="$ROOT/backend${PYTHONPATH:+:$PYTHONPATH}"

step "Environment"
echo "  python: $($PY -c 'import sys; print(sys.executable)')"
echo "  version: $($PY -c 'import sys; print(sys.version.split()[0])')"
echo "  root: $ROOT"
$PY -X utf8 -c "import fastapi,uvicorn,rasterio,numpy,scipy,sklearn,shapely,geopandas,PIL,httpx,pydantic" \
  || fail "backend dependencies are missing from the geo environment."

# Provider configuration comes from the checked-in .env unless overridden.
# Read one key from the optional .env; a missing file is normal on a fresh
# checkout (the demo works with zero configuration), so never fail here.
env_value() {
  [ -f "$ROOT/.env" ] || return 0
  sed -n "s/^[[:space:]]*$1=//p" "$ROOT/.env" 2>/dev/null | tail -1 || true
}
PROVIDER="${DATA_PROVIDER:-$(env_value DATA_PROVIDER)}"
PROVIDER="${PROVIDER:-mock}"
ARCHIVE="$(env_value GEO_DATA_ENGINE_ROOT)"
echo "  DATA_PROVIDER=$PROVIDER"
if [ "$PROVIDER" = "geodataengine" ]; then
  [ -n "$ARCHIVE" ] && [ -d "$ARCHIVE" ] \
    || fail "DATA_PROVIDER=geodataengine but GEO_DATA_ENGINE_ROOT is missing/invalid ($ARCHIVE)."
  echo "  GEO_DATA_ENGINE_ROOT=$ARCHIVE"
fi

# --- Synthetic demo (regenerable) ----------------------------------------
if [ ! -f demo_data/manifest.json ] || [ "$FORCE_DEMO" -eq 1 ]; then
  step "Generating deterministic demo dataset"
  $PY -X utf8 -m app.demo.generate --root demo_data \
    $([ "$FORCE_DEMO" -eq 1 ] && echo --force)
else
  echo "[run_all] demo dataset present (use --force-demo to regenerate)"
fi

step "Initializing GeoMemory database"
$PY -X utf8 -m app.memory.init_db

if [ "$RUN_WARM" -eq 1 ]; then
  step "Warming detection cache"
  run_child $PY -X utf8 - <<'PY'
from app.config import load_settings
from app.providers.factory import create_provider
from app.detection.engine import AnomalyEngine
s = load_settings()
eng = AnomalyEngine(create_provider(s), cache_dir=s.cache_dir)
eng.warm()
print("   ", eng.summary()["total_regions"], "regions cached")
PY
fi

# --- Verification gates ---------------------------------------------------
if [ "$RUN_TESTS" -eq 1 ]; then
  step "Backend tests (pytest)"
  $PY -X utf8 -m pytest backend/tests -q \
    || fail "backend tests failed; see output above."
fi

if [ "$RUN_VALIDATION" -eq 1 ]; then
  step "Dataset validation (software checks only — NOT scientific validation)"
  val_root="$VALIDATE_ROOT"
  if [ -z "$val_root" ]; then
    if [ "$PROVIDER" = "geodataengine" ]; then val_root="$ARCHIVE"; else val_root="demo_data"; fi
  fi
  [ -d "$val_root" ] || fail "validation root does not exist: $val_root"
  val_product="$PRODUCT"
  if [ -z "$val_product" ] && [ "$PROVIDER" = "geodataengine" ]; then
    val_product="landsat_c2_level2"
  fi
  args=(--root "$val_root" --dates "$VALIDATE_DATES" --out "$VALIDATE_OUT")
  [ -n "$val_product" ] && args+=(--product "$val_product")
  $PY -X utf8 scripts/validate_real_dataset.py "${args[@]}" \
    || fail "dataset validation reported failing checks; see $VALIDATE_OUT/validation_report.json"
fi

if [ "$RUN_FRONTEND" -eq 1 ]; then
  if [ ! -f frontend/build/index.html ]; then
    step "Building frontend (one time)"
    command -v npm >/dev/null 2>&1 || fail "npm not found; build the frontend manually."
    (cd frontend && npm install --no-audit --no-fund && npm run build) \
      || fail "frontend build failed."
  else
    echo "[run_all] frontend build present"
  fi
fi

# --- Launch ---------------------------------------------------------------
if [ "$RUN_SERVER" -eq 1 ]; then
  step "Checking ports $HOST:$PORT (API) and 127.0.0.1:$FR_PORT (frontend)"
  if $PY - "$HOST" "$PORT" <<'PY'
import socket, sys
s = socket.socket()
s.settimeout(0.3)
try:
    sys.exit(0 if s.connect_ex((sys.argv[1], int(sys.argv[2]))) == 0 else 1)
finally:
    s.close()
PY
  then
    fail "port $PORT is already in use (set PORT=8001 or stop the existing server)."
  fi
  if [ "$RUN_DEV_UI" -eq 1 ] && $PY - "127.0.0.1" "$FR_PORT" <<'PY'
import socket, sys
s = socket.socket()
s.settimeout(0.3)
try:
    sys.exit(0 if s.connect_ex((sys.argv[1], int(sys.argv[2]))) == 0 else 1)
finally:
    s.close()
PY
  then
    fail "frontend port $FR_PORT is already in use (set FR_PORT=5174 or stop that process)."
  fi

  step "Starting CropStress Agent API on http://localhost:$PORT"
  PYTHONPATH="$ROOT/backend" $PY -X utf8 backend/run.py --host "$HOST" --port "$PORT" &
  SERVER_PID=$!
  FRONTEND_PID=""
  export API_PORT="$PORT"

  echo "[run_all] waiting for /api/health ..."
  ready=0
  for _ in $(seq 1 60); do
    if $PY - "$PORT" <<'PY' >/dev/null 2>&1
import sys, urllib.request
sys.exit(0 if urllib.request.urlopen(
    f"http://127.0.0.1:{sys.argv[1]}/api/health", timeout=1).status == 200 else 1)
PY
    then ready=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || fail "server exited during startup; see output above."
    sleep 1
  done
  [ "$ready" -eq 1 ] || fail "server did not become healthy within 60 s."

  if [ "$RUN_DEV_UI" -eq 1 ]; then
    step "Starting frontend dev server on http://localhost:$FR_PORT"
    command -v npm >/dev/null 2>&1 && command -v setsid >/dev/null 2>&1 \
      || fail "npm/setsid not found; the API is still up on port $PORT (or re-run with --no-dev-ui)."
    # The dev server runs in its own process group so npm/vite exit with this script.
    setsid npm run dev --prefix frontend -- --port "$FR_PORT" &
    FRONTEND_PID=$!
  fi

  echo "[run_all] READY: API http://localhost:$PORT$([ "$RUN_DEV_UI" -eq 1 ] && echo "  UI http://localhost:$FR_PORT")  (Ctrl+C to stop)"
  wait "$SERVER_PID"
else
  step "All requested checks completed; no server started."
fi
