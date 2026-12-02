#!/usr/bin/env bash
# Full backend test suite (CPU-only, no network, no API keys).
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=backend python3 -m pytest backend/tests -q "$@"
