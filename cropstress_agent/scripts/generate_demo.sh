#!/usr/bin/env bash
# Regenerate the deterministic synthetic demo dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=backend python3 -m app.demo.generate --root demo_data --force "$@"
