#!/usr/bin/env python3
"""Seed the database with demo investigations (offline, deterministic).

Run after demo generation:  PYTHONPATH=backend python3 scripts/seed_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

REQUESTS = [
    "Investigate field R12-06 growth",
    "Find persistent anomalies across all fields",
    "Explain the flagged region in field R12-09",
    "Review previous anomalies and memory",
]


def main() -> None:
    from app.config import load_settings
    from app.agent import AgentServices

    settings = load_settings()
    services = AgentServices(settings)
    services.warm()
    for req in REQUESTS:
        print(f"→ {req}")
        result = services.runner().run(req)
        print(f"   {result.investigation_id}  {result.status}  "
              f"regions={len((result.report.get('report') or {}).get('regions') or [])}")
    print("seeded:", services.ctx.memory.stats())


if __name__ == "__main__":
    main()
