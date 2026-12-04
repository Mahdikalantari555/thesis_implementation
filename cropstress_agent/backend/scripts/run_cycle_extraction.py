"""CLI runner for Causal Cycle Extraction v0.1 + QA Ablation.

Usage example (inside geo environment):
    python cropstress_agent/backend/scripts/run_cycle_extraction.py \
        --root /home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025 \
        --fields-geojson /home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson \
        --crop sugarcane \
        --qa-ablation \
        --out cropstress_agent/var/cycle_extraction_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings, load_settings  # noqa: E402
from app.detection.engine import AnomalyEngine  # noqa: E402
from app.providers.factory import create_provider  # noqa: E402
from app.science.cycle_extraction import (  # noqa: E402
    CROP_CYCLE_CONFIGS,
    extract_field_cycles,
    run_qa_ablation,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run causal cycle extraction v0.1 on an archive.")
    parser.add_argument("--root", default=None, help="Path to GEO_DATA_ENGINE_ROOT archive")
    parser.add_argument("--fields-geojson", default=None, help="Optional path to fields GeoJSON")
    parser.add_argument("--crop", default="sugarcane", choices=sorted(CROP_CYCLE_CONFIGS))
    parser.add_argument("--field-id", default=None, help="Optional single field_id to extract")
    parser.add_argument("--qa-mode", default="flags_only", choices=("flags_only", "strict_cloud", "spatial_outlier_cloud"))
    parser.add_argument("--qa-ablation", action="store_true", help="Also run 3-mode QA ablation study")
    parser.add_argument("--max-fields", type=int, default=20)
    parser.add_argument("--out", default=None, help="Optional output JSON report path")
    args = parser.parse_args(argv)

    base = load_settings()
    overrides: Dict[str, Any] = {"qa_filter_mode": args.qa_mode}
    if args.root:
        overrides["data_provider"] = "geodataengine"
        overrides["geo_data_engine_root"] = str(args.root)
    if args.fields_geojson:
        overrides["fields_geojson"] = str(args.fields_geojson)
    settings: Settings = base.overlay(overrides)

    provider = create_provider(settings)
    if not getattr(provider, "is_configured", True):
        print(json.dumps({"error": "No data archive configured. Pass --root <archive_path>."}))
        return 2

    engine = AnomalyEngine(provider, cache_dir=settings.cache_dir)
    fields = provider.list_fields()
    if args.field_id:
        fields = [f for f in fields if f.id == args.field_id]
    else:
        fields = fields[: max(1, args.max_fields)]

    field_reports: List[Dict[str, Any]] = []
    for fld in fields:
        series = engine.field_timeseries(fld.id, blind=True)
        field_reports.append(extract_field_cycles(fld.id, series, crop=args.crop))

    report: Dict[str, Any] = {
        "provider": provider.provider_info().to_dict(),
        "crop": args.crop,
        "qa_mode": args.qa_mode,
        "fields_processed": len(field_reports),
        "field_cycles": field_reports,
    }
    if args.qa_ablation:
        report["qa_ablation"] = run_qa_ablation(
            provider,
            engine,
            field_ids=[f.id for f in fields[:5]],
            crop=args.crop,
        )

    text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote cycle extraction report to {out_path}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
