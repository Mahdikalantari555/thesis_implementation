#!/usr/bin/env python3
"""Multi-method phenology-aware anomaly benchmark CLI for MPC L30/S30/S1 archive.

Implements:
- M1: Phenology-Aware Robust Z (tau-conditioned median/MAD)
- M2: Unsupervised Isolation Forest on phase-normalized residuals
- M3: Lightweight SSL Masked Temporal Autoencoder (trained from zero on normal windows)
- M4: OlmoEarth v1.2 Nano phase-conditioned IF (if weights/embeddings supplied; else absent)
- Per-pixel per-date anomaly export + whole-timeseries persistent farm summary
- Disjoint field-split HITL calibration & held-out blind evaluation from SQLite annotations

All numeric outputs serialize via ``json.dumps(..., allow_nan=False)`` (NaN -> null).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "cropstress_agent" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _jsonable(obj: Any) -> Any:
    import math
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _append_progress(path: Path, event: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(_jsonable(event), allow_nan=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MPC multi-method phenology-aware anomaly benchmark.")
    parser.add_argument("--root", required=True, help="Path to MPC subset root (L30/S30/S1)")
    parser.add_argument("--fields", default=None, help="Optional path to Farms_subset.geojson")
    parser.add_argument("--qa-mode", default="flags_only", choices=["flags_only", "strict_cloud", "spatial_outlier_cloud"])
    parser.add_argument("--crop", default="sugarcane", choices=["sugarcane", "wheat", "rice"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ssl-epochs", type=int, default=25)
    parser.add_argument("--train-ssl", action="store_true", help="Run full SSL epochs (else lightweight default)")
    parser.add_argument("--annotations-db", default=None, help="Path to cropstress_agent SQLite annotations DB")
    parser.add_argument("--cal-fraction", type=float, default=0.4)
    parser.add_argument("--blind-only", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Fast verification on <= 3 fields and <= 12 dates")
    parser.add_argument("--out", default="reports/mpc_benchmark")
    args = parser.parse_args()

    from app.annotations.store import AnnotationStore
    from app.detection.benchmark import (
        MultiMethodBenchmarkRunner,
        calibrate_from_pixel_labels,
        evaluate_on_held_out_labels,
    )
    from app.providers.geodataengine import GeoDataEngineAdapter

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.jsonl"
    _append_progress(progress_path, {"stage": "init", "smoke": args.smoke, "qa_mode": args.qa_mode})

    provider = GeoDataEngineAdapter(
        args.root,
        fields_path=args.fields,
        qa_filter_mode=args.qa_mode,
    )
    fields = provider.list_fields()
    field_ids: Optional[List[str]] = [f.id for f in fields[:3]] if args.smoke else None
    max_dates = 12 if args.smoke else None
    epochs = args.ssl_epochs if args.train_ssl else min(12, args.ssl_epochs)

    _append_progress(
        progress_path,
        {"stage": "extract_and_score", "n_fields": len(field_ids or fields), "max_dates": max_dates},
    )
    runner = MultiMethodBenchmarkRunner(
        provider,
        qa_filter_mode=args.qa_mode,
        seed=args.seed,
        crop_type=args.crop,
    )
    result = runner.run_archive(field_ids=field_ids, max_dates=max_dates, ssl_epochs=epochs)

    hitl_cal = None
    hitl_eval = None
    if args.annotations_db and Path(args.annotations_db).is_file():
        store = AnnotationStore(Path(args.annotations_db))
        anns = store.query(entity_type="pixel", limit=10000)
        hitl_cal = calibrate_from_pixel_labels(
            anns, result["pixel_records"], cal_fraction=args.cal_fraction
        )
        hitl_eval = evaluate_on_held_out_labels(
            anns,
            result["pixel_records"],
            calibration=hitl_cal,
            cal_fraction=args.cal_fraction,
            blind_only=args.blind_only,
        )
        _append_progress(progress_path, {"stage": "hitl_eval", "status": hitl_eval.get("status")})

    wall = round(time.time() - t0, 2)
    summary = {
        "data_source": str(Path(args.root).resolve()),
        "smoke": bool(args.smoke),
        "qa_mode": result["qa_mode"],
        "crop_type": result["crop_type"],
        "seed": args.seed,
        "n_dates": result["n_dates"],
        "n_pixels": result["n_pixels"],
        "wall_seconds": wall,
        "methods": result["methods"],
        "persistent_farms": result["persistent_farms"],
        "hitl_calibration": hitl_cal,
        "hitl_evaluation": hitl_eval,
    }
    stem = "smoke_metrics.json" if args.smoke else "benchmark_metrics.json"
    out_json = out_dir / stem
    out_json.write_text(json.dumps(_jsonable(summary), indent=2, allow_nan=False), encoding="utf-8")

    # Export per-pixel per-date table as JSONL for downstream inspection/platform ingest
    px_path = out_dir / ("smoke_pixel_anomalies.jsonl" if args.smoke else "pixel_anomalies.jsonl")
    with open(px_path, "w", encoding="utf-8") as fh:
        for row in result["pixel_records"]:
            fh.write(json.dumps(_jsonable(row), allow_nan=False) + "\n")

    _append_progress(progress_path, {"stage": "done", "wall_seconds": wall, "output": str(out_json)})
    print(f"[mpc-benchmark] done in {wall}s -> {out_json} ({len(result['pixel_records'])} pixel-date rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
