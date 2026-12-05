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

Long-job contract (AGENTS.md §7): per-scene progress with ETA on stderr, progress
records in ``progress.jsonl`` during extraction, per-stage wall time, a complete
report manifest, and ``--resume`` through an extraction cache keyed by inputs and
source fingerprint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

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


def _default_workers() -> int:
    """A minority of logical cores (AGENTS.md §7: keep CPU jobs to a subset)."""
    return max(1, min(6, (os.cpu_count() or 1) // 3))


def _git_state(repo: Path) -> Dict[str, Any]:
    """HEAD SHA and whether the code that produces the report is modified."""

    def _git(*argv: str) -> Optional[str]:
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo), *argv], capture_output=True, text=True, timeout=20
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        # Only trailing whitespace: porcelain lines start with the status "XY ",
        # and for an unstaged file the first one begins with a space.
        return proc.stdout.rstrip()

    sha = _git("rev-parse", "HEAD")
    if not sha:
        return {
            "git_sha": None,
            "git_dirty": None,
            "git_dirty_paths": None,
            "git_note": "git_unavailable_or_not_a_repository",
        }
    status = _git(
        "status", "--porcelain", "--", "cropstress_agent/backend/app", "scripts/run_mpc_benchmark.py"
    )
    paths = [line[3:] for line in (status or "").splitlines()]
    return {"git_sha": sha, "git_dirty": bool(paths), "git_dirty_paths": paths[:20]}


def _device() -> Dict[str, Any]:
    try:
        import torch
    except Exception:
        return {"device": None, "device_note": "torch_unavailable"}
    return {"device": "cuda" if torch.cuda.is_available() else "cpu", "torch_version": torch.__version__}


def _split_hash(hitl: Optional[Dict[str, Any]]) -> Optional[str]:
    """Hash of the calibration/evaluation field split, taken from the HITL result.

    The split is a pair of field sets, so the hash ignores list order.
    """
    if not isinstance(hitl, dict):
        return None
    cal, ev = hitl.get("cal_fields"), hitl.get("eval_fields")
    if not isinstance(cal, list) or not isinstance(ev, list):
        return None
    joined = "|".join(sorted(map(str, cal))) + "#" + "|".join(sorted(map(str, ev)))
    return hashlib.sha256(joined.encode()).hexdigest()[:16]


class _Progress:
    """Extraction bar on stderr; stage records and throttled scene records in the file.

    ``tqdm`` disables itself when stderr is not a TTY (``nohup``, ``tee``); the
    periodic scene record is then printed to stderr as well, so a log file still
    shows the rate and ETA.
    """

    def __init__(self, path: Path, *, min_interval: float = 15.0) -> None:
        self.path = path
        self.min_interval = min_interval
        self.t0 = time.time()
        self.bar: Any = None
        self._last_scene_record = 0.0
        try:
            from tqdm import tqdm

            self._tqdm = tqdm
        except Exception:
            self._tqdm = None

    @staticmethod
    def _scene_fields(event: Dict[str, Any]) -> Dict[str, Any]:
        done, total = int(event.get("done", 0)), int(event.get("total", 0))
        elapsed = float(event.get("elapsed_s", 0.0))
        rate = (done / elapsed) if elapsed > 0 else 0.0
        return {
            "scenes_done": done,
            "scenes_total": total,
            "rate_per_s": round(rate, 3),
            "eta_s": round((total - done) / rate, 1) if rate > 0 else None,
        }

    def __call__(self, event: Dict[str, Any]) -> None:
        stage, kind = str(event.get("stage")), str(event.get("event"))
        now = time.time()
        if kind == "scene":
            if self.bar is not None:
                self.bar.update(1)
            if now - self._last_scene_record >= self.min_interval:
                self._last_scene_record = now
                fields = self._scene_fields(event)
                self._write({"stage": stage, "event": "progress", "elapsed_s": round(now - self.t0, 1), **fields})
                if self.bar is None:
                    print(
                        f"[mpc-benchmark] {stage} {fields['scenes_done']}/{fields['scenes_total']} "
                        f"{fields['rate_per_s']}/s eta {fields['eta_s']}s",
                        file=sys.stderr,
                        flush=True,
                    )
            return

        if stage == "extract" and kind == "start" and self._tqdm is not None:
            self.bar = self._tqdm(
                total=int(event.get("total", 0)), desc="extract scenes", unit="scene",
                file=sys.stderr, mininterval=1.0,
            )
        elif self.bar is not None:
            self.bar.close()
            self.bar = None

        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_s": round(now - self.t0, 2),
            **event,
        }
        if stage == "extract" and kind == "done":
            record.update(self._scene_fields({"done": event.get("total"), **event}))
        self._write(record)
        detail = ""
        if kind == "done":
            detail = f" in {event.get('elapsed_s')}s"
        elif kind == "start":
            extras = {k: v for k, v in event.items() if k not in ("stage", "event")}
            detail = f" {extras}" if extras else ""
        print(f"[mpc-benchmark] {stage} {kind}{detail}", file=sys.stderr, flush=True)

    def _write(self, record: Dict[str, Any]) -> None:
        _append_progress(self.path, record)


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
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help=f"Extraction threads (default {_default_workers()}); the result is identical for any value",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse the extraction cache under --out when its key (inputs + source fingerprint) matches",
    )
    parser.add_argument("--progress-interval", type=float, default=15.0, help="Min seconds between extraction progress records")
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
    workers = args.workers if args.workers and args.workers > 0 else _default_workers()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.jsonl"
    progress = _Progress(progress_path, min_interval=max(1.0, args.progress_interval))
    _append_progress(progress_path, {
        "stage": "init",
        "smoke": bool(args.smoke),
        "qa_mode": args.qa_mode,
        "workers": workers,
        "resume": bool(args.resume),
        "command": sys.argv[1:],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })

    provider = GeoDataEngineAdapter(
        args.root,
        fields_path=args.fields,
        qa_filter_mode=args.qa_mode,
    )
    fields = provider.list_fields()
    field_ids = [f.id for f in fields[:3]] if args.smoke else None
    max_dates = 12 if args.smoke else None
    epochs = args.ssl_epochs if args.train_ssl else min(12, args.ssl_epochs)

    _append_progress(progress_path, {
        "stage": "run",
        "event": "start",
        "n_fields": len(field_ids or fields),
        "max_dates": max_dates,
        "ssl_epochs": epochs,
        "train_ssl": bool(args.train_ssl),
    })
    runner = MultiMethodBenchmarkRunner(
        provider,
        qa_filter_mode=args.qa_mode,
        seed=args.seed,
        crop_type=args.crop,
    )
    result = runner.run_archive(
        field_ids=field_ids,
        max_dates=max_dates,
        ssl_epochs=epochs,
        workers=workers,
        progress=progress,
        cache_dir=out_dir / "cache",
        resume=args.resume,
    )

    hitl_cal = None
    hitl_eval = None
    t_hitl = time.time()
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
    hitl_s = round(time.time() - t_hitl, 3)

    # Export per-pixel per-date table as JSONL for downstream inspection/platform ingest
    stem = "smoke_metrics.json" if args.smoke else "benchmark_metrics.json"
    out_json = out_dir / stem
    px_path = out_dir / ("smoke_pixel_anomalies.jsonl" if args.smoke else "pixel_anomalies.jsonl")
    n_rows = len(result["pixel_records"])
    progress({"stage": "export", "event": "start", "n_rows": n_rows, "path": str(px_path)})
    t_export = time.time()
    with open(px_path, "w", encoding="utf-8") as fh:
        # Column-formatted JSON Lines, byte for byte what json.dumps gives per row.
        for text in result["pixel_records"].json_lines():
            fh.write(text)
    export_s = round(time.time() - t_export, 3)
    progress({"stage": "export", "event": "done", "elapsed_s": export_s})

    wall = round(time.time() - t0, 2)
    timings = {**result["timings"], "hitl_s": hitl_s, "export_s": export_s, "total_s": wall}
    archive = result["archive"]
    summary = {
        "data_source": str(Path(args.root).resolve()),
        "smoke": bool(args.smoke),
        "qa_mode": result["qa_mode"],
        "crop_type": result["crop_type"],
        "seed": args.seed,
        "seeds": [args.seed],
        "n_seeds": 1,
        "seed_note": "single seed; no spread estimated",
        "n_dates": result["n_dates"],
        "n_pixels": result["n_pixels"],
        "n_fields": archive["n_fields"],
        "field_ids": archive["field_ids"],
        "date_range": {"first": archive["first_scene"], "last": archive["last_scene"]},
        "scene_sensors": archive["sensors"],
        "ssl": {"train_ssl": bool(args.train_ssl), "epochs_requested": args.ssl_epochs, "epochs_used": epochs},
        "workers": result["workers"],
        "device": _device(),
        "git": _git_state(REPO_ROOT),
        "split_hash": _split_hash(hitl_cal or hitl_eval),
        "cache": result["cache"],
        "timings": timings,
        "wall_seconds": wall,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "methods": result["methods"],
        "persistent_farms": result["persistent_farms"],
        "hitl_calibration": hitl_cal,
        "hitl_evaluation": hitl_eval,
    }
    out_json.write_text(json.dumps(_jsonable(summary), indent=2, allow_nan=False), encoding="utf-8")

    _append_progress(progress_path, {"stage": "done", "wall_seconds": wall, "output": str(out_json)})
    stage_txt = " ".join(f"{k[:-2]}={v}s" for k, v in timings.items() if k.endswith("_s"))
    cache = result["cache"]
    print(
        f"[mpc-benchmark] done in {wall}s -> {out_json} ({n_rows} pixel-date rows)"
        f" | workers={result['workers']} cache={cache['lookup']}->{cache['status']} | {stage_txt}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
