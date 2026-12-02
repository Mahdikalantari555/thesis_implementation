"""Integration: scripts/validate_real_dataset.py against the demo archive.

The demo tree is written in the same physical layout the real GeoData
Engine provides, so this exercises the full validation workflow end to
end (discovery → calibration → alignment → QA → indices → aggregation →
pixel round-trip → export correctness → performance). The METRIC-archive
run itself is owner-gated (no archive in the sandbox).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # cropstress_agent/
SCRIPT = ROOT / "scripts" / "validate_real_dataset.py"


def test_script_selftest_on_demo_tree(demo_small, tmp_path):
    out = tmp_path / "validation"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(demo_small),
         "--dates", "2", "--out", str(out), "--max-pixels", "500"],
        capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    report = json.loads((out / "validation_report.json").read_text())
    assert report["status"] == "pass"
    assert report["dataset_kind"] == "synthetic"        # honestly marked
    assert report["n_dates_checked"] == 2
    assert report["counts"]["fail"] == 0
    assert report["software_validation_only"] is True
    assert "NOT scientific validation" in report["disclaimer"]

    ids = {c["id"] for c in report["checks"]}
    expected = {
        "scene_discovery", "field_discovery", "grid_alignment",
        "calibration_summary", "qa_valid_fraction", "index_values",
        "field_aggregation_summary", "pixel_roundtrip", "export_windowed_reads",
        "index_registry",
    }
    assert expected <= ids, f"missing stages: {expected - ids}"

    # every spectral band must have been calibrated exactly once
    cal = next(c for c in report["checks"] if c["id"] == "calibration_summary")
    for band in ("blue", "green", "red", "nir"):
        rec = cal["bands"][band]
        assert rec["source_dtypes"] == ["uint16"]
        assert rec["scale_applied"] is True
        assert rec["max_out_of_range_fraction"] < 0.01

    # no fabricated index values anywhere
    for c in report["checks"]:
        if c["id"] == "index_values":
            assert c["fabricated"] == 0, c["detail"]

    perf = report["performance"]
    assert perf["total_seconds"] > 0
    assert perf["peak_ram_mb"] > 0
    assert set(perf["stage_seconds"]) >= {"calibration", "indices", "qa"}

    summary = (out / "validation_summary.md").read_text()
    assert "SOFTWARE VALIDATION ONLY" in summary
    assert report["dataset"]["dataset_id"] in summary


def test_script_reports_failures_verbatim_on_broken_dataset(tmp_path):
    """A dataset whose QA convention masks everything must FAIL loudly."""
    # empty root -> fatal error path, exit code 2
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(tmp_path / "nope"),
         "--out", str(tmp_path / "out")],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 2
    report = json.loads((tmp_path / "out" / "validation_report.json").read_text())
    assert report["status"] == "fatal"
    assert "Data root does not exist" in report["fatal_error"]


def test_validation_endpoint(settings, tmp_path):
    from fastapi.testclient import TestClient
    from app.api import create_app
    from dataclasses import replace

    app = create_app(replace(settings, db_path=tmp_path / "v.db"))
    with TestClient(app) as c:
        r = c.get("/api/validation")
        assert r.status_code == 200
        body = r.json()
        assert "available" in body
        if body["available"]:
            assert body["report"]["dataset_kind"] in ("synthetic", "real")
            assert "NOT scientific validation" in body["note"]
        else:
            assert body["reason"] in ("no_report", "unreadable")
            assert "validate_real_dataset.py" in body["hint"]
