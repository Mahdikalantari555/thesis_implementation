"""Integration: scripts/validate_real_dataset.py against the demo archive.

The demo tree is written in the same physical layout the real GeoData
Engine provides, so this exercises the full validation workflow end to
end (discovery → calibration → alignment → QA → indices → aggregation →
pixel round-trip → export correctness → performance). The METRIC-archive
run itself is owner-gated (no archive in the sandbox).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # cropstress_agent/
SCRIPT = ROOT / "scripts" / "validate_real_dataset.py"


def _validation_module():
    spec = importlib.util.spec_from_file_location("validate_real_dataset", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_git_provenance_records_null_with_reason_when_git_unavailable(monkeypatch):
    module = _validation_module()

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("git missing")

    monkeypatch.setattr(module.subprocess, "run", unavailable)
    provenance = module._git_provenance()

    assert provenance["git_sha"] is None
    assert "git missing" in provenance["git_sha_reason"]
    assert provenance["git_dirty"] is None
    assert provenance["git_dirty_reason"]


def test_index_check_reports_gross_error_hidden_by_clipping(monkeypatch):
    """A deliberately wrong red scale must not become a clean clipped NDVI pass."""
    module = _validation_module()
    monkeypatch.setattr(module, "INDEX_NAMES", ("ndvi",))

    # True red would be 0.1; the deliberately wrong -10 scale yields -1.0.
    # Raw NDVI is -3, while the production API clips it to -1.
    arrays = {
        "red": np.full((2, 2), 0.1 * -10.0),
        "nir": np.full((2, 2), 0.5),
    }

    class Provider:
        def get_scene(self, date):
            return SimpleNamespace(
                bands={name: SimpleNamespace(path=f"{name}.tif") for name in arrays}
            )

        def read_band(self, date, band):
            return arrays[band]

    report = module.Report()
    module.check_indices(Provider(), ["2025-01-01"], report)
    check = next(c for c in report.checks if c["id"] == "index_values")

    assert check["status"] == "fail"
    assert check["valid_range"] == [-1.0, 1.0]
    assert check["preclip_out_of_range_count"] == 4
    assert check["preclip_out_of_range_fraction"] == 1.0
    assert check["clipped_count"] == 4
    assert check["raw_min"] == -3.0
    assert check["clipped_min"] == -1.0
    assert "UNCLIPPED" in check["detail"]


def test_index_check_reports_boundary_rounding_clip_without_false_violation(monkeypatch):
    from dataclasses import replace

    from app.science.indices import REGISTRY

    module = _validation_module()
    monkeypatch.setattr(module, "INDEX_NAMES", ("ndvi",))
    just_above_boundary = np.nextafter(1.0, np.inf)
    monkeypatch.setitem(
        REGISTRY,
        "ndvi",
        replace(
            REGISTRY["ndvi"],
            fn=lambda bands, params: np.full((2, 2), just_above_boundary),
        ),
    )
    arrays = {
        "red": np.full((2, 2), 0.1),
        "nir": np.full((2, 2), 0.5),
    }

    class Provider:
        def get_scene(self, date):
            return SimpleNamespace(
                bands={name: SimpleNamespace(path=f"{name}.tif") for name in arrays}
            )

        def read_band(self, date, band):
            return arrays[band]

    report = module.Report()
    module.check_indices(Provider(), ["2025-01-01"], report)
    check = next(c for c in report.checks if c["id"] == "index_values")

    assert check["status"] == "pass"
    assert check["preclip_out_of_range_count"] == 0
    assert check["clipped_count"] == 4
    assert check["raw_min"] == just_above_boundary
    assert check["clipped_max"] == 1.0
    assert "boundary clip" in check["detail"]


def test_script_selftest_on_demo_tree(demo_small, tmp_path):
    out = tmp_path / "validation"
    command = [
        sys.executable,
        str(SCRIPT),
        "--root",
        str(demo_small),
        "--dates",
        "2",
        "--out",
        str(out),
        "--max-pixels",
        "500",
        "--product",
        "demo_multispectral",
        "--seed",
        "31415",
    ]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    report = json.loads((out / "validation_report.json").read_text())
    assert report["status"] == "pass"
    assert report["dataset_kind"] == "synthetic"        # honestly marked
    assert report["n_dates_checked"] == 2
    assert report["counts"]["fail"] == 0
    assert report["software_validation_only"] is True
    assert "NOT scientific validation" in report["disclaimer"]

    # Complete run reconstruction lives in the JSON, not only console output.
    assert report["seed"] == 31415
    assert report["argv"] == command[1:]
    assert report["git_sha"] and len(report["git_sha"]) >= 7
    assert report["git_sha_reason"] is None
    assert isinstance(report["git_dirty"], bool)
    assert report["dataset_root"] == str(demo_small.resolve())
    assert report["dataset_root_reason"] is None
    assert report["product"] == "demo_multispectral"
    assert report["product"] == report["dataset"]["product"]
    assert report["product_reason"] is None
    assert report["dates_checked"] == sorted(report["dates_checked"])
    assert len(report["dates_checked"]) == 2
    assert report["dates_checked_reason"] is None
    assert report["n"] == 500
    assert report["n_reason"] is None
    assert report["n_requested_max"] == 500
    assert report["wall_time_seconds"] == report["performance"]["total_seconds"]
    assert report["wall_time_seconds"] > 0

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
    assert report["seed"] == 42
    assert report["dataset_root"] == str((tmp_path / "nope").resolve())
    assert report["product"] is None and report["product_reason"]
    assert report["dates_checked"] is None and report["dates_checked_reason"]
    assert report["n"] is None and report["n_reason"]
    assert report["wall_time_seconds"] >= 0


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
