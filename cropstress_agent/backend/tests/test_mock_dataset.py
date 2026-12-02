"""Deterministic mock dataset: seed reproducibility, injections, quality flags."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def test_manifest_present(provider):
    root = Path(provider.root)
    assert (root / "manifest.json").exists()
    assert (root / "fields.geojson").exists()
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest.get("synthetic") is True
    assert "synthetic_injections" in manifest
    assert len(manifest["scenes"]) == len(provider.scene_dates())
    scene_list = list(manifest["scenes"].values())


def test_determinism():
    """Same seed → bit-identical NDVI arrays across two generations."""
    from app.demo.generate import main as gen_main
    import tempfile

    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
        gen_main(["--root", td1, "--small", "--force", "--seed", "7"])
        gen_main(["--root", td2, "--small", "--force", "--seed", "7"])
        from app.config import Settings
        from app.providers.factory import create_provider

        p1 = create_provider(Settings(data_provider="mock", demo_data_root=Path(td1)))
        p2 = create_provider(Settings(data_provider="mock", demo_data_root=Path(td2)))
        d = p1.scene_dates()[3]
        a = p1.read_band(d, "ndvi")
        b = p2.read_band(d, "ndvi")
        assert np.array_equal(a, b, equal_nan=True)


def test_injections_catalogued(provider):
    root = Path(provider.root)
    manifest = json.loads((root / "manifest.json").read_text())
    injections = manifest["synthetic_injections"]
    ids = {i["id"] for i in injections}
    assert {"INJ-01", "INJ-02", "INJ-03", "INJ-04"} <= ids
    fields_used = {i.get("field_id") for i in injections}
    assert "R12-06" in fields_used


def test_quality_flags_present(provider):
    root = Path(provider.root)
    manifest = json.loads((root / "manifest.json").read_text())
    scene_list = list(manifest["scenes"].values())
    flags = [s for s in scene_list if s.get("quality", {}).get("flag") != "good"]
    assert flags, "expected at least one quality-flagged scene"


def test_missing_observation(provider):
    root = Path(provider.root)
    manifest = json.loads((root / "manifest.json").read_text())
    scene_list = list(manifest["scenes"].values())
    missing = [s for s in scene_list if s.get("quality", {}).get("missing_fields")]
    assert missing, "expected a scene with missing field observations"


def test_qa_and_nodata(provider):
    dates = provider.scene_dates()
    qa = provider.read_band(dates[1], "qa")
    vals = set(np.unique(qa[~np.isnan(qa)]).tolist())
    assert vals <= {0.0, 1.0, 2.0, 3.0}
    assert 0.0 in vals  # clear pixels exist


def test_regenerate_idempotent(settings):
    from app.demo.generate import main as gen_main
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        gen_main(["--root", td, "--small", "--force"])
        m1 = json.loads((Path(td) / "manifest.json").read_text())
        gen_main(["--root", td, "--small", "--force"])
        m2 = json.loads((Path(td) / "manifest.json").read_text())
        assert m1["scenes"] == m2["scenes"]
