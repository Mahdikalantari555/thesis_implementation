"""Anomaly detection engine: injections found, types, persistence, cache."""

from __future__ import annotations

from pathlib import Path


def test_warm_produces_regions(engine):
    summary = engine.summary()
    assert summary["total_regions"] >= 6
    assert summary["n_tracks"] >= 3


def test_persistent_injection_found(engine):
    """INJ-03 (circle, all dates) must appear as a persistent track."""
    tracks = engine.tracklets()
    persistent = [t for t in tracks if t["persistence"] >= 0.75]
    assert persistent, "expected a persistent track"
    assert any(t["field_id"] == "R12-09" for t in persistent)


def test_progressive_decline_found(engine):
    """INJ-01 on R12-06 must be detected on late dates with temporal type."""
    canon = engine.regions_all()
    r1206 = [r for regs in canon.values() for r in regs if r.field_id == "R12-06"]
    assert r1206, "expected regions in R12-06"
    assert any(r.anomaly_type == "temporal_growth_anomaly" for r in r1206)


def test_region_metadata_quality(engine):
    for regs in engine.regions_all().values():
        for r in regs:
            assert r.id.startswith("AN-")
            assert r.score >= 0.5 and r.score <= 1.0
            assert 0.0 <= r.confidence <= 1.0
            assert r.anomaly_type in {
                "spectral_anomaly", "temporal_growth_anomaly", "spatial_anomaly",
                "persistent_anomaly", "uncertain_observation",
            }
            assert r.geometry is not None
            assert r.area_ha >= 0


def test_single_date_modes(engine, provider):
    d = provider.scene_dates()[-1]
    for mode in ("ensemble", "spectral", "temporal", "spatial"):
        res = engine.detect(d, mode=mode)
        assert res.mode == mode
        assert res.flag.shape == res.valid.shape


def test_field_scoped_detection(engine, provider):
    d = provider.scene_dates()[-1]
    res = engine.detect(d, field_id="R12-06")
    assert res.field_id == "R12-06"


def test_disk_cache_roundtrip(provider, settings):
    from app.detection.engine import AnomalyEngine

    cache_dir = settings.cache_dir / "roundtrip"
    e1 = AnomalyEngine(provider, cache_dir=cache_dir)
    e1.warm()
    n1 = e1.summary()["total_regions"]
    e2 = AnomalyEngine(provider, cache_dir=cache_dir)
    n2 = e2.summary()["total_regions"]
    assert n1 == n2 and n1 > 0


def test_temporal_field_analysis(engine):
    out = engine.field_timeseries("R12-06")
    assert len(out) >= 6
    assert all("date" in row and "ndvi_median" in row for row in out)
    assert any(row.get("anomaly_regions", 0) > 0 for row in out)


def test_compare_field_dates(engine):
    out = engine.compare_field_dates("R12-06", None, None)
    assert out.get("ok", True) is not False
    assert "ndvi_delta" in out
