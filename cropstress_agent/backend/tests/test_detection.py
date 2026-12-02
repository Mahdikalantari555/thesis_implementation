"""Anomaly detection engine: injections found, types, persistence, cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


def test_lof_failure_returns_zero_score_fallback(monkeypatch):
    from sklearn.neighbors import LocalOutlierFactor
    from app.detection.methods import lof_scores

    def fail_score_samples(self, values):  # noqa: ARG001
        raise RuntimeError("forced LOF scoring failure")

    monkeypatch.setattr(LocalOutlierFactor, "score_samples", fail_score_samples)
    scores, provenance = lof_scores(np.random.default_rng(7).normal(size=(40, 3)))

    assert np.array_equal(scores, np.zeros(40))
    assert provenance["method"] == "lof"
    assert provenance["estimator"] == "zero_scores"
    assert provenance["fallback"] == "zero_scores"
    assert "forced LOF scoring failure" in provenance["reason"]


def test_mahalanobis_failure_records_empirical_estimator(monkeypatch):
    from sklearn.covariance import MinCovDet
    from app.detection.methods import robust_mahalanobis_scores

    def fail_mcd(self, values):  # noqa: ARG001
        raise RuntimeError("forced MCD failure")

    monkeypatch.setattr(MinCovDet, "fit", fail_mcd)
    scores, provenance = robust_mahalanobis_scores(
        np.random.default_rng(11).normal(size=(60, 3))
    )

    assert np.isfinite(scores).all()
    assert np.any(scores > 0)
    assert provenance["method"] == "mahalanobis"
    assert provenance["estimator"] == "empirical_covariance"
    assert provenance["fallback"] == "empirical_covariance"
    assert "forced MCD failure" in provenance["reason"]


def test_causal_temporal_score_is_invariant_to_later_extreme_scene():
    from app.detection.methods import causal_temporal_deviation_scores

    series = np.array([
        [0.20, 0.50],
        [0.30, 0.55],
        [0.35, 0.48],
        [0.10, 0.60],
    ])
    valid = np.ones(len(series), dtype=bool)
    original, original_n = causal_temporal_deviation_scores(series, valid)
    extended = np.vstack([series, np.array([[99.0, -99.0]])])
    rescored, rescored_n = causal_temporal_deviation_scores(
        extended, np.ones(len(extended), dtype=bool)
    )

    assert np.allclose(original, rescored[: len(series)], equal_nan=True)
    assert np.array_equal(original_n, rescored_n[: len(series)])
    assert np.isnan(original[:2]).all()  # no fabricated score before spread is estimable
    assert np.isfinite(original[2:]).all()


@pytest.mark.parametrize(
    ("quality_state", "valid_fraction", "cloud_fraction", "reason"),
    [
        ("flagged", 0.0, 0.1, "QA marks every pixel invalid"),
        ("flagged", 0.4, 0.8, "QA-derived cloud fraction exceeds threshold"),
        ("unknown", None, None, "QA band unavailable"),
    ],
    ids=["all-invalid", "qa-cloudy", "qa-absent"],
)
def test_nonclear_qa_never_fabricates_temporal_scores(
    provider, settings, monkeypatch, quality_state, valid_fraction, cloud_fraction, reason
):
    from app.detection.engine import AnomalyEngine

    def quality(_date):
        return {
            "temporal_validity": quality_state,
            "valid_fraction": valid_fraction,
            "cloud_fraction": cloud_fraction,
            "cloud_fraction_source": "qa_pixel" if cloud_fraction is not None else None,
            "reason": reason,
        }

    monkeypatch.setattr(provider, "qa_summary", quality)
    detector = AnomalyEngine(provider, cache_dir=settings.cache_dir / f"qa-{quality_state}-{cloud_fraction}")
    context = detector.temporal_context()

    assert not context.valid_dates.any()
    assert {record["temporal_validity"] for record in context.date_quality} == {quality_state}
    assert np.isnan(context.z).all()
    result = detector.detect(provider.scene_dates()[-1], mode="temporal")
    assert np.isnan(result.method_scores["temporal_deviation"]).all()
    provenance = result.method_provenance["temporal_deviation"]
    assert provenance["estimator"] == "absent"
    assert provenance["fallback"] == "absent"
    assert reason in provenance["reason"]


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
    assert any(r.anomaly_type == "ndvi_trend_deviation" for r in r1206)


def test_region_metadata_quality(engine):
    for regs in engine.regions_all().values():
        for r in regs:
            assert r.id.startswith("AN-")
            assert r.score >= 0.5 and r.score <= 1.0
            assert 0.0 <= r.confidence <= 1.0
            assert r.anomaly_type in {
                "spectral_anomaly", "ndvi_trend_deviation", "spatial_anomaly",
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
