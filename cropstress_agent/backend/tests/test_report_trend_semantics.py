"""Regression tests for honest temporal trend naming and selection disclosure."""

from __future__ import annotations


def test_report_canonicalizes_legacy_trend_alias_and_discloses_selection(memory):
    from app.agent.report import ReportGenerator

    inv_id = memory.create_investigation("Review the temporal NDVI deviation")
    memory.update_investigation(
        inv_id,
        status="completed",
        provider_used="mock",
        plan_json={"intent": "investigate_field", "planner": "test"},
        evidence_json={},
        trace_json=[
            {
                "kind": "tool",
                "tool": "extract_anomaly_regions",
                "ok": True,
                "args": {"date": "2025-07-19", "field_id": "R12-06"},
                "result": {
                    "regions": [
                        {
                            "id": "AN-LEGACY-001",
                            "date": "2025-07-19",
                            "field_id": "R12-06",
                            "anomaly_type": "temporal_growth_anomaly",
                            "score": 0.99,
                            "confidence": 0.8,
                            "persistence": 0.4,
                            "area_ha": 1.2,
                            "track_id": "TRK-001",
                            "stats": {"track_trend_slope_per_day": -0.002},
                        }
                    ]
                },
            }
        ],
    )

    generated = ReportGenerator(memory).generate(inv_id)
    report = generated["report"]
    region = report["regions"][0]

    assert region["anomaly_type"] == "ndvi_trend_deviation"
    assert region["deprecated_anomaly_type_aliases"] == ["temporal_growth_anomaly"]
    assert "already-flagged regions" in region["trend_selection_disclosure"]
    assert "already-flagged regions" in report["methodology_disclosures"][
        "trend_slope_selection"
    ]
    hypothesis = next(
        item
        for item in report["possible_explanations"]
        if "NDVI magnitude/trend deviation" in item["hypothesis"]
    )
    assert "not independent evidence" in hypothesis["support"]
    assert "not a verified phenological-phase" in hypothesis["against"]
    assert "Trend-slope selection" in generated["markdown"]
