"""Report generation: structured sections, markdown export, synthetic labelling."""

from __future__ import annotations


def test_full_investigation_and_report(agent_services):
    runner = agent_services.runner()
    result = runner.run("Investigate field R12-06 growth")
    assert result.status == "completed"
    assert result.error is None

    # trace: plan + tools + evaluation
    kinds = {s["kind"] for s in result.trace}
    assert "plan" in kinds and "tool" in kinds and "evaluation" in kinds
    tools = [s["tool"] for s in result.trace if s["kind"] == "tool"]
    assert "run_anomaly_detection" in tools
    assert "extract_anomaly_regions" in tools
    assert "generate_visual_evidence" in tools
    assert "generate_investigation_report" in tools

    report = result.report.get("report") or {}
    # required sections
    for key in ("id", "dataset", "fields", "dates", "methods", "regions",
                "statistics", "temporal_evidence", "visual_evidence", "uncertainty",
                "possible_explanations", "recommendations", "disclaimer"):
        assert key in report, f"missing report section {key}"
    assert report["synthetic"] is True
    assert "Synthetic demonstration data" in report["disclaimer"]
    assert report["regions"], "expected regions in report"
    # no causal claims
    md = (result.report.get("markdown") or "").lower()
    for banned in ("water stress caused", "salinity caused", "disease detected"):
        assert banned not in md
    assert "synthetic" in md


def test_markdown_export_via_memory(agent_services):
    runner = agent_services.runner()
    result = runner.run("Find persistent anomalies across all fields")
    inv = agent_services.ctx.memory.get_investigation(result.investigation_id)
    assert inv["report_md"].startswith("# Investigation")
    assert inv["status"] == "completed"
    # md contains the trace summary section
    assert "Trace summary" in inv["report_md"]


def test_review_history_intent(agent_services):
    runner = agent_services.runner()
    r1 = runner.run("Review previous anomalies and memory")
    assert r1.status == "completed"
    # memory query step present
    assert any(s.get("tool") == "memory_query" for s in r1.trace if s.get("kind") == "memory")


def test_evidence_evaluation_present(agent_services):
    runner = agent_services.runner()
    result = runner.run("Explain the flagged region in field R12-09")
    ev = result.evidence
    assert ev["verdict"] in ("sufficient_evidence", "partial_evidence", "insufficient_evidence")
    assert 0 < ev["confidence"] <= 1
    assert isinstance(ev["covered"], list)
