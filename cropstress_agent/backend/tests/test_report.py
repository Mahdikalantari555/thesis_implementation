"""Report generation: structured sections, markdown export, synthetic labelling."""

from __future__ import annotations


def test_complete_engine_trace_is_partial_without_independent_evidence():
    from app.agent.runner import EvidenceEvaluator

    trace = [
        {"kind": "tool", "tool": "run_anomaly_detection", "ok": True,
         "result": {"evidence_source": {
             "name": "anomaly engine", "type": "detection_engine",
             "independent_of_detection": False,
         }}},
        {"kind": "tool", "tool": "extract_anomaly_regions", "ok": True},
        {"kind": "tool", "tool": "read_field_timeseries", "ok": True},
        {"kind": "tool", "tool": "generate_visual_evidence", "ok": True,
         "result": {"evidence_source": {
             "name": "rendered anomaly output", "type": "rendered_engine_output",
             "independent_of_detection": False,
         }}},
    ]

    evaluation = EvidenceEvaluator().evaluate("investigate_field", trace)

    assert evaluation["trace_completeness"] == 1.0
    assert "coverage" not in evaluation
    assert evaluation["verdict"] == "partial_evidence"
    assert evaluation["corroborated"] is False
    assert evaluation["independent_evidence_sources"] == []
    assert "No independent agronomic evidence" in evaluation["independence_gap"]
    assert evaluation["l4_validated"] is False


def test_explicit_independent_source_allows_corroborated_verdict():
    from app.agent.runner import EvidenceEvaluator

    trace = [
        {"kind": "tool", "tool": "run_anomaly_detection", "ok": True},
        {"kind": "tool", "tool": "extract_anomaly_regions", "ok": True},
        {"kind": "tool", "tool": "read_field_timeseries", "ok": True},
        {"kind": "tool", "tool": "generate_visual_evidence", "ok": True},
        {
            "kind": "independent_evidence",
            "evidence_source": {
                "name": "expert annotation ANN-42",
                "type": "expert_annotation",
                "independent_of_detection": True,
            },
        },
    ]

    evaluation = EvidenceEvaluator().evaluate("investigate_field", trace)

    assert evaluation["verdict"] == "corroborated_evidence"
    assert evaluation["independence_gap"] is None
    assert evaluation["independent_evidence_sources"] == [
        {"name": "expert annotation ANN-42", "type": "expert_annotation"}
    ]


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
    assert ev["verdict"] in ("corroborated_evidence", "partial_evidence", "insufficient_evidence")
    assert 0 < ev["confidence"] <= 1
    assert isinstance(ev["covered"], list)
    assert "trace_completeness" in ev
    assert "coverage" not in ev
    assert ev["verdict"] == "partial_evidence"
    assert ev["independence_gap"]
