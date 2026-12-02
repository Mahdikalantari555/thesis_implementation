"""Agent tools: registry completeness, typed validation, real execution."""

from __future__ import annotations

import pytest


def test_registry_has_13_tools(agent_services):
    reg = agent_services.ctx.registry
    names = reg.names()
    assert len(names) == 13
    expected = {
        "list_available_scenes", "get_scene_metadata", "list_field_boundaries",
        "get_field_statistics", "read_field_timeseries", "compute_vegetation_indices",
        "run_anomaly_detection", "extract_anomaly_regions", "compare_temporal_patterns",
        "analyze_spatial_neighbors", "generate_visual_evidence",
        "inspect_image_with_vision", "generate_investigation_report",
    }
    assert set(names) == expected


def test_schemas_are_typed(agent_services):
    for schema in agent_services.ctx.registry.schemas():
        assert schema["name"]
        assert schema["description"]
        assert "parameters" in schema
        assert schema["parameters"].get("type") == "object"


def test_invalid_arguments_rejected(agent_services):
    reg = agent_services.ctx.registry
    out = reg.run("get_scene_metadata", {})
    assert out["ok"] is False
    assert "invalid_arguments" in out["error"]
    out = reg.run("run_anomaly_detection", {"date": "2025-07-19", "mode": "banana"})
    assert out["ok"] is False
    out = reg.run("drop_database", {})
    assert out["ok"] is False


def test_scene_tools_execute(agent_services):
    reg = agent_services.ctx.registry
    out = reg.run("list_available_scenes", {})
    assert out["ok"] and out["count"] >= 6
    d = out["scenes"][-1]["date"]
    out = reg.run("get_scene_metadata", {"date": d})
    assert out["ok"] and len(out["scene"]["bands"]) >= 8
    out = reg.run("get_scene_metadata", {"date": "2031-01-01"})
    assert out["ok"] is False


def test_detection_tools_execute(agent_services):
    reg = agent_services.ctx.registry
    scenes = reg.run("list_available_scenes", {})
    d = scenes["scenes"][-1]["date"]
    out = reg.run("run_anomaly_detection", {"date": d})
    assert out["ok"] and out["summary"]["valid_patches"] > 0
    out = reg.run("extract_anomaly_regions", {"date": d})
    assert out["ok"] and out["count"] >= 1
    r = out["regions"][0]
    assert {"id", "anomaly_type", "score", "confidence", "geometry"} <= set(r)


def test_timeseries_and_compare(agent_services):
    reg = agent_services.ctx.registry
    out = reg.run("read_field_timeseries", {"field_id": "R12-06"})
    assert out["ok"] and len(out["series"]) >= 6
    out = reg.run("compare_temporal_patterns", {"field_id": "R12-06"})
    assert out["ok"] and "ndvi_delta" in out


def test_evidence_and_vision_fallback(agent_services):
    reg = agent_services.ctx.registry
    scenes = reg.run("list_available_scenes", {})
    d = scenes["scenes"][-1]["date"]
    out = reg.run("generate_visual_evidence", {"date": d, "field_id": "R12-06"})
    assert out["ok"]
    bundle = out["bundle"]["bundle_id"]
    assert out["bundle"]["synthetic"] is True
    out = reg.run("inspect_image_with_vision", {"bundle_id": bundle})
    assert out["ok"]
    obs = out["observation"]
    assert obs["source"] == "local_heuristic"
    assert "limitations" in obs and len(obs["limitations"]) >= 1
    assert 0.0 <= obs["confidence"] <= 1.0


def test_unknown_bundle_fails_gracefully(agent_services):
    out = agent_services.ctx.registry.run("inspect_image_with_vision", {"bundle_id": "ev_nope"})
    assert out["ok"] is False
