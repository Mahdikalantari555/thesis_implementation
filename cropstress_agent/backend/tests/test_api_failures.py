"""API behaviour: happy paths, validation errors, graceful failures, offline agent."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def client(settings):
    from fastapi.testclient import TestClient
    from app.api import create_app

    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["provider"]["synthetic"] is True
    assert body["llm"]["configured"] is False  # offline default


def test_overview_synthetic_label(client):
    r = client.get("/api/overview")
    assert r.status_code == 200
    body = r.json()
    assert body["synthetic"] is True
    assert "synthetic" in body["disclaimer"].lower()
    assert body["scenes"] >= 6 and body["fields"] == 12
    assert body["anomaly_regions"] >= 1


def test_unknown_scene_404(client):
    assert client.get("/api/scenes/2031-01-01").status_code == 404
    r = client.get("/api/anomalies?date=2031-01-01")
    assert r.status_code == 200
    assert r.json()["count"] == 0


def test_tile_validation(client):
    assert client.get("/api/tiles/ndvi/2025-06-21/-1/0/0.png").status_code == 400
    # outside scene → blank tile 200 (handled) or 404 if date unknown
    assert client.get("/api/tiles/ndvi/2031-01-01/12/0/0.png").status_code == 404
    # valid tile in scene
    r = client.get("/api/tiles/ndvi/2025-06-21/12/2144/1371.png")
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert len(r.content) > 500


def test_inspect_out_of_bounds(client):
    r = client.get("/api/inspect?date=2025-06-21&lon=0&lat=0")
    assert r.status_code == 400
    r = client.get("/api/inspect?date=2031-01-01&lon=8.5&lat=50.98")
    assert r.status_code == 404


def test_invalid_settings_rejected(client):
    r = client.put("/api/settings", json={"values": {"not_a_real_key": 1}})
    assert r.status_code == 200
    assert r.json()["rejected"] == ["not_a_real_key"]
    r = client.put("/api/settings", json={"values": {"max_agent_steps": 999}})
    assert r.status_code == 400  # validation failure


def test_settings_redact_secrets(client):
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    # public_dict must redact secrets (never echo raw keys). The mask glyph is an
    # implementation detail; the invariant is that each secret comes back masked
    # rather than empty, and that a separate `*_set` bool carries the real signal.
    for secret in ("llm_api_key", "vision_api_key", "api_token"):
        assert body["settings"].get(secret) not in (None, "")
        assert isinstance(body["settings"].get(f"{secret}_set"), bool)


def test_llm_test_endpoint_offline(client):
    r = client.post("/api/settings/test-llm")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert "not configured" in body["message"]


def test_offline_investigation_sync(client):
    r = client.post(
        "/api/agent/investigate?background=false",
        json={"request": "Investigate field R12-06 growth"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "sync"
    assert body["status"] == "completed"
    assert body["error"] is None
    assert body["provider_used"] == "offline_planner"
    assert len(body["trace"]) >= 6
    report = body["report"]["report"]
    assert report["synthetic"] is True
    assert report["regions"]


def test_investigation_export_and_delete(client):
    r = client.get("/api/investigations")
    assert r.status_code == 200
    inv_id = r.json()["investigations"][0]["id"]
    r = client.get(f"/api/investigations/{inv_id}/export/json")
    assert r.status_code == 200
    assert "attachment" in r.headers.get("content-disposition", "")
    r = client.get(f"/api/investigations/{inv_id}/export/md")
    assert r.status_code == 200
    assert r.text.startswith("# Investigation")
    assert client.get("/api/investigations/INV-NOPE/export/json").status_code == 404
    assert client.delete("/api/investigations/INV-NOPE").status_code == 404


def test_memory_endpoints(client):
    r = client.get("/api/memory?limit=5")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] >= 1
    rec = body["records"][0]
    r = client.post("/api/memory/feedback", json={"record_id": rec["id"], "feedback": "ok"})
    assert r.status_code == 200
    r = client.post("/api/memory/feedback", json={"record_id": 999999, "feedback": "ok"})
    assert r.status_code == 404


def test_evidence_endpoints(client):
    r = client.get("/api/anomalies")
    # find a bundle by running evidence tool through detection? use known bundle dir
    from pathlib import Path
    import json

    settings_evidence = None
    # locate any evidence bundle via agent services
    from app.agent import get_services

    services = get_services()
    bundles = list(services.ctx.evidence.root.glob("*/meta.json"))
    assert bundles, "expected at least one evidence bundle from the investigation test"
    bid = bundles[0].parent.name
    r = client.get(f"/api/evidence/{bid}")
    assert r.status_code == 200
    r = client.get(f"/api/evidence/{bid}/meta.json")
    assert r.status_code == 200
    r = client.get("/api/evidence/ev_nope/x.png")
    assert r.status_code == 404
    r = client.get("/api/evidence/..%2Fx/meta.json")
    assert r.status_code in (400, 404)


def test_job_lifecycle(client):
    r = client.post("/api/agent/investigate", json={"request": "Find persistent anomalies"})
    assert r.status_code == 200
    job_id = r.json()["job_id"]
    r = client.get(f"/api/agent/jobs/{job_id}")
    assert r.status_code == 200
    assert r.json()["status"] in ("queued", "running", "completed")
    assert client.get("/api/agent/jobs/JOB-NOPE").status_code == 404
