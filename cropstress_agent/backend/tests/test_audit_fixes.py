"""Security, robustness, Blind Review Mode, and two-axis annotation audit tests."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import replace

import numpy as np
import pytest


def test_json_clean_sanitizes_non_finite_and_numpy():
    from app.api import _json_clean

    payload = {
        "nan": float("nan"),
        "inf": float("inf"),
        "ninf": float("-inf"),
        "np_float": np.float32(1.25),
        "np_nan": np.float64("nan"),
        "np_int": np.int64(42),
        "nested": [1.0, float("nan"), {"x": np.float64("inf")}],
    }
    cleaned = _json_clean(payload)
    assert cleaned["nan"] is None
    assert cleaned["inf"] is None
    assert cleaned["ninf"] is None
    assert cleaned["np_float"] == pytest.approx(1.25, abs=1e-6)
    assert cleaned["np_nan"] is None
    assert cleaned["np_int"] == 42 and isinstance(cleaned["np_int"], int)
    assert cleaned["nested"] == [1.0, None, {"x": None}]
    # Must serialize strictly without allow_nan
    json.dumps(cleaned, allow_nan=False)


def test_safe_filename_strips_traversal():
    from app.api import _safe_filename

    assert "/" not in _safe_filename("../../etc/passwd")
    assert ".." not in _safe_filename("../../etc/passwd")
    assert _safe_filename("...///...") == "export"
    assert _safe_filename("INV-2026-001") == "INV-2026-001"


@pytest.fixture()
def auth_client(settings, tmp_path):
    from fastapi.testclient import TestClient
    from app.agent import reset_services
    from app.api import create_app

    cfg = replace(
        settings,
        db_path=tmp_path / "auth.db",
        evidence_dir=tmp_path / "ev",
        cache_dir=tmp_path / "cache",
        api_token="super-secret-token",
        llm_provider="openai",
        llm_base_url="https://api.example.com/v1",
        llm_api_key="initial-key-123",
        llm_model="gpt-4o-mini",
        weather_enabled=False,
    )
    app = create_app(cfg)
    try:
        with TestClient(app) as client:
            yield client, cfg
    finally:
        reset_services()


def test_bearer_auth_and_ssrf_and_live_settings(auth_client):
    client, _cfg = auth_client
    headers = {"Authorization": "Bearer super-secret-token"}

    # Public GET routes work without token, and secrets are redacted
    r_get = client.get("/api/settings")
    assert r_get.status_code == 200
    assert r_get.json()["settings"]["llm_api_key"] == "***"
    assert r_get.json()["settings"]["api_token"] == "***"

    # Mutating routes reject missing (401) or wrong (403) token
    assert client.put("/api/settings", json={"values": {"qa_filter_mode": "strict_cloud"}}).status_code == 401
    assert client.put(
        "/api/settings",
        json={"values": {"qa_filter_mode": "strict_cloud"}},
        headers={"Authorization": "Bearer wrong-token"},
    ).status_code == 403
    assert client.post("/api/detection/run").status_code == 401
    assert client.post("/api/settings/test-llm", json={"values": {}}).status_code == 401

    # SSRF scheme rejection on PUT /api/settings & POST /api/settings/test-llm
    r_ssrf = client.put(
        "/api/settings",
        json={"values": {"llm_base_url": "file:///etc/passwd", "llm_api_key": "k2"}},
        headers=headers,
    )
    assert r_ssrf.status_code == 400
    r_ssrf_test = client.post(
        "/api/settings/test-llm",
        json={"values": {"llm_base_url": "ftp://internal/host", "llm_api_key": "k2"}},
        headers=headers,
    )
    assert r_ssrf_test.status_code == 200
    assert r_ssrf_test.json()["ok"] is False

    # Key-change guard: changing base_url without re-entering api_key must fail 400
    r_guard = client.put(
        "/api/settings",
        json={"values": {"llm_base_url": "https://other.example.com/v1"}},
        headers=headers,
    )
    assert r_guard.status_code == 400
    assert "Re-enter llm_api_key" in r_guard.json()["detail"]

    # Valid update mutates runtime state and GET /api/settings reflects it immediately
    r_ok = client.put(
        "/api/settings",
        json={"values": {"qa_filter_mode": "strict_cloud", "llm_api_key": "rotated-key"}},
        headers=headers,
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["applied"]["qa_filter_mode"] == "strict_cloud"
    assert r_ok.json()["applied"]["llm_api_key"] == "***"

    r_after = client.get("/api/settings")
    assert r_after.status_code == 200
    assert r_after.json()["settings"]["qa_filter_mode"] == "strict_cloud"


def test_blind_review_mode_and_two_axis_annotations(settings, tmp_path):
    from fastapi.testclient import TestClient
    from app.annotations.store import (
        AGRONOMIC_INTERPRETATIONS,
        EVIDENCE_SOURCES,
        OBSERVED_STATUSES,
    )
    from app.agent import reset_services
    from app.api import create_app
    from app.providers.factory import create_provider

    cfg = replace(
        settings,
        db_path=tmp_path / "blind.db",
        evidence_dir=tmp_path / "ev",
        cache_dir=tmp_path / "cache",
        weather_enabled=False,
        api_token="",
    )
    prov = create_provider(cfg)
    dates = [s.date for s in prov.list_scenes()]
    fld = prov.list_fields()[0]
    lon, lat = fld.centroid

    app = create_app(cfg)
    try:
        with TestClient(app) as client:
            # 1) Blind mode strips anomaly regions/tracks/scores across inspect & timeseries
            r_insp = client.get(
                "/api/inspect",
                params={"date": dates[0], "lon": lon, "lat": lat, "blind": "true"},
            )
            assert r_insp.status_code == 200
            assert r_insp.json()["blind_mode"] is True
            assert r_insp.json()["nearby_anomalies"] == []

            r_px = client.get(
                "/api/inspect/pixel/history",
                params={
                    "lon": lon, "lat": lat, "blind": "true",
                    "include_detection": "true", "include_weather": "false",
                    "date_from": dates[0], "date_to": dates[0],
                },
            )
            assert r_px.status_code == 200
            px_body = r_px.json()
            assert px_body["blind_mode"] is True
            assert px_body["detection"] is None
            assert "detection" not in px_body["observations"][0]

            r_fh = client.get(
                "/api/inspect/field/history",
                params={
                    "field_id": fld.id, "blind": "true",
                    "include_detection": "true", "include_weather": "false",
                    "date_from": dates[0], "date_to": dates[0],
                },
            )
            assert r_fh.status_code == 200
            fh_body = r_fh.json()
            assert fh_body["blind_mode"] is True
            assert fh_body["tracklets"] == []
            assert "anomaly_regions" not in fh_body["dates"][0]

            r_ts = client.get(f"/api/fields/{fld.id}/timeseries", params={"blind": "true"})
            assert r_ts.status_code == 200
            ts_body = r_ts.json()
            assert ts_body["blind_mode"] is True
            assert all("anomaly_regions" not in row for row in ts_body["series"])

            # 2) Causal cycle extraction & QA ablation endpoints
            r_cyc = client.get("/api/cycles/extract", params={"field_id": fld.id, "crop": "sugarcane"})
            assert r_cyc.status_code == 200
            assert r_cyc.json()["field_id"] == fld.id
            assert r_cyc.json()["provenance"]["causal_only"] is True

            r_abl = client.get("/api/qa/ablation", params={"field_id": fld.id, "crop": "sugarcane"})
            assert r_abl.status_code == 200
            assert set(r_abl.json()["results"]) == {"flags_only", "strict_cloud", "spatial_outlier_cloud"}

            # 3) Two-axis annotation creation, validation, revision, and export
            tax = client.get("/api/annotations/taxonomy").json()
            assert tax["observed_statuses"] == list(OBSERVED_STATUSES)
            assert tax["agronomic_interpretations"] == list(AGRONOMIC_INTERPRETATIONS)
            assert tax["evidence_sources"] == list(EVIDENCE_SOURCES)

            bad = client.post("/api/annotations", json={
                "entity_type": "field",
                "field_id": fld.id,
                "label": "growth_anomaly",
                "observed_status": "bogus_status",
                "annotator": "expert-blind",
            })
            assert bad.status_code == 400

            created = client.post("/api/annotations", json={
                "entity_type": "field",
                "field_id": fld.id,
                "label": "possible_vegetation_stress",
                "observed_status": "gradual_decline",
                "agronomic_interpretation": "possible_water_deficit",
                "evidence_source": "blind_expert_multisensor",
                "blind_review": True,
                "annotator": "expert-blind",
                "confidence": 0.8,
            })
            assert created.status_code == 201, created.text
            ann = created.json()
            assert ann["observed_status"] == "gradual_decline"
            assert ann["agronomic_interpretation"] == "possible_water_deficit"
            assert ann["evidence_source"] == "blind_expert_multisensor"
            assert ann["blind_review"] is True

            rev = client.put(f"/api/annotations/{ann['id']}", json={
                "editor": "expert-blind",
                "observed_status": "abrupt_drop",
                "comment": "SAR drop observed",
            })
            assert rev.status_code == 200
            assert rev.json()["observed_status"] == "abrupt_drop"
            assert rev.json()["current_revision"] == 2

            csv_resp = client.get("/api/annotations/export/csv", params={"field_id": fld.id})
            rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
            assert len(rows) == 1
            assert rows[0]["observed_status"] == "abrupt_drop"
            assert rows[0]["agronomic_interpretation"] == "possible_water_deficit"
            assert rows[0]["evidence_source"] == "blind_expert_multisensor"
            assert rows[0]["blind_review"] in ("True", "true", "1")

            gj_resp = client.get("/api/annotations/export/geojson", params={"field_id": fld.id})
            gj = json.loads(gj_resp.text)
            props = gj["features"][0]["properties"]
            assert props["observed_status"] == "abrupt_drop"
            assert props["blind_review"] is True
    finally:
        reset_services()


def test_create_app_isolates_distinct_settings_without_manual_reset(settings, tmp_path):
    """Sequential create_app calls with different Settings must not leak api_token state."""
    from fastapi.testclient import TestClient
    from app.agent import reset_services
    from app.api import create_app

    cfg_auth = replace(
        settings,
        db_path=tmp_path / "iso_auth.db",
        evidence_dir=tmp_path / "ev_a",
        cache_dir=tmp_path / "cache_a",
        api_token="isolated-secret",
        weather_enabled=False,
    )
    cfg_open = replace(
        settings,
        db_path=tmp_path / "iso_open.db",
        evidence_dir=tmp_path / "ev_b",
        cache_dir=tmp_path / "cache_b",
        api_token="",
        weather_enabled=False,
    )
    try:
        with TestClient(create_app(cfg_auth)) as c_auth:
            assert c_auth.put("/api/settings", json={"values": {"qa_filter_mode": "strict_cloud"}}).status_code == 401

        with TestClient(create_app(cfg_open)) as c_open:
            r = c_open.put("/api/settings", json={"values": {"qa_filter_mode": "strict_cloud"}})
            assert r.status_code == 200
    finally:
        reset_services()

