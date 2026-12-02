"""Weather REST API tests — offline via httpx.MockTransport injection."""
from __future__ import annotations

from dataclasses import replace
from datetime import date as _date, timedelta

import httpx
import pytest

from app.weather.openmeteo import OpenMeteoProvider

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _daily_payload(request: httpx.Request):
    params = request.url.params
    start = _date.fromisoformat(params["start_date"])
    end = _date.fromisoformat(params["end_date"])
    dates, t, pr, rh = [], [], [], []
    d = start
    while d <= end:
        dates.append(d.isoformat())
        t.append(25.0 + (d.timetuple().tm_yday % 7))
        pr.append(0.0 if d.day % 3 else 2.5)
        rh.append(40.0)
        d += timedelta(days=1)
    return {
        "latitude": float(params["latitude"]),
        "longitude": float(params["longitude"]),
        "timezone": "UTC",
        "daily": {
            "time": dates,
            "temperature_2m_min": [v - 5 for v in t],
            "temperature_2m_max": [v + 5 for v in t],
            "temperature_2m_mean": t,
            "precipitation_sum": pr,
            "relative_humidity_2m_mean": rh,
        },
        "daily_units": {
            "time": "iso8601", "temperature_2m_min": "°C", "temperature_2m_max": "°C",
            "temperature_2m_mean": "°C", "precipitation_sum": "mm",
            "relative_humidity_2m_mean": "%",
        },
    }


@pytest.fixture(scope="module")
def wx_client(settings, tmp_path_factory):
    from fastapi.testclient import TestClient
    from app.api import create_app

    var = tmp_path_factory.mktemp("wx_var")
    prov = OpenMeteoProvider(
        archive_url=ARCHIVE_URL,
        cache_dir=var / "weather",
        timeout_s=5.0,
        max_retries=1,
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_daily_payload(req))),
    )
    app = create_app(replace(settings, db_path=var / "wx.db"), weather_provider=prov)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def offline_client(settings, tmp_path_factory):
    from fastapi.testclient import TestClient
    from app.api import create_app

    var = tmp_path_factory.mktemp("wx_off")

    def _fail(req):
        raise httpx.ConnectError("offline")

    prov = OpenMeteoProvider(archive_url=ARCHIVE_URL, cache_dir=var / "weather",
                             timeout_s=1.0, max_retries=0,
                             transport=httpx.MockTransport(_fail))
    app = create_app(replace(settings, db_path=var / "off.db"), weather_provider=prov)
    with TestClient(app) as c:
        yield c


def test_weather_history(wx_client):
    r = wx_client.get("/api/weather", params={
        "lon": 48.5, "lat": 31.2, "start": "2024-05-01", "end": "2024-05-10",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    wx = body["weather"]
    assert wx["dates"][0] == "2024-05-01" and wx["dates"][-1] == "2024-05-10"
    assert len(wx["dates"]) == 10
    assert wx["units"]["precipitation_sum"] == "mm"
    assert "vpd_kpa" in wx["daily"]                      # derived, flagged
    assert wx["derived"]["vpd_kpa"]["derived"] == "true"
    p = wx["provenance"]
    assert p["source"] == "open-meteo"
    assert p["source_kind"] == "reanalysis"
    assert p["endpoint"] == ARCHIVE_URL
    assert p["latitude"] == 31.2 and p["longitude"] == 48.5
    assert p["timezone"] == "UTC"
    assert p["retrieved_at"]


def test_weather_at_date_windows(wx_client):
    r = wx_client.get("/api/weather/at-date", params={
        "date": "2024-05-10", "lon": 48.5, "lat": 31.2, "windows": "0,7",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    assert body["location"]["kind"] == "point"
    aggs = body["aggregates"]
    assert aggs["acquisition_date"] == "2024-05-10"
    assert set(aggs["windows"].keys()) == {"0", "7"}
    w0 = aggs["windows"]["0"]["aggregates"]["temperature_2m_mean"]
    assert w0["value"] is not None and w0["n_obs"] == 1
    w7 = aggs["windows"]["7"]["aggregates"]["precipitation_sum"]
    assert w7["rule"] == "sum" and w7["n_dates"] == 7
    assert "sufficient" in aggs["note"]


def test_weather_at_date_field_centroid(wx_client, settings):
    from app.providers.factory import create_provider

    prov = create_provider(settings)
    fld = prov.list_fields()[0]
    r = wx_client.get("/api/weather/at-date", params={
        "date": "2024-05-10", "field_id": fld.id, "windows": "0,3",
    })
    body = r.json()
    assert body["available"] is True
    assert body["location"]["kind"] == "field_centroid"
    assert body["location"]["field_id"] == fld.id
    assert body["location"]["lon"] == pytest.approx(fld.centroid[0], abs=1e-6)


def test_weather_bad_params(wx_client):
    assert wx_client.get("/api/weather/at-date", params={"date": "2024-05-10"}).status_code == 400
    assert wx_client.get("/api/weather/at-date", params={
        "date": "2024-05-10", "lon": 1, "lat": 1, "windows": "abc"}).status_code == 400
    assert wx_client.get("/api/weather/at-date", params={
        "date": "05-10-2024", "lon": 1, "lat": 1}).status_code == 400
    assert wx_client.get("/api/weather/at-date", params={
        "date": "2024-05-10", "field_id": "NOPE"}).status_code == 404


def test_weather_degrades_without_blocking_app(offline_client):
    # the app itself is healthy
    assert offline_client.get("/api/health").status_code == 200
    r = offline_client.get("/api/weather", params={
        "lon": 48.5, "lat": 31.2, "start": "2024-05-01", "end": "2024-05-02",
    })
    assert r.status_code == 200                     # NOT a 5xx
    body = r.json()
    assert body["available"] is False
    assert body["reason"] == "unreachable"
    assert body["weather"] is None
    r = offline_client.get("/api/weather/at-date", params={
        "date": "2024-05-10", "lon": 48.5, "lat": 31.2,
    })
    assert r.status_code == 200 and r.json()["available"] is False


def test_weather_disabled(settings, tmp_path_factory):
    from fastapi.testclient import TestClient
    from app.api import create_app

    var = tmp_path_factory.mktemp("wx_dis")
    app = create_app(replace(settings, db_path=var / "d.db", weather_enabled=False))
    with TestClient(app) as c:
        body = c.get("/api/weather", params={
            "lon": 1, "lat": 1, "start": "2024-05-01", "end": "2024-05-02",
        }).json()
        assert body == {"available": False, "reason": "weather_disabled", "weather": None}


def test_data_sources_exposes_weather_disclaimer(wx_client):
    body = wx_client.get("/api/data-sources").json()
    wx = body["weather"]
    assert wx["name"] == "open-meteo"
    assert "reanalysis" in wx["disclaimer"]
    assert wx["archive_url"] == ARCHIVE_URL
