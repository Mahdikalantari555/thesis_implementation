"""Open-Meteo weather provider tests — fully offline via httpx.MockTransport."""
from __future__ import annotations

import json

import httpx
import pytest

from app.weather.aggregation import (
    ANTECEDENT_WINDOWS,
    aggregate_series_for_date,
    aggregation_rule,
    window_dates,
)
from app.weather.base import WeatherSeries, WeatherUnavailableError
from app.weather.openmeteo import OpenMeteoProvider, _vpd_kpa

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _daily_response(dates, t_mean, precip, rh=None):
    daily = {
        "time": list(dates),
        "temperature_2m_min": [None if t is None else t - 5 for t in t_mean],
        "temperature_2m_max": [None if t is None else t + 5 for t in t_mean],
        "temperature_2m_mean": list(t_mean),
        "precipitation_sum": list(precip),
        "relative_humidity_2m_mean": list(rh) if rh else [40.0] * len(dates),
    }
    units = {
        "time": "iso8601",
        "temperature_2m_min": "°C",
        "temperature_2m_max": "°C",
        "temperature_2m_mean": "°C",
        "precipitation_sum": "mm",
        "relative_humidity_2m_mean": "%",
    }
    return {
        "latitude": 31.2, "longitude": 48.5, "timezone": "UTC",
        "utc_offset_seconds": 0, "daily": daily, "daily_units": units,
    }


def _provider(tmp_path, handler, **kw):
    transport = httpx.MockTransport(handler)
    return OpenMeteoProvider(
        archive_url=ARCHIVE_URL,
        cache_dir=tmp_path / "weather_cache",
        timeout_s=5.0,
        max_retries=kw.pop("max_retries", 2),
        max_age_days=kw.pop("max_age_days", 7),
        transport=transport,
        **kw,
    )


# --------------------------------------------------------------------------- #
# Retrieval + normalization
# --------------------------------------------------------------------------- #

def test_daily_history_normalizes_and_derives_vpd(tmp_path):
    dates = ["2024-05-0%d" % d for d in range(1, 6)]
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=_daily_response(dates, [30.0] * 5, [0.0] * 5, [40.0] * 5))

    prov = _provider(tmp_path, handler)
    series = prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-05")
    assert series.dates == dates
    assert series.daily["temperature_2m_mean"] == [30.0] * 5
    assert series.units["precipitation_sum"] == "mm"
    # derived VPD present + flagged
    assert "vpd_kpa" in series.daily
    assert series.derived["vpd_kpa"]["derived"] == "true"
    expected = _vpd_kpa(30.0, 40.0)
    assert series.daily["vpd_kpa"][0] == pytest.approx(expected)
    # provenance complete
    p = series.provenance.to_dict()
    assert p["source_kind"] == "reanalysis"
    assert p["endpoint"] == ARCHIVE_URL
    assert p["latitude"] == 31.2 and p["longitude"] == 48.5
    assert p["start_date"] == "2024-05-01" and p["end_date"] == "2024-05-05"
    assert p["timezone"] == "UTC"
    assert p["retrieved_at"]
    assert p["served_from_cache"] is False and p["stale"] is False
    assert len(calls) == 1
    q = calls[0].url.params
    assert q["daily"].startswith("temperature_2m_min,")
    assert q["timezone"] == "UTC"


def test_missing_values_stay_null(tmp_path):
    dates = ["2024-05-01", "2024-05-02"]
    resp = _daily_response(dates, [30.0, None], [1.0, None])

    prov = _provider(tmp_path, lambda r: httpx.Response(200, json=resp))
    series = prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-02")
    assert series.daily["temperature_2m_mean"] == [30.0, None]
    assert series.daily["precipitation_sum"] == [1.0, None]


def test_forecast_endpoint_labeled_forecast(tmp_path):
    dates = ["2026-12-02"]
    prov = _provider(tmp_path, lambda r: httpx.Response(200, json=_daily_response(dates, [20.0], [0.0])))
    series = prov.forecast_daily(48.5, 31.2, "2026-12-02", "2026-12-02")
    assert series.provenance.source_kind == "forecast"


# --------------------------------------------------------------------------- #
# Caching + degradation
# --------------------------------------------------------------------------- #

def test_cache_avoids_second_network_call(tmp_path):
    state = {"calls": 0}

    def handler(request):
        state["calls"] += 1
        return httpx.Response(200, json=_daily_response(["2024-05-01"], [30.0], [0.0]))

    prov = _provider(tmp_path, handler)
    s1 = prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-01")
    s2 = prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-01")
    assert state["calls"] == 1
    assert s2.provenance.served_from_cache is True
    assert s2.provenance.stale is False
    assert s2.provenance.retrieved_at == s1.provenance.retrieved_at


def test_network_down_serves_stale_cache(tmp_path):
    state = {"fail": False}

    def handler(request):
        if state["fail"]:
            raise httpx.ConnectError("offline")
        return httpx.Response(200, json=_daily_response(["2024-05-01"], [30.0], [0.0]))

    prov = _provider(tmp_path, handler, max_retries=0, max_age_days=0)  # cache immediately stale
    prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-01")
    state["fail"] = True
    series = prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-01")
    assert series.provenance.stale is True
    assert series.provenance.served_from_cache is True
    assert series.provenance.error
    assert series.daily["temperature_2m_mean"] == [30.0]  # cached data usable


def test_network_down_cold_cache_raises_unavailable(tmp_path):
    def handler(request):
        raise httpx.ConnectError("offline")

    prov = _provider(tmp_path, handler, max_retries=0)
    with pytest.raises(WeatherUnavailableError) as exc:
        prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-01")
    assert exc.value.reason == "unreachable"


def test_rate_limit_retry_then_success(tmp_path):
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json=_daily_response(["2024-05-01"], [30.0], [0.0]))

    prov = _provider(tmp_path, handler)
    series = prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-01")
    assert state["n"] == 2
    assert series.dates == ["2024-05-01"]


def test_api_error_reason_surfaced(tmp_path):
    prov = _provider(tmp_path, lambda r: httpx.Response(400, json={"reason": "Cannot initialize WeatherModel"}))
    with pytest.raises(WeatherUnavailableError) as exc:
        prov.daily_history(48.5, 31.2, "2024-05-01", "2024-05-01")
    assert "api_error" in exc.value.reason or "Cannot initialize" in exc.value.detail


def test_invalid_request_rejected_without_network(tmp_path):
    prov = _provider(tmp_path, lambda r: httpx.Response(200, json={}))
    with pytest.raises(WeatherUnavailableError):
        prov.daily_history(48.5, 31.2, "2024-05-05", "2024-05-01")  # start > end
    with pytest.raises(WeatherUnavailableError):
        prov.daily_history(48.5, 999.0, "2024-05-01", "2024-05-02")  # bad lat
    with pytest.raises(WeatherUnavailableError):
        prov.daily_history(48.5, 31.2, "05/01/2024", "2024-05-02")  # bad format


# --------------------------------------------------------------------------- #
# Aggregation + windows
# --------------------------------------------------------------------------- #

def _series(dates, t_mean, precip, rh=None):
    return WeatherSeries(
        dates=list(dates),
        daily={
            "temperature_2m_mean": list(t_mean),
            "precipitation_sum": list(precip),
            "relative_humidity_2m_mean": list(rh or [40.0] * len(dates)),
        },
        units={"temperature_2m_mean": "°C", "precipitation_sum": "mm"},
    )


def test_window_dates():
    assert window_dates("2024-05-10", 0) == ["2024-05-10"]
    assert window_dates("2024-05-10", 3) == ["2024-05-07", "2024-05-08", "2024-05-09"]
    assert window_dates("2024-03-02", 3) == ["2024-02-28", "2024-02-29", "2024-03-01"]  # leap


def test_aggregation_rules():
    assert aggregation_rule("precipitation_sum") == "sum"
    assert aggregation_rule("et0_fao_evapotranspiration") == "sum"
    assert aggregation_rule("temperature_2m_mean") == "mean"
    assert aggregation_rule("vpd_kpa") == "mean"


def test_aggregate_series_for_date_windows():
    dates = ["2024-05-%02d" % d for d in range(1, 11)]
    t = [20.0 + d for d in range(10)]
    pr = [1.0] * 10
    series = _series(dates, t, pr)
    out = aggregate_series_for_date(series, "2024-05-10", windows=(0, 3, 7),
                                    variables=["temperature_2m_mean", "precipitation_sum"])
    w0 = out["windows"]["0"]["aggregates"]
    assert w0["temperature_2m_mean"]["value"] == pytest.approx(29.0)  # acq day only
    assert w0["precipitation_sum"]["value"] == pytest.approx(1.0)
    w3 = out["windows"]["3"]["aggregates"]
    # previous 3 days: 2024-05-07..09 -> t = 26,27,28
    assert w3["temperature_2m_mean"]["value"] == pytest.approx(27.0)
    assert w3["precipitation_sum"]["value"] == pytest.approx(3.0)     # sum rule
    assert w3["precipitation_sum"]["n_obs"] == 3
    w7 = out["windows"]["7"]["aggregates"]
    assert w7["temperature_2m_mean"]["value"] == pytest.approx(25.0)  # 22..28 mean
    assert "sufficient" in out["note"]


def test_aggregate_handles_missing_and_absent_variables():
    series = _series(["2024-05-08", "2024-05-09", "2024-05-10"],
                     [None, 25.0, None], [None, 2.0, None])
    out = aggregate_series_for_date(series, "2024-05-10", windows=(3,),
                                    variables=["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"])
    aggs = out["windows"]["3"]["aggregates"]
    assert aggs["temperature_2m_mean"]["value"] == pytest.approx(25.0)
    assert aggs["temperature_2m_mean"]["n_obs"] == 1          # missing ignored, not interpolated
    assert aggs["precipitation_sum"]["value"] == pytest.approx(2.0)
    assert aggs["et0_fao_evapotranspiration"]["available"] is False  # variable absent
    assert aggs["et0_fao_evapotranspiration"]["value"] is None


def test_all_missing_window_is_none():
    series = _series(["2024-05-09"], [None], [None])
    out = aggregate_series_for_date(series, "2024-05-10", windows=(3,),
                                    variables=["temperature_2m_mean"])
    agg = out["windows"]["3"]["aggregates"]["temperature_2m_mean"]
    assert agg["value"] is None and agg["n_obs"] == 0


def test_vpd_derivation():
    # es(30°C) = 0.6108*exp(17.27*30/267.3) ≈ 4.243 kPa; VPD = es*(1-0.40)
    assert _vpd_kpa(30.0, 40.0) == pytest.approx(2.5458, abs=1e-3)
    assert _vpd_kpa(30.0, 100.0) == pytest.approx(0.0)
    assert _vpd_kpa(None, 40.0) is None
    assert _vpd_kpa(20.0, None) is None


def test_default_windows_constant():
    assert ANTECEDENT_WINDOWS == (0, 3, 7, 14, 30)
