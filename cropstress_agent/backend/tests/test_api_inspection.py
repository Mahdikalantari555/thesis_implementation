"""Expert inspection endpoints: exact-pixel history, field history, data sources."""
from __future__ import annotations

from dataclasses import replace

import pytest


@pytest.fixture(scope="module")
def insp_settings(settings, tmp_path_factory):
    var = tmp_path_factory.mktemp("insp_var")
    return replace(settings, db_path=var / "insp.db", weather_enabled=False)


@pytest.fixture(scope="module")
def client(insp_settings):
    from fastapi.testclient import TestClient
    from app.api import create_app

    app = create_app(insp_settings)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def in_field_point(insp_settings):
    """A lon/lat point whose pixel lies inside a field on the first date."""
    from app.providers.factory import create_provider

    prov = create_provider(insp_settings)
    dates = [s.date for s in prov.list_scenes()]
    fm = prov.field_mask(dates[0])
    flds = prov.list_fields()
    import numpy as np

    target = None
    for num, fld in enumerate(flds, start=1):
        rc = np.argwhere(fm == num)
        if rc.size:
            row, col = (int(v) for v in rc[len(rc) // 2])
            target = (fld.id, dates, row, col, *prov.pixel_lonlat(dates[0], row, col))
            break
    assert target, "demo dataset has no field pixels"
    return target


# --------------------------------------------------------------------------- #
# Single-date inspect (affine-correct)
# --------------------------------------------------------------------------- #

def test_inspect_single_date_affine(client, in_field_point, insp_settings):
    from app.providers.factory import create_provider

    fid, dates, row, col, lon, lat = in_field_point
    prov = create_provider(insp_settings)
    r = client.get("/api/inspect", params={"date": dates[0], "lon": lon, "lat": lat})
    assert r.status_code == 200
    body = r.json()
    assert (body["row"], body["col"]) == (row, col)      # exact inverse affine
    assert body["field_id"] == fid
    assert body["crs"] == prov.get_scene(dates[0]).raster.crs
    qa = body["qa"]
    assert qa["convention"] == "demo_categorical"
    assert qa["valid"] in (True, False)
    assert "ndvi" in body["values"]


def test_inspect_outside_scene_400(client, in_field_point):
    fid, dates, row, col, lon, lat = in_field_point
    r = client.get("/api/inspect", params={"date": dates[0], "lon": lon + 10, "lat": lat + 10})
    assert r.status_code == 400


# --------------------------------------------------------------------------- #
# Pixel history
# --------------------------------------------------------------------------- #

def test_pixel_history_complete_timeline(client, in_field_point):
    fid, dates, row, col, lon, lat = in_field_point
    r = client.get("/api/inspect/pixel/history", params={
        "lon": lon, "lat": lat, "include_weather": "false", "include_detection": "false",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["entity"]["type"] == "pixel"
    assert body["n_dates"] == len(dates)
    obs = body["observations"]
    assert len(obs) == len(dates)

    for o in obs:
        assert o["in_scene"] is True
        assert (o["row"], o["col"]) == (row, col)   # same grid every date
        assert o["field_id"] == fid
        assert o["observation_valid"] in (True, False)
        # values are explicit nulls or finite floats — never interpolated
        for v in o["values"].values():
            assert v is None or isinstance(v, float)

    # The demo archive intentionally has no LST on the first date:
    first = next(o for o in obs if o["date"] == dates[0])
    assert first["values"]["lst"] is None
    # variables metadata documents kind/version/unit per series
    assert body["variables"]["ndvi"]["kind"] == "derived_index"
    assert body["variables"]["ndvi"]["version"] == "1.0.0"
    assert body["variables"]["lst"]["unit"] == "kelvin"
    assert body["provenance"]["coordinate_method"].startswith("inverse affine")
    # weather not requested -> explicit reason, never a silent null
    assert body["weather"]["available"] is False
    assert body["weather"]["reason"] == "not_requested"


def test_pixel_history_detection_evidence(client, in_field_point):
    fid, dates, row, col, lon, lat = in_field_point
    r = client.get("/api/inspect/pixel/history", params={
        "lon": lon, "lat": lat, "include_weather": "false", "include_detection": "true",
        "date_from": dates[0], "date_to": dates[0],
    })
    assert r.status_code == 200
    body = r.json()
    det = body["observations"][0].get("detection")
    assert det is None or det["granularity"] == "patch_8px"
    if det and det.get("patch_valid"):
        assert "method_ranks" in det
        assert "not a verified stress label" in det["note"]
    assert body["detection"]["engine"] == "cropstress-detection-ensemble-v1"


def test_pixel_history_unknown_variable_400(client, in_field_point):
    fid, dates, row, col, lon, lat = in_field_point
    r = client.get("/api/inspect/pixel/history", params={
        "lon": lon, "lat": lat, "variables": "ndvi,bogus", "include_weather": "false",
    })
    assert r.status_code == 400


# --------------------------------------------------------------------------- #
# Field history
# --------------------------------------------------------------------------- #

def test_field_history_valid_pixel_aggregates(client, in_field_point):
    fid, dates, row, col, lon, lat = in_field_point
    r = client.get("/api/inspect/field/history", params={
        "field_id": fid, "include_weather": "false", "include_detection": "false",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["entity"]["type"] == "field"
    assert body["n_dates"] == len(dates)

    ndvi = body["series"]["ndvi"]
    assert len(ndvi) == len(dates)
    with_stats = [p for p in ndvi if p["stats"]]
    assert with_stats, "expected NDVI stats on at least one date"
    for p in with_stats:
        s = p["stats"]
        assert s["min"] <= s["mean"] <= s["max"]
        assert s["n"] > 0

    for d in body["dates"]:
        assert d["n_field_pixels"] > 0
        assert 0 <= d["n_valid_pixels"] <= d["n_field_pixels"]
        assert d["valid_fraction"] is not None

    assert body["provenance"]["aggregation"].startswith("valid field pixels")
    assert body["annotations"] == []        # none created in this module
    assert "reanalysis" in body["note"]


def test_field_history_with_detection(client, in_field_point):
    fid, dates, row, col, lon, lat = in_field_point
    r = client.get("/api/inspect/field/history", params={
        "field_id": fid, "include_weather": "false", "include_detection": "true",
        "date_from": dates[0], "date_to": dates[0],
    })
    assert r.status_code == 200
    entry = r.json()["dates"][0]
    assert isinstance(entry.get("anomaly_regions"), list)


def test_field_history_unknown_field_404(client):
    assert client.get("/api/inspect/field/history", params={
        "field_id": "NOPE", "include_weather": "false"}).status_code == 404


# --------------------------------------------------------------------------- #
# Data sources
# --------------------------------------------------------------------------- #

def test_data_sources(client):
    body = client.get("/api/data-sources").json()
    assert body["provider"]["synthetic"] is True
    assert body["detection"]["clustering_used"] is False
    assert "robust_zscore" in body["detection"]["methods"]
    assert body["indices"]["registry_version"] == "2.1.0"
    assert body["indices"]["definitions"]["savi"]["params"] == {"L": 0.5}
    conventions = set(body["qa"]["convention_by_scene"].values())
    assert conventions == {"demo_categorical"}
    assert body["weather"] == {"enabled": False}
    assert "labels" in body["annotations"]
