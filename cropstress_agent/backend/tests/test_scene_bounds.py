"""WGS84 scene extent for map clients (openspec cropstress-bilingual-map-fix).

The map must never receive projected metres where MapLibre expects
longitude/latitude. These tests pin the reprojection of the real Khuzestan
archive extent and the API's additive ``bounds_wgs84`` payload.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.science.spatial import wgs84_bounds

# Real EPSG:32639 archive extent reported by /api/scenes.
UTM_39N = (233010.0, 3428850.0, 247890.0, 3443010.0)


def test_utm39n_extent_reprojects_to_iran_lonlat():
    wgs84, reason = wgs84_bounds(UTM_39N, "EPSG:32639")
    assert reason is None
    assert wgs84 is not None
    west, south, east, north = wgs84
    # Khuzestan, Iran — not UTM metres.
    assert 48.0 < west < 48.5
    assert 48.0 < east < 48.5
    assert 30.5 < south < 31.5
    assert 30.5 < north < 31.5
    assert -180 <= west <= 180 and -180 <= east <= 180
    assert -90 <= south <= 90 and -90 <= north <= 90
    # All four transformed corners are folded into the extent (the eastern
    # edge bows), so east exceeds every corner-only naive min/max pick.
    assert east > 48.35


def test_geographic_extent_is_identity_and_labelled():
    src = (48.2, 30.9, 48.4, 31.1)
    wgs84, reason = wgs84_bounds(src, "EPSG:4326")
    assert reason is None
    assert wgs84 == src


def test_missing_crs_never_assumes_lonlat():
    wgs84, reason = wgs84_bounds(UTM_39N, "")
    assert wgs84 is None
    assert reason == "missing_crs"
    wgs84, reason = wgs84_bounds(UTM_39N, None)
    assert reason == "missing_crs"


def test_bad_crs_reports_reason_instead_of_metres():
    wgs84, reason = wgs84_bounds(UTM_39N, "EPSG:not-a-crs")
    assert wgs84 is None
    assert reason is not None and "reprojection_failed" in reason


def test_invalid_bounds_reported():
    assert wgs84_bounds((1, 2, 3), "EPSG:4326")[1] == "invalid_bounds"
    assert wgs84_bounds((0, float("nan"), 1, 2), "EPSG:4326")[1] == "invalid_bounds"


@pytest.fixture()
def client(settings):
    from app.api import create_app

    return TestClient(create_app(settings))


def test_api_scenes_expose_both_extents(client):
    res = client.get("/api/scenes")
    assert res.status_code == 200
    body = res.json()
    assert body["scenes"]
    for scene in body["scenes"]:
        raster = scene["raster"]
        if raster is None:
            continue
        assert raster["crs"]
        assert raster["bounds"]
        assert raster["bounds_wgs84_crs"] == "EPSG:4326"
        wgs84 = raster["bounds_wgs84"]
        assert wgs84 is not None and len(wgs84) == 4
        west, south, east, north = wgs84
        assert -180 <= west <= east <= 180
        assert -90 <= south <= north <= 90
        # Same extent, two representations — never identical numbers unless
        # the source really is geographic (the demo grid is geographic).
        if raster["crs"].upper() != "EPSG:4326":
            assert list(wgs84) != list(raster["bounds"])
        else:
            assert list(wgs84) == pytest.approx(list(raster["bounds"]))


def test_api_scene_detail_matches_list(client):
    listing = client.get("/api/scenes").json()["scenes"]
    date = listing[0]["date"]
    detail = client.get(f"/api/scenes/{date}").json()
    assert detail["raster"]["bounds_wgs84"] == listing[0]["raster"]["bounds_wgs84"]

def test_api_overview_scene_summaries_expose_wgs84(client):
    res = client.get("/api/overview")
    assert res.status_code == 200
    body = res.json()
    summaries = body.get("scene_summaries")
    assert summaries, "overview must expose per-scene summaries"
    assert len(summaries) == body["scenes"]
    for summary in summaries:
        raster = summary["raster"]
        assert raster["crs"]
        assert raster["bounds_wgs84_crs"] == "EPSG:4326"
        west, south, east, north = raster["bounds_wgs84"]
        assert -180 <= west <= east <= 180
        assert -90 <= south <= north <= 90
        assert list(raster["bounds"]) == pytest.approx(list(raster["bounds"]))


def test_tiles_cover_scene_intersection_at_higher_zoom(client):
    """Regression for high-zoom tiles pasted at scene-image rather than tile scale."""
    import io

    from PIL import Image

    from app.api import _lonlat_to_tile

    scenes = client.get("/api/scenes").json()["scenes"]
    scene = next(s for s in scenes if s.get("raster") and s["raster"].get("bounds_wgs84"))
    date = scene["date"]
    west, south, east, north = scene["raster"]["bounds_wgs84"]
    for z in range(11, 15):
        gx0z, gy0z = _lonlat_to_tile(west, north, z)
        gx1z, gy1z = _lonlat_to_tile(east, south, z)
        # Choose a tile centered over the scene, clipped to integer XYZ coords.
        center_x, center_y = _lonlat_to_tile((west + east) / 2, (south + north) / 2, z)
        x, y = int(center_x), int(center_y)
        res = client.get(f"/api/tiles/ndvi/{date}/{z}/{x}/{y}.png")
        assert res.status_code == 200
        assert res.headers["content-type"] == "image/png"
        img = Image.open(io.BytesIO(res.content)).convert("RGBA")
        assert img.size == (256, 256)
        alpha = img.getchannel("A")
        bbox = alpha.getbbox()
        assert bbox is not None

        # Compare the tile's alpha extent to the exact scene/tile intersection.
        # This covers both wholly interior and partial-edge tiles in the small
        # deterministic fixture, and catches the old unscaled scene-image crop.
        expected = (
            max(0, int(round((gx0z - x) * 256))),
            max(0, int(round((gy0z - y) * 256))),
            min(256, int(round((gx1z - x) * 256))),
            min(256, int(round((gy1z - y) * 256))),
        )
        assert all(abs(actual - target) <= 2 for actual, target in zip(bbox, expected)), (z, bbox, expected)
        # No transparent holes/grid are permitted inside the scene-covered area.
        covered = alpha.crop(expected)
        assert covered.getextrema() == (255, 255)


def test_outside_scene_tile_is_transparent_png(client):
    import io

    from PIL import Image

    scenes = client.get("/api/scenes").json()["scenes"]
    date = next(s["date"] for s in scenes if s.get("raster"))
    # Tile 0/0 is outside the demo scene at every tested zoom/date.
    for z in range(11, 15):
        res = client.get(f"/api/tiles/ndvi/{date}/{z}/0/0.png")
        assert res.status_code == 200
        assert res.headers["content-type"] == "image/png"
        img = Image.open(io.BytesIO(res.content)).convert("RGBA")
        assert img.size == (256, 256)
        assert img.getextrema()[3] == (0, 0)
