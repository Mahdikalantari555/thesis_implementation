"""Provider abstraction: scene/band discovery, metadata, alignment, lazy reads."""

from __future__ import annotations

import numpy as np
import pytest


def test_scene_discovery(provider):
    dates = provider.scene_dates()
    assert len(dates) >= 6
    assert dates == sorted(dates)
    scenes = provider.list_scenes()
    assert len(scenes) == len(dates)
    assert all(s.date in dates for s in scenes)


def test_band_discovery(provider):
    dates = provider.scene_dates()
    mid = dates[len(dates) // 2]
    scene = provider.get_scene(mid)
    for band in ("blue", "green", "red", "nir", "swir1", "swir2", "ndvi", "ndmi", "qa"):
        assert band in scene.bands, f"missing core band {band}"
    # lst missing on the first date by design
    first = provider.get_scene(dates[0])
    assert "lst" not in first.bands
    assert provider.has_band(dates[0], "lst") is False
    assert provider.has_band(mid, "lst") is True


def test_raster_metadata(provider):
    scene = provider.get_scene(provider.scene_dates()[1])
    r = scene.raster
    assert r.width >= 256 and r.height >= 256
    assert "4326" in r.crs
    west, south, east, north = r.bounds
    assert west < east and south < north
    assert r.res[0] > 0 and r.res[1] > 0
    # geotransform consistent with bounds
    a, b, c, d, e, f = r.transform
    assert b == 0 and d == 0
    assert abs(c - west) < 1e-9 and abs(f - north) < 1e-9


def test_windowed_lazy_reads(provider):
    dates = provider.scene_dates()
    scene = provider.get_scene(dates[2])
    arr = provider.read_band(dates[2], "ndvi", window=(10, 10, 32, 32))
    assert arr.shape == (32, 32)
    assert np.isfinite(arr).any()
    full = provider.read_band(dates[2], "ndvi")
    assert full.shape == (scene.raster.height, scene.raster.width)
    assert np.allclose(arr, full[10:42, 10:42], equal_nan=True)


def test_alignment_consistent(provider):
    dates = provider.scene_dates()
    ref = provider.get_scene(dates[0]).raster
    for d in dates[1:]:
        r = provider.get_scene(d).raster
        assert r.crs == ref.crs
        assert r.bounds == ref.bounds
        assert r.transform == ref.transform


def test_field_boundaries(provider):
    fields = provider.list_fields()
    assert len(fields) == 12
    ids = [f.id for f in fields]
    assert "R12-06" in ids
    assert len(set(ids)) == len(ids)
    f = provider.get_field("R12-06")
    assert f.geometry["type"] in ("Polygon", "MultiPolygon")
    assert f.area_ha > 0


def test_field_mask(provider):
    dates = provider.scene_dates()
    fm = provider.field_mask(dates[3])
    r = provider.get_scene(dates[3]).raster
    assert fm.shape == (r.height, r.width)
    assert fm.max() == 12 and fm.min() == 0


def test_scene_cloud_fraction_is_decoded_from_qa(provider):
    cloudy_date = next(
        date
        for date in provider.scene_dates()
        if np.any(provider.read_band(date, "qa") == 1)
    )
    qa = provider.read_band(cloudy_date, "qa")
    expected = float(np.mean(qa == 1))

    summary = provider.qa_summary(cloudy_date)

    assert summary["cloud_fraction_source"] == "qa_categorical"
    assert summary["cloud_fraction"] == pytest.approx(expected, abs=1e-6)
    assert summary["temporal_validity"] in {"clear", "flagged"}
    assert provider.get_scene(cloudy_date).quality.cloud_fraction == pytest.approx(
        expected, abs=1e-6
    )
    assert provider.get_scene(cloudy_date).quality.flag == summary["temporal_validity"]


def test_missing_scene_raises(provider):
    from app.providers.base import SceneNotFoundError

    with pytest.raises(SceneNotFoundError):
        provider.get_scene("1999-01-01")
