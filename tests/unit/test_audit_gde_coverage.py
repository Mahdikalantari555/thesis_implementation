"""Unit tests for scripts/audit_gde_coverage.py (no network, no thesis data)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "audit_gde_coverage.py"
spec = importlib.util.spec_from_file_location("audit_gde_coverage", SCRIPT)
audit = importlib.util.module_from_spec(spec)
sys.modules["audit_gde_coverage"] = audit
spec.loader.exec_module(audit)


def test_parse_scene_date_from_dirname(tmp_path: Path) -> None:
    scene = tmp_path / "2015-06-01"
    scene.mkdir()
    assert audit.parse_scene_date(scene) == ("2015-06-01", "dirname")


def test_parse_scene_date_from_name_segment(tmp_path: Path) -> None:
    scene = tmp_path / "landsat_20160126_166_038"
    scene.mkdir()
    assert audit.parse_scene_date(scene) == ("2016-01-26", "name_segment")


def test_parse_scene_date_from_mtl(tmp_path: Path) -> None:
    scene = tmp_path / "arbitrary_scene_id"
    scene.mkdir()
    (scene / "MTL.json").write_text(
        json.dumps({"datetime": "2020-07-14T07:12:00Z", "cloud_cover": 1.2}),
        encoding="utf-8",
    )
    assert audit.parse_scene_date(scene) == ("2020-07-14", "mtl")


def test_parse_scene_date_unparseable(tmp_path: Path) -> None:
    scene = tmp_path / "scene_without_date"
    scene.mkdir()
    assert audit.parse_scene_date(scene) == (None, "unparseable")


def test_qa_clear_mask_condition_bits() -> None:
    values = np.array([21824, 21952, 22080, 23888, 30048, 1, np.nan])
    mask = audit.qa_clear_mask(values)
    assert mask.tolist() == [True, True, True, False, False, False, False]


def test_qa_clear_mask_water_is_valid() -> None:
    assert bool(audit.qa_clear_mask(np.array([21824 | 128]))[0]) is True


def _write_qa(tmp_path: Path, values: np.ndarray) -> tuple[Path, gpd.GeoDataFrame]:
    qa_path = tmp_path / "qa_pixel.tif"
    transform = from_origin(400000.0, 3600000.0, 30.0, 30.0)
    with rasterio.open(
        qa_path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype="float64",
        crs="EPSG:32639",
        transform=transform,
    ) as ds:
        ds.write(values.astype("float64"), 1)
    roi = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(400060.0, 3599820.0, 400180.0, 3599940.0)],
        crs="EPSG:32639",
    )
    return qa_path, roi


def test_count_clear_inside_roi(tmp_path: Path) -> None:
    values = np.full((8, 8), 21824, dtype=np.float64)
    values[3, 3] = 30048  # snow, inside the inset ROI
    values[4, 4] = 21952  # clear water, inside the inset ROI
    qa_path, roi = _write_qa(tmp_path, values)
    scene = audit.Scene(
        scene_id="s1",
        path=str(tmp_path),
        date="2016-01-26",
        date_status="mtl",
        qa_path=str(qa_path),
        source="raw",
    )
    record = audit.count_clear(scene, roi)
    assert record["status"] == "ok"
    assert record["roi_pixels"] == 16
    assert record["clear_pixels"] == 15
    assert record["cloud_or_invalid_pixels"] == 1
    assert record["clear_fraction"] == pytest.approx(15 / 16)


def test_count_clear_outside_roi(tmp_path: Path) -> None:
    values = np.full((8, 8), 21824, dtype=np.float64)
    qa_path, _ = _write_qa(tmp_path, values)
    far_roi = gpd.GeoDataFrame(
        {"id": [1]}, geometry=[box(0.0, 0.0, 10.0, 10.0)], crs="EPSG:32639"
    )
    scene = audit.Scene("s2", str(tmp_path), "2016-01-26", "mtl", str(qa_path), "raw")
    record = audit.count_clear(scene, far_roi)
    assert record["status"] == "outside_roi"
    assert record["clear_pixels"] == 0


def test_count_clear_missing_qa(tmp_path: Path) -> None:
    roi = gpd.GeoDataFrame(
        {"id": [1]}, geometry=[box(0.0, 0.0, 10.0, 10.0)], crs="EPSG:32639"
    )
    scene = audit.Scene("s3", str(tmp_path), "2016-01-26", "mtl", None, "gde")
    record = audit.count_clear(scene, roi)
    assert record["status"] == "unmaskable"
    assert record["reason"] == "qa_band_absent"


def test_summary_zero_coverage_is_zero_not_estimated(tmp_path: Path) -> None:
    args = type(
        "Args",
        (),
        {
            "source": "gde",
            "start_date": "2015-01-01",
            "end_date": None,
            "root": tmp_path,
        },
    )()
    roi_meta = {"path": "x", "sha256": "0" * 64, "crs": "EPSG:4326", "bounds_wgs84": []}
    summary = audit.build_summary(
        args, roi_meta, [], [], "absent", 0.1, {}, None
    )
    assert summary["n_scenes_in_range"] == 0
    assert summary["n_with_clear_pixels"] == 0
    assert summary["overall_clear_fraction"] is None
    assert summary["absence_reason"] == "no_scene_in_date_range"


def test_weather_failure_is_null_with_reason(tmp_path: Path, monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(audit.requests, "get", boom)
    result = audit.fetch_weather(31.0, 48.3, "2015-01-01", "2015-01-02", tmp_path)
    assert result is not None
    assert result["status"] == "unavailable"
    assert "offline" in result["reason"]
    assert result["source_kind"] == "reanalysis"


def test_weather_success_records_provenance(tmp_path: Path, monkeypatch) -> None:
    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "latitude": 31.0,
                "longitude": 48.3,
                "timezone": "Asia/Tehran",
                "daily": {"time": ["2015-01-01"], "temperature_2m_max": [20.0]},
                "daily_units": {"temperature_2m_max": "°C"},
            }

    monkeypatch.setattr(audit.requests, "get", lambda *a, **k: Response())
    result = audit.fetch_weather(31.0, 48.3, "2015-01-01", "2015-01-02", tmp_path)
    assert result is not None
    assert result["status"] == "ok"
    assert result["source_kind"] == "reanalysis"
    assert result["endpoint"] == audit.OPEN_METEO_URL
    assert result["daily_units"]["temperature_2m_max"] == "°C"


def test_weather_request_has_no_endpoint_param(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, object] = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"daily": {}, "daily_units": {}}

    def fake_get(url, params=None, timeout=None):
        seen["params"] = params
        return Response()

    monkeypatch.setattr(audit.requests, "get", fake_get)
    audit.fetch_weather(31.0, 48.3, "2015-01-01", "2015-01-02", tmp_path)
    params = seen["params"]
    assert "endpoint" not in params
    assert "et0_fao_evapotranspiration" in params["daily"]
    assert "et0_fao56" not in params["daily"]


def test_summary_records_explicit_root_for_raw_source(tmp_path: Path) -> None:
    args = type(
        "Args",
        (),
        {
            "source": "raw",
            "start_date": "2015-01-01",
            "end_date": None,
            "root": tmp_path / "wrong_gde_root",
        },
    )()
    expected_root = tmp_path / "Data" / "Metric"
    summary = audit.build_summary(
        args, {}, [], [], "absent", 0.1, {}, None, root=expected_root
    )
    assert summary["root"] == str(expected_root.resolve())
