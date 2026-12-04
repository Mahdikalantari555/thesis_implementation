"""Tests for MPC multi-sensor HLS (L30/S30) + Sentinel-1 (S1) + unconfigured startup."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest


def _write_geotiff(path: Path, data: np.ndarray, *, crs: str, transform, nodata=None) -> None:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=int(data.shape[0]),
        width=int(data.shape[1]),
        count=1,
        dtype=str(data.dtype),
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data, 1)


@pytest.fixture(scope="module")
def mpc_archive(tmp_path_factory):
    """Create a realistic synthetic MPC L30/S30/S1 archive + external GeoJSON."""
    from affine import Affine
    from pyproj import Transformer

    root = tmp_path_factory.mktemp("mpc_subset")
    roi_dir = tmp_path_factory.mktemp("roi")
    fields_geojson = roi_dir / "Farms_subset.geojson"

    # 24x24 grid at 30 m in UTM zone 39N (Khuzestan)
    crs = "EPSG:32639"
    x0, y0 = 280000.0, 3445000.0
    res = 30.0
    h, w = 24, 24
    transform = Affine(res, 0.0, x0, 0.0, -res, y0)

    # Convert inner field box (cols 2..22, rows 2..22) to EPSG:4326 for Farms_subset.geojson
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    fx0, fy1 = x0 + 2 * res, y0 - 2 * res
    fx1, fy0 = x0 + 22 * res, y0 - 22 * res
    lon0, lat0 = tr.transform(fx0, fy0)
    lon1, lat1 = tr.transform(fx1, fy1)
    ring = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
    fields_geojson.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": "FARM-01",
                        "properties": {"id": "FARM-01", "name": "Farm 01", "crop": "sugarcane"},
                        "geometry": {"type": "Polygon", "coordinates": [ring]},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    date = "2024-06-15"
    # 1) HLS L30 on 2024-06-15
    l30_dir = root / "L30" / f"{date}__39RTQ__HLS.L30.T39R"
    blue_l30 = np.full((h, w), 800, dtype=np.int16)
    green_l30 = np.full((h, w), 1000, dtype=np.int16)
    red_l30 = np.full((h, w), 1000, dtype=np.int16)
    nir_l30 = np.full((h, w), 6000, dtype=np.int16)
    swir1_l30 = np.full((h, w), 2500, dtype=np.int16)
    swir2_l30 = np.full((h, w), 1500, dtype=np.int16)
    # Uncalibrated lwir11 DN=3000 -> 3000 * 0.01 = 30 K (< 150 K) => must be quarantined
    lwir_l30 = np.full((h, w), 3000, dtype=np.uint16)

    # Fmask uint8:
    # - row 4, col 4: snow bit 4 (16) -> NEVER masked
    # - row 5, col 5: cloud bit 1 (2), same reflectance as neighbors (non-outlier)
    # - row 6, col 6: cloud bit 1 (2) + bright outlier reflectance in blue/red/swir1
    # - row 7, col 7: AOT bits 6-7 only (192) -> clear
    fmask_l30 = np.zeros((h, w), dtype=np.uint8)
    fmask_l30[4, 4] = 16
    fmask_l30[5, 5] = 2
    fmask_l30[6, 6] = 2
    fmask_l30[7, 7] = 192
    # Add slight natural variance across clear pixels so MAD/std > 0 for spatial outlier test
    rng = np.random.default_rng(7)
    blue_l30 = (blue_l30 + rng.integers(-20, 21, size=(h, w))).astype(np.int16)
    red_l30 = (red_l30 + rng.integers(-20, 21, size=(h, w))).astype(np.int16)
    swir1_l30 = (swir1_l30 + rng.integers(-25, 26, size=(h, w))).astype(np.int16)
    blue_l30[6, 6] = 9500
    red_l30[6, 6] = 9500
    swir1_l30[6, 6] = 9500

    for fname, arr in (
        ("blue.tif", blue_l30),
        ("green.tif", green_l30),
        ("red.tif", red_l30),
        ("nir08.tif", nir_l30),
        ("swir16.tif", swir1_l30),
        ("swir22.tif", swir2_l30),
        ("lwir11.tif", lwir_l30),
        ("fmask.tif", fmask_l30),
    ):
        _write_geotiff(l30_dir / fname, arr, crs=crs, transform=transform)
    (l30_dir / "MTL.json").write_text(
        json.dumps({"id": "HLS.L30.T39RTQ.2024167", "properties": {"datetime": f"{date}T07:00:00Z"}}),
        encoding="utf-8",
    )

    # 2) HLS S30 on the SAME date 2024-06-15 with red-edge bands + nir08a
    s30_dir = root / "S30" / f"{date}__39RTQ__HLS.S30.T39R"
    re1_s30 = np.full((h, w), 3000, dtype=np.int16)
    re2_s30 = np.full((h, w), 4200, dtype=np.int16)
    re3_s30 = np.full((h, w), 5100, dtype=np.int16)
    nir_narrow_s30 = np.full((h, w), 6200, dtype=np.int16)
    fmask_s30 = np.zeros((h, w), dtype=np.uint8)
    fmask_s30[4, 4] = 16  # snow bit

    for fname, arr in (
        ("blue.tif", blue_l30),
        ("green.tif", green_l30),
        ("red.tif", red_l30),
        ("nir08.tif", nir_l30),
        ("nir08a.tif", nir_narrow_s30),
        ("rededge05.tif", re1_s30),
        ("rededge06.tif", re2_s30),
        ("rededge07.tif", re3_s30),
        ("swir16.tif", swir1_l30),
        ("swir22.tif", swir2_l30),
        ("fmask.tif", fmask_s30),
    ):
        _write_geotiff(s30_dir / fname, arr, crs=crs, transform=transform)

    # 3) Sentinel-1 S1 on the SAME date 2024-06-15 (vv, vh in dB including exact 0.0 dB)
    s1_dir = root / "S1" / f"{date}__S1A_IW_GRDH_"
    vv_s1 = np.full((h, w), -10.5, dtype=np.float32)
    vh_s1 = np.full((h, w), -17.0, dtype=np.float32)
    vv_s1[10, 10] = 0.0  # exact 0.0 dB must NOT be dropped as nodata
    vh_s1[10, 10] = -6.0
    _write_geotiff(s1_dir / "vv.tif", vv_s1, crs=crs, transform=transform, nodata=-9999.0)
    _write_geotiff(s1_dir / "vh.tif", vh_s1, crs=crs, transform=transform, nodata=-9999.0)

    # 4) manifest.csv
    with open(root / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["date", "sensor", "scene_id", "cloud_fraction"])
        writer.writeheader()
        writer.writerow({"date": date, "sensor": "L30", "scene_id": "HLS.L30.1", "cloud_fraction": "0.0035"})
        writer.writerow({"date": date, "sensor": "S30", "scene_id": "HLS.S30.1", "cloud_fraction": "0.0017"})
        writer.writerow({"date": date, "sensor": "S1", "scene_id": "S1A.1", "cloud_fraction": ""})

    return root, fields_geojson, date, float((lon0 + lon1) / 2.0), float((lat0 + lat1) / 2.0)


def test_unconfigured_startup_never_serves_synthetic(tmp_path):
    from fastapi.testclient import TestClient
    from app.api import create_app
    from app.config import Settings
    from app.providers.factory import UnconfiguredGeoDataProvider, create_provider

    cfg = Settings(
        data_provider="geodataengine",
        geo_data_engine_root="",
        db_path=tmp_path / "unconf.db",
        evidence_dir=tmp_path / "ev",
        cache_dir=tmp_path / "cache",
        weather_enabled=False,
    )
    prov = create_provider(cfg)
    assert isinstance(prov, UnconfiguredGeoDataProvider)
    assert prov.is_configured is False
    assert prov.is_synthetic is False
    assert prov.list_scenes() == []
    assert prov.list_fields() == []
    assert prov.provider_info().configured is False

    app = create_app(cfg)
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        assert h["status"] == "unconfigured"
        assert h["provider"]["configured"] is False
        assert h["provider"]["synthetic"] is False

        ov = client.get("/api/overview").json()
        assert ov["configured"] is False
        assert ov["synthetic"] is False
        assert ov["scenes"] == 0
        assert ov["fields"] == 0

        fl = client.get("/api/fields").json()
        assert fl["configured"] is False and fl["count"] == 0


def test_mpc_coincident_dates_preserve_all_sensors(mpc_archive):
    from app.providers.geodataengine import GeoDataEngineAdapter

    root, fields_geojson, date, _lon, _lat = mpc_archive
    adapter = GeoDataEngineAdapter(root=root, fields_path=fields_geojson)
    scenes = adapter.list_scenes()
    keys = [s.date for s in scenes]
    assert keys == [f"{date}__L30", f"{date}__S1", f"{date}__S30"]

    by_key = {s.date: s for s in scenes}
    assert by_key[f"{date}__L30"].sensor == "L30"
    assert by_key[f"{date}__S30"].sensor == "S30"
    assert by_key[f"{date}__S1"].sensor == "S1"

    assert all(s.acquisition_date == date for s in scenes)
    assert by_key[f"{date}__L30"].is_sar is False
    assert by_key[f"{date}__S30"].is_sar is False
    assert by_key[f"{date}__S1"].is_sar is True

    # External GeoJSON projected from EPSG:4326 onto UTM grid
    fields = adapter.list_fields()
    assert [f.id for f in fields] == ["FARM-01"]
    fm = adapter.field_mask(f"{date}__L30")
    assert int((fm == 1).sum()) > 100


def test_mpc_s30_rededge_ndre_and_s1_sar_zero_db(mpc_archive):
    from app.providers.geodataengine import GeoDataEngineAdapter

    root, fields_geojson, date, _lon, _lat = mpc_archive
    adapter = GeoDataEngineAdapter(root=root, fields_path=fields_geojson)

    # S30 red-edge + derived NDRE
    s30_scene = adapter.get_scene(f"{date}__S30")
    assert {"rededge1", "rededge2", "rededge3", "nir_narrow", "ndre"}.issubset(s30_scene.bands)
    assert s30_scene.bands["ndre"].derived is True

    rec_ndre = {}
    ndre = adapter.read_band(f"{date}__S30", "ndre", record=rec_ndre)
    assert rec_ndre["derived"] is True
    # nir=0.6, rededge1=0.3 => (0.6 - 0.3) / (0.6 + 0.3) = 1/3
    assert ndre[10, 10] == pytest.approx(1.0 / 3.0, abs=1e-4)

    # S1 SAR preserves 0.0 dB and computes vh_vv = vh - vv
    s1_scene = adapter.get_scene(f"{date}__S1")
    assert s1_scene.bands["vh_vv"].derived is True
    vv = adapter.read_band(f"{date}__S1", "vv")
    vh = adapter.read_band(f"{date}__S1", "vh")
    vh_vv = adapter.read_band(f"{date}__S1", "vh_vv")
    assert np.isfinite(vv[10, 10]) and vv[10, 10] == pytest.approx(0.0, abs=1e-6)
    assert vh[10, 10] == pytest.approx(-6.0, abs=1e-6)
    assert vh_vv[10, 10] == pytest.approx(-6.0, abs=1e-6)
    assert vh_vv[2, 2] == pytest.approx(-6.5, abs=1e-6)


def test_mpc_lwir11_quarantine_and_qa_modes(mpc_archive, tmp_path):
    from fastapi.testclient import TestClient
    from app.api import create_app
    from app.config import Settings
    from app.providers.geodataengine import GeoDataEngineAdapter

    root, fields_geojson, date, lon, lat = mpc_archive
    l30_key = f"{date}__L30"

    # 1) lwir11 quarantine
    adapter_flags = GeoDataEngineAdapter(
        root=root, fields_path=fields_geojson, qa_filter_mode="flags_only"
    )
    rec_lst = {}
    lst_arr = adapter_flags.read_band(l30_key, "lst", record=rec_lst)
    assert rec_lst["quarantined"] is True
    assert rec_lst["quarantine_reason"] == "uncalibrated_lwir11_quarantined_below_150K"
    assert not np.isfinite(lst_arr).any()

    # 2) QA modes on hls_fmask_v2: snow (4,4) NEVER masked in any mode
    mask_flags = adapter_flags.qa_valid_mask(l30_key)
    assert bool(mask_flags[4, 4]) is True   # snow unmasked
    assert bool(mask_flags[5, 5]) is True   # cloud retained in flags_only
    assert bool(mask_flags[6, 6]) is True   # outlier cloud retained in flags_only
    assert bool(mask_flags[7, 7]) is True   # AOT ignored

    adapter_strict = GeoDataEngineAdapter(
        root=root, fields_path=fields_geojson, qa_filter_mode="strict_cloud"
    )
    mask_strict = adapter_strict.qa_valid_mask(l30_key)
    assert bool(mask_strict[4, 4]) is True   # snow STILL unmasked
    assert bool(mask_strict[5, 5]) is False  # cloud masked
    assert bool(mask_strict[6, 6]) is False  # outlier cloud masked

    adapter_outlier = GeoDataEngineAdapter(
        root=root, fields_path=fields_geojson, qa_filter_mode="spatial_outlier_cloud"
    )
    mask_outlier = adapter_outlier.qa_valid_mask(l30_key)
    assert bool(mask_outlier[4, 4]) is True   # snow unmasked
    assert bool(mask_outlier[5, 5]) is True   # spectrally normal cloud pixel retained
    assert bool(mask_outlier[6, 6]) is False  # bright spectral outlier cloud masked

    # 3) Inspect endpoint reports quarantined lst + hls_fmask_v2 flags cleanly
    cfg = Settings(
        data_provider="geodataengine",
        geo_data_engine_root=str(root),
        fields_geojson=str(fields_geojson),
        qa_filter_mode="flags_only",
        db_path=tmp_path / "mpc_api.db",
        evidence_dir=tmp_path / "ev",
        cache_dir=tmp_path / "cache",
        weather_enabled=False,
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.get("/api/inspect", params={"date": l30_key, "lon": lon, "lat": lat})
        assert r.status_code == 200
        body = r.json()
        assert body["sensor"] == "L30"
        assert body["acquisition_date"] == date
        assert body["values"]["lst"] is None
        assert "lst" in body["quarantined_bands"]
        assert body["qa"]["convention"] == "hls_fmask_v2"
        assert "clear" in body["qa"]["flags"]

        ov = client.get("/api/overview").json()
        assert ov["configured"] is True
        assert ov["synthetic"] is False
        assert ov["scenes"] == 3
        assert any(q.get("snow_fraction") is not None for q in ov["quality_flags"])
