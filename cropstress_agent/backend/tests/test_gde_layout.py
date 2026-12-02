"""GeoDataEngine real-output compatibility (github.com/Mahdikalantari555/GeoDataEngine).

Fixtures reproduce the on-disk contract from the engine's ``app/core/layout.py``:

- ``scenes/<scene_id>/`` with band rasters named by internal stems
  (``nir08``, ``swir16``, ``swir22``, ``lwir11``, ``qa_pixel``, ``scl``,
  ``qa60``, ``fmask``) plus an ``MTL*.json`` sidecar carrying ``datetime``,
  ``item_id`` and ``platform``;
- zarr scenes with a ``bands.json`` index of logical member paths;
- ``products/<product>/<scene_id>.tif`` with ``products/<product>/metadata/
  <scene_id>.json`` sidecars (product, scene_id, date, crs, transform, ...);
- date-directory layout kept for backward compatibility.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from app.providers.geodataengine import GeoDataEngineAdapter
from app.providers.base import ProviderError

W = H = 64
TRANSFORM = from_origin(10.0, 50.0, 0.0002, 0.0002)
CRS = "EPSG:4326"

LS_SCENE = "LC09_L2SP_193024_20250704_20250705_02_T1"
S2_SCENE = "S2A_MSIL2A_20250701T104021_N0511_R108_T32UPU_20250701T140736"
HLS_SCENE = "HLS.L30.T193024.v2.0"


def _write_tif(path: Path, data: np.ndarray, *, dtype=None, nodata=None, desc=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 1,
        "dtype": dtype or data.dtype,
        "crs": CRS,
        "transform": TRANSFORM,
    }
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(data.astype(profile["dtype"]), 1)
        if desc:
            ds.update_tags(1, DESCRIPTION=desc)


def _dn(seed: int, lo: int, hi: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(lo, hi, size=(H, W), dtype=np.uint16)


def _fields_geojson(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "id": "F1",
                        "properties": {"name": "Test field", "crop": "wheat"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[
                                [10.003, 49.991],
                                [10.009, 49.991],
                                [10.009, 49.995],
                                [10.003, 49.995],
                                [10.003, 49.991],
                            ]],
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture()
def gde_archive(tmp_path: Path) -> Path:
    """A miniature but faithful GeoDataEngine output directory."""
    root = tmp_path / "gde_out"
    scenes = root / "scenes"

    # --- Landsat 9 C2 L2 scene (uint16 DN, C2 SR/ST constants) ------------
    ls = scenes / LS_SCENE
    ls.mkdir(parents=True)
    _write_tif(ls / "blue.tif", _dn(1, 6000, 9000))
    _write_tif(ls / "green.tif", _dn(2, 7000, 10000))
    _write_tif(ls / "red.tif", _dn(3, 5000, 8000))
    _write_tif(ls / "nir08.tif", _dn(4, 15000, 18500))
    _write_tif(ls / "swir16.tif", _dn(5, 12000, 15000))
    _write_tif(ls / "swir22.tif", _dn(6, 6000, 9000))
    _write_tif(ls / "lwir11.tif", _dn(7, 40000, 46000))
    qa = np.full((H, W), 64, dtype=np.uint16)  # clear (bit 6 only), no flags
    qa[0, 0] = 65  # fill (bit 0) + clear
    qa[1, 1] = 64 | (1 << 3) | (3 << 8)  # cloud, high confidence
    _write_tif(ls / "qa_pixel.tif", qa)
    (ls / "MTL.xml.json").write_text(
        json.dumps(
            {
                "type": "Feature",
                "id": LS_SCENE,
                "properties": {"datetime": "2025-07-04T10:12:34.567890Z", "platform": "landsat-9"},
                "METADATA": {"PRODUCT_METADATA": {"LANDSAT_PRODUCT_ID": LS_SCENE}},
            }
        ),
        encoding="utf-8",
    )

    # --- Sentinel-2 L2A scene (uint16 DN * 10000, scl + qa60) -------------
    s2 = scenes / S2_SCENE
    s2.mkdir(parents=True)
    _write_tif(s2 / "blue.tif", _dn(11, 800, 1200))
    _write_tif(s2 / "green.tif", _dn(12, 900, 1300))
    _write_tif(s2 / "red.tif", _dn(13, 700, 1100))
    _write_tif(s2 / "nir08.tif", _dn(14, 3000, 3600))
    _write_tif(s2 / "swir16.tif", _dn(15, 2500, 3000))
    _write_tif(s2 / "swir22.tif", _dn(16, 1500, 2000))
    scl = np.full((H, W), 4, dtype=np.uint8)  # vegetation
    scl[2, 2] = 9  # cloud high probability
    scl[3, 3] = 3  # cloud shadow
    scl[4, 4] = 6  # water
    _write_tif(s2 / "scl.tif", scl)
    _write_tif(s2 / "qa60.tif", _dn(17, 0, 2000).astype(np.uint16))
    (s2 / "MTL.json").write_text(
        json.dumps(
            {
                "id": S2_SCENE,
                "datetime": "2025-07-01T10:40:21Z",
                "platform": "sentinel-2a",
            }
        ),
        encoding="utf-8",
    )

    # --- HLS L30 scene (uint16 DN; SR *10000, ST *100 K; fmask) -----------
    hls = scenes / HLS_SCENE
    hls.mkdir(parents=True)
    _write_tif(hls / "blue.tif", _dn(21, 700, 1000))
    _write_tif(hls / "green.tif", _dn(22, 800, 1100))
    _write_tif(hls / "red.tif", _dn(23, 600, 900))
    _write_tif(hls / "nir08.tif", _dn(24, 3000, 3500))
    _write_tif(hls / "swir16.tif", _dn(25, 2000, 2500))
    _write_tif(hls / "swir22.tif", _dn(26, 1000, 1500))
    _write_tif(hls / "lwir11.tif", _dn(27, 29000, 31000))
    fm = np.zeros((H, W), dtype=np.uint8)  # 0 = valid
    fm[5, 5] = 2  # cloud
    fm[6, 6] = 5  # water
    _write_tif(hls / "fmask.tif", fm)
    (hls / "MTL.json").write_text(
        json.dumps(
            {
                "item_id": HLS_SCENE,
                "datetime": "2025-07-09T15:31:10Z",
                "platform": "landsat-8",
                "properties": {"roi_cloud_fraction": 0.04, "skipped": False},
            }
        ),
        encoding="utf-8",
    )

    # --- zarr scene (bands.json index of logical members) ------------------
    zs = scenes / "S2B_MSIL2A_20250706T104019_N0511_R108_T32UPU_zarr"
    zs.mkdir(parents=True)
    (zs / "scene.zarr").mkdir()
    (zs / "bands.json").write_text(
        json.dumps(
            {
                "bands": {
                    "blue": "scene.zarr/blue",
                    "green": "scene.zarr/green",
                    "red": "scene.zarr/red",
                    "nir08": "scene.zarr/nir08",
                    "swir16": "scene.zarr/swir16",
                    "swir22": "scene.zarr/swir22",
                    "scl": "scene.zarr/scl",
                    "qa60": "scene.zarr/qa60",
                }
            }
        ),
        encoding="utf-8",
    )
    (zs / "MTL.json").write_text(
        json.dumps({"datetime": "2025-07-06T10:40:19Z", "platform": "sentinel-2b"}),
        encoding="utf-8",
    )

    # --- products (basic NDVI + METRIC ETaDaily casing preserved) ---------
    ndvi_dir = root / "products" / "ndvi"
    ndvi_dir.mkdir(parents=True)
    _write_tif(
        ndvi_dir / f"{LS_SCENE}.tif",
        np.random.default_rng(31).uniform(0.2, 0.9, size=(H, W)).astype(np.float32),
    )
    (ndvi_dir / "metadata").mkdir()
    (ndvi_dir / "metadata" / f"{LS_SCENE}.json").write_text(
        json.dumps(
            {
                "product": "ndvi",
                "scene_id": LS_SCENE,
                "date": "2025-07-04",
                "source_bands": {"nir": "nir08.tif", "red": "red.tif"},
                "crs": CRS,
                "transform": list(TRANSFORM)[:6],
                "width": W,
                "height": H,
                "parameters": {},
                "created_utc": "2025-07-05T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    et_dir = root / "products" / "ETaDaily"
    et_dir.mkdir(parents=True)
    _write_tif(
        et_dir / f"{LS_SCENE}_ETaDaily.tif",
        np.random.default_rng(32).uniform(0.5, 4.0, size=(H, W)).astype(np.float32),
    )

    _fields_geojson(root / "fields.geojson")
    return root


@pytest.fixture()
def adapter(gde_archive: Path) -> GeoDataEngineAdapter:
    return GeoDataEngineAdapter(root=gde_archive)


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def test_discovers_scene_id_directories_with_mtl_dates(adapter):
    dates = adapter.scene_dates()
    assert "2025-07-04" in dates  # Landsat, from MTL datetime
    assert "2025-07-01" in dates  # Sentinel-2, from MTL datetime
    assert "2025-07-09" in dates  # HLS, from MTL datetime
    assert dates == sorted(dates)


def test_scene_ids_and_satellites_from_records(adapter):
    rec = adapter._scene_records["2025-07-04"]
    assert rec["scene_id"] == LS_SCENE
    assert rec["satellite"] == "landsat"
    assert rec["product"] == "landsat_c2_level2"
    assert rec["extra"]["mtl_file"] == "MTL.xml.json"
    rec2 = adapter._scene_records["2025-07-01"]
    assert rec2["satellite"] == "sentinel-2"
    assert rec2["product"] == "sentinel2_l2a"
    rec3 = adapter._scene_records["2025-07-09"]
    assert rec3["satellite"] == "hls"
    assert rec3["product"] == "hls_l30"


def test_band_stem_aliases(adapter):
    ls = adapter.get_scene("2025-07-04")
    assert {"blue", "green", "red", "nir", "swir1", "swir2", "lst", "qa"} <= set(ls.bands)
    s2 = adapter.get_scene("2025-07-01")
    # scl is the primary QA mask; qa60 stays supplementary under its own name
    assert {"blue", "green", "red", "nir", "swir1", "swir2", "qa", "qa60"} <= set(s2.bands)
    assert Path(s2.bands["qa"].path).stem == "scl"
    hls = adapter.get_scene("2025-07-09")
    assert {"blue", "green", "red", "nir", "swir1", "swir2", "lst", "qa"} <= set(hls.bands)
    assert Path(hls.bands["qa"].path).stem == "fmask"


# --------------------------------------------------------------------------- #
# QA conventions per sensor (declared evidence, never values)
# --------------------------------------------------------------------------- #
def test_qa_conventions_per_scene(adapter):
    assert adapter.qa_metadata("2025-07-04")["convention"] == "landsat_c2_qa_pixel"
    assert adapter.qa_metadata("2025-07-01")["convention"] == "sentinel2_scl"
    assert adapter.qa_metadata("2025-07-09")["convention"] == "hls_fmask"


def test_qa_masks_use_sensor_semantics(adapter):
    ls_mask = adapter.qa_valid_mask("2025-07-04")
    assert not ls_mask[0, 0]  # fill bit
    assert not ls_mask[1, 1]  # high-confidence cloud
    assert ls_mask[10, 10]  # clear
    s2_mask = adapter.qa_valid_mask("2025-07-01")
    assert not s2_mask[2, 2] and not s2_mask[3, 3]  # cloud / shadow classes
    assert s2_mask[10, 10]  # vegetation class 4
    water = adapter.qa_water_mask("2025-07-01")
    assert water[4, 4] and not water[10, 10]
    hls_mask = adapter.qa_valid_mask("2025-07-09")
    assert not hls_mask[5, 5]  # fmask cloud class 2
    assert hls_mask[6, 6]  # water class 5 valid by default
    assert adapter.qa_water_mask("2025-07-09")[6, 6]


# --------------------------------------------------------------------------- #
# Calibration: product defaults from scene naming
# --------------------------------------------------------------------------- #
def test_landsat_c2_product_defaults_applied(adapter):
    rec: dict = {}
    arr = adapter.read_band("2025-07-04", "red", record=rec)
    assert rec.get("calibration_source") == "product_default:landsat_c2_level2"
    assert rec["product"] == "landsat_c2_level2"
    assert np.nanmax(arr) <= 1.0 and np.nanmin(arr) >= -0.2
    lst = adapter.read_band("2025-07-04", "lst")
    # DN ~40000-46000 -> 285.7-307.2 K at 0.00341802/149.0
    assert 280.0 < float(np.nanmin(lst)) and float(np.nanmax(lst)) < 315.0


def test_sentinel2_l2a_product_defaults(adapter):
    rec: dict = {}
    arr = adapter.read_band("2025-07-01", "nir", record=rec)
    assert rec.get("calibration_source") == "product_default:sentinel2_l2a"
    # DN 3000-3600 at 1e-4 -> 0.30-0.36 reflectance
    assert 0.25 < float(np.nanmin(arr)) and float(np.nanmax(arr)) < 0.45


def test_hls_product_defaults_sr_and_st(adapter):
    rec: dict = {}
    sr = adapter.read_band("2025-07-09", "red", record=rec)
    assert rec.get("calibration_source") == "product_default:hls_l30"
    assert 0.05 < float(np.nanmin(sr)) and float(np.nanmax(sr)) < 0.12
    st = adapter.read_band("2025-07-09", "lst")
    # DN 29000-31000 at 0.01 -> 290-310 K
    assert 285.0 < float(np.nanmin(st)) and float(np.nanmax(st)) < 315.0


def test_qa_bands_never_scaled_as_reflectance(adapter):
    qa = adapter.read_band("2025-07-01", "qa")
    vals = set(np.unique(qa[np.isfinite(qa)]).astype(np.int64).tolist())
    assert vals <= {3, 4, 6, 9}  # raw SCL classes preserved
    qa60 = adapter.read_band("2025-07-01", "qa60")
    assert float(np.nanmax(qa60)) > 1.0  # DN preserved, not scaled to reflectance
    # HLS Fmask class 0 = valid: zero-is-nodata must NOT apply to flag bands
    fm = adapter.read_band("2025-07-09", "qa")
    assert float(np.nanmin(fm)) == 0.0
    assert np.isfinite(fm).all()


# --------------------------------------------------------------------------- #
# Reads, computed indices, windows
# --------------------------------------------------------------------------- #
def test_computed_ndvi_from_gde_bands(adapter):
    ls = adapter.get_scene("2025-07-04")
    assert "ndvi" in ls.bands and str(ls.bands["ndvi"].path).startswith("computed:")
    ndvi = adapter.read_band("2025-07-04", "ndvi", window=(0, 0, 16, 16))
    assert ndvi.shape == (16, 16)
    assert float(np.nanmax(ndvi)) <= 1.0 and float(np.nanmin(ndvi)) >= -1.0


def test_window_read_matches_full(adapter):
    full = adapter.read_band("2025-07-04", "red")
    win = adapter.read_band("2025-07-04", "red", window=(8, 8, 16, 16))
    assert np.allclose(win, full[8:24, 8:24], equal_nan=True)


# --------------------------------------------------------------------------- #
# Zarr scenes: listed, graceful read error
# --------------------------------------------------------------------------- #
def test_zarr_scene_listed_but_reads_fail_clearly(adapter):
    zarr_dates = [d for d, r in adapter._scene_records.items() if r["extra"]["layout"] == "gde_scene" and r["zarr_bands"]]
    assert len(zarr_dates) == 1
    d = zarr_dates[0]
    scene = adapter.get_scene(d)
    assert scene.extra.get("zarr_only") is True
    assert "qa" in scene.bands and "qa60" in scene.bands
    assert scene.bands["qa"].dtype == "zarr"
    # Serializable for /api/scenes without a readable grid (raster=None)
    js = scene.to_dict()
    assert js["raster"] is None and js["extra"]["read_error"]
    with pytest.raises(ProviderError, match="zarr"):
        adapter.read_band(d, "red")


# --------------------------------------------------------------------------- #
# Products inventory
# --------------------------------------------------------------------------- #
def test_products_indexed_with_metadata(adapter):
    products = adapter.list_products()
    assert "ndvi" in products and products["ndvi"]["scene_count"] == 1
    entry = products["ndvi"]["scenes"][LS_SCENE]
    assert entry["has_metadata"] is True
    assert entry["date"] == "2025-07-04"
    # METRIC output folder keeps engine casing; multi-scene naming falls back
    # to the file stem as scene key.
    assert "ETaDaily" in products
    assert f"{LS_SCENE}_ETaDaily" in products["ETaDaily"]["scenes"]


def test_provider_info_reports_satellites_and_products(adapter):
    info = adapter.provider_info().to_dict()
    assert info["synthetic"] is False
    assert info["satellites_by_scene"]["2025-07-04"] == "landsat"
    assert info["satellites_by_scene"]["2025-07-01"] == "sentinel-2"
    assert "ndvi" in info["products"]


# --------------------------------------------------------------------------- #
# Backward compatibility
# --------------------------------------------------------------------------- #
def test_date_dir_layout_still_supported(tmp_path: Path):
    root = tmp_path / "legacy"
    d = root / "scenes" / "2025-06-15"
    d.mkdir(parents=True)
    _write_tif(d / "red.tif", _dn(41, 5000, 8000))
    _write_tif(d / "nir08.tif", _dn(42, 15000, 18000))
    qa = np.full((H, W), 64, dtype=np.uint16)
    _write_tif(d / "qa_pixel.tif", qa)
    _fields_geojson(root / "fields.geojson")
    prov = GeoDataEngineAdapter(root=root)
    assert prov.scene_dates() == ["2025-06-15"]
    scene = prov.get_scene("2025-06-15")
    assert {"red", "nir", "qa"} <= set(scene.bands)
    assert scene.quality.qa["convention"] == "landsat_c2_qa_pixel"
    rec = prov._scene_records["2025-06-15"]
    assert rec["extra"]["layout"] == "date_dir"
    # No MTL/platform evidence: satellite unknown, no product calibration
    assert rec["satellite"] == "unknown"
    assert rec["product"] is None
    probe: dict = {}
    prov.read_band("2025-06-15", "red", record=probe)
    assert "calibration_source" not in probe  # DN kept raw, never silently scaled


def test_same_date_two_scenes_keeps_richer_and_records_collision(tmp_path: Path):
    root = tmp_path / "collision"
    scenes = root / "scenes"
    small = scenes / "LC09_L2SP_193024_20250704_A"
    small.mkdir(parents=True)
    _write_tif(small / "red.tif", _dn(51, 5000, 8000))
    (small / "MTL.json").write_text(json.dumps({"datetime": "2025-07-04T10:00:00Z"}), encoding="utf-8")
    big = scenes / "LC09_L2SP_193024_20250704_B"
    big.mkdir(parents=True)
    for stem, seed in (("red", 52), ("nir08", 53), ("qa_pixel", 54)):
        _write_tif(big / f"{stem}.tif", _dn(seed, 5000, 8000))
    (big / "MTL.json").write_text(json.dumps({"datetime": "2025-07-04T10:00:01Z"}), encoding="utf-8")
    _fields_geojson(root / "fields.geojson")
    prov = GeoDataEngineAdapter(root=root)
    assert prov.scene_dates() == ["2025-07-04"]
    rec = prov._scene_records["2025-07-04"]
    assert rec["dir"].name == "LC09_L2SP_193024_20250704_B"
    assert "LC09_L2SP_193024_20250704_A" in rec["extra"]["date_collisions"]
    assert prov._scene_collisions  # surfaced, never silent
