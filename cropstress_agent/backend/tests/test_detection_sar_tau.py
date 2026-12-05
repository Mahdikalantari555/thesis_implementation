"""Tests for Gap 1 unification: Sentinel-1 SAR detection, causal phase (tau) conditioning,
cross-sensor Optical+SAR tracklet bridging, and UTM-to-WGS84 region geometry."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

from app.detection.engine import AnomalyEngine
from app.providers.base import GeoDataProvider, ProviderError
from app.providers.models import BandInfo, FieldInfo, ProviderInfo, RasterMeta, SceneMetadata, SceneQuality


class _SyntheticSarOpticalProvider(GeoDataProvider):
    """Minimal deterministic in-memory GeoDataProvider supporting Optical, SAR, and UTM CRS."""

    def __init__(
        self,
        scenes: List[Tuple[SceneMetadata, Dict[str, np.ndarray], Optional[np.ndarray]]],
        field_mask_arr: np.ndarray,
        fields: List[FieldInfo],
    ) -> None:
        self._scenes = {sc.date: sc for sc, _b, _qa in scenes}
        self._bands = {sc.date: b for sc, b, _qa in scenes}
        self._qa = {sc.date: qa for sc, _b, qa in scenes}
        self._fmask = field_mask_arr
        self._fields = fields

    def info(self) -> Dict[str, Any]:
        return {"provider": "synthetic_sar_tau_test"}

    def list_scenes(self) -> List[SceneMetadata]:
        return sorted(self._scenes.values(), key=lambda s: s.date)

    def get_scene(self, date: str) -> SceneMetadata:
        if date not in self._scenes:
            raise ProviderError(f"no scene {date}")
        return self._scenes[date]

    def get_field(self, field_id: str) -> FieldInfo:
        for f in self._fields:
            if f.id == field_id:
                return f
        raise KeyError(f"Unknown field id: {field_id}")

    def provider_info(self) -> ProviderInfo:
        scenes = self.list_scenes()
        return ProviderInfo(
            name="synthetic_sar_tau_test",
            root="/tmp",
            synthetic=True,
            scene_count=len(scenes),
            field_count=len(self._fields),
            description="Synthetic SAR/optical provider for SAR-tau tests",
            bands_by_scene={s.date: s.band_names for s in scenes},
        )

    def window_from_lonlat(self, date: str, bounds) -> Optional[Tuple[int, int, int, int]]:
        """Map a lon/lat bounding box to a pixel window on this scene's grid."""
        west, south, east, north = bounds
        if west >= east or south >= north:
            return None
        ref = self.get_scene(date).raster
        if ref is None:
            raise ProviderError(f"Scene {date} has no readable raster grid")
        rw, rs, re, rn = ref.bounds
        if east <= rw or west >= re or north <= rs or south >= rn:
            return None
        res_x, _, _, _, res_y, _ = ref.transform
        # Geographic bounds → pixel offsets via the grid's own resolution.
        col_off = int((west - rw) / res_x)
        row_off = int((north - rn) / res_y)  # res_y is negative
        col_end = int((east - rw) / res_x)
        row_end = int((south - rn) / res_y)
        col_off, row_off = max(0, col_off), max(0, row_off)
        col_end, row_end = min(ref.width, col_end), min(ref.height, row_end)
        if col_end <= col_off or row_end <= row_off:
            return None
        return (row_off, col_off, row_end - row_off, col_end - col_off)

    def list_fields(self) -> List[FieldInfo]:
        return list(self._fields)

    def read_band(
        self,
        date: str,
        band: str,
        window=None,
        record: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        if date not in self._bands or band not in self._bands[date]:
            raise ProviderError(f"missing {band} for {date}")
        arr = self._bands[date][band]
        if window is not None:
            r0, c0, h, w = window
            arr = arr[r0 : r0 + h, c0 : c0 + w]
        if record is not None:
            record["band"] = band
        return np.array(arr, dtype=np.float32)

    def field_mask(self, date: str, window=None) -> np.ndarray:
        if window is not None:
            r0, c0, h, w = window
            return self._fmask[r0 : r0 + h, c0 : c0 + w]
        return self._fmask

    def qa_valid_mask(self, date: str, window=None, qa_filter_mode=None) -> np.ndarray:
        qa = self._qa.get(date)
        if qa is None:
            sc = self.get_scene(date)
            if window is not None:
                return np.ones((int(window[2]), int(window[3])), dtype=bool)
            return np.ones((sc.raster.height, sc.raster.width), dtype=bool)
        if window is not None:
            r0, c0, h, w = window
            return qa[r0 : r0 + h, c0 : c0 + w]
        return qa

    def qa_summary(self, date: str, window=None, qa_filter_mode=None) -> Dict[str, Any]:
        sc = self.get_scene(date)
        if sc.is_sar:
            return {
                "convention": "none",
                "band": None,
                "valid_fraction": None,
                "cloud_fraction": None,
                "cloud_fraction_source": None,
                "temporal_validity": "unknown",
                "reason": "SAR scene (no optical QA)",
            }
        qa = self._qa.get(date)
        vf = float(qa.mean()) if qa is not None else 1.0
        return {
            "convention": "demo_categorical",
            "band": "qa",
            "valid_fraction": vf,
            "cloud_fraction": 1.0 - vf,
            "cloud_fraction_source": "qa",
            "temporal_validity": "clear" if vf >= 0.5 else "flagged",
            "reason": "clear" if vf >= 0.5 else "cloudy",
        }

    def validate_alignment(self, date: str) -> Dict[str, Any]:
        return {"ok": True}


def _make_geo_meta(h: int = 64, w: int = 64, crs: str = "EPSG:4326") -> Tuple[RasterMeta, np.ndarray, List[FieldInfo]]:
    if crs == "EPSG:4326":
        res = 0.00025
        west, north = 48.20, 31.10
        east = west + w * res
        south = north - h * res
        tr = (res, 0.0, west, 0.0, -res, north)
        bounds = (west, south, east, north)
        geom = {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        }
    else:
        from pyproj import Transformer

        res = 30.0
        west, north = 240000.0, 3440000.0
        east = west + w * res
        south = north - h * res
        tr = (res, 0.0, west, 0.0, -res, north)
        bounds = (west, south, east, north)
        tf = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        c1 = tf.transform(west, south)
        c2 = tf.transform(east, south)
        c3 = tf.transform(east, north)
        c4 = tf.transform(west, north)
        geom = {
            "type": "Polygon",
            "coordinates": [[[c1[0], c1[1]], [c2[0], c2[1]], [c3[0], c3[1]], [c4[0], c4[1]], [c1[0], c1[1]]]],
        }
    meta = RasterMeta(width=w, height=h, crs=crs, transform=tr, bounds=bounds, res=(res, res))
    fmask = np.ones((h, w), dtype=np.int32)
    # FieldInfo carries the field centroid in its native CRS; derive it from the
    # polygon the way the engine does when it reprojects a region.
    from shapely.geometry import shape as _shape

    center = _shape(geom).centroid
    fields = [FieldInfo(
        id="F-01", name="Field 01", crop="sugarcane", geometry=geom, area_ha=25.0,
        centroid=(float(center.x), float(center.y)),
    )]
    return meta, fmask, fields


def _make_sar_scene(date: str, meta: RasterMeta, vv: np.ndarray, vh: np.ndarray) -> Tuple[SceneMetadata, Dict[str, np.ndarray], None]:
    sc = SceneMetadata(
        date=date,
        scene_dir="/tmp",
        bands={
            "vv": BandInfo(name="vv", path="vv.tif", unit="dB"),
            "vh": BandInfo(name="vh", path="vh.tif", unit="dB"),
        },
        raster=meta,
        quality=SceneQuality(flag="clear", qa={"convention": "none", "band": None}),
        extra={"sensor": "S1"},
    )
    return sc, {"vv": vv.astype(np.float32), "vh": vh.astype(np.float32)}, None


def _make_optical_scene(date: str, meta: RasterMeta, ndvi: np.ndarray, clear_frac: float = 1.0) -> Tuple[SceneMetadata, Dict[str, np.ndarray], np.ndarray]:
    h, w = ndvi.shape
    nir = np.clip(0.35 + 0.4 * ndvi, 0.05, 0.9)
    red = nir * (1.0 - ndvi) / (1.0 + ndvi)
    sc = SceneMetadata(
        date=date,
        scene_dir="/tmp",
        bands={
            "blue": BandInfo(name="blue", path="b.tif", unit="reflectance"),
            "green": BandInfo(name="green", path="g.tif", unit="reflectance"),
            "red": BandInfo(name="red", path="r.tif", unit="reflectance"),
            "nir": BandInfo(name="nir", path="n.tif", unit="reflectance"),
            "ndvi": BandInfo(name="ndvi", path="ndvi.tif", unit="index"),
        },
        raster=meta,
        quality=SceneQuality(flag="clear" if clear_frac >= 0.5 else "flagged", qa={"convention": "demo_categorical", "band": "qa"}),
        extra={"sensor": "S30"},
    )
    qa = np.ones((h, w), dtype=bool) if clear_frac >= 0.5 else np.zeros((h, w), dtype=bool)
    return sc, {
        "blue": np.full((h, w), 0.05, dtype=np.float32),
        "green": np.full((h, w), 0.08, dtype=np.float32),
        "red": red.astype(np.float32),
        "nir": nir.astype(np.float32),
        "ndvi": ndvi.astype(np.float32),
    }, qa


def test_sar_only_detection_and_regions(tmp_path):
    """SAR-only scenes must run full ensemble, temporal, spatial detection and yield SAR regions."""
    meta, fmask, fields = _make_geo_meta(64, 64)
    rng = np.random.default_rng(101)
    sar_dates = ["2024-05-01__S1", "2024-05-13__S1", "2024-05-25__S1", "2024-06-06__S1"]
    scenes = []
    for i, d in enumerate(sar_dates):
        vv = -11.0 + rng.normal(0.0, 0.15, size=(64, 64))
        vh = -18.0 + rng.normal(0.0, 0.15, size=(64, 64))
        if i >= 2:
            # Coherent anomalous block (patches rows 1..3, cols 1..3 -> pixels 8..32)
            vv[8:32, 8:32] -= 7.5
            vh[8:32, 8:32] -= 9.0
        scenes.append(_make_sar_scene(d, meta, vv, vh))

    prov = _SyntheticSarOpticalProvider(scenes, fmask, fields)
    eng = AnomalyEngine(prov, cache_dir=tmp_path / "cache")
    feats = eng.patch_features(sar_dates[-1])
    assert "vv" in feats.feature_names and "vh" in feats.feature_names and "vh_vv" in feats.feature_names

    for mode in ("ensemble", "spectral", "temporal", "spatial"):
        res = eng.detect(sar_dates[-1], mode=mode)
        assert res.valid.any()
        assert np.isfinite(res.ensemble[res.valid]).any()

    temp_res = eng.detect(sar_dates[-1], mode="temporal")
    tp = temp_res.method_provenance["temporal_deviation"]
    assert tp["sensor_group"] == "sar"
    assert tp["primary_channel"] == "vv"
    assert tp["fallback"] is None

    canon = eng.warm()
    regs = canon[sar_dates[-1]]
    assert len(regs) >= 1
    assert regs[0].stats["sensor_group"] == "sar"
    assert regs[0].stats["mean_vv_db"] is not None
    assert regs[0].stats["delta_vv_vs_field"] < -3.0


def test_mixed_optical_sar_tracklet_bridging(tmp_path):
    """Alternating Optical and SAR dates detecting the same hotspot bridge into one cross-sensor track."""
    meta, fmask, fields = _make_geo_meta(64, 64)
    rng = np.random.default_rng(404)
    # The robust temporal detector needs a stable baseline before an anomaly to flag a
    # region, and needs an anomaly across >=2 acquisitions to span a track. Two clean
    # optical and three clean SAR dates establish that baseline; the alternating
    # anomalous pairs that follow then bridge into a single cross-sensor track.
    from datetime import date as _date, timedelta as _timedelta

    plan: List[Tuple[str, str, bool]] = []  # (kind, level, is_anomalous)
    for _ in range(2):
        plan.append(("opt", 0.60, False))
    for _ in range(3):
        plan.append(("sar", -10.5, False))
    for _ in range(4):
        plan.append(("opt", 0.60, True))
        plan.append(("sar", -10.5, True))

    base = _date(2024, 4, 1)
    scenes = []
    for i, (kind, level, is_anom) in enumerate(plan):
        d = (base + _timedelta(days=7 * i)).isoformat() + ("__S30" if kind == "opt" else "__S1")
        if kind == "opt":
            ndvi = level + rng.normal(0.0, 0.015, size=(64, 64))
            if is_anom:
                ndvi[8:32, 8:32] -= 0.6
            scenes.append(_make_optical_scene(d, meta, ndvi))
        else:
            vv = level + rng.normal(0.0, 0.15, size=(64, 64))
            vh = (level - 7.0) + rng.normal(0.0, 0.15, size=(64, 64))
            if is_anom:
                vv[8:32, 8:32] -= 7.5
                vh[8:32, 8:32] -= 9.0
            scenes.append(_make_sar_scene(d, meta, vv, vh))

    prov = _SyntheticSarOpticalProvider(scenes, fmask, fields)
    eng = AnomalyEngine(prov, cache_dir=tmp_path / "cache")
    eng.warm()
    tracks = eng.tracklets()
    assert any(
        len(t["dates"]) >= 4
        and any(d.endswith("__S30") for d in t["dates"])
        and any(d.endswith("__S1") for d in t["dates"])
        for t in tracks
    ), f"Expected cross-sensor Optical+SAR tracklet, got {tracks}"


def test_causal_tau_and_detection_invariant_to_future_acquisitions(tmp_path):
    """Adding future scenes/harvest drops must never alter historical tau or anomaly scores."""
    meta, fmask, fields = _make_geo_meta(48, 48)
    rng = np.random.default_rng(303)
    prefix_schedule = [
        ("2024-03-01__S30", 0.30),
        ("2024-03-20__S30", 0.50),
        ("2024-04-10__S30", 0.72),
        ("2024-05-01__S30", 0.78),
        ("2024-05-20__S30", 0.74),
        ("2024-06-10__S30", 0.68),
    ]
    future_schedule = [
        ("2024-07-05__S30", 0.18),  # later sharp harvest drop + cycle transition
        ("2024-07-25__S30", 0.20),
        ("2024-08-15__S30", 0.22),
        ("2024-09-10__S30", 0.55),
    ]

    prefix_scenes = [
        _make_optical_scene(d, meta, base + rng.normal(0.0, 0.01, size=(48, 48)))
        for d, base in prefix_schedule
    ]
    full_scenes = list(prefix_scenes) + [
        _make_optical_scene(d, meta, base + rng.normal(0.0, 0.01, size=(48, 48)))
        for d, base in future_schedule
    ]

    e_prefix = AnomalyEngine(_SyntheticSarOpticalProvider(prefix_scenes, fmask, fields), cache_dir=tmp_path / "p")
    e_full = AnomalyEngine(_SyntheticSarOpticalProvider(full_scenes, fmask, fields), cache_dir=tmp_path / "f")

    p_ctx_1 = e_prefix._phase_context()
    p_ctx_2 = e_full._phase_context()
    t_ctx_1 = e_prefix.temporal_context("optical")
    t_ctx_2 = e_full.temporal_context("optical")

    for i, (d, _) in enumerate(prefix_schedule):
        assert p_ctx_1.tau_by_date_field[(d, "F-01")] == p_ctx_2.tau_by_date_field[(d, "F-01")]
        assert p_ctx_1.cycle_by_date_field[(d, "F-01")] == p_ctx_2.cycle_by_date_field[(d, "F-01")]
        assert np.allclose(t_ctx_1.z[i], t_ctx_2.z[i], equal_nan=True)

    r1 = e_prefix.detect(prefix_schedule[-1][0], mode="ensemble")
    r2 = e_full.detect(prefix_schedule[-1][0], mode="ensemble")
    assert np.allclose(r1.ensemble, r2.ensemble, equal_nan=True)
    assert np.array_equal(r1.flag, r2.flag)


def test_utm_region_geometry_reprojects_to_wgs84_and_renders_png(tmp_path):
    """Projected UTM scenes must emit WGS84 EPSG:4326 GeoJSON polygons and render anomaly tiles."""
    pytest.importorskip("pyproj")
    from app.perception import EvidenceRenderer

    meta, fmask, fields = _make_geo_meta(64, 64, crs="EPSG:32639")
    rng = np.random.default_rng(404)
    scenes = []
    # Two clean baseline scenes, then two carrying a coherent anomalous block: the
    # robust temporal detector needs a stable baseline before the anomaly to flag a
    # full region (a 3-scene archive with the anomaly at index 1 flags too little).
    for i, d in enumerate(["2024-05-01__S1", "2024-05-13__S1", "2024-05-25__S1", "2024-06-06__S1"]):
        vv = -11.0 + rng.normal(0.0, 0.15, size=(64, 64))
        vh = -18.0 + rng.normal(0.0, 0.15, size=(64, 64))
        if i >= 2:
            vv[8:32, 8:32] -= 7.5
            vh[8:32, 8:32] -= 9.0
        scenes.append(_make_sar_scene(d, meta, vv, vh))

    prov = _SyntheticSarOpticalProvider(scenes, fmask, fields)
    eng = AnomalyEngine(prov, cache_dir=tmp_path / "utm_cache")
    regs = eng.regions_for_date("2024-05-25__S1")
    assert regs, "Expected UTM SAR region"
    cx, cy = regs[0].centroid
    assert 47.5 < cx < 49.0 and 30.5 < cy < 32.0, f"Expected WGS84 Iran coordinates, got {(cx, cy)}"

    renderer = EvidenceRenderer(prov, evidence_dir=tmp_path / "ev")
    png = renderer.layer_png("anomaly", "2024-05-25__S1", regions=regs)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_field_timeseries_date_range_includes_composite_sar_and_optical_keys(tmp_path):
    """Inclusive date_to='YYYY-MM-DD' must match composite keys 'YYYY-MM-DD__S1' and '__S30'."""
    meta, fmask, fields = _make_geo_meta(32, 32)
    scenes = [
        _make_optical_scene("2024-06-10__S30", meta, np.full((32, 32), 0.55)),
        _make_sar_scene("2024-06-15__S1", meta, np.full((32, 32), -11.0), np.full((32, 32), -18.0)),
        _make_optical_scene("2024-06-15__S30", meta, np.full((32, 32), 0.60)),
        _make_sar_scene("2024-06-21__S1", meta, np.full((32, 32), -10.8), np.full((32, 32), -17.5)),
    ]
    eng = AnomalyEngine(_SyntheticSarOpticalProvider(scenes, fmask, fields), cache_dir=tmp_path / "ts_cache")
    ts = eng.field_timeseries("F-01", date_from="2024-06-15", date_to="2024-06-15", blind=True)
    assert [row["date"] for row in ts] == ["2024-06-15__S1", "2024-06-15__S30"]
