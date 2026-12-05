"""Tests for CPU-bounded parallel I/O utilities, sensor_group partition, and read_bands batching.

Pure-Python unit tests run directly with ``python3 -m unittest tests/test_parallel_io.py``
without geospatial dependencies; geospatial and FastAPI integration tests run under pytest
in the geo environment.
"""

from __future__ import annotations

import importlib.util
import sys
import time
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _load_module_direct(name: str, rel_path: str):
    path = BACKEND_DIR / rel_path
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_parallel = _load_module_direct("_test_parallel_mod", "app/providers/parallel.py")
_models = _load_module_direct("_test_models_mod", "app/providers/models.py")
_config = _load_module_direct("_test_config_mod", "app/config.py")


class TestParallelUtilitiesPurePython(unittest.TestCase):
    def test_resolve_io_workers_bounds(self):
        auto_w = _parallel.resolve_io_workers(0)
        self.assertGreaterEqual(auto_w, 2)
        self.assertLessEqual(auto_w, _parallel.AUTO_MAX_IO_WORKERS)

        self.assertEqual(_parallel.resolve_io_workers(1), 1)
        self.assertEqual(_parallel.resolve_io_workers(4), 4)
        self.assertEqual(_parallel.resolve_io_workers(99), _parallel.MAX_IO_WORKERS)
        self.assertEqual(_parallel.resolve_io_workers(8, item_count=3), 3)
        self.assertEqual(_parallel.resolve_io_workers(8, item_count=0), 1)

    def test_parallel_map_ordered_preserves_order_and_inline_fallback(self):
        self.assertEqual(_parallel.parallel_map_ordered(lambda x: x * 2, []), [])
        self.assertEqual(_parallel.parallel_map_ordered(lambda x: x * 2, [5]), [10])
        self.assertEqual(
            _parallel.parallel_map_ordered(lambda x: x + 1, [1, 2, 3], max_workers=1),
            [2, 3, 4],
        )

        # Even when earlier items sleep longer, output preserves exact input order
        items = [0.04, 0.01, 0.03, 0.005, 0.02]

        def _work(delay: float) -> float:
            time.sleep(delay)
            return delay

        out = _parallel.parallel_map_ordered(_work, items, max_workers=4)
        self.assertEqual(out, items)

    def test_parallel_map_ordered_propagates_exceptions(self):
        def _boom(x: int) -> int:
            if x == 2:
                raise RuntimeError("boom-on-2")
            return x

        with self.assertRaises(RuntimeError):
            _parallel.parallel_map_ordered(_boom, [1, 2, 3, 4], max_workers=3)

    def test_call_read_bands_handles_standard_and_legacy_signatures(self):
        class _LegacyProvider:
            def read_bands(self, date, bands, window=None, records=None):
                return {"called_with_max_workers": False, "bands": list(bands)}

        class _ParallelProvider:
            def read_bands(self, date, bands, window=None, records=None, max_workers=None):
                return {"called_with_max_workers": max_workers, "bands": list(bands)}

        res_legacy = _parallel.call_read_bands(
            _LegacyProvider(), "2024-06-15", ["ndvi"], max_workers=1
        )
        self.assertEqual(res_legacy["called_with_max_workers"], False)

        res_parallel = _parallel.call_read_bands(
            _ParallelProvider(), "2024-06-15", ["ndvi", "vv"], max_workers=1
        )
        self.assertEqual(res_parallel["called_with_max_workers"], 1)

    def test_scene_metadata_sensor_group_partition(self):
        def _b(name: str):
            return _models.BandInfo(name=name, path=f"/tmp/{name}.tif", dtype="float32")

        opt_l30 = _models.SceneMetadata(
            date="2024-06-15__L30",
            scene_dir="/tmp/l30",
            bands={k: _b(k) for k in ("blue", "green", "red", "nir")},
            raster=None,
            extra={"sensor": "L30"},
        )
        self.assertFalse(opt_l30.is_sar)
        self.assertEqual(opt_l30.sensor_group, "optical")
        self.assertEqual(opt_l30.to_dict()["sensor_group"], "optical")

        opt_s30 = _models.SceneMetadata(
            date="2024-06-15__S30",
            scene_dir="/tmp/s30",
            bands={k: _b(k) for k in ("blue", "green", "red", "nir")},
            raster=None,
            extra={"sensor": "S30"},
        )
        self.assertEqual(opt_s30.sensor_group, "optical")

        sar_s1 = _models.SceneMetadata(
            date="2024-06-16__S1",
            scene_dir="/tmp/s1",
            bands={"vv": _b("vv"), "vh": _b("vh")},
            raster=None,
            extra={"sensor": "S1"},
        )
        self.assertTrue(sar_s1.is_sar)
        self.assertEqual(sar_s1.sensor_group, "sar")
        self.assertEqual(sar_s1.to_dict()["sensor_group"], "sar")

        sar_sensor_only = _models.SceneMetadata(
            date="2024-06-17__S1",
            scene_dir="/tmp/s1_zarr",
            bands={},
            raster=None,
            extra={"sensor": "S1"},
        )
        self.assertTrue(sar_sensor_only.is_sar)
        self.assertEqual(sar_sensor_only.sensor_group, "sar")

    def test_settings_io_max_workers_validation(self):
        self.assertIn("io_max_workers", _config.RUNTIME_SETTING_KEYS)
        base = _config.Settings()
        self.assertEqual(base.io_max_workers, 0)
        self.assertEqual(base.validate(), [])

        ok = replace(base, io_max_workers=4)
        self.assertEqual(ok.validate(), [])

        neg_problems = replace(base, io_max_workers=-1).validate()
        self.assertTrue(any("IO_MAX_WORKERS" in p for p in neg_problems))

        high_problems = replace(base, io_max_workers=17).validate()
        self.assertTrue(any("IO_MAX_WORKERS" in p for p in high_problems))

    def test_filter_scene_dates_handles_composite_keys(self):
        keys = [
            "2024-06-01__L30",
            "2024-06-15__S1",
            "2024-06-15__S30",
            "2024-06-16",
            "2024-07-01__S1",
        ]
        # Inclusive date_to='2024-06-15' must still match '2024-06-15__S1' & '__S30'
        bounded = _models.filter_scene_dates(keys, date_from="2024-06-15", date_to="2024-06-15")
        self.assertEqual(bounded, ["2024-06-15__S1", "2024-06-15__S30"])
        self.assertEqual(
            _models.filter_scene_dates(keys, date_from="2024-06-15", date_to="2024-06-16"),
            ["2024-06-15__S1", "2024-06-15__S30", "2024-06-16"],
        )
        self.assertEqual(_models.filter_scene_dates(keys), keys)


# --------------------------------------------------------------------------- #
# Geospatial & FastAPI integration tests (run under pytest in geo environment)
# --------------------------------------------------------------------------- #

try:
    import numpy as np
    import pytest
    import rasterio  # noqa: F401
except Exception:  # pragma: no cover
    pytest = None  # type: ignore[assignment]


if pytest is not None:

    def test_read_bands_reads_each_source_once_and_matches_read_band(settings, tmp_path):
        from dataclasses import replace as dc_replace
        from app.providers.factory import create_provider

        prov = create_provider(dc_replace(settings, io_max_workers=3))
        scenes = prov.list_scenes()
        assert len(scenes) >= 1
        optical = next((s for s in scenes if s.sensor_group == "optical"), scenes[0])

        opened_paths: List[str] = []
        orig_read_band = prov.read_band

        def _counting_read_band(date, band, window=None, record=None):
            opened_paths.append(band)
            return orig_read_band(date, band, window=window, record=record)

        prov.read_band = _counting_read_band  # type: ignore[method-assign]
        try:
            wanted = [b for b in ("red", "nir", "swir1", "ndvi", "ndmi") if b in optical.bands]
            recs: Dict[str, dict] = {}
            batched = prov.read_bands(optical.date, wanted, records=recs)
        finally:
            prov.read_band = orig_read_band  # type: ignore[method-assign]

        # Each underlying physical band ('red', 'nir', 'swir1') is read once even
        # though both raw bands and derived indices ('ndvi', 'ndmi') were requested.
        for phys in ("red", "nir", "swir1"):
            if phys in wanted:
                assert opened_paths.count(phys) == 1
        assert "ndvi" not in opened_paths or not optical.bands["ndvi"].derived

        for b in wanted:
            single = prov.read_band(optical.date, b)
            np.testing.assert_allclose(batched[b], single, equal_nan=True)

        # Second field_mask call returns cached mask
        fm1 = prov.field_mask(optical.date)
        fm2 = prov.field_mask(optical.date)
        assert fm1 is fm2

    def test_api_exposes_sensor_group_across_overview_scenes_and_history(settings, tmp_path):
        from dataclasses import replace as dc_replace
        from fastapi.testclient import TestClient
        from app.api import create_app
        from app.providers.factory import create_provider

        app_settings = dc_replace(
            settings,
            db_path=tmp_path / "parallel_io.db",
            weather_enabled=False,
            io_max_workers=2,
        )
        prov = create_provider(app_settings)
        scenes = prov.list_scenes()
        fm = prov.field_mask(scenes[0].date)
        flds = prov.list_fields()
        rc = np.argwhere(fm == 1)
        row, col = (int(v) for v in rc[len(rc) // 2])
        lon, lat = prov.pixel_lonlat(scenes[0].date, row, col)

        with TestClient(create_app(app_settings)) as client:
            ov = client.get("/api/overview").json()
            assert ov["configured"] is True
            assert all(s["sensor_group"] in ("optical", "sar") for s in ov["scene_summaries"])

            sc_res = client.get("/api/scenes").json()
            assert all(s["sensor_group"] in ("optical", "sar") for s in sc_res["scenes"])

            insp = client.get("/api/inspect", params={"date": scenes[0].date, "lon": lon, "lat": lat}).json()
            assert insp["sensor_group"] in ("optical", "sar")

            px_hist = client.get(
                "/api/inspect/pixel/history",
                params={"lon": lon, "lat": lat, "include_weather": "false", "include_detection": "false"},
            ).json()
            assert len(px_hist["observations"]) == len(scenes)
            assert all(o["sensor_group"] in ("optical", "sar") for o in px_hist["observations"])

            fl_hist = client.get(
                "/api/inspect/field/history",
                params={"field_id": flds[0].id, "include_weather": "false", "include_detection": "false"},
            ).json()
            assert len(fl_hist["dates"]) == len(scenes)
            assert all(d["sensor_group"] in ("optical", "sar") for d in fl_hist["dates"])
