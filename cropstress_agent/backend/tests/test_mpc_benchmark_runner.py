"""Long-job contract of the MPC benchmark runner: parallel-extraction parity,
bounded memory (SSL stage, columnar records), extraction cache (`--resume`),
progress events, and the CLI report helpers.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.detection import benchmark as B
from app.detection.benchmark import (
    MultiMethodBenchmarkRunner,
    PixelRecordSet,
    _match_annotations_to_pixels,
    stratified_sampling_candidates,
)
from app.providers.models import RasterMeta

CRS = "EPSG:32639"
W, H = 8, 6
OPTICAL = ("ndvi", "ndmi", "ndre", "msi", "lwir11")
SAR = ("vv", "vh", "vh_vv")
DATES = [
    "2024-03-01", "2024-03-09", "2024-03-17", "2024-04-02", "2024-04-10", "2024-04-18",
    "2024-05-04", "2024-05-12", "2024-05-20", "2024-06-05", "2024-06-13", "2024-06-21",
]
_BAND_ID = {b: i + 1 for i, b in enumerate(OPTICAL + SAR)}


def _raster(res: float, w: int, h: int) -> RasterMeta:
    x0, y0 = 600000.0, 3500000.0
    return RasterMeta(
        width=w,
        height=h,
        crs=CRS,
        transform=(res, 0.0, x0, 0.0, -res, y0),
        bounds=(x0, y0 - res * h, x0 + res * w, y0),
        res=(res, res),
    )


class _FakeProvider:
    """Deterministic synthetic archive.

    S30 sets the anchor grid; S1 sits on a 10 m grid and L30 on 29.91 m, so
    reprojection really runs, including inside worker threads.
    """

    def __init__(self, *, fail_qa_on=()) -> None:
        grids = {"S30": _raster(30.0, W, H), "L30": _raster(29.91, W, H), "S1": _raster(10.0, 3 * W, 3 * H)}
        self._scenes = []
        for i, date in enumerate(DATES):
            sensor = ("S30", "S1", "L30")[i % 3]
            bands = SAR if sensor == "S1" else OPTICAL
            self._scenes.append(
                SimpleNamespace(
                    date=date, sensor=sensor, sensor_group="sar" if sensor == "S1" else "optical",
                    extra={}, raster=grids[sensor],
                    bands={b: object() for b in bands},
                )
            )
        self._fail_qa_on = set(fail_qa_on)
        mask = np.zeros((H, W), dtype=np.int32)
        mask[1:3, 1:4] = 1
        mask[3:5, 4:7] = 2
        self._mask = mask
        self.root = "/synthetic/archive"
        self.fields_path = None

    def list_scenes(self):
        return list(self._scenes)

    def list_fields(self):
        return [SimpleNamespace(id="0", name="0", crop="unknown"), SimpleNamespace(id="1", name="1", crop="unknown")]

    def field_mask(self, date):
        return self._mask

    def qa_valid_mask(self, date, qa_filter_mode=None):
        if date in self._fail_qa_on:
            raise RuntimeError("qa band unreadable")
        return np.ones((H, W), dtype=bool)

    def read_bands(self, date, bands, window=None, records=None):
        out = {}
        for band in bands:
            rec = {}
            out[band] = self.read_band(date, band, record=rec)
            if records is not None:
                records[band] = rec
        return out

    def read_band(self, date, band, record=None):
        i = DATES.index(date)
        scene = self._scenes[i]
        h, w = scene.raster.height, scene.raster.width
        yy, xx = np.mgrid[0:h, 0:w]
        rng = np.random.default_rng(1000 + 17 * i + _BAND_ID[band])
        arr = (
            0.5
            + 0.3 * np.sin(i / 3.0)
            + 0.05 * np.sin(xx / 3.0)
            + 0.05 * np.cos(yy / 2.0)
            + rng.normal(scale=0.01, size=(h, w))
        )
        arr[0, 0] = np.nan
        if i == 5:
            arr[h // 2, w // 2] += 5.0  # one controlled outlier date
        return arr


def _runner(provider, **kw):
    return MultiMethodBenchmarkRunner(provider, qa_filter_mode="flags_only", seed=42, crop_type="sugarcane", **kw)


def _assert_close(a, b, path="result"):
    """Equal structure; floats equal within 1e-9, None only equal to None."""
    if isinstance(a, dict) or isinstance(b, dict):
        assert isinstance(a, dict) and isinstance(b, dict), path
        assert list(a) == list(b), path
        for k in a:
            _assert_close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert (a is None) == (b is None), path
        if a is not None:
            assert a == pytest.approx(b, rel=0, abs=1e-9), path
    else:
        assert a == b, path


def _rows(result):
    """Materialize the columnar record table as the dicts consumers see."""
    return list(result["pixel_records"])


class _SeasonalProvider(_FakeProvider):
    """Three growing seasons: NDVI rises then crashes, the way a harvest does.

    The plain ``_FakeProvider`` wiggles around 0.5, which carries no cycle, so it
    exercises the DOY fallback. This one carries real seasonality and exercises the
    causal cycle path.
    """

    SEASON_DATES = [f"202{y}-{m:02d}-{dd:02d}" for y in range(1, 4) for m, dd in
                    [(3, 1), (4, 15), (5, 20), (7, 1), (8, 10), (11, 20)]]

    def __init__(self) -> None:
        super().__init__()
        self._scenes = []
        for i, date in enumerate(self.SEASON_DATES):
            self._scenes.append(
                SimpleNamespace(
                    date=date, sensor="S30", sensor_group="optical", extra={},
                    raster=_raster(30.0, W, H), bands={b: object() for b in OPTICAL},
                )
            )

    def read_band(self, date, band, record=None):
        i = self.SEASON_DATES.index(date)
        h, w = self._scenes[i].raster.height, self._scenes[i].raster.width
        yy, xx = np.mgrid[0:h, 0:w]
        rng = np.random.default_rng(900 + i + _BAND_ID[band])
        doy = (int(date[5:7]) * 30 + int(date[8:10])) % 365
        # NDVI climbs to a mid-year peak, then drops after harvest.
        seasonal = 0.15 + 0.6 * max(0.0, np.cos((doy - 180) / 365 * 2 * np.pi))
        arr = seasonal + 0.01 * np.sin(xx / 3.0) + 0.01 * np.cos(yy / 2.0) + rng.normal(scale=0.01, size=(h, w))
        return arr


@pytest.mark.parametrize("fail_qa_on", [(), (DATES[4],)], ids=["clean", "one_qa_failure"])
def test_parallel_extraction_matches_serial(fail_qa_on):
    provider = _FakeProvider(fail_qa_on=fail_qa_on)
    serial = _runner(provider).run_archive(workers=1)
    parallel = _runner(provider).run_archive(workers=3)

    assert parallel["workers"] == 3
    assert isinstance(serial["pixel_records"], PixelRecordSet)
    assert len(serial["pixel_records"]) > 0
    _assert_close(_rows(serial), _rows(parallel), "pixel_records")
    _assert_close(serial["persistent_farms"], parallel["persistent_farms"], "persistent_farms")
    _assert_close(serial["methods"], parallel["methods"], "methods")

    # The date whose QA read failed is invalid for every pixel in both paths.
    if fail_qa_on:
        bad_date = fail_qa_on[0]
        # A failed QA read invalidates the whole date: nothing is scored for it, while
        # the same date is scored when its QA band is readable.
        assert [r for r in serial["pixel_records"] if r["date"] == bad_date] == []
        clean = _runner(_FakeProvider()).run_archive(workers=1)
        assert any(r["date"] == bad_date for r in clean["pixel_records"])


class _SameDayProvider(_SeasonalProvider):
    """Every seasonal date carries an L30 scene as well as the S30 one.

    Landsat and Sentinel-2 share acquisition days in the real archive (57 of the 315
    L30 scenes). A date-to-ONE-scene map keeps only the last scene of the day and
    leaves the other with no phase.
    """

    def __init__(self) -> None:
        super().__init__()
        extra = []
        for i, date in enumerate(self.SEASON_DATES):
            extra.append(
                SimpleNamespace(
                    date=date, sensor="L30", sensor_group="optical", extra={},
                    raster=_raster(29.91, W, H), bands={b: object() for b in OPTICAL},
                )
            )
        # In the archive L30 comes BEFORE the S30 scene of the same day, so the later S30
        # entry is the one a single-index dict would keep. Keep that order here.
        self._scenes = sorted(self._scenes + extra, key=lambda sc: (sc.date, sc.sensor != "L30"))

    def read_band(self, date, band, record=None):
        arr = super().read_band(date, band, record)
        if getattr(record, "sensor", "S30") == "L30":
            return arr + 0.02  # a distinct but seasonally identical Landsat view
        return arr


def test_every_same_day_optical_scene_gets_a_phase():
    """A shared acquisition date must not leave the earlier scene of the day unphased."""
    res = _runner(_SameDayProvider()).run_archive(workers=1)

    assert res["methods"]["cycle_extraction"]["status"] == "ok"
    rows = _rows(res)
    l30 = [r for r in rows if r["sensor"] == "L30"]
    assert l30, "the L30 scenes must be scored at all"
    # Before the fix every L30 row of a shared date had tau None and cycle_id None.
    assert all(r["tau"] is not None for r in l30)
    assert all(r["cycle_id"] is not None for r in l30)
    # Both sensors of one date carry the same stage: it is one day of the field's cycle.
    by_date = {}
    for r in rows:
        by_date.setdefault((r["field_id"], r["date"][:10]), {})[r["sensor"]] = r["tau"]
    assert len(by_date) > 0
    for key, taus in by_date.items():
        assert set(taus) == {"S30", "L30"}, key
        assert taus["S30"] == pytest.approx(taus["L30"], abs=1e-9), key


def test_cycle_extraction_runs_and_is_reported():
    """The causal extractor (not the DOY fallback) produces the tau used by M1."""
    res = _runner(_SeasonalProvider()).run_archive(workers=1)

    cyc = res["methods"]["cycle_extraction"]
    assert cyc["status"] == "ok", cyc
    assert cyc["function"].endswith("extract_field_cycles")
    assert cyc["fields_with_cycle_path"] == 2
    assert cyc["fields_on_doy_fallback"] == 0

    rows = _rows(res)
    assert all(r["tau"] is not None for r in rows)
    # A DOY proxy gives a tau of 0 or near 0 on the March season start; the causal
    # path gives a mid-season tau once growth is under way.
    assert any(r["tau"] > 0.1 for r in rows if r["date"].startswith("2021-05"))
    # Every scored row lands in a numbered cycle.
    assert all(r["cycle_id"] is not None for r in rows)


class _SarOnlyProvider(_FakeProvider):
    """An archive whose only scenes are SAR: nothing carries NDVI to segment."""

    def __init__(self) -> None:
        super().__init__()
        self._scenes = [
            SimpleNamespace(
                date=d, sensor="S1", sensor_group="sar", extra={},
                raster=_raster(10.0, 3 * W, 3 * H), bands={b: object() for b in SAR},
            )
            for d in DATES
        ]


class _FlatOpticalProvider(_FakeProvider):
    """Optical dates but a constant NDVI: no season to segment, so the DOY proxy."""

    def read_band(self, date, band, record=None):
        h, w = self._scenes[DATES.index(date)].raster.height, self._scenes[DATES.index(date)].raster.width
        yy, xx = np.mgrid[0:h, 0:w]
        return 0.5 + 0.01 * np.sin(xx / 3.0) + 0.01 * np.cos(yy / 2.0)


def test_cycle_fallback_is_named_not_silent(monkeypatch):
    """When the extractor yields no cycle path, the DOY proxy fills tau and is named."""
    # The real extractor segments a cycle out of almost anything (even flat NDVI
    # yields one span), so exercise the no-cycle branch by stubbing the extractor
    # to return an empty timeline — the condition the DOY fallback exists for.
    monkeypatch.setattr(
        B.ce, "extract_field_cycles",
        lambda *a, **k: {"cycles": [], "timeline": []},
    )
    res = _runner(_FlatOpticalProvider()).run_archive(workers=1)

    cyc = res["methods"]["cycle_extraction"]
    assert cyc["status"] == "fallback", cyc
    assert cyc["fields_on_doy_fallback"] == 2
    assert cyc["fields_with_cycle_path"] == 0
    assert "not phenology-aware" in res["methods"]["phenology_robust_z"]["note"]
    assert res["methods"]["phenology_robust_z"]["status"] == "fallback"
    # The fallback still fills a tau (a day-of-year proxy) so scoring does not
    # stall, and it names the cycle as unassigned rather than inventing one.
    rows = _rows(res)
    assert all(r["tau"] is not None for r in rows)
    assert all(r["cycle_id"] is None for r in rows)


def test_resume_reuses_only_a_matching_cache(tmp_path, monkeypatch):
    provider = _FakeProvider()
    first = _runner(provider).run_archive(workers=2, cache_dir=tmp_path)
    assert (first["cache"]["lookup"], first["cache"]["status"]) == ("not_requested", "saved")
    assert len(list(tmp_path.glob("extract_*.npz"))) == 1

    second = _runner(provider).run_archive(workers=1, cache_dir=tmp_path, resume=True)
    assert (second["cache"]["lookup"], second["cache"]["status"]) == ("hit", "hit")
    assert second["timings"]["extract_s"] == 0.0
    _assert_close(_rows(first), _rows(second), "pixel_records")
    _assert_close(first["persistent_farms"], second["persistent_farms"], "persistent_farms")

    # A different scene list is a different key: miss, recompute, save; nothing stale is served.
    third = _runner(provider).run_archive(max_dates=9, cache_dir=tmp_path, resume=True)
    assert (third["cache"]["lookup"], third["cache"]["status"]) == ("miss", "saved")
    assert third["n_dates"] == 9

    # A changed source fingerprint changes the key as well.
    args = dict(
        data_root="r", fields_sha=None, field_ids=None, max_dates=None, qa_mode="flags_only",
        scene_dates=["a"], grid=(CRS, W, H, (30.0, 0.0, 0.0, 0.0, -30.0, 0.0)), n_px=1,
        feat_names=("ndvi",),
    )
    before = B.extraction_key(**args)
    monkeypatch.setattr(B, "extraction_source_fingerprint", lambda: "0" * 64)
    assert B.extraction_key(**args) != before
    monkeypatch.undo()

    # A file under the expected name that carries another key is rejected, not loaded.
    foreign = tmp_path / f"extract_{second['cache']['key']}.npz"
    np.savez(
        foreign, X=np.zeros(1), qa_valid=np.zeros(1, bool), scene_dates=np.array(["x"]),
        scene_sensors=np.array(["S30"]), key=np.array("not-the-key"), meta=np.array("{}"),
    )
    fourth = _runner(provider).run_archive(cache_dir=tmp_path, resume=True)
    assert fourth["cache"]["lookup"] == "miss"


def test_progress_reports_every_scene_and_every_stage():
    events = []
    res = _runner(_FakeProvider()).run_archive(workers=2, progress=events.append)

    scenes = [e for e in events if e["stage"] == "extract" and e["event"] == "scene"]
    assert [e["done"] for e in scenes] == list(range(1, res["n_dates"] + 1))
    assert all(e["total"] == res["n_dates"] for e in scenes)
    assert {e["stage"] for e in events if e["event"] == "done"} == {
        "extract", "cycles", "score", "persistence", "records",
    }
    assert set(res["timings"]) == {"setup_s", "extract_s", "cycles_s", "score_s", "persist_s", "records_s"}
    assert all(v >= 0 for v in res["timings"].values())


def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "run_mpc_benchmark",
        Path(__file__).resolve().parents[3] / "scripts" / "run_mpc_benchmark.py",
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_cli_report_helpers(tmp_path):
    script = _load_cli()

    assert 1 <= script._default_workers() <= 6

    split = {"cal_fields": ["1", "0"], "eval_fields": ["2"]}
    assert script._split_hash(split) == script._split_hash({"cal_fields": ["0", "1"], "eval_fields": ["2"]})
    assert script._split_hash(split) != script._split_hash({"cal_fields": ["1", "0"], "eval_fields": ["3"]})
    assert script._split_hash(None) is None
    assert script._split_hash({"status": "insufficient_labels"}) is None

    # Outside a repository the SHA is an explicit null with a reason, never invented.
    git = script._git_state(tmp_path)
    assert git["git_sha"] is None and git["git_note"]


def test_git_state_reports_the_runner_paths_exactly(tmp_path):
    script = _load_cli()
    repo = tmp_path / "repo"
    (repo / "cropstress_agent" / "backend" / "app").mkdir(parents=True)
    (repo / "scripts").mkdir()
    (repo / "other").mkdir()
    tracked = [
        repo / "cropstress_agent" / "backend" / "app" / "x.py",
        repo / "scripts" / "run_mpc_benchmark.py",
        repo / "other" / "unrelated.txt",
    ]
    for p in tracked:
        p.write_text("base\n", encoding="utf-8")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for argv in ("init -q", "add -A", "commit -q -m base"):
        subprocess.run([*git, *argv.split()], check=True)

    clean = script._git_state(repo)
    assert clean["git_sha"] and clean["git_dirty"] is False and clean["git_dirty_paths"] == []

    for p in tracked:  # every file modified but unstaged: porcelain lines start with a space
        p.write_text("changed\n", encoding="utf-8")
    dirty = script._git_state(repo)
    assert dirty["git_dirty"] is True
    assert dirty["git_dirty_paths"] == ["cropstress_agent/backend/app/x.py", "scripts/run_mpc_benchmark.py"]
    assert dirty["git_sha"] == clean["git_sha"]


# --------------------------------------------------------------------------- #
# Bounded memory: SSL stage and columnar records
# --------------------------------------------------------------------------- #


def _ssl_reference(X_seq, train_mask, *, seed=42, epochs=25):
    """``_ssl_masked_ae_scores`` as committed in 5103fac, before the memory rewrite.

    Kept verbatim (one small array per window, one full-batch pass) as the
    reference the vectorized version is checked against.
    """
    n_dates, n_units, n_feat = X_seq.shape
    out = np.full((n_dates, n_units), np.nan, dtype=np.float64)
    if n_dates < 3 or n_units == 0 or n_feat == 0:
        return out, {"train_samples": 0}
    half = n_feat
    windows, targets, coords, is_train = [], [], [], []
    col_med = np.nanmedian(X_seq.reshape(-1, n_feat), axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    col_std = np.nanstd(X_seq.reshape(-1, n_feat), axis=0)
    col_std = np.where(np.isfinite(col_std) & (col_std > 1e-6), col_std, 1.0)
    X_norm = (X_seq - col_med) / col_std
    X_filled = np.where(np.isfinite(X_norm), X_norm, 0.0)
    for t in range(n_dates):
        t_prev = max(0, t - 1)
        t_next = min(n_dates - 1, t + 1)
        for u in range(n_units):
            center_finite = np.isfinite(X_norm[t, u])
            if not center_finite.any():
                continue
            ctx = np.concatenate([X_filled[t_prev, u], X_filled[t_next, u]], axis=0)
            windows.append(ctx)
            targets.append(X_filled[t, u])
            coords.append((t, u))
            is_train.append(bool(train_mask[t, u]))
    if not windows:
        return out, {"train_samples": 0}
    W_in = np.asarray(windows, dtype=np.float64)
    Y_tgt = np.asarray(targets, dtype=np.float64)
    tr_idx = np.asarray(is_train, dtype=bool)
    if tr_idx.sum() < max(8, half + 2):
        tr_idx = np.ones(len(windows), dtype=bool)
    X_tr = W_in[tr_idx]
    Y_tr = Y_tgt[tr_idx]

    import torch
    import torch.nn as nn

    torch.manual_seed(int(seed))
    in_dim = W_in.shape[1]
    hid = max(8, min(32, in_dim))
    model = nn.Sequential(
        nn.Linear(in_dim, hid),
        nn.GELU(),
        nn.Linear(hid, max(4, hid // 2)),
        nn.GELU(),
        nn.Linear(max(4, hid // 2), half),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)
    xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(Y_tr.astype(np.float32))
    model.train()
    for _ in range(int(epochs)):
        opt.zero_grad()
        pred = model(xt)
        loss = ((pred - yt) ** 2).mean()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred_all = model(torch.from_numpy(W_in.astype(np.float32))).numpy()
    err = np.mean((pred_all - Y_tgt) ** 2, axis=1)
    for (t, u), e in zip(coords, err):
        out[t, u] = float(e) if math.isfinite(float(e)) else np.nan
    return out, {"train_samples": int(tr_idx.sum())}


def _ssl_input():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(14, 30, 8)).cumsum(axis=0) * 0.05
    X[1::2, :, :5] = np.nan  # SAR-only dates: optical features missing
    X[3, 7, :] = np.nan  # a pixel-date with nothing observed
    train_mask = rng.random(X.shape[:2]) < 0.8
    return X, train_mask


def test_ssl_full_mode_is_bit_identical_to_the_reference():
    X, train_mask = _ssl_input()
    ref, ref_info = _ssl_reference(X, train_mask)
    new, info = B._ssl_masked_ae_scores(X, train_mask)

    assert info["backend"] == "torch_masked_ae" and info["batch"] == "full"
    assert info["train_samples"] == ref_info["train_samples"]
    assert np.array_equal(ref, new, equal_nan=True)
    assert np.isnan(new[3, 7])  # nothing observed: no window, no score


def test_ssl_chunked_mode_matches_the_reference_and_is_repeatable():
    X, train_mask = _ssl_input()
    ref, ref_info = _ssl_reference(X, train_mask)
    new, info = B._ssl_masked_ae_scores(X, train_mask, chunk_rows=64)
    again, _ = B._ssl_masked_ae_scores(X, train_mask, chunk_rows=64)

    assert info["batch"] == "chunked(64)"
    assert info["train_samples"] == ref_info["train_samples"]
    assert np.array_equal(np.isnan(ref), np.isnan(new))  # same windows, same masks
    assert np.array_equal(new, again, equal_nan=True)  # same seed, same chunking
    rel = np.nanmax(np.abs(new - ref) / np.maximum(np.abs(ref), 1e-12))
    # Measured 2026-12-05 on this input: 8.7e-07 (range 7.9e-07..1.2e-06 over chunk
    # sizes 16/64/256), Spearman 1.000000. float32 gradient accumulation order only.
    assert rel < 1e-4


def test_ssl_ridge_fallback_still_runs_without_torch(monkeypatch):
    X, train_mask = _ssl_input()
    monkeypatch.setitem(sys.modules, "torch", None)
    out, info = B._ssl_masked_ae_scores(X, train_mask, chunk_rows=64)
    monkeypatch.undo()

    assert (info["backend"], info["batch"]) == ("numpy_ridge_ae", "full")
    assert info["train_samples"] > 0
    assert 0 < np.isfinite(out).sum() < out.size and np.isnan(out[3, 7])


def _record_inputs():
    rng = np.random.default_rng(3)
    n_dates, n_px = 4, 6
    ens = rng.random((n_dates, n_px))
    ens[0, 1] = ens[1, 3] = ens[2, 0] = np.nan  # these pixel-dates get no record
    ranks = [rng.random((n_dates, n_px)) for _ in range(4)]
    ranks[2][:, :] = np.nan  # M3 absent everywhere
    ranks[1][1, :] = np.nan
    ranks[3][0, 4] = np.nan
    tau = rng.random((n_dates, n_px))
    tau[2, 2] = np.nan
    cycle_id = np.array([[0, 1, 2, 0, 1, 2]] * n_dates)
    cycle_id[1, 4] = -1
    dates = ["2024-03-01__S30", "2024-03-09__S1", "2024-03-17__L30", "2024-03-25__S30"]
    return {
        "scene_dates": dates,
        "acq_dates": [d[:10] for d in dates],
        "scene_sensors": ["S30", "S1", "L30", "S30"],
        "scene_sensor_groups": ["optical", "sar", "optical", "optical"],
        "field_ids": ["0", "0", "1", "1", "2", "2"],
        "rows": np.array([1, 1, 3, 3, 5, 5]),
        "cols": np.array([1, 2, 4, 5, 1, 2]),
        "lons": 48.0 + np.arange(n_px) * 1e-5,
        "lats": 31.0 + np.arange(n_px) * 1e-5,
        "ens": ens,
        "ranks": ranks,
        "tau": tau,
        "cycle_id": cycle_id,
        "qa_valid": np.array([[True] * n_px, [False] * n_px, [True] * n_px, [True] * n_px]),
        "persistent": np.array([0.5, np.nan, 0.2, 0.3, 0.4, 0.1]),
    }


def _columnar(inp):
    """Built the way ``run_archive`` builds it."""
    t_idx, p_idx = np.nonzero(np.isfinite(inp["ens"]))
    es = inp["ens"][t_idx, p_idx]
    return PixelRecordSet(
        scene_dates=inp["scene_dates"], acq_dates=inp["acq_dates"], scene_sensors=inp["scene_sensors"],
        scene_sensor_groups=inp["scene_sensor_groups"],
        field_ids=inp["field_ids"], rows=inp["rows"], cols=inp["cols"],
        lons=[round(float(v), 6) for v in inp["lons"]], lats=[round(float(v), 6) for v in inp["lats"]],
        t_idx=t_idx, p_idx=p_idx, tau=inp["tau"][t_idx, p_idx], cycle_id=inp["cycle_id"][t_idx, p_idx],
        qa_valid=inp["qa_valid"][t_idx, p_idx], ranks=tuple(r[t_idx, p_idx] for r in inp["ranks"]),
        ensemble=es, persistent=inp["persistent"][p_idx], flagged=es >= 0.85, qa_mode="flags_only",
    )


def _reference_rows(inp):
    """The record loop of ``run_archive`` as committed in 5103fac, verbatim."""
    recs = []
    m1, m2, m3, m4 = inp["ranks"]
    for t in range(inp["ens"].shape[0]):
        for p in range(inp["ens"].shape[1]):
            es = B._safe_float(inp["ens"][t, p])
            if es is None:
                continue
            recs.append({
                "date": inp["scene_dates"][t],
                "acquisition_date": inp["acq_dates"][t],
                "sensor": inp["scene_sensors"][t],
                "sensor_group": inp["scene_sensor_groups"][t],
                "field_id": inp["field_ids"][p],
                "row": int(inp["rows"][p]),
                "col": int(inp["cols"][p]),
                "lon": round(float(inp["lons"][p]), 6),
                "lat": round(float(inp["lats"][p]), 6),
                "tau": B._safe_float(inp["tau"][t, p]),
                "cycle_id": int(inp["cycle_id"][t, p]) if inp["cycle_id"][t, p] >= 0 else None,
                "qa_valid": bool(inp["qa_valid"][t, p]),
                "qa_mode": "flags_only",
                "scores": {
                    "phenology_robust_z": B._safe_float(m1[t, p]),
                    "isolation_forest": B._safe_float(m2[t, p]),
                    "ssl_temporal_ae": B._safe_float(m3[t, p]),
                    "olmoearth_phase_if": B._safe_float(m4[t, p]),
                },
                "ensemble_score": round(es, 4),
                "persistent_pixel_score": B._safe_float(inp["persistent"][p]),
                "flagged": bool(es >= 0.85),
            })
    return recs


def test_columnar_records_read_as_the_former_list_of_dicts():
    inp = _record_inputs()
    recs, ref = _columnar(inp), _reference_rows(inp)

    assert len(recs) == len(ref) == 4 * 6 - 3
    assert list(recs) == ref
    assert [list(r) for r in recs] == [list(r) for r in ref]  # key order as exported
    assert recs[2] == ref[2] and recs[-1] == ref[-1] and recs[1:3] == ref[1:3]
    first = recs[0]
    assert isinstance(first["lon"], float) and isinstance(first["ensemble_score"], float)
    assert first["scores"]["ssl_temporal_ae"] is None and first["cycle_id"] == 0
    with pytest.raises(IndexError):
        recs[len(recs)]

    only_field_1 = recs.positions(field_id="1")
    assert [recs[int(i)]["field_id"] for i in only_field_1] == ["1"] * 7  # 2 pixels x 4 dates - 1 NaN
    in_range = recs.positions(field_id="0", acq_from="2024-03-09", acq_to="2024-03-17")
    assert {recs[int(i)]["acquisition_date"] for i in in_range} == {"2024-03-09", "2024-03-17"}


def test_indexed_annotation_matching_equals_the_list_path():
    inp = _record_inputs()
    recs, rows = _columnar(inp), _reference_rows(inp)
    annotations = [
        {"id": "by_row_col", "entity_type": "pixel", "field_id": "1", "date_start": "2024-03-17",
         "pixel_row": 3, "pixel_col": 5, "blind_review": True, "observed_status": "gradual_decline"},
        {"id": "by_lon_lat", "entity_type": "pixel", "field_id": "2", "date_start": "2024-03-01",
         "date_end": "2024-03-17", "lon": 48.00004, "lat": 31.00004,
         "blind_review": True, "observed_status": "normal_trajectory"},
        {"id": "not_a_pixel", "entity_type": "patch", "field_id": "0", "date_start": "2024-03-01",
         "pixel_row": 1, "pixel_col": 1, "observed_status": "gradual_decline"},
        {"id": "unknown_field", "entity_type": "pixel", "field_id": "9", "date_start": "2024-03-01",
         "pixel_row": 1, "pixel_col": 1, "observed_status": "normal_trajectory"},
        {"id": "no_locator", "entity_type": "pixel", "field_id": "0", "date_start": "2024-03-01",
         "observed_status": "gradual_decline"},
        {"id": "excluded", "entity_type": "pixel", "field_id": "0", "date_start": "2024-03-01",
         "pixel_row": 1, "pixel_col": 2, "observed_status": "not_assessable"},
    ]

    via_columns = _match_annotations_to_pixels(annotations, recs)
    assert via_columns == _match_annotations_to_pixels(annotations, rows)
    assert [m["annotation_id"] for m in via_columns] == ["by_row_col", "by_lon_lat"]
    assert via_columns[0]["y"] == 1 and via_columns[0]["date"] == "2024-03-17__L30"
    assert via_columns[0]["scores"]["ssl_temporal_ae"] is None


def test_matching_ties_resolve_to_the_first_row_in_both_paths():
    one = PixelRecordSet(
        scene_dates=["2024-05-01__S30"], acq_dates=["2024-05-01"], scene_sensors=["S30"], scene_sensor_groups=["optical"],
        field_ids=["7", "7"], rows=np.array([1, 1]), cols=np.array([1, 3]), lons=[1.0, 1.5], lats=[1.0, 1.0],
        t_idx=np.array([0, 0]), p_idx=np.array([0, 1]), tau=np.array([0.1, 0.1]), cycle_id=np.array([0, 0]),
        qa_valid=np.array([True, True]), ranks=(np.array([0.2, 0.4]),) * 4,
        ensemble=np.array([0.3, 0.6]), persistent=np.array([0.1, 0.1]),
        flagged=np.array([False, False]), qa_mode="flags_only",
    )
    annotations = [
        {"id": "tie_row_col", "entity_type": "pixel", "field_id": "7", "date_start": "2024-05-01",
         "pixel_row": 2, "pixel_col": 2, "observed_status": "normal_trajectory"},
        {"id": "tie_lon_lat", "entity_type": "pixel", "field_id": "7", "date_start": "2024-05-01",
         "lon": 1.25, "lat": 1.0, "observed_status": "normal_trajectory"},
    ]

    via_columns = _match_annotations_to_pixels(annotations, one)
    assert via_columns == _match_annotations_to_pixels(annotations, list(one))
    assert [m["scores"]["phenology_robust_z"] for m in via_columns] == [0.2, 0.2]  # first row wins


@pytest.mark.parametrize("blind", [True, False])
def test_sampling_queue_candidates_equal_for_columnar_and_list(blind):
    inp = _record_inputs()
    recs, rows = _columnar(inp), _reference_rows(inp)

    via_columns = stratified_sampling_candidates(recs, 12, blind=blind)
    via_list = stratified_sampling_candidates(rows, 12, blind=blind)

    assert via_columns == via_list
    assert 0 < len(via_columns) <= 12
    assert ("scores" in via_columns[0]) is not blind  # hidden unless unblinded
    assert len({c["stratum"] for c in via_columns}) >= 2


def test_json_lines_are_byte_identical_to_dumping_each_row():
    inp = _record_inputs()
    recs, ref = _columnar(inp), _reference_rows(inp)
    expected = "".join(json.dumps(r, allow_nan=False) + "\n" for r in ref)

    assert "".join(recs.json_lines(5)) == expected  # several small chunks
    assert "".join(recs.json_lines()) == expected  # one chunk

    nan = float("nan")
    tricky = PixelRecordSet(  # floats json formats specially, escapes, and missing values
        scene_dates=['d"q\\é__S30'], acq_dates=["2024-05-01"], scene_sensors=["S30"], scene_sensor_groups=["optical"],
        field_ids=["7"], rows=np.array([3]), cols=np.array([4]), lons=[1e-05], lats=[-0.0],
        t_idx=np.array([0]), p_idx=np.array([0]), tau=np.array([0.1 + 0.2]), cycle_id=np.array([-1]),
        qa_valid=np.array([False]),
        ranks=(np.array([1e16]), np.array([nan]), np.array([0.30000000000000004]), np.array([1.0])),
        ensemble=np.array([round(0.123456789, 4)]), persistent=np.array([nan]),
        flagged=np.array([True]), qa_mode="flags_only",
    )
    assert "".join(tricky.json_lines()) == json.dumps(tricky[0], allow_nan=False) + "\n"
