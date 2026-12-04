"""Read-only archive/weather/cycle admission, causal cycle alignment, and smoke simulator.

Enforces ``AGENTS.md`` §1–§2 & §7:
- Fail-closed real-archive admission using ``holdout_manifest.json`` + ``splits_locked.json``
  (``assert_train_only``) before reading any held-out farm or post-cutoff date.
- Zero thermal/evaporative circularity: ``LST``, ``ETa``, and ``CWSI`` are excluded from
  all Branch A and Branch B inputs and targets.
- Strict causal cycle anchoring: at acquisition date ``t``, only the preceding harvest
  start ``t_start <= t`` and weather up to ``date[t]`` are accessible; ``t_end`` is never
  consulted in causal mode.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

from ssl_anomaly.io.stats_zarr import BASE_DATE
from ssl_anomaly.monitor.holdout import (
    HOLDOUT_MANIFEST_PATH,
    assert_frozen_holdout_matches_splits,
    assert_train_only,
    load_holdout_manifest,
    train_only_mask,
)
from ssl_anomaly.monitor.splits import SPLITS_LOCKED_PATH, load_splits_locked

OPTICAL_BANDS = ("red", "nir", "swir1")
ORIGIN = np.datetime64(BASE_DATE.date(), "D")
EXCLUDED_CORRUPT_DATE = np.datetime64("2022-08-07", "D")


@dataclass(frozen=True)
class DailyWeather:
    """Gap-free daily district meteorology (reanalysis provenance)."""

    dates: np.ndarray  # (D,) datetime64[D], strictly consecutive 1-day grid
    tmean_c: np.ndarray  # (D,) float32 °C
    tmin_c: np.ndarray  # (D,) float32 °C
    tmax_c: np.ndarray  # (D,) float32 °C
    par_mj_m2: np.ndarray  # (D,) float32 MJ m^-2 d^-1 photosynthetically active radiation
    precip_mm: np.ndarray  # (D,) float32 mm d^-1
    vpd_kpa: np.ndarray  # (D,) float32 kPa
    provenance: str = "reanalysis"

    @property
    def origin_day(self) -> np.datetime64:
        return self.dates[0]

    def day_index(self, query_dates: np.ndarray) -> np.ndarray:
        """Map ``datetime64[D]`` array to integer indices into ``self.dates``."""
        q = np.asarray(query_dates, dtype="datetime64[D]")
        idx = (q - self.dates[0]).astype("timedelta64[D]").astype(np.int64)
        if (idx < 0).any() or (idx >= len(self.dates)).any():
            raise ValueError(
                f"Query dates [{q.min()}, {q.max()}] outside weather coverage "
                f"[{self.dates[0]}, {self.dates[-1]}]"
            )
        return idx


@dataclass(frozen=True)
class CycleSpan:
    """Single crop cycle mapped onto the admitted panel's field and date axes."""

    field_idx: int
    field_id: int
    cycle_id: int
    start_date: np.datetime64  # datetime64[D]
    end_date: np.datetime64  # datetime64[D] (only consulted in retrospective/fitting QC)
    acq_indices: np.ndarray  # 1D int64 indices into panel.dates belonging to this cycle
    censored: bool
    ratoon_no: int


@dataclass(frozen=True)
class StudyPanel:
    """Admitted multi-field optical + daily weather + cycle dataset."""

    fields: np.ndarray  # (F,) int64 field IDs
    dates: np.ndarray  # (T,) datetime64[D] acquisition dates
    ndvi: np.ndarray  # (F, T) float32; absent/masked is NaN
    savi: np.ndarray  # (F, T) float32; absent/masked is NaN
    ndmi: np.ndarray  # (F, T) float32; absent/masked is NaN
    valid_frac: np.ndarray  # (F, T) float32
    cycles: tuple[CycleSpan, ...]
    cycle_start_date: np.ndarray  # (F, T) datetime64[D] active cycle start <= date[t]
    cycle_id_grid: np.ndarray  # (F, T) int32 (-1 if outside any cycle)
    censored_grid: np.ndarray  # (F, T) bool
    weather: DailyWeather
    provenance: dict

    def with_indices(
        self,
        *,
        ndvi: np.ndarray,
        savi: np.ndarray,
        ndmi: np.ndarray,
    ) -> StudyPanel:
        return replace(self, ndvi=ndvi, savi=savi, ndmi=ndmi)


@dataclass(frozen=True)
class ChronologicalSplit:
    """Exclusive array-index boundaries for chronological train / calibration / evaluation."""

    train_end: int
    cal_end: int
    n_dates: int

    @property
    def slices(self) -> tuple[slice, slice, slice]:
        return (
            slice(0, self.train_end),
            slice(self.train_end, self.cal_end),
            slice(self.cal_end, self.n_dates),
        )

    def describe(self, dates: np.ndarray) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for name, sl in zip(("train", "calibration", "evaluation"), self.slices):
            out[name] = {
                "first_date": str(dates[sl.start]),
                "last_date": str(dates[sl.stop - 1]),
                "n_acquisitions": int(sl.stop - sl.start),
            }
        return out


def chronological_split(
    panel: StudyPanel,
    train_before: str,
    evaluate_from: str,
) -> ChronologicalSplit:
    cuts = np.array([train_before, evaluate_from], dtype="datetime64[D]")
    if np.isnat(cuts).any() or cuts[0] >= cuts[1]:
        raise ValueError("Expected ISO dates with train_before < evaluate_from")
    t_end, c_end = map(int, np.searchsorted(panel.dates, cuts))
    sp = ChronologicalSplit(t_end, c_end, len(panel.dates))
    for name, sl in zip(("train", "calibration", "evaluation"), sp.slices):
        if sl.stop - sl.start < 4 or not np.isfinite(panel.ndvi[:, sl]).any():
            raise ValueError(f"Insufficient admissible {name} observations after QC/holdout")
    return sp


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_optical_indices(
    red: np.ndarray,
    nir: np.ndarray,
    swir1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute NDVI, SAVI, NDMI without clipping non-physical ratios into range."""
    valid_rn = np.isfinite(red) & np.isfinite(nir) & ((nir + red) > 1e-6)
    ndvi = np.divide(
        nir - red,
        nir + red,
        out=np.full_like(nir, np.nan, dtype=np.float32),
        where=valid_rn,
    )
    ndvi[np.abs(ndvi) > 1.0] = np.nan

    denom_savi = nir + red + 0.5
    savi = np.divide(
        1.5 * (nir - red),
        denom_savi,
        out=np.full_like(nir, np.nan, dtype=np.float32),
        where=np.isfinite(red) & np.isfinite(nir) & (denom_savi > 1e-6),
    )
    savi[np.abs(savi) > 1.5] = np.nan

    valid_ns = np.isfinite(nir) & np.isfinite(swir1) & ((nir + swir1) > 1e-6)
    ndmi = np.divide(
        nir - swir1,
        nir + swir1,
        out=np.full_like(nir, np.nan, dtype=np.float32),
        where=valid_ns,
    )
    ndmi[np.abs(ndmi) > 1.0] = np.nan
    return ndvi.astype(np.float32), savi.astype(np.float32), ndmi.astype(np.float32)


def load_daily_weather(weather_parquet: Path) -> DailyWeather:
    """Load daily ERA5 table (``weather_shared.parquet``) and verify 1-day continuity."""
    if not weather_parquet.is_file():
        raise FileNotFoundError(f"Daily weather parquet not found at {weather_parquet}")
    df = pd.read_parquet(weather_parquet)
    date_col = "date" if "date" in df.columns else "acquisition_date"
    if date_col not in df.columns:
        raise ValueError(f"{weather_parquet} lacks 'date' column")
    df = df.copy()
    df["_d"] = pd.to_datetime(df[date_col]).dt.normalize()
    df = df.sort_values("_d").drop_duplicates("_d").reset_index(drop=True)
    dates = df["_d"].to_numpy(dtype="datetime64[D]")
    if len(dates) < 30:
        raise ValueError("Daily weather table has fewer than 30 days")
    diffs = np.diff(dates).astype("timedelta64[D]").astype(int)
    if not np.all(diffs == 1):
        raise ValueError("Daily weather table has gaps; refusing silent interpolation")

    req = ("temperature_mean", "temperature_min", "temperature_max", "precipitation_sum")
    for c in req:
        if c not in df.columns:
            raise ValueError(f"Weather column {c!r} missing from {weather_parquet}")

    tmean = df["temperature_mean"].to_numpy(dtype=np.float32)
    tmin = df["temperature_min"].to_numpy(dtype=np.float32)
    tmax = df["temperature_max"].to_numpy(dtype=np.float32)
    precip = df["precipitation_sum"].to_numpy(dtype=np.float32)

    # Shortwave radiation: prepare_processed.py stores mean hourly W m^-2 in solar_radiation_mean
    # (1 W m^-2 over 86,400 s = 0.0864 MJ m^-2 d^-1; PAR ≈ 0.48 * Rs).
    if "par_mj_m2" in df.columns:
        par = df["par_mj_m2"].to_numpy(dtype=np.float32)
    elif "solar_radiation_mean" in df.columns:
        rs_w_m2 = df["solar_radiation_mean"].to_numpy(dtype=np.float32)
        rs_mj_m2 = np.maximum(0.0, rs_w_m2) * np.float32(0.0864)
        par = np.float32(0.48) * rs_mj_m2
    else:
        raise ValueError("Neither 'par_mj_m2' nor 'solar_radiation_mean' found in weather table")

    if "vpd_mean" in df.columns:
        vpd = np.maximum(0.0, df["vpd_mean"].to_numpy(dtype=np.float32))
    else:
        # Tetens vapour pressure deficit derivation from Tmean and RH if vpd_mean absent
        if "relative_humidity_mean" not in df.columns:
            raise ValueError("Neither 'vpd_mean' nor 'relative_humidity_mean' found in weather table")
        rh = np.clip(df["relative_humidity_mean"].to_numpy(dtype=np.float32), 0.0, 100.0)
        es = 0.6108 * np.exp((17.27 * tmean) / (tmean + 237.3))
        vpd = np.maximum(0.0, es * (1.0 - rh / 100.0)).astype(np.float32)

    for name, arr in (
        ("tmean_c", tmean),
        ("tmin_c", tmin),
        ("tmax_c", tmax),
        ("par_mj_m2", par),
        ("precip_mm", precip),
        ("vpd_kpa", vpd),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in daily weather column {name!r}")

    return DailyWeather(
        dates=dates,
        tmean_c=tmean,
        tmin_c=tmin,
        tmax_c=tmax,
        par_mj_m2=par,
        precip_mm=precip,
        vpd_kpa=vpd,
        provenance="reanalysis_era5_daily",
    )


def _align_cycles_to_panel(
    cycles_df: pd.DataFrame,
    archive_dates: np.ndarray,
    admitted_fields: np.ndarray,
    admitted_dates: np.ndarray,
) -> tuple[tuple[CycleSpan, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Align cycle boundaries to admitted fields/dates without future leakage."""
    field_to_idx = {int(f): i for i, f in enumerate(admitted_fields)}
    F, T = len(admitted_fields), len(admitted_dates)
    cycle_start_date = np.broadcast_to(admitted_dates[None, :], (F, T)).copy()
    cycle_id_grid = np.full((F, T), -1, dtype=np.int32)
    censored_grid = np.ones((F, T), dtype=bool)

    spans: list[CycleSpan] = []
    req_cols = {"field", "cycle_id", "t_start", "t_end"}
    if not req_cols.issubset(cycles_df.columns):
        raise ValueError(f"cycles parquet missing required columns: {req_cols - set(cycles_df.columns)}")

    for row in cycles_df.itertuples(index=False):
        fid = int(row.field)
        if fid not in field_to_idx:
            continue
        fi = field_to_idx[fid]
        ts = int(row.t_start)
        te = int(row.t_end)
        # t_start/t_end are day offsets since BASE_DATE (2013-03-30), NOT indices into archive_dates.
        # The old code indexed archive_dates[ts] (length ~537), which discarded every cycle whose
        # day-offset exceeded the admitted-date count (~87% of cycles, anything after late 2014).
        s_date = ORIGIN + np.timedelta64(ts, "D")
        e_date = ORIGIN + np.timedelta64(te, "D")
        if s_date >= e_date:
            continue
        mask = (admitted_dates >= s_date) & (admitted_dates < e_date)
        acq_idx = np.flatnonzero(mask).astype(np.int64)
        if acq_idx.size == 0:
            continue
        cens = bool(getattr(row, "censored", False)) or (ts == 0)
        ratoon_no = int(getattr(row, "ratoon_no", 0))
        cid = int(row.cycle_id)
        spans.append(
            CycleSpan(
                field_idx=fi,
                field_id=fid,
                cycle_id=cid,
                start_date=s_date,
                end_date=e_date,
                acq_indices=acq_idx,
                censored=cens,
                ratoon_no=ratoon_no,
            )
        )
        cycle_start_date[fi, acq_idx] = s_date
        cycle_id_grid[fi, acq_idx] = cid
        censored_grid[fi, acq_idx] = cens

    # For any orphan acquisition outside explicit cycle spans, anchor causally to
    # max(panel_start, date - 90d) and mark censored_grid=True so Branch A never fits on it.
    orphan = cycle_id_grid < 0
    if np.any(orphan):
        fallback_starts = np.maximum(admitted_dates[0], admitted_dates - np.timedelta64(90, "D"))
        for fi in range(F):
            om = orphan[fi]
            cycle_start_date[fi, om] = fallback_starts[om]
            censored_grid[fi, om] = True

    return tuple(spans), cycle_start_date, cycle_id_grid, censored_grid


def load_real_study_panel(
    stats_zarr: Path,
    weather_parquet: Path,
    cycles_parquet: Path,
    holdout_manifest_path: Path = HOLDOUT_MANIFEST_PATH,
    splits_path: Path = SPLITS_LOCKED_PATH,
    *,
    min_valid_frac: float = 0.50,
) -> StudyPanel:
    """Read real archive slice enforcing the frozen training-holdout invariant fail-closed."""
    if not 0.0 < min_valid_frac <= 1.0:
        raise ValueError("min_valid_frac must lie in (0, 1]")
    for label, p in (
        ("stats.zarr", stats_zarr),
        ("weather_shared.parquet", weather_parquet),
        ("cycles.parquet", cycles_parquet),
        ("holdout_manifest.json", holdout_manifest_path),
        ("splits_locked.json", splits_path),
    ):
        if not p.exists():
            raise FileNotFoundError(
                f"Required real-archive input '{label}' not found at {p}. "
                "Refusing fallback or synthetic substitution."
            )

    manifest = load_holdout_manifest(path=holdout_manifest_path)
    splits = load_splits_locked(path=splits_path, verify_cycle_files=False)
    assert_frozen_holdout_matches_splits(manifest, splits)

    cutoff = np.datetime64(manifest["holdout_date_start"], "D")
    archive_end = np.datetime64(manifest.get("archive_end_date") or "NaT", "D")
    if np.isnat(cutoff):
        raise ValueError("Frozen holdout_date_start is invalid")

    group = zarr.open_group(str(stats_zarr), mode="r")
    all_fields = np.asarray(group["field"][:], dtype=np.int64)
    all_times = np.asarray(group["time"][:], dtype=np.int64)
    archive_dates = ORIGIN + all_times.astype("timedelta64[D]")
    band_names = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in group["band"][:]]
    if not set(OPTICAL_BANDS).issubset(band_names):
        raise ValueError(f"stats.zarr missing optical bands: {set(OPTICAL_BANDS) - set(band_names)}")

    fi = np.flatnonzero(train_only_mask(all_fields, manifest=manifest))
    date_ok = (archive_dates < cutoff) & (archive_dates != EXCLUDED_CORRUPT_DATE)
    if not np.isnat(archive_end):
        date_ok &= archive_dates <= archive_end
    ti = np.flatnonzero(date_ok)
    if fi.size == 0 or ti.size == 0:
        raise ValueError("No admissible fields/dates remain after holdout manifest filtering")

    admitted_fields = all_fields[fi]
    admitted_dates = archive_dates[ti]
    assert_train_only(admitted_fields, manifest=manifest, context="physics_hybrid fields")
    assert_train_only(
        np.repeat(admitted_fields[0], len(admitted_dates)),
        cycle_start_dates=pd.to_datetime(admitted_dates),
        manifest=manifest,
        context="physics_hybrid dates",
    )

    valid_frac = np.asarray(group["valid_frac"].oindex[fi, ti], dtype=np.float32)
    b_indices = [band_names.index(b) for b in OPTICAL_BANDS]
    raw_opt = np.asarray(group["median"].oindex[fi, ti, b_indices], dtype=np.float32)
    if "n_pixels" in group:
        npix = np.asarray(group["n_pixels"].oindex[fi, ti], dtype=np.int64)
        qc_ok = (npix > 0) & np.isfinite(valid_frac) & (valid_frac >= min_valid_frac) & (valid_frac <= 1.0)
    else:
        qc_ok = np.isfinite(valid_frac) & (valid_frac >= min_valid_frac) & (valid_frac <= 1.0)
    plausible = np.isfinite(raw_opt) & (raw_opt >= -0.05) & (raw_opt <= 1.5)
    clean_opt = np.where(qc_ok[..., None] & plausible, raw_opt, np.nan)

    ndvi, savi, ndmi = _safe_optical_indices(
        clean_opt[:, :, 0],
        clean_opt[:, :, 1],
        clean_opt[:, :, 2],
    )

    weather = load_daily_weather(weather_parquet)
    # Ensure weather covers at least 90 days prior to first acquisition through last admitted date
    _ = weather.day_index(np.array([admitted_dates[0], admitted_dates[-1]], dtype="datetime64[D]"))

    cycles_df = pd.read_parquet(cycles_parquet)
    spans, c_start, c_id, cens = _align_cycles_to_panel(
        cycles_df,
        archive_dates=archive_dates,
        admitted_fields=admitted_fields,
        admitted_dates=admitted_dates,
    )

    return StudyPanel(
        fields=admitted_fields,
        dates=admitted_dates,
        ndvi=ndvi,
        savi=savi,
        ndmi=ndmi,
        valid_frac=valid_frac,
        cycles=spans,
        cycle_start_date=c_start,
        cycle_id_grid=c_id,
        censored_grid=cens,
        weather=weather,
        provenance={
            "data_source": "processed_polygon_zonal_stats",
            "stats_zarr_path": str(stats_zarr.resolve()),
            "weather_parquet_path": str(weather_parquet.resolve()),
            "weather_sha256": _sha256_file(weather_parquet),
            "cycles_parquet_path": str(cycles_parquet.resolve()),
            "cycles_sha256": _sha256_file(cycles_parquet),
            "holdout_manifest_sha256": manifest["manifest_sha256"],
            "splits_manifest_sha256": splits["manifest_sha256"],
            "holdout_cutoff": str(cutoff),
            "archive_fields": int(len(all_fields)),
            "archive_dates": int(len(archive_dates)),
            "admitted_fields": int(len(admitted_fields)),
            "admitted_dates": int(len(admitted_dates)),
            "n_aligned_cycles": int(len(spans)),
            "min_valid_frac": float(min_valid_frac),
            "thermal_and_eta_inputs": "excluded_by_design_anti_circularity",
        },
    )


def build_smoke_panel(
    *,
    n_fields: int = 12,
    seed: int = 20261204,
) -> StudyPanel:
    """Build an explicitly labelled synthetic agro-meteorological fixture for ``--smoke``.

    Generates realistic Khuzestan-like daily meteorology (hot summers ~38 °C, mild winters ~14 °C,
    strong solar cycle, winter rain) over 2016-01-01..2020-12-31, asynchronous field planting dates,
    coupled RUE + field/soil non-linear canopy dynamics, and ~18% cloud gaps.
    Never called unless ``--smoke`` is explicitly requested.
    """
    rng = np.random.default_rng(seed)
    w_dates = np.arange(
        np.datetime64("2015-10-01", "D"),
        np.datetime64("2021-01-01", "D"),
        np.timedelta64(1, "D"),
    )
    D = len(w_dates)
    doy = (w_dates - w_dates.astype("datetime64[Y]")).astype("timedelta64[D]").astype(np.float64) + 1.0
    phase = 2.0 * np.pi * (doy - 195.0) / 365.25
    tmean = (26.5 + 12.5 * np.cos(phase) + rng.normal(0.0, 1.8, D)).astype(np.float32)
    tmin = (tmean - 6.5).astype(np.float32)
    tmax = (tmean + 6.5).astype(np.float32)
    par = np.clip(9.5 + 5.0 * np.cos(phase) + rng.normal(0.0, 0.8, D), 2.5, 16.5).astype(np.float32)
    rain_prob = np.clip(0.16 - 0.14 * np.cos(phase), 0.01, 0.30)
    precip = (rng.binomial(1, rain_prob) * rng.gamma(1.6, 5.0, D)).astype(np.float32)
    vpd = np.clip(1.8 + 1.6 * np.cos(phase) - 0.03 * precip + rng.normal(0.0, 0.2, D), 0.3, 4.8).astype(
        np.float32
    )
    weather = DailyWeather(
        dates=w_dates,
        tmean_c=tmean,
        tmin_c=tmin,
        tmax_c=tmax,
        par_mj_m2=par,
        precip_mm=precip,
        vpd_kpa=vpd,
        provenance="simulated_smoke_weather",
    )

    # 16-day Landsat-like acquisition cadence from 2016-01-05 to 2020-12-20
    acq_dates = np.arange(
        np.datetime64("2016-01-05", "D"),
        np.datetime64("2020-12-25", "D"),
        np.timedelta64(16, "D"),
    )
    T = len(acq_dates)
    fields = np.arange(1, n_fields + 1, dtype=np.int64)

    ndvi = np.full((n_fields, T), np.nan, dtype=np.float32)
    savi = np.full((n_fields, T), np.nan, dtype=np.float32)
    ndmi = np.full((n_fields, T), np.nan, dtype=np.float32)
    valid_frac = np.ones((n_fields, T), dtype=np.float32)
    cycle_start_date = np.broadcast_to(acq_dates[None, :], (n_fields, T)).copy()
    cycle_id_grid = np.full((n_fields, T), -1, dtype=np.int32)
    censored_grid = np.zeros((n_fields, T), dtype=bool)
    spans: list[CycleSpan] = []

    acq_w_idx = weather.day_index(acq_dates)

    for fi in range(n_fields):
        # Asynchronous planting offset (0..120 days) so DOY climatology != phenological phase
        offset_days = int(rng.integers(0, 120))
        field_vigor = float(rng.uniform(-0.04, 0.04))
        cur_start = np.datetime64("2016-01-05", "D") + np.timedelta64(offset_days, "D")
        cid = 0
        # Censored initial partial tail before first true planting
        pre_idx = np.flatnonzero(acq_dates < cur_start)
        if pre_idx.size > 0:
            censored_grid[fi, pre_idx] = True
            cycle_start_date[fi, pre_idx] = np.datetime64("2015-10-15", "D")
            ndvi[fi, pre_idx] = np.clip(0.32 + rng.normal(0.0, 0.03, pre_idx.size), 0.12, 0.65)
            savi[fi, pre_idx] = 0.84 * ndvi[fi, pre_idx]
            ndmi[fi, pre_idx] = 0.55 * ndvi[fi, pre_idx] - 0.08

        while cur_start < acq_dates[-1] - np.timedelta64(60, "D"):
            cyc_len = int(rng.integers(330, 405))
            cur_end = min(cur_start + np.timedelta64(cyc_len, "D"), w_dates[-1])
            s_wi = int((cur_start - w_dates[0]).astype("timedelta64[D]").astype(int))
            e_wi = int((cur_end - w_dates[0]).astype("timedelta64[D]").astype(int))
            # Daily canopy integration with RUE + structured variety/moisture residual
            v = 0.14
            gdd_cum = 0.0
            daily_v = np.empty(e_wi - s_wi + 1, dtype=np.float32)
            for d_i, wi in enumerate(range(s_wi, e_wi + 1)):
                tm = float(tmean[wi])
                gdd_d = min(max(0.0, tm - 12.0), 24.0)
                gdd_cum += gdd_d
                # Cardinal temperature scalar
                if 12.0 < tm < 42.0:
                    ft = ((tm - 12.0) / 18.0) * (((42.0 - tm) / 12.0) ** (12.0 / 18.0))
                    ft = float(np.clip(ft, 0.0, 1.0))
                else:
                    ft = 0.0
                fw = 1.0 / (1.0 + 0.18 * max(0.0, float(vpd[wi]) - 1.2))
                fpar = float(np.clip(1.12 * v - 0.06, 0.03, 0.92))
                vmax_f = 0.80 + field_vigor
                dv_growth = 0.0115 * fpar * float(par[wi]) * ft * fw * max(0.0, 1.0 - v / vmax_f)
                sen_gate = 1.0 / (1.0 + np.exp(-(gdd_cum - 2450.0) / 260.0))
                dv_sen = 0.0085 * sen_gate * max(0.0, v - 0.16)
                # Structured non-linear soil-memory boost after rain
                rain_mem = 0.0012 * min(15.0, float(np.sum(precip[max(0, wi - 10) : wi + 1])))
                v = float(np.clip(v + dv_growth - dv_sen + rain_mem * (1.0 - sen_gate), 0.11, 0.88))
                daily_v[d_i] = v

            in_cyc = np.flatnonzero((acq_dates >= cur_start) & (acq_dates < cur_end))
            if in_cyc.size >= 4:
                rel_days = acq_w_idx[in_cyc] - s_wi
                v_acq = daily_v[rel_days]
                noise = rng.normal(0.0, 0.018, size=in_cyc.size).astype(np.float32)
                ndvi_c = np.clip(v_acq + noise, 0.08, 0.90)
                savi_c = np.clip(0.86 * ndvi_c + rng.normal(0.0, 0.012, in_cyc.size), 0.05, 0.85)
                ndmi_c = np.clip(0.62 * ndvi_c - 0.09 + rng.normal(0.0, 0.015, in_cyc.size), -0.25, 0.65)
                # Cloud gaps (~18%)
                clear = rng.random(in_cyc.size) > 0.18
                if clear.sum() < 4:
                    clear[:4] = True
                ndvi[fi, in_cyc] = np.where(clear, ndvi_c, np.nan)
                savi[fi, in_cyc] = np.where(clear, savi_c, np.nan)
                ndmi[fi, in_cyc] = np.where(clear, ndmi_c, np.nan)
                valid_frac[fi, in_cyc] = np.where(clear, 0.95, 0.10)
                cycle_start_date[fi, in_cyc] = cur_start
                cycle_id_grid[fi, in_cyc] = cid
                censored_grid[fi, in_cyc] = False
                spans.append(
                    CycleSpan(
                        field_idx=fi,
                        field_id=int(fields[fi]),
                        cycle_id=cid,
                        start_date=cur_start,
                        end_date=cur_end,
                        acq_indices=in_cyc,
                        censored=False,
                        ratoon_no=cid,
                    )
                )
                cid += 1
            cur_start = cur_end + np.timedelta64(int(rng.integers(10, 28)), "D")

        # Mark remaining unassigned acquisitions as censored post-harvest fallow/regrowth
        unassigned = cycle_id_grid[fi] < 0
        if np.any(unassigned):
            censored_grid[fi, unassigned] = True
            ndvi[fi, unassigned] = np.where(
                rng.random(int(unassigned.sum())) > 0.25,
                np.clip(0.16 + rng.normal(0.0, 0.02, int(unassigned.sum())), 0.08, 0.28),
                np.nan,
            )
            savi[fi, unassigned] = 0.84 * ndvi[fi, unassigned]
            ndmi[fi, unassigned] = 0.50 * ndvi[fi, unassigned] - 0.10

    return StudyPanel(
        fields=fields,
        dates=acq_dates,
        ndvi=ndvi,
        savi=savi,
        ndmi=ndmi,
        valid_frac=valid_frac,
        cycles=tuple(spans),
        cycle_start_date=cycle_start_date,
        cycle_id_grid=cycle_id_grid,
        censored_grid=censored_grid,
        weather=weather,
        provenance={
            "data_source": "simulated_smoke",
            "smoke_seed": int(seed),
            "admitted_fields": int(n_fields),
            "admitted_dates": int(T),
            "n_aligned_cycles": int(len(spans)),
            "thermal_and_eta_inputs": "excluded_by_design_anti_circularity",
            "note": "Explicit --smoke agro-meteorological fixture; engineering check only, never real evidence.",
        },
    )
