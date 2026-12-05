"""Anomaly detection engine: features -> methods -> regions -> tracklets.

CPU-only, deterministic (fixed seed), windowed/lazy raster access through the
provider. Detection is deliberately kept separate from causal attribution:
results describe *patterns* (spectral / temporal / spatial / persistent /
uncertain), never crop-stress causes.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass
from datetime import date as _date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..logging_conf import get_logger
from ..providers.base import GeoDataProvider, ProviderError
from ..providers.models import filter_scene_dates, parse_acquisition_date
from ..providers.parallel import call_read_bands, parallel_map_ordered
from ..science import cycle_extraction as ce
from ..science.spatial import crs_is_lonlat, xy_to_lonlat
from . import methods as M
from .models import (
    AnomalyRegion,
    DetectionResult,
    NDVI_TREND_DEVIATION,
    PatchFeatures,
    TREND_SELECTION_DISCLOSURE,
)

log = get_logger("detection")

MODE_THRESHOLDS = {
    "ensemble": (0.97, 3),
    "spectral": (0.97, 2),
    "temporal": (0.985, 1),
    "spatial": (0.985, 1),
}
RANK_FLOOR_HIGH = 0.97
Z_GATE = 4.5
TEMPORAL_FLOOR = 0.975
SPATIAL_FLOOR = 0.975
MIN_PATCHES = 3
MIN_VALID_FRAC = 0.9
MIN_QA_FRAC = 1.0
MIN_FIELD_FRAC = 0.95
PATCH_SIZE = 8
IOU_MATCH = 0.18
UNCERTAIN_CONF = 0.42
PERSISTENT_THR = 0.75
TAU_PHASE_BINS = 6
MIN_PHASE_PRIOR_DATES = 2
TRACKLET_MAX_SCENE_GAP = 2
DETECTION_CACHE_VERSION = "causal-qa-sar-tau-v4"

FEATURE_ORDER = (
    "red",
    "green",
    "blue",
    "nir",
    "nir_narrow",
    "rededge1",
    "swir1",
    "swir2",
    "ndvi",
    "ndmi",
    "ndre",
    "lst",
    "vv",
    "vh",
    "vh_vv",
)
SPECTRAL_METHODS = ("robust_zscore", "isolation_forest", "local_outlier_factor", "robust_mahalanobis")


def _doy(scene_key: str) -> int:
    date_part = parse_acquisition_date(scene_key) or scene_key[:10]
    return datetime.strptime(date_part, "%Y-%m-%d").timetuple().tm_yday


def _parse_acq_date_obj(scene_key: str) -> Optional[_date]:
    date_part = parse_acquisition_date(scene_key) or str(scene_key)[:10]
    try:
        return datetime.strptime(date_part, "%Y-%m-%d").date()
    except ValueError:
        return None


def _tau_bin(tau: float, n_bins: int = TAU_PHASE_BINS) -> int:
    if not math.isfinite(tau):
        return 0
    clamped = max(0.0, min(0.9999, float(tau)))
    return max(0, min(n_bins - 1, int(math.floor(clamped * n_bins))))


def _primary_feature_name(names: Sequence[str]) -> Optional[str]:
    for cand in ("ndvi", "vv", "vh", "vh_vv"):
        if cand in names:
            return cand
    return None


def _safe_nanmean_axis0(arr: np.ndarray) -> np.ndarray:
    """Column-wise mean over finite entries; all-NaN columns stay NaN with no warning."""
    finite = np.isfinite(arr)
    counts = finite.sum(axis=0)
    total = np.where(finite, arr, 0.0).sum(axis=0)
    out = np.full(arr.shape[1], np.nan, dtype=np.float64)
    np.divide(total, counts, out=out, where=counts > 0)
    return out


def _geojson_area_ha(geom: Dict[str, Any]) -> float:
    from shapely.geometry import shape

    shp = shape(geom)
    cy = shp.centroid.y
    m_per_deg2 = (111_320.0 ** 2) * max(1e-6, abs(float(np.cos(np.deg2rad(cy)))))
    return abs(shp.area) * m_per_deg2 / 10_000.0


def _iou(g1: Dict[str, Any], g2: Dict[str, Any]) -> float:
    from shapely.geometry import shape

    a, b = shape(g1), shape(g2)
    if a.is_empty or b.is_empty:
        return 0.0
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    return float(inter / max(a.union(b).area, 1e-12))


@dataclass
class _TemporalContext:
    dates: List[str]
    valid_dates: np.ndarray
    date_quality: List[Dict[str, Any]]
    ndvi_series: np.ndarray
    z: np.ndarray
    history_n: np.ndarray
    slopes: np.ndarray
    sensor_group: str = "optical"
    primary_band: str = "ndvi"
    phase_conditioned: Optional[np.ndarray] = None


@dataclass
class _PhaseContext:
    tau_by_date_field: Dict[Tuple[str, str], Optional[float]]
    cycle_by_date_field: Dict[Tuple[str, str], Optional[int]]
    method_by_date_field: Dict[Tuple[str, str], str]


class AnomalyEngine:
    """Runs unsupervised detection locally and aggregates regions."""

    def __init__(
        self,
        provider: GeoDataProvider,
        patch_size: int = PATCH_SIZE,
        seed: int = M.DEFAULT_SEED,
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.provider = provider
        self.patch_size = int(patch_size)
        self.seed = int(seed)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._lock = threading.RLock()
        # Single-flight guard for warm(): concurrent callers otherwise each run
        # the full-archive recompute when no disk cache exists yet.
        self._warm_lock = threading.Lock()
        self._features: Dict[str, PatchFeatures] = {}
        self._results: Dict[Tuple[str, str, Optional[str]], DetectionResult] = {}
        self._temporal: Optional[_TemporalContext] = None
        self._temporal_by_group: Dict[str, _TemporalContext] = {}
        self._phase: Optional[_PhaseContext] = None
        # Lightweight per-(scene_date, field_id) robust summaries (med, scale, feature_names)
        # populated lazily as PatchFeatures are built; avoids raster cache thrashing.
        self._field_summary_cache: Dict[Tuple[str, str], Tuple[Tuple[str, ...], np.ndarray, np.ndarray, int]] = {}
        self._canonical: Optional[Dict[str, List[AnomalyRegion]]] = None
        self._tracklets: Optional[List[Dict[str, Any]]] = None
        self._warmed = False
        self._field_ids_cache: Dict[str, np.ndarray] = {}

    def _optical_scene_dates(self) -> List[str]:
        """Return optical scene keys that expose NDVI or red+nir."""
        out: List[str] = []
        for s in self.provider.list_scenes():
            if s.raster is None or s.is_sar:
                continue
            if "ndvi" in s.bands or ("red" in s.bands and "nir" in s.bands):
                out.append(s.date)
        return out

    def _sar_scene_dates(self) -> List[str]:
        """Return Sentinel-1 SAR scene keys exposing vv or vh backscatter."""
        out: List[str] = []
        for s in self.provider.list_scenes():
            if s.raster is None or not s.is_sar:
                continue
            if "vv" in s.bands or "vh" in s.bands:
                out.append(s.date)
        return out

    def _scorable_scene_dates(self) -> List[str]:
        """Return all chronological scorable scene keys (Optical + SAR)."""
        out: List[str] = []
        for s in self.provider.list_scenes():
            if s.raster is None:
                continue
            if not s.is_sar and ("ndvi" in s.bands or ("red" in s.bands and "nir" in s.bands)):
                out.append(s.date)
            elif s.is_sar and ("vv" in s.bands or "vh" in s.bands):
                out.append(s.date)
        return out

    def _scene_dates_for_group(self, sensor_group: str) -> List[str]:
        if sensor_group == "sar":
            return self._sar_scene_dates()
        return self._optical_scene_dates()

    # ------------------------------------------------------------------ #
    # Scene arrays / patch features
    # ------------------------------------------------------------------ #
    def _scene_arrays(self, date: str, *, band_workers: Optional[int] = None) -> Dict[str, np.ndarray]:
        scene = self.provider.get_scene(date)
        base_bands = (
            "red",
            "green",
            "blue",
            "nir",
            "nir_narrow",
            "rededge1",
            "swir1",
            "swir2",
            "lst",
            "vv",
            "vh",
            "vh_vv",
        )
        idx_bands = ("ndvi", "ndmi", "ndre")
        wanted = [b for b in (*base_bands, *idx_bands) if b in scene.bands]
        recs: Dict[str, Dict[str, Any]] = {}
        effective_workers = (
            band_workers
            if band_workers is not None
            else getattr(self.provider, "io_max_workers", None)
        )
        loaded = call_read_bands(
            self.provider,
            date,
            wanted,
            records=recs,
            max_workers=effective_workers,
        )
        out: Dict[str, np.ndarray] = {}
        for band in base_bands:
            if band not in loaded:
                continue
            arr = loaded[band]
            # Exclude quarantined thermal arrays (e.g. mis-scaled lwir11 < 150 K)
            if band == "lst" and recs.get(band, {}).get("quarantined"):
                continue
            if np.isfinite(arr).any():
                out[band] = arr
        if "ndvi" in loaded:
            out["ndvi"] = loaded["ndvi"]
        elif "nir" in out and "red" in out:
            denom = out["nir"] + out["red"]
            with np.errstate(invalid="ignore", divide="ignore"):
                out["ndvi"] = np.where(np.abs(denom) > 1e-6, (out["nir"] - out["red"]) / denom, np.nan)
        if "ndmi" in loaded:
            out["ndmi"] = loaded["ndmi"]
        elif "nir" in out and "swir1" in out:
            denom = out["nir"] + out["swir1"]
            with np.errstate(invalid="ignore", divide="ignore"):
                out["ndmi"] = np.where(np.abs(denom) > 1e-6, (out["nir"] - out["swir1"]) / denom, np.nan)
        if "ndre" in loaded:
            out["ndre"] = loaded["ndre"]
        if "vh_vv" not in out and "vh" in out and "vv" in out:
            with np.errstate(invalid="ignore"):
                ratio_db = out["vh"] - out["vv"]
            if np.isfinite(ratio_db).any():
                out["vh_vv"] = ratio_db

        ref_arr = (
            out.get("ndvi")
            if "ndvi" in out
            else out.get("vv")
            if "vv" in out
            else out.get("vh")
            if "vh" in out
            else next((v for v in out.values() if isinstance(v, np.ndarray)), None)
        )
        clear = None
        water = None
        try:
            clear = self.provider.qa_valid_mask(date)
            water = self.provider.qa_water_mask(date)
        except Exception as exc:
            log.warning("QA mask unreadable for %s (%s); treating patches as invalid QA", date, exc)
            if ref_arr is not None:
                clear = np.zeros_like(ref_arr, dtype=bool)
                water = np.zeros_like(ref_arr, dtype=bool)
        if ref_arr is not None and clear is not None and clear.shape != ref_arr.shape:
            clear = np.zeros_like(ref_arr, dtype=bool)
            water = np.zeros_like(clear, dtype=bool)
        if clear is not None:
            out["_clear"] = clear
        if water is not None:
            out["_water"] = water
        return out

    def _record_field_summaries(
        self, date: str, feats: PatchFeatures, fids: np.ndarray
    ) -> None:
        fields = self.provider.list_fields()
        id_by_num = {i + 1: f.id for i, f in enumerate(fields)}
        names_tuple = tuple(feats.feature_names)
        eps = 1e-9
        entries: Dict[Tuple[str, str], Tuple[Tuple[str, ...], np.ndarray, np.ndarray, int]] = {}
        for fid_num in np.unique(fids):
            if fid_num <= 0 or int(fid_num) not in id_by_num:
                continue
            fid_str = id_by_num[int(fid_num)]
            m = (fids == fid_num) & feats.valid
            n_val = int(m.sum())
            if n_val < 4:
                continue
            sub = feats.X[m]
            finite = np.isfinite(sub)
            has_finite = finite.any(axis=0)
            n_cols = sub.shape[1]
            med = np.full(n_cols, np.nan, dtype=np.float64)
            mad = np.full(n_cols, np.nan, dtype=np.float64)
            std = np.full(n_cols, np.nan, dtype=np.float64)
            if has_finite.any():
                sub_ok = sub[:, has_finite]
                med_ok = np.nanmedian(sub_ok, axis=0)
                med[has_finite] = med_ok
                mad[has_finite] = np.nanmedian(np.abs(sub_ok - med_ok), axis=0)
                std[has_finite] = np.nanstd(sub_ok, axis=0)
            scale = 1.4826 * mad
            scale = np.where(np.isfinite(scale) & (scale > eps), scale, std)
            entries[(date, fid_str)] = (names_tuple, med, scale, n_val)
        if entries:
            with self._lock:
                self._field_summary_cache.update(entries)

    def patch_features(
        self,
        date: str,
        field_id: Optional[str] = None,
        *,
        band_workers: Optional[int] = None,
    ) -> PatchFeatures:
        key = date if field_id is None else f"{date}:{field_id}"
        with self._lock:
            if key in self._features:
                return self._features[key]
        arrays = self._scene_arrays(date, band_workers=band_workers)
        primary_name = _primary_feature_name(list(arrays.keys()))
        if primary_name is None or primary_name not in ("ndvi", "vv", "vh"):
            raise ProviderError(
                f"Scene {date} has neither optical NDVI (red/nir) nor SAR backscatter (vv/vh)"
            )
        primary = arrays[primary_name]
        h, w = primary.shape
        ps = self.patch_size
        hr, wr = h // ps, w // ps

        clear = arrays.get("_clear")
        qa_frac = M.block_reduce(clear.astype(np.float64), ps, np.nanmean)[0] if clear is not None else np.zeros(hr * wr)

        feat_names: List[str] = []
        cols: List[np.ndarray] = []
        primary_frac = None
        for name in FEATURE_ORDER:
            if name not in arrays:
                continue
            vals, frac = M.block_reduce(arrays[name], ps, np.nanmean)
            if name == primary_name:
                primary_frac = frac
            feat_names.append(name)
            cols.append(vals)
        X = np.column_stack(cols) if cols else np.zeros((hr * wr, 0))

        valid = np.ones(hr * wr, dtype=bool)
        if primary_frac is not None:
            valid &= primary_frac >= MIN_VALID_FRAC
        valid &= qa_frac >= MIN_QA_FRAC
        fmask = self.provider.field_mask(date)
        field_frac = M.block_reduce((fmask > 0).astype(np.float64), ps, np.nanmean)[0]
        in_field = field_frac >= MIN_FIELD_FRAC
        valid &= in_field
        X[~valid] = np.nan

        rc = np.array([(i // wr, i % wr) for i in range(hr * wr)], dtype=np.int32)
        feats = PatchFeatures(
            date=date,
            patch_size=ps,
            grid_shape=(hr, wr),
            feature_names=feat_names,
            X=X,
            patch_rc=rc,
            valid=valid,
            field_id=field_id,
        )
        if field_id:
            idx = None
            for i, f in enumerate(self.provider.list_fields()):
                if f.id == field_id:
                    idx = i + 1
                    break
            if idx is None:
                raise KeyError(f"Unknown field id: {field_id}")
            fmask2 = (fmask == idx).astype(np.float64)
            own = M.block_reduce(fmask2, ps, np.nanmean)[0] >= 0.5
            feats.valid = feats.valid & own
            feats.X[~feats.valid] = np.nan
        else:
            fids = self._patch_field_ids(date)
            self._record_field_summaries(date, feats, fids)
        with self._lock:
            if len(self._features) > 24:
                self._features.clear()
            self._features[key] = feats
        return feats

    # ------------------------------------------------------------------ #
    # Causal phenology-phase (tau) context
    # ------------------------------------------------------------------ #
    def _causal_cycle_timeline_for_field(
        self,
        valid_optical_pts: Sequence[Tuple[_date, str, float]],
        cfg: ce.CropCycleConfig,
    ) -> List[Tuple[_date, _date, int]]:
        """Return causal (effective_from_dt, cycle_start_dt, cycle_idx) milestones.

        Strictly causal: a harvest/senescence boundary is committed ONLY at the
        ``confirm_dt`` observation date when confirmation finishes, so adding
        future acquisitions after any query date ``q_dt`` can never alter
        ``cycle_start_dt`` or ``tau`` at ``q_dt``.
        """
        if not valid_optical_pts:
            return []
        milestones: List[Tuple[_date, _date, int]] = [
            (valid_optical_pts[0][0], valid_optical_pts[0][0], 1)
        ]
        if len(valid_optical_pts) < 4:
            return milestones

        last_boundary_dt: Optional[_date] = None
        active_provisional: Optional[Dict[str, Any]] = None
        cycle_idx = 1

        for t in range(3, len(valid_optical_pts)):
            # Bound Whittaker smoothing window to recent ~expected_max_days+30 for speed
            cur_dt, cur_date, cur_raw = valid_optical_pts[t]
            win_start_idx = 0
            cutoff_days = cfg.expected_max_days + 30
            for k in range(t, -1, -1):
                if (cur_dt - valid_optical_pts[k][0]).days > cutoff_days:
                    win_start_idx = k
                    break
            prefix = valid_optical_pts[max(0, t - max(12, t - win_start_idx)) : t + 1]
            p_dates = [r[1] for r in prefix]
            p_vals = [r[2] for r in prefix]
            smooth = ce.whittaker_smooth_daily(p_dates, p_vals, lam=cfg.lambda_whittaker)
            s_vals = smooth["observed_smoothed"]
            cur_smooth = s_vals[-1] if s_vals and s_vals[-1] is not None else cur_raw

            if active_provisional is not None:
                b_dt = active_provisional["dt"]
                post_vals = [r[2] for r in valid_optical_pts[: t + 1] if r[0] > b_dt]
                if cur_raw < active_provisional["trough_ndvi"] and (cur_dt - b_dt).days <= 35:
                    active_provisional["dt"] = cur_dt
                    active_provisional["trough_ndvi"] = cur_raw
                elif len(post_vals) >= cfg.k_confirm:
                    post_mean = float(np.mean(post_vals[: cfg.k_confirm]))
                    if post_mean <= cfg.dormant_ndvi_ceiling + 0.10:
                        last_boundary_dt = b_dt
                        cycle_idx += 1
                        milestones.append((cur_dt, b_dt, cycle_idx))
                    active_provisional = None
                continue

            full_prefix = valid_optical_pts[: t + 1]
            in_cycle = [
                r for r in full_prefix
                if last_boundary_dt is None or r[0] > last_boundary_dt
            ]
            if len(in_cycle) < 3:
                continue
            start_dt = last_boundary_dt or in_cycle[0][0]
            if (cur_dt - start_dt).days < cfg.min_cycle_days:
                continue
            prior = in_cycle[:-1]
            peak_ndvi = max(r[2] for r in prior)
            drop = peak_ndvi - cur_raw
            drop_smooth = peak_ndvi - cur_smooth
            if (
                drop >= cfg.min_drop_ndvi
                and drop_smooth >= 0.5 * cfg.min_drop_ndvi
                and cur_raw <= cfg.dormant_ndvi_ceiling + 0.10
            ):
                active_provisional = {
                    "dt": cur_dt,
                    "trough_ndvi": cur_raw,
                }
        return milestones

    def _compute_phase_context(
        self, opt_base: Optional[Tuple[List[str], np.ndarray, List[Dict[str, Any]], np.ndarray]] = None
    ) -> _PhaseContext:
        fields = self.provider.list_fields()
        id_by_num = {i + 1: f.id for i, f in enumerate(fields)}
        crop_by_id = {f.id: f.crop for f in fields}
        optical_obs_by_field: Dict[str, List[Tuple[_date, str, float]]] = {f.id: [] for f in fields}

        if opt_base is None:
            opt_dates = self._optical_scene_dates()
            if opt_dates:
                try:
                    opt_ctx = self._load_temporal_base("optical")
                    opt_base = (opt_ctx[0], opt_ctx[1], opt_ctx[2], opt_ctx[3])
                except Exception as exc:
                    log.warning("Optical base load failed during phase extraction: %s", exc)

        if opt_base is not None:
            opt_dates, opt_valid, _opt_qual, opt_series = opt_base
            for i, d in enumerate(opt_dates):
                if not opt_valid[i]:
                    continue
                dt = _parse_acq_date_obj(d)
                if dt is None:
                    continue
                fids = self._patch_field_ids(d)
                row = opt_series[i]
                for fnum, fid_str in id_by_num.items():
                    vals = row[(fids == fnum) & np.isfinite(row)]
                    if vals.size > 0:
                        optical_obs_by_field[fid_str].append(
                            (dt, dt.isoformat(), float(np.median(vals)))
                        )

        all_dates = self._scorable_scene_dates()
        tau_by_date_field: Dict[Tuple[str, str], Optional[float]] = {}
        cycle_by_date_field: Dict[Tuple[str, str], Optional[int]] = {}
        method_by_date_field: Dict[Tuple[str, str], str] = {}

        for fid_str, pts in optical_obs_by_field.items():
            pts_sorted = sorted(pts, key=lambda r: r[0])
            cfg = ce.get_crop_config(crop_by_id.get(fid_str))
            milestones = self._causal_cycle_timeline_for_field(pts_sorted, cfg)
            for d in all_dates:
                q_dt = _parse_acq_date_obj(d)
                if not milestones or q_dt is None:
                    tau_by_date_field[(d, fid_str)] = None
                    cycle_by_date_field[(d, fid_str)] = None
                    method_by_date_field[(d, fid_str)] = "absent_no_optical_cycle_history"
                    continue
                applicable = [m for m in milestones if m[0] <= q_dt]
                if not applicable:
                    tau_by_date_field[(d, fid_str)] = None
                    cycle_by_date_field[(d, fid_str)] = None
                    method_by_date_field[(d, fid_str)] = "absent_before_first_optical_obs"
                    continue
                _eff, c_start, c_idx = applicable[-1]
                elapsed = max(0, (q_dt - c_start).days)
                tau_val = min(1.0, max(0.0, elapsed / max(1.0, float(cfg.expected_cycle_days))))
                tau_by_date_field[(d, fid_str)] = round(float(tau_val), 4)
                cycle_by_date_field[(d, fid_str)] = int(c_idx)
                method_by_date_field[(d, fid_str)] = "causal_cycle_tau"

        return _PhaseContext(
            tau_by_date_field=tau_by_date_field,
            cycle_by_date_field=cycle_by_date_field,
            method_by_date_field=method_by_date_field,
        )

    def _phase_context(self) -> _PhaseContext:
        with self._lock:
            if self._phase is not None:
                return self._phase
        ctx = self._compute_phase_context()
        with self._lock:
            self._phase = ctx
        return ctx

    # ------------------------------------------------------------------ #
    # Temporal context
    # ------------------------------------------------------------------ #
    def _load_temporal_base(
        self, sensor_group: str
    ) -> Tuple[List[str], np.ndarray, List[Dict[str, Any]], np.ndarray, str]:
        dates = self._scene_dates_for_group(sensor_group)
        if not dates:
            raise ProviderError(f"No {sensor_group} scenes available for temporal analysis")
        first = self.patch_features(dates[0])
        p = first.n_patches
        primary_band = "ndvi" if sensor_group == "optical" else (_primary_feature_name(first.feature_names) or "vv")
        series = np.full((len(dates), p), np.nan)
        valid_dates = np.zeros(len(dates), dtype=bool)

        def _load_temporal_date(d: str) -> tuple[Optional[np.ndarray], Optional[int], Dict[str, Any]]:
            col: Optional[np.ndarray] = None
            band_idx: Optional[int] = None
            scene_is_sar = False
            try:
                sc = self.provider.get_scene(d)
                scene_is_sar = bool(sc.is_sar)
                f = self.patch_features(d, band_workers=1)
                if f.n_patches != p:
                    raise ProviderError(
                        f"Scene {d} patch grid {f.grid_shape} differs from {first.grid_shape}; "
                        "temporal analysis requires aligned scenes."
                    )
                cand = primary_band if primary_band in f.feature_names else _primary_feature_name(f.feature_names)
                band_idx = f.feature_names.index(cand) if cand and cand in f.feature_names else None
                if band_idx is not None:
                    col = f.X[:, band_idx]
            except Exception as exc:
                band_idx = None
                log.warning("Patch feature failure on %s: %s", d, exc)
            try:
                quality = dict(self.provider.qa_summary(d))
            except Exception as exc:
                quality = {
                    "temporal_validity": "unknown",
                    "valid_fraction": None,
                    "cloud_fraction": None,
                    "cloud_fraction_source": None,
                    "reason": f"QA summary unavailable: {type(exc).__name__}: {exc}"[:400],
                }
            quality["date"] = d
            quality["sensor_group"] = sensor_group
            if band_idx is None:
                quality["temporal_validity"] = "flagged"
                quality["reason"] = f"{primary_band.upper()} unavailable"
            elif scene_is_sar and quality.get("temporal_validity") == "unknown":
                # Sentinel-1 microwave SAR has no optical Fmask cloud QA band;
                # finite calibrated backscatter coverage determines temporal validity.
                if col is not None and np.isfinite(col).any():
                    quality["temporal_validity"] = "clear"
                    quality["valid_fraction"] = round(float(np.isfinite(col).mean()), 4)
                    quality["reason"] = "SAR finite backscatter coverage (no optical QA)"
                else:
                    quality["temporal_validity"] = "flagged"
                    quality["reason"] = "SAR backscatter contains no finite observations"
            return col, band_idx, quality

        loaded_dates = parallel_map_ordered(
            _load_temporal_date,
            dates,
            max_workers=getattr(self.provider, "io_max_workers", None),
        )
        date_quality: List[Dict[str, Any]] = []
        for i, (col, _band_idx, quality) in enumerate(loaded_dates):
            if col is not None:
                series[i] = col
            date_quality.append(quality)
            valid_dates[i] = quality.get("temporal_validity") == "clear"
        return dates, valid_dates, date_quality, series, primary_band

    def temporal_context(self, sensor_group: Optional[str] = None) -> _TemporalContext:
        if sensor_group is None:
            sensor_group = "optical" if self._optical_scene_dates() else "sar"
        with self._lock:
            if sensor_group in self._temporal_by_group:
                return self._temporal_by_group[sensor_group]

        dates, valid_dates, date_quality, series, primary_band = self._load_temporal_base(sensor_group)
        if sensor_group == "optical":
            phase_ctx = self._compute_phase_context(
                opt_base=(dates, valid_dates, date_quality, series)
            )
            with self._lock:
                self._phase = phase_ctx
        else:
            phase_ctx = self._phase_context()

        z_exp, history_n_exp = M.causal_temporal_deviation_scores(series, valid_dates)
        z_out = z_exp.copy()
        history_n_out = history_n_exp.copy()
        phase_cond = np.zeros_like(z_out, dtype=bool)

        # Causal same-phase (tau_bin) conditioning when prior cycles exist
        fields = self.provider.list_fields()
        id_by_num = {i + 1: f.id for i, f in enumerate(fields)}
        eps = 1e-9
        # Precompute patch field ids per date and date tau bins per field
        date_fids = [self._patch_field_ids(d) for d in dates]
        date_taus: List[Dict[int, Optional[int]]] = []
        for d in dates:
            tmap: Dict[int, Optional[int]] = {}
            for fnum, fid_str in id_by_num.items():
                tv = phase_ctx.tau_by_date_field.get((d, fid_str))
                tmap[fnum] = _tau_bin(tv) if tv is not None else None
            date_taus.append(tmap)

        n_dates, n_patches = series.shape
        for i in range(n_dates):
            if not valid_dates[i] or i < 2:
                continue
            fids_i = date_fids[i]
            for fnum in id_by_num:
                bin_i = date_taus[i].get(fnum)
                if bin_i is None:
                    continue
                prior_idx = [
                    j for j in range(i)
                    if valid_dates[j] and date_taus[j].get(fnum) == bin_i
                ]
                if len(prior_idx) < MIN_PHASE_PRIOR_DATES:
                    continue
                m = fids_i == fnum
                if not m.any():
                    continue
                hist = series[np.ix_(prior_idx, m)]
                counts = np.isfinite(hist).sum(axis=0)
                has_hist = counts >= MIN_PHASE_PRIOR_DATES
                if not has_hist.any():
                    continue
                sub_cols = np.nonzero(m)[0][has_hist]
                hist_ok = hist[:, has_hist]
                med = np.nanmedian(hist_ok, axis=0)
                mad = np.nanmedian(np.abs(hist_ok - med), axis=0)
                std = np.nanstd(hist_ok, axis=0)
                rscale = 1.4826 * mad
                scale = np.where(np.isfinite(rscale) & (rscale > eps), rscale, std)
                cur = series[i, sub_cols]
                ok = np.isfinite(cur) & np.isfinite(med) & np.isfinite(scale) & (scale > eps)
                if ok.any():
                    ok_idx = sub_cols[ok]
                    z_out[i, ok_idx] = np.abs((cur[ok] - med[ok]) / scale[ok])
                    history_n_out[i, ok_idx] = counts[has_hist][ok]
                    phase_cond[i, ok_idx] = True

        doys = np.array([_doy(d) for d in dates], dtype=np.float64)
        slope_series = np.where(valid_dates[:, None], series, np.nan)
        slopes = M.temporal_trend_slopes(slope_series, doys)
        ctx = _TemporalContext(
            dates=dates,
            valid_dates=valid_dates,
            date_quality=date_quality,
            ndvi_series=series,
            z=z_out,
            history_n=history_n_out,
            slopes=slopes,
            sensor_group=sensor_group,
            primary_band=primary_band,
            phase_conditioned=phase_cond,
        )
        with self._lock:
            self._temporal_by_group[sensor_group] = ctx
            if sensor_group == "optical" or self._temporal is None:
                self._temporal = ctx
        return ctx

    # ------------------------------------------------------------------ #
    # Detection
    # ------------------------------------------------------------------ #
    def _phase_and_field_normalize(
        self,
        date: str,
        feats: PatchFeatures,
        field_ids: np.ndarray,
        valid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, str, Dict[str, Optional[float]]]:
        """Return (X_for_robust_z, X_for_multivariate, conditioning_label, tau_by_field)."""
        X_field = self._field_normalize(feats.X, field_ids, valid)
        X_z = X_field.copy()
        scene = self.provider.get_scene(date)
        group = scene.sensor_group
        cur_dt = _parse_acq_date_obj(date)
        phase_ctx = self._phase_context()
        fields = self.provider.list_fields()
        id_by_num = {i + 1: f.id for i, f in enumerate(fields)}
        group_dates = self._scene_dates_for_group(group)
        prior_dates = [
            d for d in group_dates
            if d != date and cur_dt is not None and (_parse_acq_date_obj(d) or cur_dt) < cur_dt
        ]

        tau_summary: Dict[str, Optional[float]] = {}
        fields_in_scene = [int(x) for x in np.unique(field_ids) if int(x) in id_by_num]
        n_fields_phase_conditioned = 0
        X_phase_full = X_field.copy()
        eps = 1e-9

        if prior_dates:
            # Ensure causal prior summaries exist (fast when warm/temporal ran; safe otherwise)
            for d_prev in prior_dates:
                need_load = any(
                    (d_prev, id_by_num[fn]) not in self._field_summary_cache
                    for fn in fields_in_scene
                )
                if need_load:
                    try:
                        q_prev = self.provider.qa_summary(d_prev)
                        sc_prev = self.provider.get_scene(d_prev)
                        if q_prev.get("temporal_validity") == "clear" or (
                            sc_prev.is_sar and q_prev.get("temporal_validity") == "unknown"
                        ):
                            self.patch_features(d_prev, band_workers=1)
                    except Exception:
                        continue

        cur_names = tuple(feats.feature_names)
        for fnum in fields_in_scene:
            fid_str = id_by_num[fnum]
            tv = phase_ctx.tau_by_date_field.get((date, fid_str))
            tau_summary[fid_str] = tv
            if tv is None or not prior_dates:
                continue
            b_cur = _tau_bin(tv)
            matched_meds: List[np.ndarray] = []
            matched_scales: List[np.ndarray] = []
            for d_prev in prior_dates:
                tv_prev = phase_ctx.tau_by_date_field.get((d_prev, fid_str))
                if tv_prev is None or _tau_bin(tv_prev) != b_cur:
                    continue
                summ = self._field_summary_cache.get((d_prev, fid_str))
                if summ is None:
                    continue
                p_names, p_med, p_scale, _pn = summ
                if p_names == cur_names:
                    matched_meds.append(p_med)
                    matched_scales.append(p_scale)
                else:
                    # Align columns cleanly when feature subsets differ slightly
                    name_to_idx = {nm: idx for idx, nm in enumerate(p_names)}
                    aligned_m = np.full(len(cur_names), np.nan, dtype=np.float64)
                    aligned_s = np.full(len(cur_names), np.nan, dtype=np.float64)
                    for j, nm in enumerate(cur_names):
                        if nm in name_to_idx:
                            aligned_m[j] = p_med[name_to_idx[nm]]
                            aligned_s[j] = p_scale[name_to_idx[nm]]
                    matched_meds.append(aligned_m)
                    matched_scales.append(aligned_s)

            if len(matched_meds) < MIN_PHASE_PRIOR_DATES:
                continue
            med_stack = np.vstack(matched_meds)
            scale_stack = np.vstack(matched_scales)
            finite_c = np.isfinite(med_stack).any(axis=0)
            phase_center = np.full(len(cur_names), np.nan, dtype=np.float64)
            between_mad = np.full(len(cur_names), np.nan, dtype=np.float64)
            within_med = np.full(len(cur_names), np.nan, dtype=np.float64)
            if finite_c.any():
                mc = med_stack[:, finite_c]
                sc = scale_stack[:, finite_c]
                pc = np.nanmedian(mc, axis=0)
                phase_center[finite_c] = pc
                between_mad[finite_c] = 1.4826 * np.nanmedian(np.abs(mc - pc), axis=0)
                if np.isfinite(sc).any():
                    within_med[finite_c] = np.nanmedian(sc, axis=0)
            phase_scale = np.fmax(
                np.where(np.isfinite(within_med), within_med, 0.0),
                np.where(np.isfinite(between_mad), between_mad, 0.0),
            )
            phase_scale = np.where(phase_scale > eps, phase_scale, np.nan)
            m_patches = (field_ids == fnum) & valid
            if not m_patches.any():
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                z_ph = (feats.X[m_patches] - phase_center) / phase_scale
            # Preserve signed direction while capturing both spatial & phase deviations
            use_ph = np.isfinite(z_ph) & (
                ~np.isfinite(X_field[m_patches]) | (np.abs(z_ph) > np.abs(X_field[m_patches]))
            )
            X_z[m_patches] = np.where(use_ph, z_ph, X_field[m_patches])
            X_phase_full[m_patches] = np.where(np.isfinite(z_ph), z_ph, X_field[m_patches])
            n_fields_phase_conditioned += 1

        if n_fields_phase_conditioned == 0:
            label = "within_field_only"
            X_multi = X_field
        elif n_fields_phase_conditioned == len(fields_in_scene):
            label = "causal_tau_bin_and_within_field"
            X_multi = X_phase_full
        else:
            label = "partial_causal_tau_bin_and_within_field"
            X_multi = X_field
        return X_z, X_multi, label, tau_summary

    def detect(
        self,
        date: str,
        field_id: Optional[str] = None,
        mode: str = "ensemble",
    ) -> DetectionResult:
        if mode not in MODE_THRESHOLDS:
            raise ValueError(f"Unknown detection mode '{mode}'")
        key = (date, mode, field_id)
        with self._lock:
            if key in self._results:
                return self._results[key]

        scene = self.provider.get_scene(date)
        sensor_group = scene.sensor_group
        feats = self.patch_features(date, field_id)
        X, valid = feats.X, feats.valid
        n = feats.n_patches
        raw: Dict[str, np.ndarray] = {}
        ranks: Dict[str, np.ndarray] = {}
        method_provenance: Dict[str, Dict[str, Any]] = {}

        if mode in ("ensemble", "spectral"):
            X_z, X_multi, phase_label, tau_summary = self._phase_and_field_normalize(
                date, feats, self._patch_field_ids(date), valid
            )
            raw["robust_zscore"] = M.robust_zscore(X_z, valid)
            method_provenance["robust_zscore"] = {
                "method": "robust_zscore",
                "estimator": "median_mad",
                "sensor_group": sensor_group,
                "phase_conditioning": phase_label,
                "tau_by_field": tau_summary,
                "fallback": None,
                "reason": None,
            }
            raw["isolation_forest"] = M.isolation_forest_scores(X_multi, seed=self.seed)
            method_provenance["isolation_forest"] = {
                "method": "isolation_forest",
                "estimator": "isolation_forest",
                "sensor_group": sensor_group,
                "phase_conditioning": phase_label,
                "fallback": None,
                "reason": None,
            }
            raw["local_outlier_factor"], method_provenance["local_outlier_factor"] = (
                M.lof_scores(X_multi, seed=self.seed)
            )
            raw["robust_mahalanobis"], method_provenance["robust_mahalanobis"] = (
                M.robust_mahalanobis_scores(X_multi, seed=self.seed)
            )
            for name in list(raw):
                ranks[name] = M.percentile_rank(raw[name], valid)

        if mode in ("ensemble", "temporal"):
            ctx = self.temporal_context(sensor_group=sensor_group)
            di = ctx.dates.index(date) if date in ctx.dates else None
            temporal_reason: Optional[str] = None
            used_phase_temporal = False
            if di is None:
                raw["temporal_deviation"] = np.full(n, np.nan)
                temporal_reason = "date absent from temporal context"
            else:
                raw["temporal_deviation"] = np.where(valid, ctx.z[di], np.nan)
                if ctx.phase_conditioned is not None:
                    used_phase_temporal = bool((ctx.phase_conditioned[di] & valid).any())
                if not ctx.valid_dates[di]:
                    quality = ctx.date_quality[di]
                    temporal_reason = (
                        f"scene QA validity is {quality.get('temporal_validity', 'unknown')}: "
                        f"{quality.get('reason') or 'no clear-state evidence'}"
                    )
                elif not np.isfinite(raw["temporal_deviation"]).any():
                    available_history = int(np.max(ctx.history_n[di])) if n else 0
                    temporal_reason = (
                        "causal baseline unavailable: at least two prior QA-clear observations "
                        f"with estimable spread are required (max history n={available_history})"
                    )
            ranks["temporal_deviation"] = M.percentile_rank(raw["temporal_deviation"], valid)
            method_provenance["temporal_deviation"] = {
                "method": "temporal_deviation",
                "estimator": (
                    "causal_tau_bin_median_mad"
                    if temporal_reason is None and used_phase_temporal
                    else "causal_expanding_median_mad"
                    if temporal_reason is None
                    else "absent"
                ),
                "sensor_group": sensor_group,
                "primary_channel": ctx.primary_band,
                "phase_conditioning": (
                    "causal_tau_bin_baseline" if used_phase_temporal else "causal_expanding_baseline"
                ),
                "fallback": None if temporal_reason is None else "absent",
                "reason": temporal_reason,
                "baseline": (
                    "Strictly prior clear dates in same causal tau phase bin (with expanding fallback)"
                    if used_phase_temporal
                    else "QA-clear dates strictly before scored date"
                ),
                "scored_date_excluded": True,
            }

        if mode in ("ensemble", "spatial"):
            spatial_band = _primary_feature_name(feats.feature_names)
            if spatial_band is None:
                raw["spatial_deviation"] = np.full(n, np.nan)
            else:
                grid = self._feature_grid(feats, X, spatial_band)
                g = M.spatial_deviation_scores(grid)
                raw["spatial_deviation"] = np.where(
                    valid, g[feats.patch_rc[:, 0], feats.patch_rc[:, 1]], np.nan
                )
            ranks["spatial_deviation"] = M.percentile_rank(raw["spatial_deviation"], valid)
            method_provenance["spatial_deviation"] = {
                "method": "spatial_deviation",
                "estimator": "neighbor_ring_robust_zscore" if spatial_band is not None else "absent",
                "sensor_group": sensor_group,
                "channel": spatial_band,
                "fallback": "absent" if spatial_band is None else None,
                "reason": "No primary optical or SAR channel available" if spatial_band is None else None,
            }

        ensemble = np.full(n, np.nan, dtype=np.float64)
        if ranks:
            stack = np.vstack([r for r in ranks.values()])
            ensemble = _safe_nanmean_axis0(stack)
            ensemble = np.where(valid & np.isfinite(ensemble), ensemble, np.nan)
        else:
            stack = np.full((1, n), np.nan)

        rank_floor, agree_thr = MODE_THRESHOLDS[mode]
        agreement = np.zeros(n, dtype=np.int32)
        for r in ranks.values():
            agreement += valid & np.isfinite(r) & (r >= rank_floor)

        high = np.where(np.isfinite(stack) & (stack >= rank_floor), stack, np.nan)
        support = _safe_nanmean_axis0(high)
        support = np.where(np.isfinite(support), support, ensemble)
        support = np.where(valid & np.isfinite(support), support, np.nan)
        threshold = rank_floor

        zmax = raw.get("robust_zscore", np.full(n, np.nan))
        z_ok = np.isfinite(zmax) & (zmax >= Z_GATE)
        if mode in ("ensemble", "spectral"):
            spectral_agree = np.zeros(n, dtype=np.int32)
            for name in SPECTRAL_METHODS:
                if name in ranks:
                    r = ranks[name]
                    spectral_agree += valid & np.isfinite(r) & (r >= RANK_FLOOR_HIGH)
            flag = valid & z_ok & (spectral_agree >= 2)
            if mode == "ensemble":
                tr = ranks.get("temporal_deviation", np.full(n, np.nan))
                temp_ok = np.isfinite(tr) & (tr >= TEMPORAL_FLOOR)
                flag = flag | (valid & z_ok & temp_ok)
        else:
            flag = valid & (agreement >= agree_thr) & np.isfinite(support) & (support >= threshold)

        result = DetectionResult(
            date=date,
            mode=mode,
            field_id=field_id,
            patch_size=feats.patch_size,
            grid_shape=feats.grid_shape,
            feature_names=feats.feature_names,
            method_scores=raw,
            method_ranks=ranks,
            ensemble=ensemble,
            support=support,
            agreement=agreement,
            flag=flag,
            valid=valid,
            patch_rc=feats.patch_rc,
            threshold=threshold,
            min_agreement=agree_thr,
            method_provenance=method_provenance,
        )
        with self._lock:
            if len(self._results) > 48:
                self._results.clear()
            self._results[key] = result
        return result

    def _feature_grid(self, feats: PatchFeatures, X: np.ndarray, band_name: str) -> np.ndarray:
        idx = feats.feature_names.index(band_name)
        grid = np.full(feats.grid_shape, np.nan)
        grid[feats.patch_rc[:, 0], feats.patch_rc[:, 1]] = X[:, idx]
        return grid

    def _ndvi_grid(self, feats: PatchFeatures, X: np.ndarray) -> np.ndarray:
        return self._feature_grid(feats, X, "ndvi")

    def detect_temporal_field(
        self,
        field_id: str,
        dates: Optional[Sequence[str]] = None,
        *,
        sensor_group: Optional[str] = None,
    ) -> DetectionResult:
        """Field-level temporal deviation evaluating per-date field grids honestly."""
        if sensor_group is None and dates:
            first_sc = self.provider.get_scene(dates[0])
            sensor_group = first_sc.sensor_group
        ctx = self.temporal_context(sensor_group=sensor_group)
        feats_list = [self.patch_features(d, field_id=field_id) for d in ctx.dates]
        p = feats_list[0].n_patches
        valid_per_date = np.vstack([f.valid for f in feats_list])  # (D, P)
        valid = valid_per_date.any(axis=0)
        z = np.where(valid_per_date, ctx.z, np.nan)

        if dates:
            date_set = set(dates)
            keep = np.array([d in date_set for d in ctx.dates])
            z_selected = z[keep]
            date_order = [d for d in ctx.dates if d in date_set]
        else:
            z_selected = z
            date_order = ctx.dates

        if len(z_selected):
            finite_any = np.isfinite(z_selected).any(axis=0)
            safe = np.where(np.isfinite(z_selected), z_selected, -np.inf)
            tmax = safe.max(axis=0)
            tmax[~finite_any] = np.nan
        else:
            tmax = np.full(p, np.nan)

        rank = M.percentile_rank(tmax, valid)
        rank_floor_t, _ = MODE_THRESHOLDS["temporal"]
        flag = valid & np.isfinite(rank) & (rank >= rank_floor_t)
        if flag.any() and len(z_selected):
            means = [
                float(np.nanmean(z_selected[i][flag]))
                if np.isfinite(z_selected[i][flag]).any()
                else -np.inf
                for i in range(z_selected.shape[0])
            ]
            worst_date_idx = int(np.argmax(means))
        elif np.isfinite(tmax).any() and len(z_selected):
            means = [
                float(np.nanmean(z_selected[i])) if np.isfinite(z_selected[i]).any() else -np.inf
                for i in range(z_selected.shape[0])
            ]
            worst_date_idx = int(np.argmax(means))
        else:
            worst_date_idx = 0
        worst_date = date_order[worst_date_idx] if worst_date_idx < len(date_order) else ctx.dates[0]

        slopes = np.where(valid, ctx.slopes, np.nan)
        ensemble_arr = np.where(valid & np.isfinite(rank), rank, np.nan)
        support_arr = ensemble_arr.copy()
        return DetectionResult(
            date=worst_date,
            mode="temporal",
            field_id=field_id,
            patch_size=feats_list[0].patch_size,
            grid_shape=feats_list[0].grid_shape,
            feature_names=feats_list[0].feature_names,
            method_scores={"temporal_deviation": tmax, "trend_slope": slopes},
            method_ranks={"temporal_deviation": rank},
            ensemble=ensemble_arr,
            support=support_arr,
            agreement=(flag.astype(np.int32)),
            flag=flag,
            valid=valid,
            patch_rc=feats_list[0].patch_rc,
            threshold=MODE_THRESHOLDS["temporal"][0],
            min_agreement=1,
            method_provenance={
                "temporal_deviation": {
                    "method": "temporal_deviation",
                    "estimator": (
                        "causal_expanding_median_mad_max"
                        if np.isfinite(tmax).any()
                        else "absent"
                    ),
                    "sensor_group": ctx.sensor_group,
                    "primary_channel": ctx.primary_band,
                    "fallback": None if np.isfinite(tmax).any() else "absent",
                    "reason": (
                        None
                        if np.isfinite(tmax).any()
                        else "no QA-clear date has a sufficient causal baseline"
                    ),
                    "baseline": "QA-clear dates strictly before each scored date",
                    "scored_date_excluded": True,
                }
            },
        )

    # ------------------------------------------------------------------ #
    # Region aggregation
    # ------------------------------------------------------------------ #
    def _field_normalize(self, X: np.ndarray, field_ids: np.ndarray, valid: np.ndarray) -> np.ndarray:
        Xn = np.asarray(X, dtype=np.float64).copy()
        eps = 1e-9
        for fid in np.unique(field_ids):
            if fid == 0:
                continue
            m = (field_ids == fid) & valid
            if int(m.sum()) < 8:
                continue
            sub = X[m]
            finite = np.isfinite(sub)
            has_finite = finite.any(axis=0)
            n_cols = sub.shape[1]
            med = np.full(n_cols, np.nan, dtype=np.float64)
            mad = np.full(n_cols, np.nan, dtype=np.float64)
            std = np.full(n_cols, np.nan, dtype=np.float64)
            if has_finite.any():
                sub_ok = sub[:, has_finite]
                med_ok = np.nanmedian(sub_ok, axis=0)
                med[has_finite] = med_ok
                mad[has_finite] = np.nanmedian(np.abs(sub_ok - med_ok), axis=0)
                std[has_finite] = np.nanstd(sub_ok, axis=0)
            scale = 1.4826 * mad
            scale = np.where(np.isfinite(scale) & (scale > eps), scale, std + eps)
            scale = np.where(np.isfinite(scale) & (scale > eps), scale, 1.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                Xn[m] = (sub - med) / scale
        Xn[~valid] = np.nan
        return Xn

    def _patch_field_ids(self, date: str) -> np.ndarray:
        with self._lock:
            cached = self._field_ids_cache.get(date)
        if cached is not None:
            return cached
        fmask = self.provider.field_mask(date)
        ps = self.patch_size
        h, w = fmask.shape
        hr, wr = h // ps, w // ps
        out = np.zeros(hr * wr, dtype=np.int32)
        cropped = (
            fmask[: hr * ps, : wr * ps]
            .reshape(hr, ps, wr, ps)
            .transpose(0, 2, 1, 3)
            .reshape(hr * wr, ps * ps)
        )
        for i in range(hr * wr):
            vals = cropped[i]
            vals = vals[vals > 0]
            if vals.size == 0:
                continue
            uniq, counts = np.unique(vals, return_counts=True)
            out[i] = int(uniq[int(np.argmax(counts))])
        with self._lock:
            if len(self._field_ids_cache) > 16:
                self._field_ids_cache.clear()
            self._field_ids_cache[date] = out
        return out

    def _geometry_for_patches(self, date: str, patch_idx: np.ndarray) -> Optional[Dict[str, Any]]:
        if patch_idx.size == 0:
            return None
        from shapely.geometry import box as shapely_box, mapping
        from shapely.ops import transform as shapely_transform, unary_union

        scene = self.provider.get_scene(date)
        meta = scene.raster
        if meta is None:
            return None
        west, south, east, north = meta.bounds
        res_x = (east - west) / meta.width
        res_y = (north - south) / meta.height
        ps = self.patch_size
        boxes = []
        hr, wr = meta.height // ps, meta.width // ps
        for i in patch_idx:
            r, c = int(i // wr), int(i % wr)
            x0 = west + c * ps * res_x
            x1 = west + (c + 1) * ps * res_x
            y1 = north - r * ps * res_y
            y0 = north - (r + 1) * ps * res_y
            boxes.append(shapely_box(x0, y0, x1, y1))
        geom = unary_union(boxes).buffer(0)
        if geom.is_empty:
            return None
        if meta.crs and not crs_is_lonlat(meta.crs):
            try:
                geom = shapely_transform(
                    lambda xs, ys, _z=None: xy_to_lonlat(meta.crs, xs, ys),
                    geom,
                )
            except Exception as exc:
                log.warning("Could not project region geometry to WGS84 for %s: %s", date, exc)
        return mapping(geom)

    def extract_regions(self, result: DetectionResult) -> List[AnomalyRegion]:
        from scipy import ndimage
        from shapely.geometry import shape as _shape

        if not result.flag.any():
            return []
        scene = self.provider.get_scene(result.date)
        flag_grid = result.flag_grid()
        structure = np.ones((3, 3), dtype=int)
        labeled, ncomp = ndimage.label(flag_grid, structure=structure)
        feats = self.patch_features(result.date, result.field_id)
        ndvi_idx = feats.feature_names.index("ndvi") if "ndvi" in feats.feature_names else None
        lst_idx = feats.feature_names.index("lst") if "lst" in feats.feature_names else None
        vv_idx = feats.feature_names.index("vv") if "vv" in feats.feature_names else None
        vh_idx = feats.feature_names.index("vh") if "vh" in feats.feature_names else None
        vh_vv_idx = feats.feature_names.index("vh_vv") if "vh_vv" in feats.feature_names else None
        field_ids = self._patch_field_ids(result.date)
        fields = {i + 1: f for i, f in enumerate(self.provider.list_fields())}
        phase_ctx = self._phase_context()

        method_keys = list(result.method_ranks.keys())
        regions: List[AnomalyRegion] = []
        flat_flag = result.flag
        for comp in range(1, ncomp + 1):
            comp_cells = np.argwhere(labeled == comp)
            if comp_cells.size == 0:
                continue
            patch_idx = np.array(
                [r * result.grid_shape[1] + c for r, c in comp_cells], dtype=np.int64
            )
            patch_idx = patch_idx[flat_flag[patch_idx]]
            if patch_idx.size < MIN_PATCHES:
                continue
            fids = field_ids[patch_idx]
            fids = fids[fids > 0]
            field_id = int(np.bincount(fids).argmax()) if fids.size else 0
            field_obj = fields.get(field_id)

            scores = (
                result.support[patch_idx]
                if hasattr(result, "support") and result.support is not None
                else result.ensemble[patch_idx]
            )
            finite_scores = scores[np.isfinite(scores)]
            if finite_scores.size == 0:
                continue
            mean_score = float(np.mean(finite_scores))
            max_score = float(np.max(finite_scores))
            agreement = int(np.median(result.agreement[patch_idx]))

            rank_means: Dict[str, float] = {}
            for k in method_keys:
                rv = result.method_ranks[k][patch_idx]
                rv = rv[np.isfinite(rv)]
                if rv.size:
                    rank_means[k] = float(np.mean(rv))
            dominant = max(rank_means, key=rank_means.get) if rank_means else ""
            if dominant == "temporal_deviation":
                dominant_cat = "temporal"
            elif dominant == "spatial_deviation":
                dominant_cat = "spatial"
            else:
                dominant_cat = "spectral"

            stats: Dict[str, Any] = {
                "n_patches": int(patch_idx.size),
                "mean_score": round(mean_score, 4),
                "max_score": round(max_score, 4),
                "sensor_group": scene.sensor_group,
                "sensor": scene.sensor,
                "dominant_method": dominant,
                "dominant_category": dominant_cat,
                "method_rank_means": {k: round(v, 4) for k, v in rank_means.items()},
            }
            if field_obj is not None:
                tau_val = phase_ctx.tau_by_date_field.get((result.date, field_obj.id))
                if tau_val is not None:
                    stats["causal_tau"] = tau_val
                    stats["causal_cycle_index"] = phase_ctx.cycle_by_date_field.get(
                        (result.date, field_obj.id)
                    )
            if ndvi_idx is not None:
                vals = feats.X[patch_idx, ndvi_idx]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    stats["mean_ndvi"] = round(float(np.mean(vals)), 4)
            if lst_idx is not None:
                vals = feats.X[patch_idx, lst_idx]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    stats["mean_lst_k"] = round(float(np.mean(vals)), 2)
            if vv_idx is not None:
                vals = feats.X[patch_idx, vv_idx]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    stats["mean_vv_db"] = round(float(np.mean(vals)), 3)
            if vh_idx is not None:
                vals = feats.X[patch_idx, vh_idx]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    stats["mean_vh_db"] = round(float(np.mean(vals)), 3)
            if vh_vv_idx is not None:
                vals = feats.X[patch_idx, vh_vv_idx]
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    stats["mean_vh_vv_db"] = round(float(np.mean(vals)), 3)
            if field_obj is not None and ("mean_ndvi" in stats or "mean_vv_db" in stats):
                f_idx = next((idx for idx, f in fields.items() if f.id == field_obj.id), None)
                if f_idx is not None:
                    fmask = self.provider.field_mask(result.date)
                    fmask2 = (fmask == f_idx).astype(np.float64)
                    own = M.block_reduce(fmask2, self.patch_size, np.nanmean)[0] >= 0.5
                    if ndvi_idx is not None and "mean_ndvi" in stats:
                        fv = feats.X[own, ndvi_idx]
                        fv = fv[np.isfinite(fv)]
                        if fv.size:
                            fm = float(np.mean(fv))
                            stats["field_mean_ndvi"] = round(fm, 4)
                            stats["delta_ndvi_vs_field"] = round(stats["mean_ndvi"] - fm, 4)
                    if vv_idx is not None and "mean_vv_db" in stats:
                        fv = feats.X[own, vv_idx]
                        fv = fv[np.isfinite(fv)]
                        if fv.size:
                            fm = float(np.mean(fv))
                            stats["field_mean_vv_db"] = round(fm, 3)
                            stats["delta_vv_vs_field"] = round(stats["mean_vv_db"] - fm, 3)

            if result.mode == "temporal" and "trend_slope" in result.method_scores:
                slopes = result.method_scores["trend_slope"][patch_idx]
                slopes = slopes[np.isfinite(slopes)]
                if slopes.size:
                    stats["mean_trend_slope_per_day"] = round(float(np.mean(slopes)), 5)

            if result.mode == "ensemble":
                try:
                    ctx = self.temporal_context(sensor_group=scene.sensor_group)
                    if result.date in ctx.dates:
                        date_i = ctx.dates.index(result.date)
                        sub = ctx.z[: date_i + 1, patch_idx]
                        row_means = np.array([
                            float(np.nanmean(row)) if np.isfinite(row).any() else np.nan
                            for row in sub
                        ])
                        if np.isfinite(row_means).any():
                            worst_i = int(np.nanargmax(row_means))
                            stats["worst_date"] = ctx.dates[worst_i]
                            stats["worst_temporal_z"] = round(float(row_means[worst_i]), 3)
                            stats["temporal_baseline"] = (
                                "Strictly prior clear dates in same causal tau bin or expanding history; scored date excluded"
                            )
                except Exception as exc:
                    log.warning("Could not compute worst_date for %s: %s", result.date, exc)

            geom = self._geometry_for_patches(result.date, patch_idx)
            if geom is None:
                continue
            c = _shape(geom).centroid
            centroid = [float(c.x), float(c.y)]

            regions.append(
                AnomalyRegion(
                    id="",
                    date=result.date,
                    anomaly_type="spectral_anomaly",
                    score=mean_score,
                    confidence=0.0,
                    geometry=geom,
                    centroid=centroid,
                    area_ha=_geojson_area_ha(geom),
                    field_id=field_obj.id if field_obj else None,
                    methods=[k for k, v in rank_means.items() if v >= RANK_FLOOR_HIGH] or ([dominant] if dominant else []),
                    method_agreement=agreement,
                    stats=stats,
                    notes="",
                )
            )
        regions.sort(key=lambda r: r.score, reverse=True)
        return regions

    # ------------------------------------------------------------------ #
    # Canonical regions (all dates) + tracklets + classification
    # ------------------------------------------------------------------ #
    def regions_all(self) -> Dict[str, List[AnomalyRegion]]:
        return self.warm()

    def warm(self) -> Dict[str, List[AnomalyRegion]]:
        with self._warm_lock:
            return self._warm_locked()

    def _warm_locked(self) -> Dict[str, List[AnomalyRegion]]:
        t0 = time.time()
        with self._lock:
            if self._canonical is not None:
                return self._canonical
        payload = self._load_disk_cache()
        if payload is not None:
            canon = {
                d: [AnomalyRegion.from_dict(x) for x in regs]
                for d, regs in payload["regions_by_date"].items()
            }
            self._tracklets = payload.get("tracklets", [])
            with self._lock:
                self._canonical = canon
                self._warmed = True
            log.info(
                "Loaded cached anomaly regions for %d dates (%.1fs)",
                len(canon), time.time() - t0,
            )
            return canon

        dates = self._scorable_scene_dates()
        regions_by_date: Dict[str, List[AnomalyRegion]] = {}
        for i, date in enumerate(dates, 1):
            result = self.detect(date, mode="ensemble")
            regions_by_date[date] = self.extract_regions(result)
            log.info(
                "Detection warm %d/%d: %s -> %d regions",
                i, len(dates), date, len(regions_by_date[date]),
            )
        tracklets = self._build_tracklets(regions_by_date, dates)
        self._assign_ids_and_types(regions_by_date, tracklets, dates)
        with self._lock:
            self._canonical = regions_by_date
            self._tracklets = tracklets
            self._warmed = True
        self._save_disk_cache(regions_by_date, tracklets, dates)
        log.info(
            "Anomaly warm complete: %d regions, %d tracks in %.1fs",
            sum(len(v) for v in regions_by_date.values()), len(tracklets), time.time() - t0,
        )
        return regions_by_date

    def _build_tracklets(
        self, regions_by_date: Dict[str, List[AnomalyRegion]], dates: List[str]
    ) -> List[Dict[str, Any]]:
        tracks: List[Dict[str, Any]] = []
        # Maintain (last_date_idx, track_dict, last_region) so cross-sensor
        # acquisitions or single cloudy dates do not fragment persistent tracks.
        active: List[Tuple[int, Dict[str, Any], AnomalyRegion]] = []
        for date_idx, date in enumerate(dates):
            regs = regions_by_date.get(date, [])
            used: set = set()
            next_active: List[Tuple[int, Dict[str, Any], AnomalyRegion]] = []
            for last_idx, track, prev_reg in active:
                if date_idx - last_idx > TRACKLET_MAX_SCENE_GAP:
                    continue
                best, best_iou = None, IOU_MATCH
                for i, r in enumerate(regs):
                    if i in used:
                        continue
                    if r.field_id != prev_reg.field_id:
                        continue
                    v = _iou(prev_reg.geometry, r.geometry)
                    if v >= best_iou:
                        best, best_iou = i, v
                if best is not None:
                    used.add(best)
                    track["members"].append((date, regs[best]))
                    next_active.append((date_idx, track, regs[best]))
                elif date_idx - last_idx < TRACKLET_MAX_SCENE_GAP:
                    next_active.append((last_idx, track, prev_reg))
            for i, r in enumerate(regs):
                if i in used:
                    continue
                track = {"members": [(date, r)], "field_id": r.field_id}
                tracks.append(track)
                next_active.append((date_idx, track, r))
            active = next_active

        def first_date(t: Dict[str, Any]) -> str:
            return min(m[0] for m in t["members"])

        tracks.sort(key=lambda t: (first_date(t), -(len(t["members"]))))
        total = max(1, len(dates))
        out: List[Dict[str, Any]] = []
        for i, t in enumerate(tracks, 1):
            tid = f"TRK-{i:03d}"
            ds = [m[0] for m in t["members"]]
            best_region = max(t["members"], key=lambda m: m[1].score)[1]
            out.append(
                {
                    "track_id": tid,
                    "field_id": t["field_id"],
                    "dates": ds,
                    "n_dates": len(ds),
                    "persistence": round(len(ds) / total, 3),
                    "first_seen": min(ds),
                    "last_seen": max(ds),
                    "trend_selection_disclosure": TREND_SELECTION_DISCLOSURE,
                    "best_region": best_region.to_dict(),
                }
            )
            for _date, reg in t["members"]:
                reg.track_id = tid
                reg.n_dates = len(ds)
                reg.persistence = round(len(ds) / total, 3)
                reg.first_seen = min(ds)
                reg.last_seen = max(ds)
        return out

    def _assign_ids_and_types(
        self,
        regions_by_date: Dict[str, List[AnomalyRegion]],
        tracklets: List[Dict[str, Any]],
        dates: List[str],
    ) -> None:
        total = max(1, len(dates))
        by_track: Dict[str, List[AnomalyRegion]] = {}
        for regs in regions_by_date.values():
            for reg in regs:
                if reg.track_id:
                    by_track.setdefault(reg.track_id, []).append(reg)
        for _track_id, regs in by_track.items():
            regs_sorted = sorted(regs, key=lambda r: r.date)
            valid_ndvi = [
                r for r in regs_sorted if r.stats.get("delta_ndvi_vs_field") is not None
            ]
            stat_key = "delta_ndvi_vs_field"
            valid_regs = valid_ndvi
            if len(valid_regs) < 2:
                valid_sar = [
                    r for r in regs_sorted if r.stats.get("delta_vv_vs_field") is not None
                ]
                if len(valid_sar) >= 2:
                    valid_regs = valid_sar
                    stat_key = "delta_vv_vs_field"
            if len(valid_regs) < 2:
                continue
            t0 = _doy(valid_regs[0].date)
            xs = np.array([_doy(r.date) - t0 for r in valid_regs], dtype=float)
            ys = np.array([float(r.stats[stat_key]) for r in valid_regs], dtype=float)
            if xs[-1] > 0:
                slope = float(np.polyfit(xs, ys, 1)[0])
                for reg in regs_sorted:
                    reg.stats["track_trend_slope_per_day"] = slope
        for date in sorted(regions_by_date):
            clean_date = (parse_acquisition_date(date) or date).replace("-", "")
            for i, reg in enumerate(regions_by_date[date], 1):
                reg.id = f"AN-{clean_date}-{i:03d}"
                self._classify(reg, total)
        for t in tracklets:
            members = by_track.get(t.get("track_id"), [])
            if members:
                t["best_region"] = max(members, key=lambda r: r.score).to_dict()

    @staticmethod
    def _classify(reg: AnomalyRegion, total_dates: int) -> None:
        stats = reg.stats
        dominant = stats.get("dominant_category", "spectral")
        sensor_group = stats.get("sensor_group", "optical")
        slope_raw = stats.get("track_trend_slope_per_day", stats.get("mean_trend_slope_per_day"))
        slope = float(slope_raw) if slope_raw is not None and np.isfinite(slope_raw) else None
        persistence = reg.persistence or (1.0 / max(1, total_dates))
        score_frac = min(1.0, max(0.0, (reg.score - 0.96) / 0.04))
        agree_frac = min(1.0, reg.method_agreement / 3.0)
        conf = 0.4 * agree_frac + 0.35 * score_frac + 0.25 * min(1.0, persistence * 1.5)
        if reg.method_agreement < 3 and persistence < 0.5:
            conf = min(conf, 0.5)
        reg.confidence = round(float(np.clip(conf, 0.05, 0.98)), 3)
        if reg.confidence < UNCERTAIN_CONF:
            reg.anomaly_type = "uncertain_observation"
            reg.notes = "Low method agreement / weak signal — treat as uncertain."
            return
        if persistence >= PERSISTENT_THR:
            reg.anomaly_type = "persistent_anomaly"
            reg.notes = f"Detected on {reg.n_dates}/{total_dates} acquisition dates."
            return
        if dominant == "temporal" or (slope is not None and slope < -0.0015 and persistence >= 0.2):
            reg.anomaly_type = NDVI_TREND_DEVIATION
            reg.notes = (
                "SAR/optical magnitude or trend deviation within an already-flagged region; "
                "not a phenological-phase diagnosis."
                if sensor_group == "sar"
                else "NDVI magnitude/trend deviation within an already-flagged region; "
                "not a phenological-phase diagnosis."
            )
            return
        if dominant == "spatial":
            reg.anomaly_type = "spatial_anomaly"
            reg.notes = "Local deviation from neighbouring patches."
            return
        reg.anomaly_type = "spectral_anomaly"
        reg.notes = (
            "SAR backscatter response outside the robust field/phase distribution."
            if sensor_group == "sar"
            else "Spectral response outside the robust scene distribution."
        )

    # ------------------------------------------------------------------ #
    # Public query API
    # ------------------------------------------------------------------ #
    def regions_for_date(
        self, date: str, field_id: Optional[str] = None, mode: str = "ensemble"
    ) -> List[AnomalyRegion]:
        canon = self.regions_all()
        if mode == "ensemble" and field_id is None:
            return list(canon.get(date, []))
        if mode == "ensemble":
            return [r for r in canon.get(date, []) if r.field_id == field_id]
        result = self.detect(date, field_id=field_id, mode=mode)
        regs = self.extract_regions(result)
        clean_date = (parse_acquisition_date(date) or date).replace("-", "")
        for i, reg in enumerate(regs, 1):
            reg.id = f"AN-{clean_date}-{mode[:3].upper()}-{i:03d}"
            self._attach_canonical(reg, date)
            self._classify_special(reg, mode)
        return regs

    def temporal_regions(self, field_id: str, dates: Optional[Sequence[str]] = None) -> List[AnomalyRegion]:
        result = self.detect_temporal_field(field_id, dates=dates)
        regs = self.extract_regions(result)
        for i, reg in enumerate(regs, 1):
            reg.id = f"AN-TMP-{field_id}-{i:03d}"
            self._attach_canonical(reg, reg.date, field_id=field_id)
            self._classify_special(reg, "temporal")
        return regs

    def _attach_canonical(self, reg: AnomalyRegion, date: str, field_id: Optional[str] = None) -> None:
        canon = self.regions_all().get(date, [])
        best, best_iou = None, 0.15
        for c in canon:
            if field_id is not None and c.field_id not in (None, field_id):
                continue
            if reg.field_id and c.field_id and reg.field_id != c.field_id:
                continue
            v = _iou(reg.geometry, c.geometry)
            if v > best_iou:
                best, best_iou = c, v
        if best is not None:
            reg.track_id = best.track_id
            reg.persistence = best.persistence
            reg.n_dates = best.n_dates
            reg.first_seen = best.first_seen
            reg.last_seen = best.last_seen
            reg.stats["canonical_id"] = best.id

    def _classify_special(self, reg: AnomalyRegion, mode: str) -> None:
        if reg.confidence == 0.0:
            reg.confidence = round(
                float(np.clip(0.4 * min(1.0, reg.method_agreement / 2.0) + 0.35 * 0.7 + 0.25 * min(1.0, (reg.persistence or 0) * 1.5), 0.05, 0.98)),
                3,
            )
        if reg.confidence < UNCERTAIN_CONF:
            reg.anomaly_type = "uncertain_observation"
        elif reg.persistence >= PERSISTENT_THR:
            reg.anomaly_type = "persistent_anomaly"
        elif mode == "temporal":
            reg.anomaly_type = NDVI_TREND_DEVIATION
        elif mode == "spatial":
            reg.anomaly_type = "spatial_anomaly"
        else:
            reg.anomaly_type = "spectral_anomaly"

    def tracklets(self) -> List[Dict[str, Any]]:
        self.regions_all()
        return list(self._tracklets or [])

    def summary(self) -> Dict[str, Any]:
        canon = self.regions_all()
        by_type: Dict[str, int] = {}
        by_date: Dict[str, int] = {}
        n = 0
        for d, regs in canon.items():
            by_date[d] = len(regs)
            for r in regs:
                n += 1
                by_type[r.anomaly_type] = by_type.get(r.anomaly_type, 0) + 1
        return {
            "total_regions": n,
            "by_type": by_type,
            "by_date": by_date,
            "n_tracks": len(self._tracklets or []),
            "persistent_tracks": sum(
                1 for t in (self._tracklets or []) if t["persistence"] >= PERSISTENT_THR
            ),
        }

    def summary_for(self, result: DetectionResult) -> Dict[str, Any]:
        valid = int(result.valid.sum())
        flags = int(result.flag.sum())
        scores = result.ensemble[result.valid & np.isfinite(result.ensemble)] if valid else np.array([])
        return {
            "date": result.date,
            "mode": result.mode,
            "valid_patches": valid,
            "flagged_patches": flags,
            "flagged_fraction": round(flags / valid, 4) if valid > 0 else None,
            "score_median": round(float(np.median(scores)), 4) if scores.size else None,
            "score_p99": round(float(np.percentile(scores, 99)), 4) if scores.size else None,
            "methods": sorted(result.method_scores.keys()),
        }

    def field_band_stats(self, date: str, field_id: str, band: str) -> Dict[str, float]:
        rec: Dict[str, Any] = {}
        arr = self.provider.read_band(date, band, record=rec)
        if rec.get("quarantined"):
            return {}
        mask = self.provider.field_mask(date) == self._field_number(field_id)
        v = arr[mask & np.isfinite(arr)]
        if v.size == 0:
            return {}
        return {
            "min": float(np.percentile(v, 1)),
            "q25": float(np.percentile(v, 25)),
            "median": float(np.median(v)),
            "q75": float(np.percentile(v, 75)),
            "max": float(np.percentile(v, 99)),
            "mad": float(np.median(np.abs(v - np.median(v)))),
            "n": int(v.size),
        }

    def _field_number(self, field_id: str) -> int:
        fields = self.provider.list_fields()
        for i, f in enumerate(fields, 1):
            if f.id == field_id:
                return i
        raise KeyError(f"unknown field: {field_id}")

    def field_timeseries(
        self,
        field_id: str,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        *,
        blind: bool = False,
    ) -> List[Dict[str, Any]]:
        """Per-date optical + SAR statistics (and anomaly counts unless blind)."""
        dates = filter_scene_dates(self.provider.scene_dates(), date_from=date_from, date_to=date_to)
        fl = self.provider.list_fields()
        num = next((i + 1 for i, f in enumerate(fl) if f.id == field_id), None)
        if num is None:
            raise KeyError(f"Unknown field id: {field_id}")
        canon = {} if blind else self.regions_all()
        target_bands = ("ndvi", "ndmi", "ndre", "vv", "vh", "vh_vv")

        def _field_ts_date(d: str) -> Dict[str, Any]:
            scene = self.provider.get_scene(d)
            row: Dict[str, Any] = {
                "date": d,
                "acquisition_date": scene.acquisition_date,
                "sensor": scene.sensor,
                "sensor_group": scene.sensor_group,
            }
            try:
                fm = self.provider.field_mask(d)
                valid = self.provider.qa_valid_mask(d)
                sel = (fm == num) & valid
                present = [b for b in target_bands if b in scene.bands]
                recs: Dict[str, Dict[str, Any]] = {}
                band_arrays: Dict[str, np.ndarray] = {}
                if present and sel.any():
                    fr, fc = np.nonzero(sel)
                    r0, r1 = int(fr.min()), int(fr.max()) + 1
                    c0, c1 = int(fc.min()), int(fc.max()) + 1
                    window = (r0, c0, r1 - r0, c1 - c0)
                    local_sel = sel[r0:r1, c0:c1]
                    band_arrays = call_read_bands(
                        self.provider,
                        d,
                        present,
                        window=window,
                        records=recs,
                        max_workers=1,
                    )
                else:
                    local_sel = None

                def _stats_for(band: str) -> Dict[str, Any]:
                    if local_sel is None or band not in band_arrays:
                        return {"median": None, "mad": None}
                    vals = band_arrays[band][local_sel]
                    fin = vals[np.isfinite(vals)]
                    if fin.size == 0:
                        return {"median": None, "mad": None}
                    med = float(np.median(fin))
                    mad = float(np.median(np.abs(fin - med)))
                    return {"median": round(med, 5), "mad": round(mad, 5)}

                if "ndvi" in scene.bands:
                    st = _stats_for("ndvi")
                    row["ndvi_median"] = st["median"]
                    row["ndvi_mad"] = st["mad"]
                else:
                    row["ndvi_median"] = None
                    row["ndvi_mad"] = None
                if "ndmi" in scene.bands:
                    row["ndmi_median"] = _stats_for("ndmi")["median"]
                if "ndre" in scene.bands:
                    row["ndre_median"] = _stats_for("ndre")["median"]
                for sb in ("vv", "vh", "vh_vv"):
                    if sb in scene.bands:
                        row[f"{sb}_median"] = _stats_for(sb)["median"]
            except Exception as exc:
                row["error"] = str(exc)
            if not blind:
                regs = [r for r in canon.get(d, []) if r.field_id == field_id]
                row["anomaly_regions"] = len(regs)
                row["anomaly_types"] = sorted({r.anomaly_type for r in regs})
                row["max_anomaly_score"] = max((r.score for r in regs), default=None)
            return row

        return parallel_map_ordered(
            _field_ts_date,
            dates,
            max_workers=getattr(self.provider, "io_max_workers", None),
        )

    def compare_field_dates(
        self, field_id: str, date_a: Optional[str], date_b: Optional[str]
    ) -> Dict[str, Any]:
        dates = self._scorable_scene_dates() or self.provider.scene_dates()
        if date_a is None or date_b is None:
            if len(dates) < 2:
                return {"ok": False, "error": "not enough dates to compare"}
            if date_b is None:
                date_b = dates[-1]
            if date_a is None:
                earlier = [d for d in dates if d < date_b]
                date_a = earlier[-1] if earlier else dates[0]
        ts = {r["date"]: r for r in self.field_timeseries(field_id)}
        a, b = ts.get(date_a), ts.get(date_b)
        if a is None or b is None:
            return {"ok": False, "error": "date outside available range", "date_a": date_a, "date_b": date_b}

        def delta(key: str) -> Optional[float]:
            va, vb = a.get(key), b.get(key)
            if va is None or vb is None:
                return None
            return round(float(vb) - float(va), 5)

        return {
            "field_id": field_id,
            "date_a": date_a,
            "date_b": date_b,
            "ndvi_median_a": a.get("ndvi_median"),
            "ndvi_median_b": b.get("ndvi_median"),
            "ndvi_delta": delta("ndvi_median"),
            "ndmi_median_a": a.get("ndmi_median"),
            "ndmi_median_b": b.get("ndmi_median"),
            "ndmi_delta": delta("ndmi_median"),
            "vv_median_a": a.get("vv_median"),
            "vv_median_b": b.get("vv_median"),
            "vv_delta": delta("vv_median"),
            "vh_median_a": a.get("vh_median"),
            "vh_median_b": b.get("vh_median"),
            "vh_delta": delta("vh_median"),
            "anomaly_regions_a": a.get("anomaly_regions"),
            "anomaly_regions_b": b.get("anomaly_regions"),
            "anomaly_types_a": a.get("anomaly_types"),
            "anomaly_types_b": b.get("anomaly_types"),
        }

    def spatial_analysis(
        self, date: str, field_id: Optional[str] = None, top_n: int = 8
    ) -> Dict[str, Any]:
        feats = self.patch_features(date, field_id=field_id)
        names = feats.feature_names
        channel = _primary_feature_name(names)
        if channel is None or not feats.valid.any():
            return {"date": date, "top_patches": [], "note": "no valid patches"}
        vals = feats.X[:, names.index(channel)]
        grid = np.full(feats.grid_shape, np.nan, dtype=np.float64)
        rows, cols = feats.patch_rc[:, 0], feats.patch_rc[:, 1]
        grid[rows, cols] = np.where(feats.valid, vals, np.nan)
        g = M.spatial_deviation_scores(grid)
        raw = g[rows, cols]
        sr = M.percentile_rank(raw, feats.valid)
        fids = self._patch_field_ids(date)
        field_by_num = {i + 1: f.id for i, f in enumerate(self.provider.list_fields())}
        score_sort = np.where(feats.valid & np.isfinite(sr), sr, -1.0)
        order = np.argsort(-score_sort)
        picked = []
        for i in order:
            if len(picked) >= top_n:
                break
            if not (feats.valid[i] and np.isfinite(sr[i])):
                continue
            fid = field_by_num.get(int(fids[i])) if fids[i] > 0 else None
            if field_id and fid != field_id:
                continue
            entry = {
                "row": int(rows[i]),
                "col": int(cols[i]),
                "spatial_rank": round(float(sr[i]), 4),
                "field_id": fid,
                "channel": channel,
            }
            entry[channel] = round(float(vals[i]), 4) if np.isfinite(vals[i]) else None
            if channel != "ndvi":
                entry["ndvi"] = None
            picked.append(entry)
        return {
            "date": date,
            "field_id": field_id,
            "channel": channel,
            "top_patches": picked,
            "interpretation": (
                "High spatial_rank = patch differs sharply from its neighbours "
                "(edge/texture effects included — verify visually before concluding)."
            ),
        }

    def find_region(self, region_id: str) -> Optional[AnomalyRegion]:
        for regs in self.regions_all().values():
            for r in regs:
                if r.id == region_id:
                    return r
        return None

    # ------------------------------------------------------------------ #
    # Disk cache (includes full config & hyper-parameters)
    # ------------------------------------------------------------------ #
    def fingerprint(self) -> str:
        m = getattr(self.provider, "manifest", None)
        if m:
            source = json.dumps(m, sort_keys=True)
        else:
            parts = []
            for s in self.provider.list_scenes():
                parts.append(s.date + "|" + ",".join(sorted(s.bands)))
            source = "|".join(parts)
        hp = json.dumps(
            {
                "version": DETECTION_CACHE_VERSION,
                "patch_size": self.patch_size,
                "seed": self.seed,
                "mode_thresholds": MODE_THRESHOLDS,
                "z_gate": Z_GATE,
                "temporal_floor": TEMPORAL_FLOOR,
                "min_field_frac": MIN_FIELD_FRAC,
                "qa_filter_mode": getattr(self.provider, "qa_filter_mode", None),
                "qa_convention": getattr(self.provider, "qa_convention_override", None),
            },
            sort_keys=True,
        )
        payload = f"{hp}|{source}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def _cache_path(self) -> Optional[Path]:
        if not self.cache_dir:
            return None
        return Path(self.cache_dir) / "anomaly_cache.json"

    def _load_disk_cache(self) -> Optional[Dict[str, Any]]:
        path = self._cache_path()
        if path is None or not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None
        if payload.get("fingerprint") != self.fingerprint():
            log.info("Anomaly cache fingerprint mismatch -> recomputing")
            return None
        return payload

    def _save_disk_cache(
        self,
        regions_by_date: Dict[str, List[AnomalyRegion]],
        tracklets: List[Dict[str, Any]],
        dates: List[str],
    ) -> None:
        path = self._cache_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "fingerprint": self.fingerprint(),
                "computed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "total_dates": len(dates),
                "regions_by_date": {
                    d: [r.to_dict() for r in regs] for d, regs in regions_by_date.items()
                },
                "tracklets": tracklets,
                "summary": {
                    "n_regions": sum(len(v) for v in regions_by_date.values()),
                    "n_tracks": len(tracklets),
                },
            }
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            tmp.replace(path)
        except OSError as exc:
            log.warning("Could not write anomaly cache: %s", exc)

    def invalidate(self) -> None:
        with self._lock:
            self._features.clear()
            self._results.clear()
            self._temporal = None
            self._temporal_by_group.clear()
            self._phase = None
            self._field_summary_cache.clear()
            self._canonical = None
            self._tracklets = None
            self._warmed = False
        path = self._cache_path()
        if path and path.exists():
            try:
                path.unlink()
            except OSError as exc:
                log.warning("Failed to remove anomaly cache %s: %s", path, exc)
                raise
