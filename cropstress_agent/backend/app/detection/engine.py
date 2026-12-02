"""Anomaly detection engine: features -> methods -> regions -> tracklets.

CPU-only, deterministic (fixed seed), windowed/lazy raster access through the
provider. Detection is deliberately kept separate from causal attribution:
results describe *patterns* (spectral / temporal / spatial / persistent /
uncertain), never crop-stress causes.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..logging_conf import get_logger
from ..providers.base import GeoDataProvider, ProviderError
from . import methods as M
from .models import (
    AnomalyRegion,
    DetectionResult,
    METHOD_NAMES,
    NDVI_TREND_DEVIATION,
    PatchFeatures,
    TREND_SELECTION_DISCLOSURE,
)

log = get_logger("detection")

# Detection hyper-parameters (tuned for the synthetic demo; exposed for tests)
# mode -> (rank_floor, min_agreement): a patch must rank above the floor in at
# least min_agreement methods. Agreement voting is used instead of a hard
# mean-rank cut because temporal/spatial/spectral methods measure different
# properties and dilute each other in a plain average.
MODE_THRESHOLDS = {
    "ensemble": (0.97, 3),
    "spectral": (0.97, 2),
    "temporal": (0.985, 1),
    "spatial": (0.985, 1),
}
RANK_FLOOR_HIGH = 0.97
Z_GATE = 4.5            # minimum robust field-normalized z (magnitude gate)
TEMPORAL_FLOOR = 0.975  # decisive temporal-deviation rank
SPATIAL_FLOOR = 0.975   # decisive spatial-deviation rank
MIN_PATCHES = 3
MIN_VALID_FRAC = 0.9
MIN_QA_FRAC = 1.0
# Patches must be fully inside a field: field-edge mixtures are excluded
# because they blend field and background spectra (not crop anomalies).
MIN_FIELD_FRAC = 0.95
PATCH_SIZE = 8
IOU_MATCH = 0.18
UNCERTAIN_CONF = 0.42
PERSISTENT_THR = 0.75
DETECTION_CACHE_VERSION = "causal-qa-v2"

FEATURE_ORDER = ("red", "green", "blue", "nir", "swir1", "swir2", "ndvi", "ndmi", "lst")
SPECTRAL_METHODS = ("robust_zscore", "isolation_forest", "local_outlier_factor", "robust_mahalanobis")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _doy(date_str: str) -> int:
    return datetime.strptime(date_str, "%Y-%m-%d").timetuple().tm_yday


def _geojson_area_ha(geom: Dict[str, Any]) -> float:
    from shapely.geometry import shape

    shp = shape(geom)
    cy = shp.centroid.y
    m_per_deg2 = (111_320.0 ** 2) * max(0.05, float(np.cos(np.deg2rad(cy))))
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
    valid_dates: np.ndarray          # (D,) bool; true only for QA-clear scenes
    date_quality: List[Dict[str, Any]]  # provider QA records, incl. unknown/flagged
    ndvi_series: np.ndarray          # (D, P)
    z: np.ndarray                    # (D, P), NaN where the causal score is absent
    history_n: np.ndarray            # (D, P) finite past observations in each baseline
    slopes: np.ndarray               # (P,) retrospective trend; disclosure added to reports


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
        self._features: Dict[str, PatchFeatures] = {}
        self._results: Dict[Tuple[str, str, Optional[str]], DetectionResult] = {}
        self._temporal: Optional[_TemporalContext] = None
        self._canonical: Optional[Dict[str, List[AnomalyRegion]]] = None
        self._tracklets: Optional[List[Dict[str, Any]]] = None
        self._warmed = False
        self._field_ids_cache: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ #
    # Scene arrays / patch features
    # ------------------------------------------------------------------ #
    def _scene_arrays(self, date: str) -> Dict[str, np.ndarray]:
        scene = self.provider.get_scene(date)
        out: Dict[str, np.ndarray] = {}
        for band in ("red", "green", "blue", "nir", "swir1", "swir2", "lst"):
            if band in scene.bands:
                out[band] = self.provider.read_band(date, band)
        # Derived indices — computed locally when the file is absent.
        if "ndvi" in scene.bands:
            out["ndvi"] = self.provider.read_band(date, "ndvi")
        elif "nir" in out and "red" in out:
            denom = out["nir"] + out["red"]
            out["ndvi"] = np.where(np.abs(denom) > 1e-6, (out["nir"] - out["red"]) / denom, np.nan)
        if "ndmi" in scene.bands:
            out["ndmi"] = self.provider.read_band(date, "ndmi")
        elif "nir" in out and "swir1" in out:
            denom = out["nir"] + out["swir1"]
            out["ndmi"] = np.where(np.abs(denom) > 1e-6, (out["nir"] - out["swir1"]) / denom, np.nan)
        # Quality mask: provider-decoded QA validity (convention-aware —
        # Landsat C2 QA_PIXEL is a bitmask, the demo band is categorical; the
        # engine must never assume one convention for the other).
        clear = self.provider.qa_valid_mask(date)
        water = self.provider.qa_water_mask(date)
        if "ndvi" in out and clear.shape != out["ndvi"].shape:  # defensive
            clear = np.ones_like(out["ndvi"], dtype=bool)
            water = np.zeros_like(clear, dtype=bool)
        out["_clear"] = clear
        out["_water"] = water
        return out

    def patch_features(self, date: str, field_id: Optional[str] = None) -> PatchFeatures:
        key = date if field_id is None else f"{date}:{field_id}"
        with self._lock:
            if key in self._features:
                return self._features[key]
        arrays = self._scene_arrays(date)
        ndvi = arrays.get("ndvi")
        if ndvi is None:
            raise ProviderError(f"Scene {date} has no NDVI and cannot derive it (missing red/nir)")
        h, w = ndvi.shape
        ps = self.patch_size
        hr, wr = h // ps, w // ps

        clear = arrays.get("_clear")
        qa_frac = M.block_reduce(clear.astype(np.float64), ps, np.nanmean)[0] if clear is not None else np.ones(hr * wr)

        feat_names: List[str] = []
        cols: List[np.ndarray] = []
        ndvi_frac = None
        for name in FEATURE_ORDER:
            if name not in arrays:
                continue
            vals, frac = M.block_reduce(arrays[name], ps, np.nanmean)
            if name == "ndvi":
                ndvi_frac = frac
            feat_names.append(name)
            cols.append(vals)
        X = np.column_stack(cols) if cols else np.zeros((hr * wr, 0))

        valid = np.ones(hr * wr, dtype=bool)
        if ndvi_frac is not None:
            valid &= ndvi_frac >= MIN_VALID_FRAC
        valid &= qa_frac >= MIN_QA_FRAC
        # Restrict detection to interior agricultural patches (>=75% field
        # cover) — field-edge mixtures are excluded on purpose.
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
            # additionally restrict to one field
            idx = None
            for i, f in enumerate(self.provider.list_fields()):
                if f.id == field_id:
                    idx = i + 1
                    break
            if idx is None:
                raise KeyError(f"Unknown field id: {field_id}")
            field_patch = field_frac >= 0.5  # majority field pixels
            # majority of patch pixels belong to this field
            fmask2 = (fmask == idx).astype(np.float64)
            own = M.block_reduce(fmask2, ps, np.nanmean)[0] >= 0.5
            feats.valid = feats.valid & own
            feats.X[~feats.valid] = np.nan
        with self._lock:
            if len(self._features) > 24:
                self._features.clear()
            self._features[key] = feats
        return feats

    # ------------------------------------------------------------------ #
    # Temporal context (all dates)
    # ------------------------------------------------------------------ #
    def temporal_context(self) -> _TemporalContext:
        with self._lock:
            if self._temporal is not None:
                return self._temporal
        scenes = self.provider.list_scenes()
        dates = [s.date for s in scenes]
        if not dates:
            raise ProviderError("No scenes available for temporal analysis")
        first = self.patch_features(dates[0])
        p = first.n_patches
        series = np.full((len(dates), p), np.nan)
        valid_dates = np.zeros(len(dates), dtype=bool)
        date_quality: List[Dict[str, Any]] = []
        for i, d in enumerate(dates):
            f = self.patch_features(d)
            if f.n_patches != p:
                raise ProviderError(
                    f"Scene {d} patch grid {f.grid_shape} differs from {first.grid_shape}; "
                    "temporal analysis requires aligned scenes."
                )
            ndvi_idx = f.feature_names.index("ndvi") if "ndvi" in f.feature_names else None
            if ndvi_idx is not None:
                series[i] = f.X[:, ndvi_idx]
            try:
                quality = dict(self.provider.qa_summary(d))
            except Exception as exc:  # QA failure is unknown, never clear
                quality = {
                    "temporal_validity": "unknown",
                    "valid_fraction": None,
                    "cloud_fraction": None,
                    "cloud_fraction_source": None,
                    "reason": f"QA summary unavailable: {type(exc).__name__}: {exc}"[:400],
                }
            quality["date"] = d
            if ndvi_idx is None:
                quality["temporal_validity"] = "flagged"
                quality["reason"] = "NDVI unavailable"
            date_quality.append(quality)
            valid_dates[i] = quality.get("temporal_validity") == "clear"

        # Causal expanding baseline: score row i only against QA-clear rows < i.
        # No same-date seasonal median and no future acquisition can enter.
        z, history_n = M.causal_temporal_deviation_scores(series, valid_dates)
        doys = np.array([_doy(d) for d in dates], dtype=np.float64)
        slope_series = np.where(valid_dates[:, None], series, np.nan)
        slopes = M.temporal_trend_slopes(slope_series, doys)
        ctx = _TemporalContext(
            dates=dates,
            valid_dates=valid_dates,
            date_quality=date_quality,
            ndvi_series=series,
            z=z,
            history_n=history_n,
            slopes=slopes,
        )
        with self._lock:
            self._temporal = ctx
        return ctx

    # ------------------------------------------------------------------ #
    # Detection
    # ------------------------------------------------------------------ #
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

        feats = self.patch_features(date, field_id)
        X, valid = feats.X, feats.valid
        n = feats.n_patches
        raw: Dict[str, np.ndarray] = {}
        ranks: Dict[str, np.ndarray] = {}
        method_provenance: Dict[str, Dict[str, Any]] = {}

        if mode in ("ensemble", "spectral"):
            # Spectral methods run on per-field normalized features so natural
            # between-field differences are not treated as anomalies.
            Xs = self._field_normalize(X, self._patch_field_ids(date), valid)
            raw["robust_zscore"] = M.robust_zscore(Xs, valid)
            method_provenance["robust_zscore"] = {
                "method": "robust_zscore",
                "estimator": "median_mad",
                "fallback": None,
                "reason": None,
            }
            raw["isolation_forest"] = M.isolation_forest_scores(Xs, seed=self.seed)
            method_provenance["isolation_forest"] = {
                "method": "isolation_forest",
                "estimator": "isolation_forest",
                "fallback": None,
                "reason": None,
            }
            raw["local_outlier_factor"], method_provenance["local_outlier_factor"] = (
                M.lof_scores(Xs, seed=self.seed)
            )
            raw["robust_mahalanobis"], method_provenance["robust_mahalanobis"] = (
                M.robust_mahalanobis_scores(Xs, seed=self.seed)
            )
            for name in list(raw):
                ranks[name] = M.percentile_rank(raw[name], valid)
        if mode in ("ensemble", "temporal"):
            ctx = self.temporal_context()
            di = ctx.dates.index(date) if date in ctx.dates else None
            temporal_reason: Optional[str] = None
            if di is None:
                raw["temporal_deviation"] = np.full(n, np.nan)
                temporal_reason = "date absent from temporal context"
            else:
                raw["temporal_deviation"] = ctx.z[di].copy()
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
                "estimator": "causal_expanding_median_mad" if temporal_reason is None else "absent",
                "fallback": None if temporal_reason is None else "absent",
                "reason": temporal_reason,
                "baseline": "QA-clear dates strictly before scored date",
                "scored_date_excluded": True,
            }
        if mode in ("ensemble", "spatial"):
            ndvi_idx = feats.feature_names.index("ndvi") if "ndvi" in feats.feature_names else None
            if ndvi_idx is None:
                raw["spatial_deviation"] = np.zeros(n)
            else:
                grid = self._ndvi_grid(feats, X)
                g = M.spatial_deviation_scores(grid)
                raw["spatial_deviation"] = g[feats.patch_rc[:, 0], feats.patch_rc[:, 1]]
            ranks["spatial_deviation"] = M.percentile_rank(raw["spatial_deviation"], valid)
            method_provenance["spatial_deviation"] = {
                "method": "spatial_deviation",
                "estimator": "neighbor_ring_robust_zscore",
                "fallback": "zero_scores" if ndvi_idx is None else None,
                "reason": "NDVI unavailable" if ndvi_idx is None else None,
            }

        ensemble = np.zeros(n)
        if ranks:
            ensemble = np.mean(np.vstack([r for r in ranks.values()]), axis=0)
        ensemble = np.where(valid, ensemble, 0.0)
        rank_floor, agree_thr = MODE_THRESHOLDS[mode]
        agreement = np.zeros(n, dtype=np.int32)
        for r in ranks.values():
            agreement += (r >= rank_floor) & valid
        # Support score: mean rank over the methods that agree (>= floor);
        # falls back to the plain ensemble when nothing agrees.
        stack = np.vstack([r for r in ranks.values()]) if ranks else np.zeros((1, n))
        high = np.where(stack >= rank_floor, stack, np.nan)
        with np.errstate(invalid="ignore"):
            support = np.nanmean(high, axis=0)
        support = np.where(np.isfinite(support), support, ensemble)
        support = np.where(valid, support, 0.0)
        threshold = rank_floor

        # ---- Group-wise flag rule ---------------------------------------
        # A patch is flagged when, on top of a minimum spectral magnitude
        # (robust field-normalized z), EITHER the spectral group agrees
        # (>=2 of z/iforest/lof/mahalanobis above the rank floor) OR the
        # temporal or spatial method alone is decisively extreme.
        zmax = raw.get("robust_zscore", np.zeros(n))
        if mode in ("ensemble", "spectral"):
            spectral_agree = np.zeros(n, dtype=np.int32)
            for name in SPECTRAL_METHODS:
                if name in ranks:
                    spectral_agree += (ranks[name] >= RANK_FLOOR_HIGH) & valid
            flag = valid & (zmax >= Z_GATE) & (spectral_agree >= 2)
            if mode == "ensemble":
                # Temporal path: decisive deviation from the field's own
                # seasonal profile, still requiring spectral magnitude.
                # (A standalone spatial path is deliberately NOT used for
                # flagging: sharp texture noise dominates it; spatial ranks
                # remain available for classification and reporting.)
                temp_ok = ranks.get("temporal_deviation", np.zeros(n)) >= TEMPORAL_FLOOR
                flag = flag | (valid & (zmax >= Z_GATE) & temp_ok)
        else:
            flag = valid & (agreement >= agree_thr) & (support >= threshold)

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

    def _ndvi_grid(self, feats: PatchFeatures, X: np.ndarray) -> np.ndarray:
        idx = feats.feature_names.index("ndvi")
        grid = np.full(feats.grid_shape, np.nan)
        grid[feats.patch_rc[:, 0], feats.patch_rc[:, 1]] = X[:, idx]
        return grid

    def detect_temporal_field(
        self, field_id: str, dates: Optional[Sequence[str]] = None
    ) -> DetectionResult:
        """Field-level temporal deviation: max robust z across dates."""
        ctx = self.temporal_context()
        feats_list = [self.patch_features(d, field_id=field_id) for d in ctx.dates]
        p = feats_list[0].n_patches
        valid = feats_list[0].valid.copy()
        z = ctx.z.copy()
        z[:, ~valid] = np.nan
        if dates:
            keep = np.array([d in set(dates) for d in ctx.dates])
            z_selected = z[keep]
            date_order = [d for d in ctx.dates if d in set(dates)]
        else:
            z_selected = z
            date_order = ctx.dates
        if len(z_selected):
            finite_any = np.isfinite(z_selected).any(axis=0)
            safe = np.where(np.isfinite(z_selected), z_selected, -np.inf)
            tmax = safe.max(axis=0)
            tmax[~finite_any] = np.nan
            worst = safe.argmax(axis=0)
        else:
            tmax = np.full(p, np.nan)
            worst = np.zeros(p, dtype=int)
        rank = M.percentile_rank(tmax, valid)
        rank_floor_t, _ = MODE_THRESHOLDS["temporal"]
        flag = valid & (rank >= rank_floor_t)
        # pick the date where flagged patches are strongest (for reporting)
        if flag.any() and len(z_selected):
            means = [
                float(np.nanmean(z_selected[i][flag]))
                if np.isfinite(z_selected[i][flag]).any()
                else -np.inf
                for i in range(z_selected.shape[0])
            ]
            worst_date_idx = int(np.argmax(means))
        else:
            finite_tmax = np.where(np.isfinite(tmax), tmax, -np.inf)
            worst_date_idx = int(np.argmax(finite_tmax)) if tmax.size else 0
        worst_date = date_order[worst_date_idx] if worst_date_idx < len(date_order) else ctx.dates[0]
        slopes = ctx.slopes.copy()
        slopes[~valid] = 0.0
        return DetectionResult(
            date=worst_date,
            mode="temporal",
            field_id=field_id,
            patch_size=feats_list[0].patch_size,
            grid_shape=feats_list[0].grid_shape,
            feature_names=feats_list[0].feature_names,
            method_scores={"temporal_deviation": tmax, "trend_slope": slopes},
            method_ranks={"temporal_deviation": rank},
            ensemble=np.where(valid, rank, 0.0),
            support=np.where(valid, rank, 0.0),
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
        """Robust per-field normalization of patch features.

        Removes field-level offsets (crop type, soil background, management)
        so spectral methods flag patches unusual *relative to their own field*:
        smooth intra-field gradients stay normal, sharp departures stand out.
        """
        Xn = np.asarray(X, dtype=np.float64).copy()
        eps = 1e-9
        for fid in np.unique(field_ids):
            if fid == 0:
                continue
            m = (field_ids == fid) & valid
            if int(m.sum()) < 8:
                continue
            sub = X[m]
            med = np.nanmedian(sub, axis=0)
            mad = np.nanmedian(np.abs(sub - med), axis=0)
            scale = 1.4826 * mad
            with np.errstate(invalid="ignore"):
                std = np.nanstd(sub, axis=0)
            scale = np.where(np.isfinite(scale) & (scale > eps), scale, std + eps)
            scale = np.where(np.isfinite(scale) & (scale > eps), scale, 1.0)
            Xn[m] = (sub - med) / scale
        Xn[~valid] = np.nan
        return Xn

    def _patch_field_ids(self, date: str) -> np.ndarray:
        """Majority field id per patch (0 = background), cached per date."""
        with self._lock:
            cached = self._field_ids_cache.get(date)
        if cached is not None:
            return cached
        fmask = self.provider.field_mask(date)
        ps = self.patch_size
        h, w = fmask.shape
        hr, wr = h // ps, w // ps
        out = np.zeros(hr * wr, dtype=np.int32)
        # majority vote per patch via bincount on the largest field present
        cropped = fmask[: hr * ps, : wr * ps].reshape(hr, ps, wr, ps).transpose(0, 2, 1, 3).reshape(hr * wr, ps * ps)
        for i in range(hr * wr):
            vals = cropped[i]
            vals = vals[vals > 0]
            if vals.size == 0:
                continue
            out[i] = np.bincount(vals.astype(np.int64)).argmax()
        with self._lock:
            if len(self._field_ids_cache) > 16:
                self._field_ids_cache.clear()
            self._field_ids_cache[date] = out
        return out

    def _geometry_for_patches(self, date: str, patch_idx: np.ndarray) -> Optional[Dict[str, Any]]:
        if patch_idx.size == 0:
            return None
        from shapely.geometry import box as shapely_box
        from shapely.ops import unary_union

        scene = self.provider.get_scene(date)
        meta = scene.raster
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
        from shapely.geometry import mapping

        return mapping(geom)

    def extract_regions(self, result: DetectionResult) -> List[AnomalyRegion]:
        from scipy import ndimage

        if not result.flag.any():
            return []
        flag_grid = result.flag_grid()
        structure = np.ones((3, 3), dtype=int)
        labeled, ncomp = ndimage.label(flag_grid, structure=structure)
        feats = self.patch_features(result.date, result.field_id)
        ndvi_idx = feats.feature_names.index("ndvi") if "ndvi" in feats.feature_names else None
        lst_idx = feats.feature_names.index("lst") if "lst" in feats.feature_names else None
        field_ids = self._patch_field_ids(result.date)
        fields = {i + 1: f for i, f in enumerate(self.provider.list_fields())}
        scene = self.provider.get_scene(result.date)

        # per-region method rank means (for dominance classification)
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
            # field majority
            fids = field_ids[patch_idx]
            fids = fids[fids > 0]
            field_id = int(np.bincount(fids).argmax()) if fids.size else 0
            field_obj = fields.get(field_id)

            scores = result.support[patch_idx] if hasattr(result, "support") and result.support is not None else result.ensemble[patch_idx]
            mean_score = float(np.mean(scores))
            max_score = float(np.max(scores))
            agreement = int(np.median(result.agreement[patch_idx]))

            rank_means = {
                k: float(np.mean(result.method_ranks[k][patch_idx])) for k in method_keys
            }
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
                "dominant_method": dominant,
                "dominant_category": dominant_cat,
                "method_rank_means": {k: round(v, 4) for k, v in rank_means.items()},
            }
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
            if field_obj is not None and "mean_ndvi" in stats:
                # field mean ndvi from valid patches of that field
                f_idx = None
                for i, f in enumerate(fields.values()):
                    if f.id == field_obj.id:
                        f_idx = i + 1
                        break
                if f_idx is not None and ndvi_idx is not None:
                    fmask = self.provider.field_mask(result.date)
                    ps = self.patch_size
                    fmask2 = (fmask == f_idx).astype(np.float64)
                    own = M.block_reduce(fmask2, ps, np.nanmean)[0] >= 0.5
                    fv = feats.X[own, ndvi_idx]
                    fv = fv[np.isfinite(fv)]
                    if fv.size:
                        fm = float(np.mean(fv))
                        stats["field_mean_ndvi"] = round(fm, 4)
                        stats["delta_ndvi_vs_field"] = round(stats["mean_ndvi"] - fm, 4)
            # temporal extras
            if result.mode == "temporal" and "trend_slope" in result.method_scores:
                slopes = result.method_scores["trend_slope"][patch_idx]
                slopes = slopes[np.isfinite(slopes)]
                if slopes.size:
                    stats["mean_trend_slope_per_day"] = round(float(np.mean(slopes)), 5)
            if result.mode == "ensemble":
                # worst date per patch from temporal context
                try:
                    ctx = self.temporal_context()
                    date_i = ctx.dates.index(result.date)
                    sub = ctx.z[: date_i + 1, patch_idx]  # causal rows only
                    row_means = np.array([
                        float(np.nanmean(row)) if np.isfinite(row).any() else np.nan
                        for row in sub
                    ])
                    if np.isfinite(row_means).any():
                        worst_i = int(np.nanargmax(row_means))
                        stats["worst_date"] = ctx.dates[worst_i]
                        stats["worst_temporal_z"] = round(float(row_means[worst_i]), 3)
                        stats["temporal_baseline"] = (
                            "QA-clear dates strictly before each scored date; scored date excluded"
                        )
                except Exception:
                    pass

            geom = self._geometry_for_patches(result.date, patch_idx)
            if geom is None:
                continue
            centroid = [
                float(np.mean([geom["coordinates"][0][i][0] for i in range(len(geom["coordinates"][0]))])),
                float(np.mean([geom["coordinates"][0][i][1] for i in range(len(geom["coordinates"][0]))])),
            ]
            try:
                from shapely.geometry import shape as _shape

                c = _shape(geom).centroid
                centroid = [c.x, c.y]
            except Exception:
                pass

            regions.append(
                AnomalyRegion(
                    id="",  # assigned later
                    date=result.date,
                    anomaly_type="spectral_anomaly",  # assigned after tracklets
                    score=mean_score,
                    confidence=0.0,
                    geometry=geom,
                    centroid=centroid,
                    area_ha=_geojson_area_ha(geom),
                    field_id=field_obj.id if field_obj else None,
                    methods=[k for k, v in rank_means.items() if v >= RANK_FLOOR_HIGH] or [dominant],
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
        """Load or compute canonical regions for every scene.

        Order: in-memory -> disk cache (fingerprint-checked) -> full compute.
        """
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
        dates = self.provider.scene_dates()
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
        prev: List[Tuple[Dict[str, Any], AnomalyRegion]] = []
        for date in dates:
            regs = regions_by_date.get(date, [])
            used: set = set()
            next_prev: List[Tuple[Dict[str, Any], AnomalyRegion]] = []
            for track, prev_reg in prev:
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
                    next_prev.append((track, regs[best]))
            for i, r in enumerate(regs):
                if i in used:
                    continue
                track = {"members": [(date, r)], "field_id": r.field_id}
                tracks.append(track)
                next_prev.append((track, r))
            prev = next_prev
        # sort by first appearance, assign ids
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
            for date, reg in t["members"]:
                reg.track_id = tid
                reg.n_dates = len(ds)
                reg.persistence = round(len(ds) / total, 3)
                reg.first_seen = min(ds)
                reg.last_seen = max(ds)
        # regions without track (shouldn't happen — every region starts a track)
        return out

    def _assign_ids_and_types(
        self,
        regions_by_date: Dict[str, List[AnomalyRegion]],
        tracklets: List[Dict[str, Any]],
        dates: List[str],
    ) -> None:
        total = max(1, len(dates))
        # Per-track trend slope (NDVI delta vs field per day), fitted only to
        # regions already selected by anomaly detection. This is descriptive,
        # post-selection evidence—not an unbiased field trend or phase estimate.
        by_track: Dict[str, List[AnomalyRegion]] = {}
        for regs in regions_by_date.values():
            for reg in regs:
                if reg.track_id:
                    by_track.setdefault(reg.track_id, []).append(reg)
        for track_id, regs in by_track.items():
            regs_sorted = sorted(regs, key=lambda r: r.date)
            if len(regs_sorted) < 2:
                continue
            t0 = _doy(regs_sorted[0].date)
            xs = np.array([_doy(r.date) - t0 for r in regs_sorted], dtype=float)
            ys = np.array(
                [float(r.stats.get("delta_ndvi_vs_field", 0.0) or 0.0) for r in regs_sorted],
                dtype=float,
            )
            if xs[-1] > 0:
                slope = float(np.polyfit(xs, ys, 1)[0])
                for reg in regs_sorted:
                    reg.stats["track_trend_slope_per_day"] = slope
        for date in sorted(regions_by_date):
            for i, reg in enumerate(regions_by_date[date], 1):
                reg.id = f"AN-{date.replace('-', '')}-{i:03d}"
                self._classify(reg, total)
        # Refresh tracklet snapshots now that ids/types/confidences exist.
        for t in tracklets:
            members = by_track.get(t.get("track_id"), [])
            if members:
                t["best_region"] = max(members, key=lambda r: r.score).to_dict()

    @staticmethod
    def _classify(reg: AnomalyRegion, total_dates: int) -> None:
        stats = reg.stats
        dominant = stats.get("dominant_category", "spectral")
        slope = float(stats.get("track_trend_slope_per_day", stats.get("mean_trend_slope_per_day", 0.0)) or 0.0)
        persistence = reg.persistence or (1.0 / max(1, total_dates))
        score_frac = min(1.0, max(0.0, (reg.score - 0.96) / 0.04))
        agree_frac = min(1.0, reg.method_agreement / 3.0)
        conf = 0.4 * agree_frac + 0.35 * score_frac + 0.25 * min(1.0, persistence * 1.5)
        # weak support -> cap confidence so borderline finds stay "uncertain"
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
        if dominant == "temporal" or (slope < -0.0015 and persistence >= 0.2):
            reg.anomaly_type = NDVI_TREND_DEVIATION
            reg.notes = (
                "NDVI magnitude/trend deviation within an already-flagged region; "
                "not a phenological-phase diagnosis."
            )
            return
        if dominant == "spatial":
            reg.anomaly_type = "spatial_anomaly"
            reg.notes = "Local deviation from neighbouring patches."
            return
        reg.anomaly_type = "spectral_anomaly"
        reg.notes = "Spectral response outside the robust scene distribution."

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
        # specialized view
        result = self.detect(date, field_id=field_id, mode=mode)
        regs = self.extract_regions(result)
        for i, reg in enumerate(regs, 1):
            reg.id = f"AN-{date.replace('-','')}-{mode[:3].upper()}-{i:03d}"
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
        total = max(1, len(self.provider.scene_dates()))
        if reg.confidence == 0.0:
            # compute confidence roughly as in _classify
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
        """Compact summary of a single-date detection result."""
        valid = int(result.valid.sum())
        flags = int(result.flag.sum())
        scores = result.ensemble[result.valid] if valid else np.array([])
        return {
            "date": result.date,
            "mode": result.mode,
            "valid_patches": valid,
            "flagged_patches": flags,
            "flagged_fraction": round(flags / max(1, valid), 4),
            "score_median": round(float(np.median(scores)), 4) if scores.size else None,
            "score_p99": round(float(np.percentile(scores, 99)), 4) if scores.size else None,
            "methods": sorted(result.method_scores.keys()),
        }

    def field_band_stats(self, date: str, field_id: str, band: str) -> Dict[str, float]:
        """Robust statistics of one band inside a field (valid pixels only)."""
        import numpy as np

        arr = self.provider.read_band(date, band)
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
    ) -> List[Dict[str, Any]]:
        """Per-date median NDVI/NDMI plus anomaly-region counts for a field."""
        dates = [
            d for d in self.provider.scene_dates()
            if (date_from is None or d >= date_from) and (date_to is None or d <= date_to)
        ]
        canon = self.regions_all()
        out: List[Dict[str, Any]] = []
        for d in dates:
            row: Dict[str, Any] = {"date": d}
            try:
                row["ndvi_median"] = self.field_band_stats(d, field_id, "ndvi").get("median")
                row["ndvi_mad"] = self.field_band_stats(d, field_id, "ndvi").get("mad")
                if self.provider.has_band(d, "ndmi"):
                    row["ndmi_median"] = self.field_band_stats(d, field_id, "ndmi").get("median")
            except Exception as exc:  # noqa: BLE001
                row["error"] = str(exc)
            regs = [r for r in canon.get(d, []) if r.field_id == field_id]
            row["anomaly_regions"] = len(regs)
            row["anomaly_types"] = sorted({r.anomaly_type for r in regs})
            row["max_anomaly_score"] = max((r.score for r in regs), default=None)
            out.append(row)
        return out

    def compare_field_dates(
        self, field_id: str, date_a: Optional[str], date_b: Optional[str]
    ) -> Dict[str, Any]:
        dates = self.provider.scene_dates()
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
            "anomaly_regions_a": a.get("anomaly_regions"),
            "anomaly_regions_b": b.get("anomaly_regions"),
            "anomaly_types_a": a.get("anomaly_types"),
            "anomaly_types_b": b.get("anomaly_types"),
        }

    def spatial_analysis(
        self, date: str, field_id: Optional[str] = None, top_n: int = 8
    ) -> Dict[str, Any]:
        """Top neighbourhood-deviation patches with local context."""
        from . import methods as M

        feats = self.patch_features(date, field_id=field_id)
        names = feats.feature_names
        if "ndvi" not in names or not feats.valid.any():
            return {"date": date, "top_patches": [], "note": "no valid patches"}
        ndvi = feats.X[:, names.index("ndvi")]
        grid = np.full(feats.grid_shape, np.nan, dtype=np.float64)
        rows, cols = feats.patch_rc[:, 0], feats.patch_rc[:, 1]
        grid[rows, cols] = np.where(feats.valid, ndvi, np.nan)
        g = M.spatial_deviation_scores(grid)
        raw = np.nan_to_num(g[rows, cols], nan=0.0)
        sr = M.percentile_rank(raw, feats.valid)
        fids = self._patch_field_ids(date)
        field_ids = [f.id for f in self.provider.list_fields()]
        order = np.argsort(-np.where(feats.valid, sr, -1.0))
        picked = []
        for i in order:
            if len(picked) >= top_n:
                break
            if not feats.valid[i]:
                continue
            fid = field_ids[int(fids[i]) - 1] if fids[i] and fids[i] > 0 else None
            if field_id and fid != field_id:
                continue
            picked.append(
                {
                    "row": int(rows[i]),
                    "col": int(cols[i]),
                    "spatial_rank": round(float(sr[i]), 4),
                    "field_id": fid,
                    "ndvi": round(float(ndvi[i]), 4) if np.isfinite(ndvi[i]) else None,
                }
            )
        return {
            "date": date,
            "field_id": field_id,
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
    # Disk cache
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
        payload = f"{DETECTION_CACHE_VERSION}|{source}".encode("utf-8")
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
                "computed_at": datetime.utcnow().isoformat() + "Z",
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
            self._canonical = None
            self._tracklets = None
            self._warmed = False
        path = self._cache_path()
        if path and path.exists():
            try:
                path.unlink()
            except OSError:
                pass
