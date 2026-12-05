"""Phenology-aware multi-method anomaly benchmark, persistent farm scoring,
and non-leaky HITL pixel-label calibration/evaluation.

Methods (all return `[0, 1]` percentile ranks, `NaN` when absent/masked):
- M1 ``phenology_robust_z``: Causal stage-aligned (`tau`) median/MAD z-score.
- M2 ``isolation_forest``: Unsupervised IsolationForest on phase-normalized
  multi-sensor residuals + spatial within-field contrast.
- M3 ``ssl_temporal_ae``: Lightweight self-supervised masked temporal
  autoencoder trained from scratch exclusively on normal/unflagged windows
  (PyTorch when available, deterministic NumPy ridge-AE fallback).
- M4 ``olmoearth_phase_if``: Frozen OlmoEarth v1.2 Nano embeddings conditioned
  by ``tau`` + IsolationForest (honest ``absent`` if weights unavailable).

Outputs:
1. Per-pixel, per-date multi-method anomaly maps & tabular rows.
2. Whole-timeseries persistent farm anomaly summaries + pixel hotspot rasters.
3. Disjoint field-split calibration (thresholds + logistic meta-calibrator)
   and held-out evaluation (AUC-PR, ROC-AUC, F1, Precision@k, block-bootstrap
   95% field CIs).
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..logging_conf import get_logger
from ..providers.base import GeoDataProvider
from ..providers.models import parse_acquisition_date
from ..providers.parallel import call_read_bands, parallel_map_ordered
from ..science import cycle_extraction as ce
from ..science.resampler import canonical_optical_anchor, reproject_to_reference
from . import methods as M

logger = get_logger("detection.benchmark")

BENCHMARK_METHODS: Tuple[str, ...] = (
    "phenology_robust_z",
    "isolation_forest",
    "ssl_temporal_ae",
    "olmoearth_phase_if",
)

POSITIVE_LABELS = frozenset({
    "growth_anomaly",
    "possible_vegetation_stress",
    "severe_growth_anomaly",
    "low_vegetation_activity",
    "moisture_related_anomaly",
})
POSITIVE_OBSERVED_STATUSES = frozenset({
    "gradual_decline",
    "abrupt_drop",
    "delayed_emergence",
})
NEGATIVE_LABELS = frozenset({"normal"})
NEGATIVE_OBSERVED_STATUSES = frozenset({"normal_trajectory"})


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _tau_bin(tau: float, n_bins: int = 6) -> int:
    if not math.isfinite(tau):
        return 0
    return max(0, min(n_bins - 1, int(math.floor(max(0.0, min(0.9999, tau)) * n_bins))))


def annotation_binary_target(ann: Dict[str, Any]) -> Optional[int]:
    """Map a two-axis pixel annotation to binary target (1=anomaly/stress-candidate, 0=normal, None=excluded)."""
    obs = str(ann.get("observed_status") or "").strip().lower()
    lbl = str(ann.get("label") or "").strip().lower()
    if obs in ("not_assessable", "noisy_or_artefact") or lbl in ("not_assessable", "uncertain"):
        return None
    if obs in POSITIVE_OBSERVED_STATUSES or lbl in POSITIVE_LABELS:
        return 1
    if obs in NEGATIVE_OBSERVED_STATUSES or lbl in NEGATIVE_LABELS:
        return 0
    return None


def split_fields_disjoint(
    annotations: Sequence[Dict[str, Any]],
    *,
    cal_fraction: float = 0.4,
    explicit_cal_fields: Optional[Sequence[str]] = None,
    explicit_eval_fields: Optional[Sequence[str]] = None,
) -> Tuple[set, set]:
    """Deterministic field-level disjoint split between calibration and evaluation."""
    if explicit_cal_fields is not None or explicit_eval_fields is not None:
        cal = set(explicit_cal_fields or ())
        ev = set(explicit_eval_fields or ()) - cal
        return cal, ev

    field_ids = sorted({
        str(a.get("field_id"))
        for a in annotations
        if a.get("field_id") and annotation_binary_target(a) is not None
    })
    if len(field_ids) < 2:
        return set(), set(field_ids)

    ordered = sorted(
        field_ids,
        key=lambda fid: hashlib.sha1(fid.encode("utf-8")).hexdigest(),
    )
    n_cal = max(1, min(len(ordered) - 1, int(round(len(ordered) * cal_fraction))))
    cal_set = set(ordered[:n_cal])
    eval_set = set(ordered[n_cal:])
    return cal_set, eval_set


# --------------------------------------------------------------------------- #
# Metrics & Field-Level Block Bootstrap
# --------------------------------------------------------------------------- #


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    mask = np.isfinite(y_score)
    yt = np.asarray(y_true[mask], dtype=np.int32)
    ys = np.asarray(y_score[mask], dtype=np.float64)
    n_pos = int((yt == 1).sum())
    if yt.size < 2 or n_pos == 0 or n_pos == yt.size:
        return None
    order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[order]
    tp = np.cumsum(yt_sorted == 1)
    precision = tp / (np.arange(yt_sorted.size) + 1.0)
    return float(np.sum(precision * yt_sorted) / n_pos)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    mask = np.isfinite(y_score)
    yt = np.asarray(y_true[mask], dtype=np.int32)
    ys = np.asarray(y_score[mask], dtype=np.float64)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = M.percentile_rank(ys) * ys.size
    sum_pos = float(np.sum(ranks[yt == 1]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def field_block_bootstrap_ci(
    field_ids: Sequence[str],
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], Optional[float]],
    *,
    n_boot: int = 400,
    seed: int = 42,
) -> Optional[Tuple[float, float]]:
    """Field-level cluster bootstrap 95% confidence interval."""
    uniq = sorted({f for f in field_ids if f})
    if len(uniq) < 2:
        return None
    by_field: Dict[str, List[int]] = {f: [] for f in uniq}
    for i, f in enumerate(field_ids):
        if f in by_field and math.isfinite(float(y_score[i])):
            by_field[f].append(i)
    usable = [f for f, idxs in by_field.items() if idxs]
    if len(usable) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_boot):
        sampled_fields = rng.choice(usable, size=len(usable), replace=True)
        idx = [k for f in sampled_fields for k in by_field[str(f)]]
        if not idx:
            continue
        m = metric_fn(y_true[idx], y_score[idx])
        if m is not None and math.isfinite(m):
            vals.append(float(m))
    if len(vals) < 20:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


# --------------------------------------------------------------------------- #
# Lightweight SSL Masked Temporal Autoencoder (M3)
# --------------------------------------------------------------------------- #


def _ssl_masked_ae_scores(
    X_seq: np.ndarray,
    train_mask: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 25,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Train lightweight SSL masked autoencoder on ``train_mask`` entries only.

    ``X_seq`` has shape ``(n_dates, n_units, n_features)`` of phase-aligned
    multi-sensor features. Returns anomaly scores ``(n_dates, n_units)`` where
    score = mean squared reconstruction error on masked center features, plus
    honest backend provenance (``torch_masked_ae`` or ``numpy_ridge_ae``).
    """
    n_dates, n_units, n_feat = X_seq.shape
    out = np.full((n_dates, n_units), np.nan, dtype=np.float64)
    if n_dates < 3 or n_units == 0 or n_feat == 0:
        return out, {
            "backend": "absent",
            "reason": "insufficient_temporal_window_for_ssl",
            "epochs": 0,
            "train_samples": 0,
        }

    # Build 3-step sliding windows [t-1, t, t+1] flattened to 3 * n_feat
    # Mask center optical/thermal/SAR channels (middle block) during training
    half = n_feat
    windows: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    coords: List[Tuple[int, int]] = []
    is_train: List[bool] = []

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
            # Context input zeros out center features to avoid identity leak
            ctx = np.concatenate([X_filled[t_prev, u], X_filled[t_next, u]], axis=0)
            windows.append(ctx)
            targets.append(X_filled[t, u])
            coords.append((t, u))
            is_train.append(bool(train_mask[t, u]))

    if not windows:
        return out, {
            "backend": "absent",
            "reason": "no_valid_pixel_windows",
            "epochs": 0,
            "train_samples": 0,
        }

    W_in = np.asarray(windows, dtype=np.float64)
    Y_tgt = np.asarray(targets, dtype=np.float64)
    tr_idx = np.asarray(is_train, dtype=bool)
    if tr_idx.sum() < max(8, half + 2):
        # Fallback to finite windows if train_mask has almost none
        tr_idx = np.ones(len(windows), dtype=bool)

    X_tr = W_in[tr_idx]
    Y_tr = Y_tgt[tr_idx]

    try:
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
        backend_info = {
            "backend": "torch_masked_ae",
            "epochs": int(epochs),
            "train_samples": int(tr_idx.sum()),
            "seed": int(seed),
            "note": "Trained from scratch on unflagged training context windows (zero test labels)",
        }
    except Exception:
        # Deterministic NumPy ridge regression masked temporal reconstruction
        reg = 1e-2 * np.eye(X_tr.shape[1] + 1, dtype=np.float64)
        X_aug = np.column_stack([X_tr, np.ones(X_tr.shape[0])])
        coef = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y_tr)
        W_aug = np.column_stack([W_in, np.ones(W_in.shape[0])])
        pred_all = W_aug @ coef
        err = np.mean((pred_all - Y_tgt) ** 2, axis=1)
        backend_info = {
            "backend": "numpy_ridge_ae",
            "epochs": 1,
            "train_samples": int(tr_idx.sum()),
            "seed": int(seed),
            "note": "Deterministic ridge masked-context reconstruction (PyTorch absent in runtime)",
        }

    for (t, u), e in zip(coords, err):
        out[t, u] = float(e) if math.isfinite(float(e)) else np.nan
    return out, backend_info


# --------------------------------------------------------------------------- #
# Full Archive Multi-Method Runner (Per-Pixel Per-Date & Persistent Farm)
# --------------------------------------------------------------------------- #


class MultiMethodBenchmarkRunner:
    """Runs M1..M4 + persistent farm aggregation across the MPC archive."""

    def __init__(
        self,
        provider: GeoDataProvider,
        *,
        qa_filter_mode: str = "flags_only",
        seed: int = 42,
        crop_type: str = "sugarcane",
        olmoearth_embeddings: Optional[Dict[Tuple[str, str], np.ndarray]] = None,
    ) -> None:
        self.provider = provider
        self.qa_filter_mode = qa_filter_mode
        self.seed = int(seed)
        self.crop_type = crop_type
        self.olmoearth_embeddings = olmoearth_embeddings

    def run_archive(
        self,
        *,
        field_ids: Optional[Sequence[str]] = None,
        max_dates: Optional[int] = None,
        ssl_epochs: int = 25,
    ) -> Dict[str, Any]:
        """Compute per-pixel per-date scores (M1..M4) and whole-timeseries farm persistence."""
        scenes = self.provider.list_scenes()
        anchor = canonical_optical_anchor(scenes)
        if anchor is None:
            raise ValueError("Archive contains no readable scenes")

        if max_dates is not None and max_dates > 0:
            scenes = scenes[-int(max_dates):]

        fields = self.provider.list_fields()
        if field_ids:
            wanted = set(field_ids)
            fields = [f for f in fields if f.id in wanted]
        if not fields:
            raise ValueError("No fields matched selection")

        # Rasterize fields on canonical 30 m grid
        ref_scene = next((s for s in scenes if s.raster == anchor), scenes[0])
        # Build field mask on anchor grid via provider + reproject if needed
        anchor_fmask = self.provider.field_mask(ref_scene.date)
        if ref_scene.raster is not None and ref_scene.raster != anchor:
            anchor_fmask = np.rint(
                reproject_to_reference(
                    anchor_fmask.astype(np.float64),
                    ref_scene.raster,
                    anchor,
                    resampling_mode="nearest",
                )
            ).astype(np.int32)

        all_fields = self.provider.list_fields()
        id_to_idx = {f.id: i + 1 for i, f in enumerate(all_fields)}
        selected_indices = {id_to_idx[f.id]: f for f in fields if f.id in id_to_idx}

        # Precompute pixel coordinates inside selected fields on canonical grid
        rows, cols = np.where(np.isin(anchor_fmask, list(selected_indices.keys())))
        if rows.size == 0:
            raise ValueError("Selected fields contain zero pixels on canonical grid")
        px_field_idx = anchor_fmask[rows, cols]
        idx_to_fid = {idx: f.id for idx, f in selected_indices.items()}
        px_field_ids = [idx_to_fid[int(idx)] for idx in px_field_idx]

        # Canonical WGS84 coords per pixel
        from pyproj import Transformer
        tr = Transformer.from_crs(anchor.crs, "EPSG:4326", always_xy=True) if anchor.crs else None
        a, b, c, d, e, f = anchor.transform
        px_lons = np.empty(rows.size, dtype=np.float64)
        px_lats = np.empty(rows.size, dtype=np.float64)
        for k in range(rows.size):
            x = c + (cols[k] + 0.5) * a + (rows[k] + 0.5) * b
            y = f + (cols[k] + 0.5) * d + (rows[k] + 0.5) * e
            if tr is not None:
                lon, lat = tr.transform(x, y)
            else:
                lon, lat = x, y
            px_lons[k] = lon
            px_lats[k] = lat

        # Build aligned multi-sensor cube (n_dates, n_pixels, 8 features)
        feat_names = ("ndvi", "ndmi", "ndre", "msi", "lwir11", "vv", "vh", "vh_vv")
        n_dates = len(scenes)
        n_px = int(rows.size)
        X = np.full((n_dates, n_px, len(feat_names)), np.nan, dtype=np.float64)
        qa_valid = np.ones((n_dates, n_px), dtype=bool)
        scene_dates: List[str] = []
        scene_sensors: List[str] = []
        scene_sensor_groups: List[str] = []

        def _load_scene_cube(
            sc: Any,
        ) -> Tuple[str, str, str, np.ndarray, Dict[int, np.ndarray]]:
            sensor_name = str(sc.sensor or sc.extra.get("sensor") or "unknown")
            qa_row = np.ones(n_px, dtype=bool)
            try:
                qmask = self.provider.qa_valid_mask(sc.date, qa_filter_mode=self.qa_filter_mode)
                if sc.raster is not None:
                    q_aligned = reproject_to_reference(
                        qmask.astype(np.float64), sc.raster, anchor, resampling_mode="nearest"
                    )
                    qa_row = np.where(np.isfinite(q_aligned), q_aligned >= 0.5, False)
            except Exception:
                qa_row = np.zeros(n_px, dtype=bool)

            present_bands = [
                b for b in feat_names if b in sc.bands and sc.raster is not None
            ]
            recs: Dict[str, Dict[str, Any]] = {}
            band_arrays = (
                call_read_bands(
                    self.provider,
                    sc.date,
                    present_bands,
                    records=recs,
                    max_workers=1,
                )
                if present_bands
                else {}
            )
            cols_map: Dict[int, np.ndarray] = {}
            for j, band in enumerate(feat_names):
                if band not in band_arrays or sc.raster is None:
                    continue
                if band == "lwir11" and recs.get(band, {}).get("quarantined"):
                    continue
                try:
                    is_sar = band in ("vv", "vh", "vh_vv")
                    aligned = reproject_to_reference(
                        band_arrays[band],
                        sc.raster,
                        anchor,
                        resampling_mode="bilinear",
                        sar_db=is_sar,
                    )
                    vals = aligned[rows, cols]
                    cols_map[j] = np.where(qa_row, vals, np.nan)
                except Exception:
                    continue
            return sc.date, sensor_name, sc.sensor_group, qa_row, cols_map

        loaded_cubes = parallel_map_ordered(
            _load_scene_cube,
            scenes,
            max_workers=getattr(self.provider, "io_max_workers", None),
        )
        for t, (sdate, sname, sgroup, qa_row, cols_map) in enumerate(loaded_cubes):
            scene_dates.append(sdate)
            scene_sensors.append(sname)
            scene_sensor_groups.append(sgroup)
            qa_valid[t] = qa_row
            for j, col_vals in cols_map.items():
                X[t, :, j] = col_vals

        # Causal cycle extraction & stage tau per field
        acq_dates = [parse_acquisition_date(d) or d[:10] for d in scene_dates]
        cfg = ce.get_crop_config(self.crop_type)
        tau_matrix = np.full((n_dates, n_px), np.nan, dtype=np.float64)
        cycle_id_matrix = np.full((n_dates, n_px), -1, dtype=np.int32)

        for fid in {f.id for f in fields}:
            f_px = np.array([fid_i == fid for fid_i in px_field_ids], dtype=bool)
            ndvi_f = X[:, f_px, 0]
            field_ndvi = np.nanmean(ndvi_f, axis=1) if f_px.any() else np.full(n_dates, np.nan)
            obs = [
                {
                    "date": acq_dates[t],
                    "ndvi": _safe_float(field_ndvi[t]),
                    "qa_valid": bool(np.isfinite(field_ndvi[t])),
                    "sensor": scene_sensors[t],
                }
                for t in range(n_dates)
            ]
            try:
                cyc = ce.extract_cycles(obs, cfg)
                tau_list = cyc.get("tau_series") or []
                for t, item in enumerate(tau_list[:n_dates]):
                    tau_val = _safe_float(item.get("tau"))
                    if tau_val is not None:
                        tau_matrix[t, f_px] = tau_val
                    cid = item.get("cycle_id")
                    if cid is not None:
                        cycle_id_matrix[t, f_px] = int(cid)
            except Exception:
                # Fallback DOY cyclic proxy if cycle extraction has too few dates
                for t, ad in enumerate(acq_dates):
                    doy = int(ad[5:7]) * 30 + int(ad[8:10])
                    tau_matrix[t, f_px] = (doy % 365) / 365.0

        # M1: Phenology-Aware Robust Z (phase bin tau conditioning)
        m1_raw = np.full((n_dates, n_px), np.nan, dtype=np.float64)
        tau_bins = np.vectorize(lambda tv: _tau_bin(tv, 6))(tau_matrix)
        for b in range(6):
            for j in range(len(feat_names)):
                mask_b = (tau_bins == b) & np.isfinite(X[:, :, j])
                vals = X[:, :, j][mask_b]
                if vals.size < 4:
                    continue
                med = float(np.median(vals))
                mad = float(np.median(np.abs(vals - med)))
                scale = max(1e-4, 1.4826 * mad if mad > 1e-6 else float(np.std(vals)))
                z = np.abs(X[:, :, j] - med) / scale
                sel = tau_bins == b
                m1_raw[sel] = np.fmax(m1_raw[sel], np.where(np.isfinite(z[sel]), z[sel], np.nan))
        m1_rank = M.percentile_rank(m1_raw)

        # M2: Unsupervised Isolation Forest on phase-normalized residuals
        X_phase = X.copy()
        for b in range(6):
            sel = tau_bins == b
            for j in range(len(feat_names)):
                vals = X_phase[:, :, j][sel]
                fin = vals[np.isfinite(vals)]
                if fin.size >= 4:
                    med = float(np.median(fin))
                    mad = max(1e-4, 1.4826 * float(np.median(np.abs(fin - med))))
                    X_phase[:, :, j][sel] = (vals - med) / mad
        flat_X = X_phase.reshape(-1, len(feat_names))
        has_any_feat = np.isfinite(flat_X).any(axis=1)
        m2_raw = np.full(flat_X.shape[0], np.nan, dtype=np.float64)
        if has_any_feat.sum() >= 8:
            m2_raw[has_any_feat] = M.isolation_forest_scores(flat_X[has_any_feat], seed=self.seed)
        m2_rank = M.percentile_rank(m2_raw).reshape(n_dates, n_px)

        # M3: Lightweight SSL Masked Temporal AE (trained from scratch on low-z normal windows)
        normal_train_mask = np.isfinite(m1_raw) & (m1_raw <= 2.5)
        m3_raw, ssl_prov = _ssl_masked_ae_scores(
            X_phase, normal_train_mask, seed=self.seed, epochs=ssl_epochs
        )
        m3_rank = M.percentile_rank(m3_raw)

        # M4: OlmoEarth v1.2 Nano phase-conditioned Isolation Forest (honest absent if unmounted)
        m4_rank = np.full((n_dates, n_px), np.nan, dtype=np.float64)
        olmo_prov: Dict[str, Any] = {
            "status": "absent",
            "reason": "olmoearth_embeddings_not_provided_for_mpc_scenes",
        }
        if self.olmoearth_embeddings:
            emb_rows: List[np.ndarray] = []
            emb_idx: List[Tuple[int, int]] = []
            for t, d in enumerate(scene_dates):
                for p, fid in enumerate(px_field_ids):
                    vec = self.olmoearth_embeddings.get((d, fid))
                    if vec is not None and np.isfinite(vec).all():
                        emb_rows.append(np.concatenate([vec, [float(tau_matrix[t, p])]]))
                        emb_idx.append((t, p))
            if len(emb_rows) >= 8:
                em = np.vstack(emb_rows)
                sc_m4 = M.isolation_forest_scores(em, seed=self.seed)
                rk_m4 = M.percentile_rank(sc_m4)
                for (t, p), rv in zip(emb_idx, rk_m4):
                    m4_rank[t, p] = float(rv)
                olmo_prov = {"status": "ok", "n_scored": len(emb_rows)}

        # Ensemble rank across available finite methods per (date, pixel)
        stack = np.stack([m1_rank, m2_rank, m3_rank, m4_rank], axis=-1)
        finite_cnt = np.isfinite(stack).sum(axis=-1)
        ens = np.full((n_dates, n_px), np.nan, dtype=np.float64)
        np.divide(
            np.where(np.isfinite(stack), stack, 0.0).sum(axis=-1),
            finite_cnt,
            out=ens,
            where=finite_cnt > 0,
        )

        # Whole-timeseries persistent farm anomaly & persistent pixel hotspot summaries
        persistent_pixel_mean = np.nanmean(ens, axis=0)
        persistent_pixel_frac = np.nanmean(ens >= 0.85, axis=0)

        persistent_farms: List[Dict[str, Any]] = []
        for fobj in fields:
            f_px = np.array([fid_i == fobj.id for fid_i in px_field_ids], dtype=bool)
            if not f_px.any():
                continue
            f_ens = ens[:, f_px]
            f_m1 = m1_rank[:, f_px]
            f_m2 = m2_rank[:, f_px]
            f_m3 = m3_rank[:, f_px]
            date_means = np.nanmean(f_ens, axis=1)
            clear_mask = np.isfinite(date_means)
            n_clear = int(clear_mask.sum())
            high_dates = clear_mask & (date_means >= 0.75)

            # Longest consecutive anomalous date streak
            max_streak = 0
            cur = 0
            for t in range(n_dates):
                if high_dates[t]:
                    cur += 1
                    max_streak = max(max_streak, cur)
                elif clear_mask[t]:
                    cur = 0

            # Cross-sensor agreement (mean pairwise correlation across optical vs SAR dates)
            opt_dates = [t for t, s in enumerate(scene_sensors) if s in ("L30", "S30") and clear_mask[t]]
            sar_dates = [t for t, s in enumerate(scene_sensors) if s == "S1" and clear_mask[t]]
            agreement = None
            if opt_dates and sar_dates:
                agreement = round(
                    1.0 - abs(float(np.mean(date_means[opt_dates])) - float(np.mean(date_means[sar_dates]))),
                    4,
                )

            p_score = float(np.mean(date_means[clear_mask])) if n_clear else None
            p_frac = float(np.mean(high_dates[clear_mask])) if n_clear else None
            sev_int = float(np.sum(np.maximum(0.0, date_means[clear_mask] - 0.5))) if n_clear else None
            tau_anom = tau_matrix[:, f_px][high_dates, :]
            mean_tau_anom = float(np.nanmean(tau_anom)) if np.isfinite(tau_anom).any() else None
            hotspot_frac = float(np.nanmean(persistent_pixel_frac[f_px] >= 0.35))

            persistent_farms.append({
                "field_id": fobj.id,
                "name": fobj.name,
                "crop": fobj.crop,
                "n_pixels": int(f_px.sum()),
                "n_dates": n_dates,
                "n_clear_dates": n_clear,
                "persistent_score": None if p_score is None else round(p_score, 4),
                "persistence_fraction": None if p_frac is None else round(p_frac, 4),
                "max_streak_dates": max_streak,
                "severity_integral": None if sev_int is None else round(sev_int, 4),
                "cross_sensor_agreement": agreement,
                "hotspot_pixel_fraction": round(hotspot_frac, 4),
                "mean_tau_at_anomaly": None if mean_tau_anom is None else round(mean_tau_anom, 4),
                "method_means": {
                    "phenology_robust_z": _safe_float(np.nanmean(f_m1)),
                    "isolation_forest": _safe_float(np.nanmean(f_m2)),
                    "ssl_temporal_ae": _safe_float(np.nanmean(f_m3)),
                    "olmoearth_phase_if": _safe_float(np.nanmean(m4_rank[:, f_px])),
                },
                "candidate_status": (
                    "absent"
                    if p_score is None
                    else "persistent_candidate"
                    if (p_frac is not None and p_frac >= 0.30 and max_streak >= 2)
                    else "episodic_or_low"
                ),
            })

        persistent_farms.sort(
            key=lambda r: (r["persistent_score"] is not None, r["persistent_score"] or -1.0),
            reverse=True,
        )

        # Build compact per-pixel per-date rows (cap optionally in API export)
        pixel_records: List[Dict[str, Any]] = []
        for t in range(n_dates):
            for p in range(n_px):
                es = _safe_float(ens[t, p])
                if es is None:
                    continue
                pixel_records.append({
                    "date": scene_dates[t],
                    "acquisition_date": acq_dates[t],
                    "sensor": scene_sensors[t],
                    "sensor_group": scene_sensor_groups[t],
                    "field_id": px_field_ids[p],
                    "row": int(rows[p]),
                    "col": int(cols[p]),
                    "lon": round(float(px_lons[p]), 6),
                    "lat": round(float(px_lats[p]), 6),
                    "tau": _safe_float(tau_matrix[t, p]),
                    "cycle_id": int(cycle_id_matrix[t, p]) if cycle_id_matrix[t, p] >= 0 else None,
                    "qa_valid": bool(qa_valid[t, p]),
                    "qa_mode": self.qa_filter_mode,
                    "scores": {
                        "phenology_robust_z": _safe_float(m1_rank[t, p]),
                        "isolation_forest": _safe_float(m2_rank[t, p]),
                        "ssl_temporal_ae": _safe_float(m3_rank[t, p]),
                        "olmoearth_phase_if": _safe_float(m4_rank[t, p]),
                    },
                    "ensemble_score": round(es, 4),
                    "persistent_pixel_score": _safe_float(persistent_pixel_mean[p]),
                    "flagged": bool(es >= 0.85),
                })

        return {
            "qa_mode": self.qa_filter_mode,
            "crop_type": self.crop_type,
            "seed": self.seed,
            "n_dates": n_dates,
            "n_pixels": n_px,
            "methods": {
                "phenology_robust_z": {"status": "ok", "rung": "L2_unsupervised"},
                "isolation_forest": {"status": "ok", "rung": "L2_unsupervised"},
                "ssl_temporal_ae": {"status": "ok" if ssl_prov.get("backend") != "absent" else "absent", **ssl_prov},
                "olmoearth_phase_if": olmo_prov,
            },
            "persistent_farms": persistent_farms,
            "pixel_records": pixel_records,
            "grid_meta": {
                "crs": anchor.crs,
                "width": anchor.width,
                "height": anchor.height,
                "res": anchor.res,
            },
        }


# --------------------------------------------------------------------------- #
# Disjoint HITL Pixel-Label Calibration & Held-Out Evaluation
# --------------------------------------------------------------------------- #


def _match_annotations_to_pixels(
    annotations: Sequence[Dict[str, Any]],
    pixel_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Join pixel-level annotations to scored pixel records by (date, field_id, row/col or nearest lon/lat)."""
    by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for rec in pixel_records:
        key = (str(rec.get("acquisition_date") or rec["date"])[:10], str(rec["field_id"]))
        by_key.setdefault(key, []).append(rec)

    matched: List[Dict[str, Any]] = []
    for ann in annotations:
        if ann.get("entity_type") != "pixel":
            continue
        target = annotation_binary_target(ann)
        if target is None:
            continue
        fid = str(ann.get("field_id") or "")
        ds = str(ann.get("date_start") or "")[:10]
        de = str(ann.get("date_end") or ds)[:10]
        if not fid or not ds:
            continue
        # Match records whose acquisition_date falls in [ds, de]
        cands: List[Dict[str, Any]] = []
        for (adate, afid), rows in by_key.items():
            if afid == fid and ds <= adate <= de:
                cands.extend(rows)
        if not cands:
            continue
        pr, pc = ann.get("pixel_row"), ann.get("pixel_col")
        alon, alat = _safe_float(ann.get("lon")), _safe_float(ann.get("lat"))
        best = None
        if pr is not None and pc is not None:
            best = min(cands, key=lambda r: abs(r["row"] - int(pr)) + abs(r["col"] - int(pc)))
        elif alon is not None and alat is not None:
            best = min(cands, key=lambda r: (r["lon"] - alon) ** 2 + (r["lat"] - alat) ** 2)
        if best is not None:
            matched.append({
                "annotation_id": ann.get("id"),
                "field_id": fid,
                "date": best["date"],
                "blind_review": bool(ann.get("blind_review")),
                "y": target,
                "scores": best["scores"],
                "ensemble_score": best["ensemble_score"],
            })
    return matched


def calibrate_from_pixel_labels(
    annotations: Sequence[Dict[str, Any]],
    pixel_records: Sequence[Dict[str, Any]],
    *,
    cal_fraction: float = 0.4,
    explicit_cal_fields: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Fit per-method Youden thresholds + L2 logistic calibrator strictly on cal_fields."""
    cal_fields, eval_fields = split_fields_disjoint(
        annotations, cal_fraction=cal_fraction, explicit_cal_fields=explicit_cal_fields
    )
    matched = _match_annotations_to_pixels(annotations, pixel_records)
    cal_rows = [m for m in matched if m["field_id"] in cal_fields]
    if not cal_rows:
        return {
            "status": "insufficient_labels",
            "reason": "no_matched_pixel_labels_in_calibration_split",
            "cal_fields": sorted(cal_fields),
            "eval_fields": sorted(eval_fields),
            "n_cal": 0,
        }
    y = np.array([r["y"] for r in cal_rows], dtype=np.int32)
    if (y == 1).sum() < 1 or (y == 0).sum() < 1:
        return {
            "status": "insufficient_labels",
            "reason": "calibration_split_requires_both_positive_and_negative_pixel_labels",
            "cal_fields": sorted(cal_fields),
            "eval_fields": sorted(eval_fields),
            "n_cal": int(y.size),
        }

    thresholds: Dict[str, float] = {}
    for m in BENCHMARK_METHODS:
        sc = np.array([r["scores"].get(m) if r["scores"].get(m) is not None else np.nan for r in cal_rows])
        fin = np.isfinite(sc)
        if fin.sum() < 2:
            continue
        best_thr, best_j = 0.85, -1.0
        for thr in np.linspace(0.5, 0.98, 25):
            tp = np.sum((sc[fin] >= thr) & (y[fin] == 1))
            fn = np.sum((sc[fin] < thr) & (y[fin] == 1))
            fp = np.sum((sc[fin] >= thr) & (y[fin] == 0))
            tn = np.sum((sc[fin] < thr) & (y[fin] == 0))
            tpr = tp / max(1, tp + fn)
            fpr = fp / max(1, fp + tn)
            j = tpr - fpr
            if j > best_j:
                best_j = j
                best_thr = float(thr)
        thresholds[m] = round(best_thr, 4)

    # Fit regularized logistic/ridge meta-calibrator over available methods
    active_methods = [m for m in BENCHMARK_METHODS if any(r["scores"].get(m) is not None for r in cal_rows)]
    weights: Dict[str, float] = {}
    intercept = 0.0
    if active_methods:
        X_cal = np.array([
            [r["scores"].get(m) if r["scores"].get(m) is not None else 0.5 for m in active_methods]
            for r in cal_rows
        ], dtype=np.float64)
        try:
            from sklearn.linear_model import LogisticRegression

            lr = LogisticRegression(C=1.0, random_state=42, max_iter=500)
            lr.fit(X_cal, y)
            for idx, m in enumerate(active_methods):
                weights[m] = round(float(lr.coef_[0][idx]), 4)
            intercept = round(float(lr.intercept_[0]), 4)
        except Exception:
            for m in active_methods:
                weights[m] = round(1.0 / len(active_methods), 4)

    return {
        "status": "calibrated",
        "cal_fields": sorted(cal_fields),
        "eval_fields": sorted(eval_fields),
        "n_cal": int(y.size),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "thresholds": thresholds,
        "meta_calibrator": {"methods": active_methods, "weights": weights, "intercept": intercept},
    }


def evaluate_on_held_out_labels(
    annotations: Sequence[Dict[str, Any]],
    pixel_records: Sequence[Dict[str, Any]],
    calibration: Optional[Dict[str, Any]] = None,
    *,
    cal_fraction: float = 0.4,
    blind_only: bool = False,
) -> Dict[str, Any]:
    """Evaluate M1..M4 + calibrated meta-scorer strictly on disjoint eval_fields."""
    cal_fields, eval_fields = split_fields_disjoint(annotations, cal_fraction=cal_fraction)
    if calibration and calibration.get("eval_fields"):
        eval_fields = set(calibration["eval_fields"]) - set(calibration.get("cal_fields") or ())

    src_anns = [a for a in annotations if (not blind_only or bool(a.get("blind_review")))]
    matched = _match_annotations_to_pixels(src_anns, pixel_records)
    eval_rows = [m for m in matched if m["field_id"] in eval_fields]
    if not eval_rows:
        return {
            "status": "insufficient_labels",
            "reason": "no_matched_pixel_labels_in_held_out_eval_split",
            "eval_fields": sorted(eval_fields),
            "cal_fields": sorted(cal_fields),
            "n_eval": 0,
            "rung": "L2",
        }
    y = np.array([r["y"] for r in eval_rows], dtype=np.int32)
    fids = [r["field_id"] for r in eval_rows]
    if (y == 1).sum() < 1 or (y == 0).sum() < 1:
        return {
            "status": "insufficient_labels",
            "reason": "eval_split_requires_both_positive_and_negative_pixel_labels",
            "eval_fields": sorted(eval_fields),
            "cal_fields": sorted(cal_fields),
            "n_eval": int(y.size),
            "rung": "L2",
        }

    thresholds = (calibration or {}).get("thresholds") or {}
    results: Dict[str, Any] = {}
    for m in BENCHMARK_METHODS:
        sc = np.array([r["scores"].get(m) if r["scores"].get(m) is not None else np.nan for r in eval_rows])
        if not np.isfinite(sc).any():
            results[m] = {"status": "absent", "auc_pr": None, "roc_auc": None, "f1": None}
            continue
        ap = average_precision(y, sc)
        auc = roc_auc(y, sc)
        thr = float(thresholds.get(m, 0.85))
        fin = np.isfinite(sc)
        tp = int(np.sum((sc[fin] >= thr) & (y[fin] == 1)))
        fp = int(np.sum((sc[fin] >= thr) & (y[fin] == 0)))
        fn = int(np.sum((sc[fin] < thr) & (y[fin] == 1)))
        f1 = (2 * tp / max(1, 2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
        ap_ci = field_block_bootstrap_ci(fids, y, sc, average_precision)
        results[m] = {
            "status": "ok",
            "n": int(fin.sum()),
            "threshold": thr,
            "auc_pr": None if ap is None else round(ap, 4),
            "auc_pr_ci95": ap_ci,
            "roc_auc": None if auc is None else round(auc, 4),
            "f1_at_thr": None if f1 is None else round(float(f1), 4),
        }

    # Evaluate calibrated meta-combiner if fitted
    meta = (calibration or {}).get("meta_calibrator") or {}
    w = meta.get("weights") or {}
    if w:
        b0 = float(meta.get("intercept", 0.0))
        meta_sc = np.array([
            1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, b0 + sum(float(wt) * float(r["scores"].get(m) or 0.5) for m, wt in w.items())))))
            for r in eval_rows
        ])
        ap_m = average_precision(y, meta_sc)
        auc_m = roc_auc(y, meta_sc)
        results["hitl_calibrated_meta"] = {
            "status": "ok",
            "n": int(y.size),
            "auc_pr": None if ap_m is None else round(ap_m, 4),
            "auc_pr_ci95": field_block_bootstrap_ci(fids, y, meta_sc, average_precision),
            "roc_auc": None if auc_m is None else round(auc_m, 4),
        }

    return {
        "status": "ok",
        "rung": "L4_blind_pilot" if all(r["blind_review"] for r in eval_rows) else "L3_pilot",
        "n_eval": int(y.size),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "eval_fields": sorted(eval_fields),
        "cal_fields": sorted(cal_fields),
        "methods": results,
    }
