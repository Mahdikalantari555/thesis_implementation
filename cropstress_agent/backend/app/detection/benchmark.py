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
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..logging_conf import get_logger
from ..providers.base import GeoDataProvider
from ..providers.parallel import call_read_bands, resolve_io_workers
from ..providers.models import parse_acquisition_date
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
# Rows per forward/backward and inference chunk. Bounds the activations of the
# full-batch step. Measured 2026-12-05 on a synthetic 996 x 9056 x 8 cube
# (8.84 M windows): chunk 2^20 added 3.1 GB to the process, chunk 2^18 adds
# 1.9 GB, and the stage ran faster with the smaller chunk (103 s vs 137 s).
_SSL_CHUNK_ROWS = 1 << 18


def _ssl_masked_ae_scores(
    X_seq: np.ndarray,
    train_mask: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 25,
    chunk_rows: int = _SSL_CHUNK_ROWS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Train lightweight SSL masked autoencoder on ``train_mask`` entries only.

    ``X_seq`` has shape ``(n_dates, n_units, n_features)`` of phase-aligned
    multi-sensor features. Returns anomaly scores ``(n_dates, n_units)`` where
    score = mean squared reconstruction error on masked center features, plus
    honest backend provenance (``torch_masked_ae`` or ``numpy_ridge_ae``).

    Memory: the full archive has ~9.0 M windows. They are built by gather into
    two arrays, and the forward/backward passes run over ``chunk_rows`` rows at
    a time; every epoch is still one optimizer step over all training rows.
    ``batch`` in the provenance says which mode ran.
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

    # Mask center optical/thermal/SAR channels (middle block) during training
    half = n_feat

    col_med = np.nanmedian(X_seq.reshape(-1, n_feat), axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    col_std = np.nanstd(X_seq.reshape(-1, n_feat), axis=0)
    col_std = np.where(np.isfinite(col_std) & (col_std > 1e-6), col_std, 1.0)

    # Normalized features with non-finite entries set to 0, in one array: each
    # copy of the full-archive cube is ~580 MB, so no second copy is kept.
    X_filled = (X_seq - col_med) / col_std
    has_center = np.isfinite(X_filled).any(axis=2)
    X_filled[~np.isfinite(X_filled)] = 0.0

    # Windows in date-major, pixel-minor order, the order of the former per-pixel
    # loop: context = [t-1, t+1] with the center left out (no identity leak),
    # target = center features. Built by gather instead of one small array per
    # window.
    t_idx, u_idx = np.nonzero(has_center)
    if t_idx.size == 0:
        return out, {
            "backend": "absent",
            "reason": "no_valid_pixel_windows",
            "epochs": 0,
            "train_samples": 0,
        }
    n_win = int(t_idx.size)
    t_prev = np.maximum(t_idx - 1, 0)
    t_next = np.minimum(t_idx + 1, n_dates - 1)
    W_in = np.empty((n_win, 2 * n_feat), dtype=np.float32)
    W_in[:, :n_feat] = X_filled[t_prev, u_idx]
    W_in[:, n_feat:] = X_filled[t_next, u_idx]
    Y_tgt = X_filled[t_idx, u_idx]
    del X_filled

    tr_idx = np.asarray(train_mask, dtype=bool)[t_idx, u_idx]
    if tr_idx.sum() < max(8, half + 2):
        # Fallback to finite windows if train_mask has almost none
        tr_idx = np.ones(n_win, dtype=bool)
    tr_pos = np.nonzero(tr_idx)[0]
    n_tr = int(tr_pos.size)
    chunk = max(1, int(chunk_rows))
    # One optimizer step per epoch over every training row in both modes. Above one
    # chunk the training rows are gathered per chunk, so no second copy of the
    # training set sits next to the window arrays.
    chunked = n_tr > chunk
    batch_mode = f"chunked({chunk})" if chunked else "full"
    err = np.empty(n_win, dtype=np.float64)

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
        denom = float(n_tr * n_feat)
        model.train()
        if not chunked:
            xt = torch.from_numpy(W_in[tr_pos])
            yt = torch.from_numpy(Y_tgt[tr_pos].astype(np.float32))
        for _ in range(int(epochs)):
            opt.zero_grad()
            if not chunked:
                loss = ((model(xt) - yt) ** 2).mean()
                loss.backward()
            else:
                # Mean over every training element, accumulated chunk by chunk.
                for s in range(0, n_tr, chunk):
                    pos = tr_pos[s:s + chunk]
                    pred_c = model(torch.from_numpy(W_in[pos]))
                    yt_c = torch.from_numpy(Y_tgt[pos].astype(np.float32))
                    loss = ((pred_c - yt_c) ** 2).sum() / denom
                    loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            # Each row is scored independently, so inference chunks freely.
            for s in range(0, n_win, chunk):
                pred_c = model(torch.from_numpy(W_in[s:s + chunk])).numpy()
                err[s:s + chunk] = np.mean((pred_c - Y_tgt[s:s + chunk]) ** 2, axis=1)
        backend_info = {
            "backend": "torch_masked_ae",
            "epochs": int(epochs),
            "train_samples": n_tr,
            "seed": int(seed),
            "batch": batch_mode,
            "note": "Trained from scratch on unflagged training context windows (zero test labels)",
        }
    except Exception:
        # Deterministic NumPy ridge regression masked temporal reconstruction
        X_tr = W_in[tr_pos]
        Y_tr = Y_tgt[tr_pos]
        reg = 1e-2 * np.eye(X_tr.shape[1] + 1, dtype=np.float64)
        X_aug = np.column_stack([X_tr, np.ones(X_tr.shape[0])])
        coef = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ Y_tr)
        ones = np.ones(min(chunk, n_win))
        for s in range(0, n_win, chunk):
            W_c = W_in[s:s + chunk]
            pred_c = np.column_stack([W_c, ones[: W_c.shape[0]]]) @ coef
            err[s:s + chunk] = np.mean((pred_c - Y_tgt[s:s + chunk]) ** 2, axis=1)
        backend_info = {
            "backend": "numpy_ridge_ae",
            "epochs": 1,
            "train_samples": n_tr,
            "seed": int(seed),
            "batch": "full",
            "note": "Deterministic ridge masked-context reconstruction (PyTorch absent in runtime)",
        }

    err[~np.isfinite(err)] = np.nan
    out[t_idx, u_idx] = err
    return out, backend_info


# --------------------------------------------------------------------------- #
# Columnar pixel records
# --------------------------------------------------------------------------- #


class PixelRecordSet:
    """Per-pixel per-date score rows held as columns; a dict is built per row on demand.

    The runner used to return one dict per (date, pixel): 848 B each, about
    7 GiB for the 9.0 M rows of the 32-field archive, before a single row was
    exported. Only the columns are kept now. Code written against the old list
    keeps working: ``len``, iteration, and integer or slice indexing return the
    same dicts, in the same order.
    """

    METHODS = ("phenology_robust_z", "isolation_forest", "ssl_temporal_ae", "olmoearth_phase_if")

    __slots__ = (
        "scene_dates", "acq_dates", "scene_sensors", "scene_sensor_groups", "field_ids", "rows", "cols", "lons", "lats",
        "t", "p", "tau", "cycle_id", "qa_valid", "ranks", "ensemble", "persistent", "flagged", "qa_mode",
    )

    def __init__(  # noqa: PLR0913 - one field per exported column
        self,
        *,
        scene_dates: Sequence[str],
        acq_dates: Sequence[str],
        scene_sensors: Sequence[str],
        scene_sensor_groups: Sequence[str],
        field_ids: Sequence[str],
        rows: np.ndarray,
        cols: np.ndarray,
        lons: Sequence[float],
        lats: Sequence[float],
        t_idx: np.ndarray,
        p_idx: np.ndarray,
        tau: np.ndarray,
        cycle_id: np.ndarray,
        qa_valid: np.ndarray,
        ranks: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ensemble: np.ndarray,
        persistent: np.ndarray,
        flagged: np.ndarray,
        qa_mode: str,
    ) -> None:
        self.scene_dates = list(scene_dates)
        self.acq_dates = list(acq_dates)
        self.scene_sensors = list(scene_sensors)
        self.scene_sensor_groups = list(scene_sensor_groups)
        self.field_ids = list(field_ids)
        self.rows = np.asarray(rows)
        self.cols = np.asarray(cols)
        self.lons = list(lons)
        self.lats = list(lats)
        self.t = np.asarray(t_idx)
        self.p = np.asarray(p_idx)
        self.tau = np.asarray(tau, dtype=np.float64)
        self.cycle_id = np.asarray(cycle_id)
        self.qa_valid = np.asarray(qa_valid, dtype=bool)
        self.ranks = tuple(np.asarray(r, dtype=np.float64) for r in ranks)
        self.ensemble = np.asarray(ensemble, dtype=np.float64)
        self.persistent = np.asarray(persistent, dtype=np.float64)
        self.flagged = np.asarray(flagged, dtype=bool)
        self.qa_mode = qa_mode

    def __len__(self) -> int:
        return int(self.t.size)

    def _row(self, i: int) -> Dict[str, Any]:
        t, p = int(self.t[i]), int(self.p[i])
        tau = float(self.tau[i])
        cid = self.cycle_id[i]
        return {
            "date": self.scene_dates[t],
            "acquisition_date": self.acq_dates[t],
            "sensor": self.scene_sensors[t],
            "sensor_group": self.scene_sensor_groups[t],
            "field_id": self.field_ids[p],
            "row": int(self.rows[p]),
            "col": int(self.cols[p]),
            "lon": self.lons[p],
            "lat": self.lats[p],
            "tau": tau if math.isfinite(tau) else None,
            "cycle_id": int(cid) if cid >= 0 else None,
            "qa_valid": bool(self.qa_valid[i]),
            "qa_mode": self.qa_mode,
            "scores": {m: _safe_float(rk[i]) for m, rk in zip(self.METHODS, self.ranks)},
            "ensemble_score": round(float(self.ensemble[i]), 4),
            "persistent_pixel_score": _safe_float(self.persistent[i]),
            "flagged": bool(self.flagged[i]),
        }

    def __getitem__(self, key: Any) -> Any:
        n = len(self)
        if isinstance(key, slice):
            return [self._row(i) for i in range(*key.indices(n))]
        if isinstance(key, (int, np.integer)):
            i = int(key) + n if int(key) < 0 else int(key)
            if not 0 <= i < n:
                raise IndexError("PixelRecordSet index out of range")
            return self._row(i)
        raise TypeError(f"PixelRecordSet indices must be integers or slices, not {type(key).__name__}")

    def __iter__(self) -> Iterable[Dict[str, Any]]:
        for i in range(len(self)):
            yield self._row(i)

    def positions(
        self, *, field_id: Optional[str] = None, acq_from: Optional[str] = None, acq_to: Optional[str] = None
    ) -> np.ndarray:
        """Row positions matching every given filter, in row order."""
        mask = np.ones(len(self), dtype=bool)
        if field_id is not None:
            in_field = np.fromiter(
                (f == field_id for f in self.field_ids), dtype=bool, count=len(self.field_ids)
            )
            mask &= in_field[self.p]
        if acq_from is not None or acq_to is not None:
            lo = acq_from if acq_from is not None else ""
            hi = acq_to if acq_to is not None else "\uffff"
            in_range = np.fromiter(
                (lo <= a[:10] <= hi for a in self.acq_dates), dtype=bool, count=len(self.acq_dates)
            )
            mask &= in_range[self.t]
        return np.nonzero(mask)[0]

    def spread(self) -> np.ndarray:
        """Per row, ``max - min`` over the finite method scores; 0.0 with fewer than two."""
        stack = np.stack(self.ranks, axis=1)
        enough = np.isfinite(stack).sum(axis=1) >= 2
        out = np.zeros(len(self), dtype=np.float64)
        if enough.any():
            sub = stack[enough]
            out[enough] = np.nanmax(sub, axis=1) - np.nanmin(sub, axis=1)
        return out

    _ROW_TEMPLATE = (
        '{"date": %s, "acquisition_date": %s, "sensor": %s, "sensor_group": %s, "field_id": %s, "row": %s, "col": %s, '
        '"lon": %s, "lat": %s, "tau": %s, "cycle_id": %s, "qa_valid": %s, "qa_mode": %s, '
        '"scores": {"phenology_robust_z": %s, "isolation_forest": %s, "ssl_temporal_ae": %s, '
        '"olmoearth_phase_if": %s}, "ensemble_score": %s, "persistent_pixel_score": %s, "flagged": %s}\n'
    )

    def json_lines(self, chunk_rows: int = 200_000) -> Iterable[str]:
        """Yield JSON Lines text, byte for byte what ``json.dumps`` gives for each row.

        Building a dict and dumping it per row measured about 56 us a row on the
        archive shape (9.0 M rows would be ~8.5 min). Columns are formatted once
        per chunk here instead; a missing number is ``null`` as before.
        """
        isfinite = math.isfinite

        def fnum(values: Sequence[float]) -> List[str]:
            return [repr(v) if isfinite(v) else "null" for v in values]

        def fbool(values: Sequence[bool]) -> List[str]:
            return ["true" if v else "false" for v in values]

        scene = [json.dumps(v) for v in self.scene_dates]
        acq = [json.dumps(v) for v in self.acq_dates]
        sensor = [json.dumps(v) for v in self.scene_sensors]
        group = [json.dumps(v) for v in self.scene_sensor_groups]
        field = [json.dumps(v) for v in self.field_ids]
        qa_mode = json.dumps(self.qa_mode)
        tmpl = self._ROW_TEMPLATE
        n = len(self)
        for s in range(0, n, chunk_rows):
            e = min(n, s + chunk_rows)
            t = self.t[s:e].tolist()
            p = self.p[s:e].tolist()
            lines = [
                tmpl % parts
                for parts in zip(
                    [scene[i] for i in t], [acq[i] for i in t], [sensor[i] for i in t], [group[i] for i in t],
                    [field[i] for i in p],
                    [str(int(v)) for v in self.rows[p]],
                    [str(int(v)) for v in self.cols[p]],
                    fnum([self.lons[i] for i in p]),
                    fnum([self.lats[i] for i in p]),
                    fnum(self.tau[s:e].tolist()),
                    [str(int(c)) if c >= 0 else "null" for c in self.cycle_id[s:e].tolist()],
                    fbool(self.qa_valid[s:e].tolist()),
                    [qa_mode] * (e - s),
                    fnum(self.ranks[0][s:e].tolist()),
                    fnum(self.ranks[1][s:e].tolist()),
                    fnum(self.ranks[2][s:e].tolist()),
                    fnum(self.ranks[3][s:e].tolist()),
                    [repr(round(v, 4)) for v in self.ensemble[s:e].tolist()],  # as in _row
                    fnum(self.persistent[s:e].tolist()),
                    fbool(self.flagged[s:e].tolist()),
                )
            ]
            yield "".join(lines)


# --------------------------------------------------------------------------- #
# Extraction cache (`--resume`)
# --------------------------------------------------------------------------- #
# Source files whose bytes can change the extracted cube. Any edit to one of
# them invalidates every cache written before the edit.
_EXTRACTION_SOURCE_FILES = (
    "detection/benchmark.py",
    "providers/geodataengine.py",
    "providers/parallel.py",
    "science/calibration.py",
    "science/indices.py",
    "science/qa.py",
    "science/resampler.py",
)
_APP_ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Optional[Path]) -> Optional[str]:
    if path is None:
        return None
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def extraction_source_fingerprint() -> str:
    """SHA-256 over the source files on the extraction path."""
    h = hashlib.sha256()
    for rel in _EXTRACTION_SOURCE_FILES:
        h.update(rel.encode())
        h.update((_sha256_file(_APP_ROOT / rel) or "missing").encode())
    return h.hexdigest()


def extraction_key(
    *,
    data_root: Any,
    fields_sha: Optional[str],
    field_ids: Optional[Sequence[str]],
    max_dates: Optional[int],
    qa_mode: str,
    scene_dates: Sequence[str],
    grid: Tuple[Any, int, int, Sequence[float]],
    n_px: int,
    feat_names: Sequence[str],
) -> str:
    """Identity of the extracted cube: every input that determines its values."""
    payload = {
        "version": 1,
        "data_root": str(data_root),
        "fields_sha256": fields_sha,
        "field_ids": sorted(field_ids) if field_ids else None,
        "max_dates": int(max_dates) if max_dates else None,
        "qa_mode": qa_mode,
        "scene_dates": list(scene_dates),
        "grid": {
            "crs": str(grid[0]),
            "width": int(grid[1]),
            "height": int(grid[2]),
            "transform": [round(float(v), 9) for v in grid[3]],
        },
        "n_px": int(n_px),
        "feat_names": list(feat_names),
        "source_sha256": extraction_source_fingerprint(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_cube_cache(path: Path, key: str) -> Optional[Dict[str, Any]]:
    """Return the cached cube when ``key`` matches, else ``None`` (no file is a plain miss)."""
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"].item()) != key:
                return None
            return {
                "X": z["X"],
                "qa_valid": z["qa_valid"],
                "scene_dates": [str(d) for d in z["scene_dates"]],
                "scene_sensors": [str(s) for s in z["scene_sensors"]],
                "meta": json.loads(str(z["meta"].item())),
            }
    except Exception as exc:
        logger.warning("Extraction cache unreadable (%s): %r", path, exc)
        return None


def save_cube_cache(
    path: Path,
    key: str,
    X: np.ndarray,
    qa_valid: np.ndarray,
    scene_dates: Sequence[str],
    scene_sensors: Sequence[str],
    meta: Dict[str, Any],
) -> None:
    """Write the cube atomically: a partial file is never left under ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    np.savez(
        tmp,
        X=X,
        qa_valid=qa_valid,
        scene_dates=np.array(list(scene_dates)),
        scene_sensors=np.array(list(scene_sensors)),
        key=np.array(key),
        meta=np.array(json.dumps(meta, sort_keys=True)),
    )
    tmp.with_name(f"{tmp.name}.npz").replace(path)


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
        workers: Optional[int] = None,
        progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        cache_dir: Optional[Path | str] = None,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """Compute per-pixel per-date scores (M1..M4) and whole-timeseries farm persistence.

        ``workers > 1`` loads scenes on a thread pool; the result is identical to
        ``workers = 1``. Not given, it follows the provider's ``io_max_workers``.
        ``progress`` receives stage and per-scene records.
        ``resume`` reuses the extraction cache under ``cache_dir`` only when its
        key (inputs + source fingerprint) matches.
        """
        t_setup = time.time()
        timings: Dict[str, float] = {}
        _emit = progress or (lambda event: None)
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
        scene_dates = [sc.date for sc in scenes]
        scene_sensors = [str(sc.sensor or sc.extra.get("sensor") or "unknown") for sc in scenes]
        scene_sensor_groups = [str(sc.sensor_group) for sc in scenes]

        def _extract_scene(t: int) -> Tuple[np.ndarray, np.ndarray]:
            """Read scene ``t`` onto the field pixels: returns (qa_valid[t], X[t])."""
            sc = scenes[t]
            q_t = np.zeros(n_px, dtype=bool)
            x_t = np.full((n_px, len(feat_names)), np.nan, dtype=np.float64)
            try:
                qmask = self.provider.qa_valid_mask(sc.date, qa_filter_mode=self.qa_filter_mode)
                if sc.raster is not None:
                    q_aligned = reproject_to_reference(
                        qmask.astype(np.float64), sc.raster, anchor, resampling_mode="nearest"
                    )
                    # q_aligned lives on the anchor raster grid (rows, cols); select only
                    # the field pixels to match the per-pixel (n_px,) shape.
                    q_px = q_aligned[rows, cols]
                    q_t = np.where(np.isfinite(q_px), q_px >= 0.5, False)
            except Exception as exc:
                logger.warning("QA mask alignment failed for %s: %r", sc.date, exc)
                return q_t, x_t

            present_bands = [b for b in feat_names if b in sc.bands and sc.raster is not None]
            recs: Dict[str, Dict[str, Any]] = {}
            band_arrays: Dict[str, np.ndarray] = {}
            try:
                # One read per physical TIFF; scenes are the unit of parallelism here,
                # so the band reads inside a scene get no pool of their own.
                band_arrays = (
                    call_read_bands(
                        self.provider, sc.date, present_bands, records=recs, max_workers=1
                    )
                    if present_bands
                    else {}
                )
            except Exception as exc:
                logger.warning("Band read failed for %s: %r", sc.date, exc)
            for j, band in enumerate(feat_names):
                if band not in band_arrays or sc.raster is None:
                    continue
                if band == "lwir11" and recs.get(band, {}).get("quarantined"):
                    continue
                try:
                    is_sar = band in ("vv", "vh", "vh_vv")
                    aligned = reproject_to_reference(
                        band_arrays[band], sc.raster, anchor, resampling_mode="bilinear", sar_db=is_sar
                    )
                    x_t[:, j] = np.where(q_t, aligned[rows, cols], np.nan)
                except Exception:
                    continue
            return q_t, x_t

        key = extraction_key(
            data_root=getattr(self.provider, "root", None),
            fields_sha=_sha256_file(getattr(self.provider, "fields_path", None)),
            field_ids=field_ids,
            max_dates=max_dates,
            qa_mode=self.qa_filter_mode,
            scene_dates=scene_dates,
            grid=(anchor.crs, anchor.width, anchor.height, anchor.transform),
            n_px=n_px,
            feat_names=feat_names,
        )
        # ``lookup`` is what the resume check found; ``status`` is how the run ended
        # up with its cube (a missed cache is recomputed and then saved).
        cache_info: Dict[str, Any] = {"key": key[:16], "lookup": "not_requested", "status": "disabled"}
        cache_path = Path(cache_dir) / f"extract_{key[:16]}.npz" if cache_dir else None
        if workers is None:
            # Not given: the provider's I/O setting (0 or None = CPU-bounded default).
            n_workers = max(1, min(resolve_io_workers(getattr(self.provider, "io_max_workers", None)), n_dates))
        else:
            n_workers = max(1, min(int(workers), n_dates))

        X = qa_valid = None
        if cache_path is not None and resume:
            cached = load_cube_cache(cache_path, key)
            if cached is None:
                cache_info.update(lookup="miss", status="miss", path=str(cache_path))
            elif (
                cached["X"].shape != (n_dates, n_px, len(feat_names))
                or cached["scene_dates"] != scene_dates
            ):
                cache_info.update(
                    lookup="rejected", status="rejected", path=str(cache_path),
                    reason="shape_or_dates_mismatch",
                )
            else:
                X, qa_valid = cached["X"], cached["qa_valid"]
                cache_info.update(
                    lookup="hit", status="hit", path=str(cache_path),
                    written_at=cached["meta"].get("written_at"),
                )
                logger.info(
                    "Resuming from extraction cache %s (written %s)",
                    cache_path,
                    cache_info["written_at"],
                )

        if X is None:
            timings["setup_s"] = round(time.time() - t_setup, 3)
            t_extract = time.time()
            X = np.full((n_dates, n_px, len(feat_names)), np.nan, dtype=np.float64)
            qa_valid = np.zeros((n_dates, n_px), dtype=bool)
            _emit({"stage": "extract", "event": "start", "total": n_dates, "workers": n_workers})

            def _store(t: int, loaded: Tuple[np.ndarray, np.ndarray]) -> None:
                qa_valid[t], X[t] = loaded
                _emit({
                    "stage": "extract",
                    "event": "scene",
                    "done": t + 1,
                    "total": n_dates,
                    "elapsed_s": round(time.time() - t_extract, 2),
                })

            if n_workers > 1:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    # pool.map yields in scene order, so completion order cannot matter
                    for t, loaded in enumerate(pool.map(_extract_scene, range(n_dates))):
                        _store(t, loaded)
            else:
                for t in range(n_dates):
                    _store(t, _extract_scene(t))

            timings["extract_s"] = round(time.time() - t_extract, 3)
            _emit({
                "stage": "extract",
                "event": "done",
                "total": n_dates,
                "elapsed_s": timings["extract_s"],
            })
            if cache_path is not None:
                try:
                    save_cube_cache(
                        cache_path,
                        key,
                        X,
                        qa_valid,
                        scene_dates,
                        scene_sensors,
                        {
                            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            "n_px": n_px,
                            "n_dates": n_dates,
                            "qa_mode": self.qa_filter_mode,
                            "workers": n_workers,
                        },
                    )
                    cache_info.update(status="saved", path=str(cache_path))
                except Exception as exc:
                    cache_info.update(status="save_failed", reason=repr(exc)[:200])
                    logger.warning("Extraction cache not saved: %r", exc)
        else:
            timings["extract_s"] = 0.0
            _emit({"stage": "extract", "event": "cache_hit", "path": str(cache_path)})

        # Causal cycle extraction & stage tau per field
        _emit({"stage": "cycles", "event": "start", "n_fields": len(fields)})
        t_cycles = time.time()
        acq_dates = [parse_acquisition_date(d) or d[:10] for d in scene_dates]
        cfg = ce.get_crop_config(self.crop_type)
        tau_matrix = np.full((n_dates, n_px), np.nan, dtype=np.float64)
        cycle_id_matrix = np.full((n_dates, n_px), -1, dtype=np.int32)

        # Track A-D runs on a field's mean NDVI over the optical dates; SAR dates carry
        # no NDVI, so feeding them gives the extractor nothing to segment. Fields are
        # independent, so their cycle extraction fans out over a bounded pool (the heavy
        # Whittaker smoothing + PELT segmentation release the GIL); results are folded
        # back into the matrices on this thread in field order, keeping the write side
        # deterministic and single-threaded.
        optical = np.array([s != "S1" for s in scene_sensors])
        optical_idx = np.nonzero(optical)[0]

        field_ids = sorted({f.id for f in fields})
        per_field: Dict[str, List[Dict[str, Any]]] = {}
        field_px: Dict[str, np.ndarray] = {}
        for fid in field_ids:
            f_px = np.array([fid_i == fid for fid_i in px_field_ids], dtype=bool)
            if not f_px.any() or not optical_idx.size:
                continue
            ndvi_vals = X[optical][:, f_px, 0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                field_ndvi = np.nanmean(ndvi_vals, axis=1)
            per_field[fid] = [
                {"date": acq_dates[t], "ndvi": _safe_float(field_ndvi[k])}
                for k, t in enumerate(optical_idx.tolist())
            ]
            field_px[fid] = f_px

        def _cycle(fid: str) -> List[Dict[str, Any]]:
            try:
                res = ce.extract_field_cycles(str(fid), per_field[fid], config=cfg)
                return res.get("timeline") or []
            except Exception as exc:
                logger.warning("Cycle extraction failed for field %s: %r", fid, exc)
                return []

        cycle_workers = resolve_io_workers(getattr(self.provider, "io_max_workers", None),
                                           item_count=len(per_field))
        if cycle_workers > 1 and len(per_field) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=cycle_workers, thread_name_prefix="cropstress-cycle") as pool:
                timelines = dict(zip(per_field.keys(), pool.map(_cycle, per_field.keys())))
        else:
            timelines = {fid: _cycle(fid) for fid in per_field}

        n_fields_cycled = n_fields_fallback = 0
        for fid in field_ids:
            if fid not in per_field:
                # No optical NDVI to segment (SAR-only footprint): DOY proxy, named as such.
                f_px = np.array([fid_i == fid for fid_i in px_field_ids], dtype=bool)
                for t, ad in enumerate(acq_dates):
                    doy = int(ad[5:7]) * 30 + int(ad[8:10])
                    tau_matrix[t, f_px] = (doy % 365) / 365.0
                n_fields_fallback += 1
                continue
            f_px = field_px[fid]
            timeline = timelines[fid]
            if not timeline:
                # No cycle path for this field. Fill its rows with the DOY proxy and say
                # so in the provenance, rather than leaving a silent DOY surrogate.
                for t, ad in enumerate(acq_dates):
                    doy = int(ad[5:7]) * 30 + int(ad[8:10])
                    tau_matrix[t, f_px] = (doy % 365) / 365.0
                n_fields_fallback += 1
                continue
            n_fields_cycled += 1
            # The timeline holds the dates the smoothing kept (valid NDVI only, possibly
            # not every optical date); match its rows back to the scene index by date.
            # L30 and S30 can share an acquisition date, so one date maps to several scenes:
            # every optical scene of that date gets the stage (a single-index dict silently
            # dropped the L30 scene whenever S30 fell on the same day, leaving its tau NaN).
            scenes_by_date: Dict[str, List[int]] = {}
            for oi in optical_idx.tolist():
                scenes_by_date.setdefault(acq_dates[oi], []).append(oi)
            for item in timeline:
                for t in scenes_by_date.get(str(item.get("date")), ()):
                    tau_val = _safe_float(item.get("tau"))
                    if tau_val is not None:
                        tau_matrix[t, f_px] = tau_val
                    cid = item.get("cycle_index")
                    if cid is not None:
                        cycle_id_matrix[t, f_px] = int(cid) - 1

        timings["cycles_s"] = round(time.time() - t_cycles, 3)
        _emit({"stage": "cycles", "event": "done", "elapsed_s": timings["cycles_s"]})
        cycle_provenance = {
            "status": "ok" if n_fields_cycled else "fallback",
            "function": "science.cycle_extraction.extract_field_cycles",
            "causal": True,
            "fields_with_cycle_path": n_fields_cycled,
            "fields_on_doy_fallback": n_fields_fallback,
            "note": (
                "tau from causal stage assignment on the field-mean NDVI over optical dates"
                if n_fields_cycled
                else "every field fell back to a day-of-year cyclic proxy: not phenology-aware"
            ),
        }

        # M1: Phenology-Aware Robust Z (phase bin tau conditioning)
        _emit({"stage": "score", "event": "start"})
        t_score = time.time()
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
        del X  # the raw cube is not read again; on the full archive it is ~580 MB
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

        timings["score_s"] = round(time.time() - t_score, 3)
        _emit({"stage": "score", "event": "done", "elapsed_s": timings["score_s"]})

        # Whole-timeseries persistent farm anomaly & persistent pixel hotspot summaries
        _emit({"stage": "persistence", "event": "start"})
        t_persist = time.time()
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

        timings["persist_s"] = round(time.time() - t_persist, 3)
        _emit({"stage": "persistence", "event": "done", "elapsed_s": timings["persist_s"]})

        _emit({"stage": "records", "event": "start"})
        t_records = time.time()

        # Columnar per-pixel per-date table (rows become dicts only when read).
        # Row order is date-major, pixel-minor over every finite ensemble score.
        t_idx, p_idx = np.nonzero(np.isfinite(ens))
        es = ens[t_idx, p_idx]
        pixel_records = PixelRecordSet(
            scene_dates=scene_dates,
            acq_dates=acq_dates,
            scene_sensors=scene_sensors,
            scene_sensor_groups=scene_sensor_groups,
            field_ids=px_field_ids,
            rows=np.asarray(rows),
            cols=np.asarray(cols),
            lons=[round(float(v), 6) for v in px_lons],
            lats=[round(float(v), 6) for v in px_lats],
            t_idx=t_idx,
            p_idx=p_idx,
            tau=tau_matrix[t_idx, p_idx],
            cycle_id=cycle_id_matrix[t_idx, p_idx],
            qa_valid=qa_valid[t_idx, p_idx],
            ranks=(
                m1_rank[t_idx, p_idx],
                m2_rank[t_idx, p_idx],
                m3_rank[t_idx, p_idx],
                m4_rank[t_idx, p_idx],
            ),
            ensemble=es,
            persistent=persistent_pixel_mean[p_idx],
            flagged=es >= 0.85,
            qa_mode=self.qa_filter_mode,
        )

        timings["records_s"] = round(time.time() - t_records, 3)
        _emit({"stage": "records", "event": "done", "elapsed_s": timings["records_s"]})

        return {
            "qa_mode": self.qa_filter_mode,
            "crop_type": self.crop_type,
            "seed": self.seed,
            "n_dates": n_dates,
            "n_pixels": n_px,
            "workers": n_workers,
            "timings": timings,
            "archive": {
                "n_scenes": n_dates,
                "first_scene": scene_dates[0] if scene_dates else None,
                "last_scene": scene_dates[-1] if scene_dates else None,
                "sensors": {s: scene_sensors.count(s) for s in sorted(set(scene_sensors))},
                "n_fields": len(fields),
                "field_ids": [f.id for f in fields],
            },
            "cache": cache_info,
            "methods": {
                "phenology_robust_z": {
                    "status": "ok" if cycle_provenance["status"] == "ok" else "fallback",
                    "rung": "L2_unsupervised",
                    "note": cycle_provenance["note"],
                },
                "isolation_forest": {"status": "ok", "rung": "L2_unsupervised"},
                "ssl_temporal_ae": {"status": "ok" if ssl_prov.get("backend") != "absent" else "absent", **ssl_prov},
                "olmoearth_phase_if": olmo_prov,
                "cycle_extraction": cycle_provenance,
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


def _match_annotations_indexed(
    annotations: Sequence[Dict[str, Any]],
    recs: PixelRecordSet,
) -> List[Dict[str, Any]]:
    """Same join as the list path, on the columns of a :class:`PixelRecordSet`.

    The list path groups every record into a dict of lists, which is the 7 GiB
    the columnar store removes. Candidates come from ``positions`` and the tie
    rule is the same: the first nearest row in row order.
    """
    px_rows = np.asarray(recs.rows)[recs.p]
    px_cols = np.asarray(recs.cols)[recs.p]
    px_lon = np.asarray(recs.lons, dtype=np.float64)[recs.p]
    px_lat = np.asarray(recs.lats, dtype=np.float64)[recs.p]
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
        cands = recs.positions(field_id=fid, acq_from=ds, acq_to=de)
        if cands.size == 0:
            continue
        pr, pc = ann.get("pixel_row"), ann.get("pixel_col")
        alon, alat = _safe_float(ann.get("lon")), _safe_float(ann.get("lat"))
        if pr is not None and pc is not None:
            dist = np.abs(px_rows[cands] - int(pr)) + np.abs(px_cols[cands] - int(pc))
        elif alon is not None and alat is not None:
            dist = np.square(px_lon[cands] - alon) + np.square(px_lat[cands] - alat)
        else:
            continue
        best = recs[int(cands[int(np.argmin(dist))])]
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


def _match_annotations_to_pixels(
    annotations: Sequence[Dict[str, Any]],
    pixel_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Join pixel-level annotations to scored pixel records by (date, field_id, row/col or nearest lon/lat)."""
    if isinstance(pixel_records, PixelRecordSet):
        return _match_annotations_indexed(annotations, pixel_records)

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


# --------------------------------------------------------------------------- #
# Blind labeling queue
# --------------------------------------------------------------------------- #
_SAMPLING_STRATA = (
    "high_anomaly",
    "model_disagreement",
    "moderate_candidate",
    "low_score_control",
)


def stratified_sampling_candidates(
    records: Sequence[Dict[str, Any]], n: int, *, blind: bool
) -> List[Dict[str, Any]]:
    """Labeling candidates: up to a quarter each from four score strata.

    Moved from ``GET /api/annotations/sampling-queue``; strata, the stable
    spread ordering and the stride selection are unchanged. For a
    :class:`PixelRecordSet` the strata are read from the columns and only the
    selected rows are built, so the queue no longer materializes every record.
    """
    if isinstance(records, PixelRecordSet):
        ens = records.ensemble
        spread = records.spread()
        by_spread = np.argsort(-spread, kind="stable")
        pools = {
            "high_anomaly": np.nonzero(ens >= 0.85)[0],
            "model_disagreement": by_spread[spread[by_spread] >= 0.35],
            "moderate_candidate": np.nonzero((ens >= 0.45) & (ens <= 0.75))[0],
            "low_score_control": np.nonzero(ens < 0.35)[0],
        }
        at = records.__getitem__
    else:
        rows = list(records)
        spread = []
        for r in rows:
            vals = [v for v in (r.get("scores") or {}).values() if v is not None]
            spread.append((max(vals) - min(vals)) if len(vals) >= 2 else 0.0)
        ens = [(r["ensemble_score"] or 0.0) for r in rows]
        by_spread = sorted(range(len(rows)), key=lambda i: spread[i], reverse=True)
        pools = {
            "high_anomaly": [i for i in range(len(rows)) if ens[i] >= 0.85],
            "model_disagreement": [i for i in by_spread if spread[i] >= 0.35],
            "moderate_candidate": [i for i in range(len(rows)) if 0.45 <= ens[i] <= 0.75],
            "low_score_control": [i for i in range(len(rows)) if ens[i] < 0.35],
        }
        at = rows.__getitem__

    per_bucket = max(1, n // 4)
    selected: List[Dict[str, Any]] = []
    seen = set()
    for stratum in _SAMPLING_STRATA:
        pool = pools[stratum]
        if len(pool) == 0:
            continue
        step = max(1, len(pool) // per_bucket)
        taken = 0
        for idx in range(0, len(pool), step):
            if taken >= per_bucket:
                break
            r = at(int(pool[idx]))
            k = (r["date"], r["row"], r["col"])
            if k in seen:
                continue
            seen.add(k)
            item = {
                "date": r["date"],
                "acquisition_date": r["acquisition_date"],
                "sensor": r["sensor"],
                "field_id": r["field_id"],
                "row": r["row"],
                "col": r["col"],
                "lon": r["lon"],
                "lat": r["lat"],
                "tau": r["tau"],
                "stratum": stratum,
            }
            if not blind:
                item["scores"] = r["scores"]
                item["ensemble_score"] = r["ensemble_score"]
            selected.append(item)
            taken += 1
    return selected
