"""Lightweight, CPU-friendly unsupervised anomaly scoring methods.

All methods return one raw score per sample (higher = more anomalous).
Scores are converted to percentile ranks before ensembling so heterogeneous
scales become comparable. Absent or unassessable entries remain ``NaN``,
never fabricated as zeros. Everything is deterministic given ``seed``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

EPS = 1e-9
DEFAULT_SEED = 42


def _nan_cols(X: np.ndarray) -> np.ndarray:
    """Replace NaNs with the column median (0 if the column is all-NaN) for sklearn."""
    X = np.asarray(X, dtype=np.float64)
    if not np.isnan(X).any():
        return X
    med = np.zeros(X.shape[1], dtype=np.float64)
    has_finite = np.isfinite(X).any(axis=0)
    if has_finite.any():
        med[has_finite] = np.nanmedian(X[:, has_finite], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(np.isnan(X))
    X = X.copy()
    X[inds] = np.take(med, inds[1])
    return X


def percentile_rank(scores: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Rank scores into (0, 1] (average ranks for ties). Absent/invalid -> NaN."""
    scores = np.asarray(scores, dtype=np.float64)
    out = np.full(scores.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(scores) if valid is None else (np.asarray(valid, dtype=bool) & np.isfinite(scores))
    if mask.sum() == 0:
        return out
    vals = scores[mask]
    order = vals.argsort()
    ranks = np.empty_like(vals, dtype=np.float64)
    ranks[order] = np.arange(1, len(vals) + 1, dtype=np.float64)
    _, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
    if len(counts) < len(vals):
        cum = np.cumsum(counts)
        start = cum - counts
        avg = (start + cum + 1) / 2.0
        ranks = avg[inv]
    out[mask] = ranks / len(vals)
    return out


def robust_zscore(X: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Max absolute robust z-score across features (median/MAD scaling).

    Rows with no finite features (or marked invalid) receive ``NaN``.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.shape[1] == 0:
        return np.full(X.shape[0], np.nan, dtype=np.float64)
    has_finite_col = np.isfinite(X).any(axis=0)
    med = np.full(X.shape[1], np.nan, dtype=np.float64)
    mad = np.full(X.shape[1], np.nan, dtype=np.float64)
    std = np.full(X.shape[1], np.nan, dtype=np.float64)
    if has_finite_col.any():
        X_ok = X[:, has_finite_col]
        med_ok = np.nanmedian(X_ok, axis=0)
        med[has_finite_col] = med_ok
        mad[has_finite_col] = np.nanmedian(np.abs(X_ok - med_ok), axis=0)
        std[has_finite_col] = np.nanstd(X_ok, axis=0)
    scale = 1.4826 * mad
    scale = np.where(np.isfinite(scale) & (scale >= EPS), scale, std)
    safe_scale = np.where(np.isfinite(scale) & (scale >= EPS), scale, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.abs((X - med) / safe_scale)
    has_finite_row = np.isfinite(z).any(axis=1)
    zmax = np.full(X.shape[0], np.nan, dtype=np.float64)
    if has_finite_row.any():
        zmax[has_finite_row] = np.nanmax(z[has_finite_row], axis=1)
    zmax = np.where(np.isfinite(zmax), zmax, np.nan)
    if valid is not None:
        zmax = np.where(np.asarray(valid, dtype=bool), zmax, np.nan)
    return zmax


def isolation_forest_scores(
    X: np.ndarray, seed: int = DEFAULT_SEED, n_estimators: int = 100
) -> np.ndarray:
    from sklearn.ensemble import IsolationForest

    Xc = _nan_cols(X)
    clf = IsolationForest(
        n_estimators=n_estimators,
        contamination="auto",
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(Xc)
    return -clf.score_samples(Xc)


def lof_scores(
    X: np.ndarray,
    seed: int = DEFAULT_SEED,
    n_neighbors: int = 20,
    max_fit: int = 4000,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return LOF scores plus the estimator/fallback actually used."""
    from sklearn.neighbors import LocalOutlierFactor

    Xc = _nan_cols(X)
    n = Xc.shape[0]
    provenance: Dict[str, Any] = {
        "method": "lof",
        "estimator": "local_outlier_factor",
        "fallback": None,
        "reason": None,
    }
    if n <= 2:
        provenance.update(
            estimator="zero_scores",
            fallback="zero_scores",
            reason=f"insufficient_samples: n={n}, need at least 3",
        )
        return np.zeros(n), provenance
    k = min(n_neighbors, n - 1)
    if n > max_fit:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_fit, replace=False)
        fit_X = Xc[idx]
    else:
        fit_X = Xc
    clf = LocalOutlierFactor(
        n_neighbors=k, novelty=True, contamination="auto", p=2
    )
    try:
        clf.fit(fit_X)
        scores = np.asarray(clf.score_samples(Xc), dtype=np.float64)
    except Exception as exc:
        provenance.update(
            estimator="zero_scores",
            fallback="zero_scores",
            reason=f"{type(exc).__name__}: {exc}"[:400],
        )
        return np.zeros(n), provenance
    finite = np.isfinite(scores)
    if not finite.all():
        scores = np.where(finite, scores, np.nan)
        provenance.update(
            fallback="nonfinite_to_nan",
            reason=f"marked {int((~finite).sum())} non-finite score(s) as absent (NaN)",
        )
    return scores, provenance


def robust_mahalanobis_scores(
    X: np.ndarray, seed: int = DEFAULT_SEED, max_fit: int = 2000
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Return Mahalanobis scores and the covariance estimator actually used."""
    from sklearn.covariance import MinCovDet

    Xc = _nan_cols(X)
    n = Xc.shape[0]
    provenance: Dict[str, Any] = {
        "method": "mahalanobis",
        "estimator": "minimum_covariance_determinant",
        "fallback": None,
        "reason": None,
    }
    min_samples = max(8, Xc.shape[1] + 2)
    if n < min_samples:
        provenance.update(
            estimator="zero_scores",
            fallback="zero_scores",
            reason=f"insufficient_samples: n={n}, need at least {min_samples}",
        )
        return np.zeros(n), provenance
    if n > max_fit:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_fit, replace=False)
        fit_X = Xc[idx]
    else:
        fit_X = Xc
    try:
        mcd = MinCovDet(support_fraction=0.75, random_state=seed)
        mcd.fit(fit_X)
        d = mcd.mahalanobis(Xc)
    except Exception as mcd_exc:
        from sklearn.covariance import EmpiricalCovariance

        try:
            ec = EmpiricalCovariance().fit(fit_X)
            d = ec.mahalanobis(Xc)
            provenance.update(
                estimator="empirical_covariance",
                fallback="empirical_covariance",
                reason=f"minimum_covariance_determinant failed: {type(mcd_exc).__name__}: {mcd_exc}"[:400],
            )
        except Exception as empirical_exc:
            provenance.update(
                estimator="zero_scores",
                fallback="zero_scores",
                reason=(
                    f"minimum_covariance_determinant failed: {type(mcd_exc).__name__}: {mcd_exc}; "
                    f"empirical_covariance failed: {type(empirical_exc).__name__}: {empirical_exc}"
                )[:400],
            )
            return np.zeros(n), provenance
    d = np.asarray(d, dtype=np.float64)
    finite = np.isfinite(d)
    if not finite.all():
        d = np.where(finite, d, np.nan)
        prior = provenance.get("fallback")
        provenance["fallback"] = (
            f"{prior}+nonfinite_to_nan" if prior else "nonfinite_to_nan"
        )
        detail = f"marked {int((~finite).sum())} non-finite distance(s) as absent (NaN)"
        provenance["reason"] = (
            f"{provenance['reason']}; {detail}" if provenance.get("reason") else detail
        )
    return d, provenance


def causal_temporal_deviation_scores(
    series: np.ndarray,
    valid_dates: Optional[np.ndarray] = None,
    min_history: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Past-only robust temporal scores with leave-current-date-out baselines."""
    s = np.asarray(series, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError("series must be (n_dates, n_samples)")
    if min_history < 2:
        raise ValueError("min_history must be at least 2 to estimate temporal spread")
    n_dates, n_samples = s.shape
    if valid_dates is None:
        valid = np.ones(n_dates, dtype=bool)
    else:
        valid = np.asarray(valid_dates, dtype=bool)
        if valid.shape != (n_dates,):
            raise ValueError("valid_dates must have shape (n_dates,)")

    scores = np.full((n_dates, n_samples), np.nan, dtype=np.float64)
    history_n = np.zeros((n_dates, n_samples), dtype=np.int32)
    for i in range(n_dates):
        prior_rows = valid[:i]
        if prior_rows.any():
            history = s[:i][prior_rows]
            counts = np.isfinite(history).sum(axis=0)
            history_n[i] = counts
        else:
            continue
        if not valid[i]:
            continue
        med = np.full(n_samples, np.nan, dtype=np.float64)
        mad = np.full(n_samples, np.nan, dtype=np.float64)
        std = np.full(n_samples, np.nan, dtype=np.float64)
        has_hist = counts > 0
        if has_hist.any():
            hist_ok = history[:, has_hist]
            med_ok = np.nanmedian(hist_ok, axis=0)
            med[has_hist] = med_ok
            mad[has_hist] = np.nanmedian(np.abs(hist_ok - med_ok), axis=0)
            std[has_hist] = np.nanstd(hist_ok, axis=0)
        robust_scale = 1.4826 * mad
        scale = np.where(
            np.isfinite(robust_scale) & (robust_scale > EPS),
            robust_scale,
            std,
        )
        assessable = (
            (counts >= min_history)
            & np.isfinite(s[i])
            & np.isfinite(med)
            & np.isfinite(scale)
            & (scale > EPS)
        )
        scores[i, assessable] = np.abs(
            (s[i, assessable] - med[assessable]) / scale[assessable]
        )
    return scores, history_n


def temporal_deviation_scores(
    series: np.ndarray,
    valid_dates: Optional[np.ndarray] = None,
) -> np.ndarray:
    scores, _history_n = causal_temporal_deviation_scores(series, valid_dates)
    return scores


def temporal_trend_slopes(series: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Least-squares slope per sample over coordinates ``x``. Undefined -> NaN."""
    s = np.asarray(series, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_d, n_s = s.shape
    slopes = np.full(n_s, np.nan, dtype=np.float64)
    if n_d < 2:
        return slopes
    xm = np.nanmean(x) if np.isfinite(x).any() else np.nan
    if not np.isfinite(xm):
        return slopes
    for i in range(n_s):
        col = s[:, i]
        m = np.isfinite(col) & np.isfinite(x)
        if m.sum() < 2:
            continue
        xc = x[m] - x[m].mean()
        yc = col[m] - col[m].mean()
        d2 = float((xc ** 2).sum())
        if d2 > EPS:
            slopes[i] = float((xc * yc).sum() / d2)
    return slopes


def spatial_deviation_scores(grid: np.ndarray) -> np.ndarray:
    """Deviation of each cell from its 8-neighbour ring median (NaN when undefined)."""
    from scipy.ndimage import generic_filter

    g = np.asarray(grid, dtype=np.float64)

    def _ring_z(window: np.ndarray) -> float:
        center = window[len(window) // 2]
        if not np.isfinite(center):
            return np.nan
        ring = np.delete(window, len(window) // 2)
        ring = ring[np.isfinite(ring)]
        if ring.size < 3:
            return np.nan
        med = float(np.median(ring))
        mad = float(np.median(np.abs(ring - med)))
        scale = 1.4826 * mad
        if scale < EPS:
            scale = float(np.std(ring))
        if scale < EPS:
            return 0.0 if abs(float(center) - med) < EPS else np.nan
        return float(abs(float(center) - med) / scale)

    out = generic_filter(g, _ring_z, size=3, mode="constant", cval=np.nan)
    out[~np.isfinite(g)] = np.nan
    return out


def block_reduce(arr: np.ndarray, patch_size: int, func=np.nanmean) -> Tuple[np.ndarray, np.ndarray]:
    """Reduce a 2-D array to non-overlapping patch aggregates."""
    a = np.asarray(arr, dtype=np.float64)
    h, w = a.shape
    hr, wr = h // patch_size, w // patch_size
    if hr == 0 or wr == 0:
        raise ValueError(f"array {a.shape} too small for patch_size={patch_size}")
    cropped = a[: hr * patch_size, : wr * patch_size]
    blocks = (
        cropped.reshape(hr, patch_size, wr, patch_size)
        .transpose(0, 2, 1, 3)
        .reshape(hr * wr, patch_size * patch_size)
    )
    finite = np.isfinite(blocks)
    counts = finite.sum(axis=1)
    frac = counts / float(patch_size * patch_size)
    vals = np.full(hr * wr, np.nan, dtype=np.float64)
    if func is np.nanmean:
        totals = np.where(finite, blocks, 0.0).sum(axis=1)
        np.divide(totals, counts, out=vals, where=counts > 0)
    else:
        non_empty = counts > 0
        if non_empty.any():
            with np.errstate(invalid="ignore"):
                vals[non_empty] = func(blocks[non_empty], axis=1)
    vals = np.where(np.isfinite(vals), vals, np.nan)
    return vals, frac
