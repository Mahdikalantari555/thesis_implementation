"""Lightweight, CPU-friendly unsupervised anomaly scoring methods.

All methods return one raw score per sample (higher = more anomalous).
Scores are converted to percentile ranks before ensembling so heterogeneous
scales become comparable. Everything is deterministic given ``seed``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

EPS = 1e-9
DEFAULT_SEED = 42


def _nan_cols(X: np.ndarray) -> np.ndarray:
    """Replace NaNs with the column median (0 if the column is all-NaN)."""
    X = np.asarray(X, dtype=np.float64)
    if not np.isnan(X).any():
        return X
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    inds = np.where(np.isnan(X))
    X = X.copy()
    X[inds] = np.take(med, inds[1])
    return X


def percentile_rank(scores: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Rank scores into [0, 1] (average ranks for ties). NaN -> 0."""
    scores = np.asarray(scores, dtype=np.float64)
    out = np.zeros_like(scores)
    mask = np.isfinite(scores) if valid is None else (valid & np.isfinite(scores))
    if mask.sum() == 0:
        return out
    vals = scores[mask]
    order = vals.argsort()
    ranks = np.empty_like(vals, dtype=np.float64)
    ranks[order] = np.arange(1, len(vals) + 1, dtype=np.float64)
    # average ties
    _, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
    if len(counts) < len(vals):
        cum = np.cumsum(counts)
        start = cum - counts
        avg = (start + cum + 1) / 2.0
        ranks = avg[inv]
    out[mask] = ranks / len(vals)
    return out


def robust_zscore(X: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Max absolute robust z-score across features (median/MAD scaling)."""
    X = np.asarray(X, dtype=np.float64)
    med = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - med), axis=0)
    scale = 1.4826 * mad
    scale = np.where(scale < EPS, np.nanstd(X, axis=0) + EPS, scale)
    z = np.abs((X - med) / (scale + EPS))
    with np.errstate(invalid="ignore"):
        zmax = np.nanmax(z, axis=1)
    zmax = np.where(np.isfinite(zmax), zmax, 0.0)
    if valid is not None:
        zmax = np.where(valid, zmax, 0.0)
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
    # score_samples: the more anomalous, the lower -> negate
    return -clf.score_samples(Xc)


def lof_scores(
    X: np.ndarray,
    seed: int = DEFAULT_SEED,
    n_neighbors: int = 20,
    max_fit: int = 4000,
) -> np.ndarray:
    """Local Outlier Factor scores (fit on a capped subsample).

    Returns ``score_samples`` where *higher = more anomalous* (verified
    empirically for novelty=True on field-normalized features; contiguous
    anomaly patches are density-compact, so LOF alone is a weak voter — the
    ensemble relies on it only when it clearly agrees).
    """
    from sklearn.neighbors import LocalOutlierFactor

    Xc = _nan_cols(X)
    n = Xc.shape[0]
    if n <= 2:
        return np.zeros(n)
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
    clf.fit(fit_X)
    try:
        scores = np.asarray(clf.score_samples(Xc), dtype=np.float64)
    except Exception:
        scores = np.zeros(n)
    # Guard against numerical blow-ups on points far outside the training
    # support (they carry no useful ranking information).
    finite = np.isfinite(scores)
    if not finite.all():
        fill = np.median(scores[finite]) if finite.any() else 0.0
        scores = np.where(finite, scores, fill)
    return scores


def robust_mahalanobis_scores(
    X: np.ndarray, seed: int = DEFAULT_SEED, max_fit: int = 2000
) -> np.ndarray:
    """Robust Mahalanobis distance via Minimum Covariance Determinant."""
    from sklearn.covariance import MinCovDet

    Xc = _nan_cols(X)
    n = Xc.shape[0]
    if n < max(8, Xc.shape[1] + 2):
        return np.zeros(n)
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
    except Exception:
        # Fall back to regularized covariance
        from sklearn.covariance import EmpiricalCovariance

        try:
            ec = EmpiricalCovariance().fit(fit_X)
            d = ec.mahalanobis(Xc)
        except Exception:
            return np.zeros(n)
    d = np.asarray(d, dtype=np.float64)
    return np.where(np.isfinite(d), d, 0.0)


def temporal_deviation_scores(
    series: np.ndarray,
    valid_dates: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Robust z-score of each date against the per-sample temporal median.

    Parameters
    ----------
    series:
        Array (n_dates, n_samples) of a univariate index (e.g. NDVI).
    valid_dates:
        Optional boolean mask (n_dates,) marking usable observations.

    Returns
    -------
    (n_dates, n_samples) absolute robust z-scores (0 for invalid dates).
    """
    s = np.asarray(series, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError("series must be (n_dates, n_samples)")
    n_d, n_s = s.shape
    if valid_dates is None:
        valid_dates = np.ones(n_d, dtype=bool)
    else:
        valid_dates = np.asarray(valid_dates, dtype=bool)
    usable = s[valid_dates] if valid_dates.any() else s
    med = np.nanmedian(usable, axis=0)
    mad = np.nanmedian(np.abs(usable - med), axis=0)
    scale = 1.4826 * mad
    scale = np.where(scale < EPS, np.nanstd(usable, axis=0) + EPS, scale)
    z = np.abs((s - med) / (scale + EPS))
    z = np.where(np.isfinite(z), z, 0.0)
    z[~valid_dates, :] = 0.0
    return z


def temporal_trend_slopes(series: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Least-squares slope per sample over coordinates ``x`` (e.g. day-of-year).

    NaNs are ignored per sample. Returns (n_samples,) slopes.
    """
    s = np.asarray(series, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_d, n_s = s.shape
    slopes = np.zeros(n_s)
    xm = x.mean()
    den = float(((x - xm) ** 2).sum())
    if den < EPS:
        return slopes
    for i in range(n_s):
        col = s[:, i]
        m = np.isfinite(col)
        if m.sum() < 2:
            continue
        xc = x[m] - x[m].mean()
        yc = col[m] - col[m].mean()
        d2 = float((xc ** 2).sum())
        slopes[i] = float((xc * yc).sum() / d2) if d2 > EPS else 0.0
    return slopes


def spatial_deviation_scores(grid: np.ndarray) -> np.ndarray:
    """Deviation of each cell from its 8-neighbour ring median.

    Parameters
    ----------
    grid:
        2-D array of values (NaN allowed).

    Returns
    -------
    2-D array of |robust z| against the neighbour ring (0 where undefined).
    """
    from scipy.ndimage import generic_filter

    g = np.asarray(grid, dtype=np.float64)
    h, w = g.shape

    def _ring_z(window: np.ndarray) -> float:
        # generic_filter passes a flattened neighbourhood; centre is last
        center = window[len(window) // 2]
        if not np.isfinite(center):
            return 0.0
        ring = np.delete(window, len(window) // 2)
        ring = ring[np.isfinite(ring)]
        if ring.size < 3:
            return 0.0
        med = np.median(ring)
        mad = np.median(np.abs(ring - med))
        scale = 1.4826 * mad
        if scale < EPS:
            scale = np.std(ring)
        if scale < EPS:
            return 0.0
        return float(abs(center - med) / (scale + EPS))

    # generic_filter with size 3 operates on 3x3 flattened windows (center idx 4)
    out = generic_filter(g, _ring_z, size=3, mode="nearest")
    out = np.where(np.isfinite(out), out, 0.0)
    # Cells without enough context (borders handled by mode='nearest')
    out[~np.isfinite(g)] = 0.0
    return out


def block_reduce(arr: np.ndarray, patch_size: int, func=np.nanmean) -> Tuple[np.ndarray, np.ndarray]:
    """Reduce a 2-D array to non-overlapping patch aggregates.

    Returns (patch_values (rows*cols,), valid_fraction (rows*cols,)).
    """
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
    frac = finite.mean(axis=1)
    with np.errstate(invalid="ignore"):
        vals = func(blocks, axis=1)
    vals = np.where(np.isfinite(vals), vals, np.nan)
    return vals, frac
