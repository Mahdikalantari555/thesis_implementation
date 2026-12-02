"""Affine-transform based spatial helpers.

Pixel geometry must be computed from the actual affine transform of the
scene grid — never by linearly interpolating bounding-box coordinates
(which is wrong for projected, resampled, or rotated grids). All pixel↔
lon/lat conversions in the API, exports, and inspection panels go through
this module.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from affine import Affine

TransformLike = Union[Affine, Sequence[float], Tuple[float, ...]]

WGS84 = "EPSG:4326"


def to_affine(transform: TransformLike) -> Affine:
    """Coerce a rasterio/GDAL 6-tuple (a, b, c, d, e, f) or Affine to Affine."""
    if isinstance(transform, Affine):
        return transform
    values = tuple(float(v) for v in transform)
    if len(values) != 6:
        raise ValueError(f"Affine transform needs 6 coefficients, got {len(values)}")
    return Affine(*values)


def crs_is_lonlat(crs: Optional[str]) -> bool:
    text = (crs or "").upper()
    return text in ("EPSG:4326", "WGS84", "OGC:CRS84") or "4326" in text


@lru_cache(maxsize=32)
def _transformer(src_crs: str):
    from pyproj import Transformer

    return Transformer.from_crs(src_crs, WGS84, always_xy=True)


@lru_cache(maxsize=32)
def _inverse_transformer(src_crs: str):
    from pyproj import Transformer

    return Transformer.from_crs(WGS84, src_crs, always_xy=True)


# --------------------------------------------------------------------------- #
# pixel -> coordinates
# --------------------------------------------------------------------------- #


def pixel_center_xy(transform: TransformLike, row: int, col: int) -> Tuple[float, float]:
    """Scene-CRS coordinates of a pixel center (affine at col+0.5, row+0.5)."""
    aff = to_affine(transform)
    x, y = aff @ (float(col) + 0.5, float(row) + 0.5)
    return (float(x), float(y))


def pixel_centers_xy(
    transform: TransformLike, rows: np.ndarray, cols: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized :func:`pixel_center_xy` over row/col integer arrays."""
    aff = to_affine(transform)
    rows = np.asarray(rows, dtype=np.float64)
    cols = np.asarray(cols, dtype=np.float64)
    xs = aff.a * (cols + 0.5) + aff.b * (rows + 0.5) + aff.c
    ys = aff.d * (cols + 0.5) + aff.e * (rows + 0.5) + aff.f
    return xs, ys


def xy_to_lonlat(crs: Optional[str], xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Scene-CRS coordinates → (lon, lat); identity for geographic grids."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    if crs is None or crs_is_lonlat(crs):
        return xs, ys
    transformer = _transformer(crs)
    lon, lat = transformer.transform(xs, ys)
    return np.asarray(lon), np.asarray(lat)


def pixel_to_lonlat(
    transform: TransformLike, crs: Optional[str], row: int, col: int
) -> Tuple[float, float]:
    """Lon/lat of a pixel center via the true affine transform + CRS."""
    x, y = pixel_center_xy(transform, row, col)
    lon, lat = xy_to_lonlat(crs, np.array([x]), np.array([y]))
    return (float(lon[0]), float(lat[0]))


# --------------------------------------------------------------------------- #
# coordinates -> pixel
# --------------------------------------------------------------------------- #


def lonlat_to_xy(crs: Optional[str], lon: float, lat: float) -> Tuple[float, float]:
    if crs is None or crs_is_lonlat(crs):
        return (float(lon), float(lat))
    transformer = _inverse_transformer(crs)
    x, y = transformer.transform(float(lon), float(lat))
    return (float(x), float(y))


def xy_to_pixel(transform: TransformLike, x: float, y: float) -> Tuple[int, int]:
    """Inverse-affine (row, col) of the pixel containing scene-CRS point (x, y).

    Returns unbounded float-floored indices; callers check array bounds.
    """
    aff = ~to_affine(transform)
    col_f, row_f = aff @ (float(x), float(y))
    return (int(np.floor(row_f)), int(np.floor(col_f)))


def lonlat_to_pixel(
    transform: TransformLike, crs: Optional[str], lon: float, lat: float
) -> Tuple[int, int]:
    """(row, col) of the pixel containing a lon/lat point (exact inverse affine)."""
    x, y = lonlat_to_xy(crs, lon, lat)
    return xy_to_pixel(transform, x, y)


def pixel_in_bounds(row: int, col: int, height: int, width: int) -> bool:
    return 0 <= row < height and 0 <= col < width


# --------------------------------------------------------------------------- #
# scene extent
# --------------------------------------------------------------------------- #

def wgs84_bounds(
    bounds: Sequence[float],
    crs: Optional[str],
) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[str]]:
    """WGS84 ``(west, south, east, north)`` extent of a scene raster.

    All four corners of the source extent are transformed with
    ``pyproj.Transformer.from_crs(..., always_xy=True)`` and the
    axis-aligned min/max is returned. This is an *extent*, not a reprojected
    raster. The source CRS is never guessed: missing CRS or a failed
    reprojection returns ``(None, reason)`` so callers cannot silently treat
    projected metres as longitude/latitude.

    Already-geographic scenes return their source bounds unchanged.
    """
    if crs is None or not str(crs).strip():
        return None, "missing_crs"
    try:
        west, south, east, north = (float(v) for v in bounds)
    except (TypeError, ValueError):
        return None, "invalid_bounds"
    if not all(np.isfinite(v) for v in (west, south, east, north)):
        return None, "invalid_bounds"
    if crs_is_lonlat(crs):
        return (west, south, east, north), None
    try:
        transformer = _transformer(str(crs))
        xs = [west, west, east, east]
        ys = [south, north, south, north]
        lons, lats = transformer.transform(xs, ys)
        lons = np.asarray(lons, dtype=np.float64)
        lats = np.asarray(lats, dtype=np.float64)
    except Exception as exc:  # noqa: BLE001 - pyproj raises many types
        return None, f"reprojection_failed: {exc}"
    if not (np.all(np.isfinite(lons)) and np.all(np.isfinite(lats))):
        return None, "reprojection_failed: non-finite coordinates"
    w, e = float(np.min(lons)), float(np.max(lons))
    s, n = float(np.min(lats)), float(np.max(lats))
    if not (-180.0 <= w <= 180.0 and -180.0 <= e <= 180.0):
        return None, "longitude_out_of_range"
    if not (-90.0 <= s <= 90.0 and -90.0 <= n <= 90.0):
        return None, "latitude_out_of_range"
    return (w, s, e, n), None
