"""Spatial tests: affine-correct pixel geometry (never bounds interpolation)."""
from __future__ import annotations

import numpy as np
import pytest

from app.science.spatial import (
    lonlat_to_pixel,
    pixel_center_xy,
    pixel_centers_xy,
    pixel_in_bounds,
    pixel_to_lonlat,
    to_affine,
    xy_to_pixel,
)

# Demo-like geographic grid: 0.0001 deg pixels, origin at (48.0, 31.0)
GEO_TRANSFORM = (0.0001, 0.0, 48.0, 0.0, -0.0001, 31.0)

# UTM Zone 38N-like projected grid (Khuzestan), 30 m pixels
UTM_TRANSFORM = (30.0, 0.0, 500000.0, 0.0, -30.0, 3500000.0)
UTM_CRS = "EPSG:32638"


def test_to_affine_accepts_tuple_and_affine():
    aff = to_affine(GEO_TRANSFORM)
    assert to_affine(aff) is aff


def test_pixel_center_geographic_roundtrip():
    row, col = 17, 42
    lon, lat = pixel_to_lonlat(GEO_TRANSFORM, "EPSG:4326", row, col)
    # exact expected center: west + (col+0.5)*res, north - (row+0.5)*res
    assert lon == pytest.approx(48.0 + (col + 0.5) * 0.0001)
    assert lat == pytest.approx(31.0 - (row + 0.5) * 0.0001)
    r2, c2 = lonlat_to_pixel(GEO_TRANSFORM, "EPSG:4326", lon, lat)
    assert (r2, c2) == (row, col)


def test_projected_crs_roundtrip_within_one_pixel():
    row, col = 100, 250
    lon, lat = pixel_to_lonlat(UTM_TRANSFORM, UTM_CRS, row, col)
    r2, c2 = lonlat_to_pixel(UTM_TRANSFORM, UTM_CRS, lon, lat)
    assert (r2, c2) == (row, col)
    # lon/lat must be plausible for UTM 38N (Khuzestan ~ 48-50E, 30-33N)
    assert 40.0 < lon < 60.0 and 25.0 < lat < 40.0


def test_vectorized_matches_scalar():
    rows = np.array([0, 5, 100])
    cols = np.array([0, 7, 250])
    xs, ys = pixel_centers_xy(UTM_TRANSFORM, rows, cols)
    for r, c, x, y in zip(rows, cols, xs, ys):
        sx, sy = pixel_center_xy(UTM_TRANSFORM, int(r), int(c))
        assert (x, y) == pytest.approx((sx, sy))


def test_bounds_interpolation_wrong_for_rotated_grid():
    # Rotated grid (b, d != 0): affine pixel centers differ from the naive
    # linear interpolation of bounding-box coordinates — the naive formula
    # is what the old export used, and it must not be reproduced here.
    rot = (20.0, 5.0, 500000.0, 5.0, -20.0, 3500000.0)
    row, col = 10, 30
    x_aff, y_aff = pixel_center_xy(rot, row, col)
    # naive bounds interpolation (the old bug), computed from corner extents
    aff = to_affine(rot)
    W, H = 100, 100
    xs = [aff @ (c + 0.5, r + 0.5) for r in (0, H) for c in (0, W)]
    west = min(p[0] for p in xs); east = max(p[0] for p in xs)
    north = max(p[1] for p in xs); south = min(p[1] for p in xs)
    x_naive = west + (col + 0.5) / W * (east - west)
    y_naive = north - (row + 0.5) / H * (north - south)
    assert abs(x_aff - x_naive) > 1.0 or abs(y_aff - y_naive) > 1.0
    # inverse of the affine center returns exactly the original pixel
    r2, c2 = xy_to_pixel(rot, x_aff, y_aff)
    assert (r2, c2) == (row, col)


def test_pixel_in_bounds():
    assert pixel_in_bounds(0, 0, 10, 10)
    assert pixel_in_bounds(9, 9, 10, 10)
    assert not pixel_in_bounds(10, 0, 10, 10)
    assert not pixel_in_bounds(0, -1, 10, 10)


def test_invalid_transform_rejected():
    with pytest.raises(ValueError):
        to_affine((1.0, 2.0, 3.0))
