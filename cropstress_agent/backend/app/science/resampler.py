"""Cross-sensor canonical grid alignment for MPC HLS (L30/S30) and Sentinel-1 (S1).

Sample audit (2020-01-03..2020-01-16) showed:
- S1A GRDH RTC: 10 m, 329x524, EPSG:32639
- HLS S30 MSI:  30 m, 110x175, EPSG:32639
- HLS L30 OLI:  29.91 m, 110x175, EPSG:32639 (UL-aligned, 16.5 m right-edge delta)

For SAR dB bands aggregated from 10 m -> 30 m, resampling converts dB back to
linear power (`10 ** (db / 10)`), computes weighted spatial average, and converts
back to dB (`10 * log10(power)`), preserving physical energy conservation.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..providers.models import RasterMeta


def grids_match(a: RasterMeta, b: RasterMeta, *, tol: float = 1e-6) -> bool:
    """True when CRS, dimensions, and affine transform match within ``tol``."""
    if a.crs != b.crs:
        return False
    if (a.width, a.height) != (b.width, b.height):
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a.transform, b.transform))


def reproject_to_reference(
    arr: np.ndarray,
    src_meta: RasterMeta,
    ref_meta: RasterMeta,
    *,
    resampling_mode: str = "bilinear",
    sar_db: bool = False,
) -> np.ndarray:
    """Resample ``arr`` onto ``ref_meta``'s canonical grid, preserving NaNs."""
    data = np.asarray(arr, dtype=np.float64)
    if grids_match(src_meta, ref_meta):
        return data

    from affine import Affine
    from rasterio.warp import Resampling, reproject

    src_transform = Affine(*src_meta.transform)
    dst_transform = Affine(*ref_meta.transform)
    dst_shape = (int(ref_meta.height), int(ref_meta.width))

    if sar_db:
        # Energy-conserving resampling: average in linear power, then return dB.
        finite = np.isfinite(data)
        lin = np.where(finite, np.power(10.0, np.clip(data, -60.0, 30.0) / 10.0), np.nan)
        work = lin
        rmode = Resampling.average if resampling_mode == "bilinear" else Resampling.nearest
    else:
        work = data
        rmode = (
            Resampling.nearest
            if resampling_mode == "nearest"
            else Resampling.average
            if resampling_mode == "average"
            else Resampling.bilinear
        )

    dst = np.full(dst_shape, np.nan, dtype=np.float64)
    reproject(
        source=work,
        destination=dst,
        src_transform=src_transform,
        src_crs=src_meta.crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=ref_meta.crs,
        dst_nodata=np.nan,
        resampling=rmode,
    )
    if sar_db:
        pos = np.isfinite(dst) & (dst > 0.0)
        out = np.full(dst_shape, np.nan, dtype=np.float64)
        out[pos] = 10.0 * np.log10(dst[pos])
        return out
    return dst


def canonical_optical_anchor(scenes) -> Optional[RasterMeta]:
    """Pick the canonical 30 m S30 (fallback L30, then first) raster metadata."""
    s30 = [s for s in scenes if s.raster is not None and (s.sensor == "S30" or s.extra.get("sensor") == "S30")]
    if s30:
        return s30[0].raster
    l30 = [s for s in scenes if s.raster is not None and (s.sensor == "L30" or s.extra.get("sensor") == "L30")]
    if l30:
        return l30[0].raster
    for s in scenes:
        if s.raster is not None:
            return s.raster
    return None
