"""Explicit radiometric and thermal calibration.

Rules (openspec change ``scientific-validation-expert-review``):

- NoData is converted to NaN **first**, on the raw digital numbers, before
  any scaling — scaling a NoData sentinel would move it out of reach.
- Scale/offset are applied only when the source values are stored as
  unscaled digital numbers (integer source dtype) or when metadata
  explicitly declares the band uncalibrated. Float rasters are assumed
  physically calibrated; a non-unit scale tag on a float source is recorded
  as a validation problem and **not** applied (double-scaling guard).
- QA/flag bands are never scaled.
- Landsat Collection 2 Level-2 defaults are provided when the dataset
  declares the product and no scale/offset metadata exists:
  surface reflectance ``scale=2.75e-5, offset=-0.2``; surface temperature
  ``scale=0.00341802, offset=149.0`` (Kelvin).
- Every read produces a calibration record (parameters applied, nodata
  handling, unit, problems) suitable for provenance metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Constants — Landsat Collection 2 Level-2
# --------------------------------------------------------------------------- #

LANDSAT_C2_SR_SCALE = 0.0000275
LANDSAT_C2_SR_OFFSET = -0.2
LANDSAT_C2_ST_SCALE = 0.00341802
LANDSAT_C2_ST_OFFSET = 149.0

# Sentinel-2 L2A reflectance scaling (no thermal bands in the archive).
SENTINEL2_L2A_SR_SCALE = 0.0001
SENTINEL2_L2A_SR_OFFSET = 0.0

# HLS (Harmonized Landsat-Sentinel) L30/S30: surface reflectance 0.0001,
# surface temperature (lwir11) 0.01 K.
HLS_SR_SCALE = 0.0001
HLS_SR_OFFSET = 0.0
HLS_ST_SCALE = 0.01
HLS_ST_OFFSET = 0.0

SR_BAND_NAMES: Tuple[str, ...] = ("blue", "green", "red", "nir", "swir1", "swir2")
ST_BAND_NAMES: Tuple[str, ...] = ("lst", "thermal", "st", "st_b10", "temperature", "lwir11")

# --------------------------------------------------------------------------- #
# Units
# --------------------------------------------------------------------------- #

UNIT_ALIASES: Dict[str, str] = {
    "reflectance": "reflectance",
    "sr": "reflectance",
    "surface_reflectance": "reflectance",
    "index": "index",
    "vi": "index",
    "temperature": "kelvin",
    "thermal": "kelvin",
    "kelvin": "kelvin",
    "k": "kelvin",
    "st": "kelvin",
    "celsius": "celsius",
    "flag": "flag",
    "flags": "flag",
    "qa": "flag",
    "qa_bitmask": "flag",
    "bitmask": "flag",
    "class": "flag",
    "unitless": "unitless",
    "none": "unitless",
    "": "unitless",
}

# Plausible physical ranges per unit (validation, not clamping).
VALID_RANGES: Dict[str, Optional[Tuple[float, float]]] = {
    "reflectance": (-0.2, 1.6),
    "index": (-1.5, 2.5),
    "kelvin": (150.0, 400.0),
    "celsius": (-80.0, 80.0),
    "flag": None,
    "unitless": None,
}


def normalize_unit(unit: Optional[str]) -> str:
    """Map a source unit string to the canonical unit vocabulary."""
    key = (unit or "").strip().lower()
    return UNIT_ALIASES.get(key, "unitless")


def landsat_c2_defaults(band_name: str, unit: Optional[str] = None) -> Optional[Tuple[float, float]]:
    """Collection 2 scale/offset defaults for a band, or None.

    Only used when the dataset declares ``landsat_c2_level2`` and the band
    carries no explicit scale/offset metadata.
    """
    name = band_name.strip().lower()
    canonical = normalize_unit(unit)
    # Band name wins over the generic unit: an ST-named band (lst/lwir11)
    # is never silently scaled as reflectance.
    if name in ST_BAND_NAMES or canonical == "kelvin":
        return (LANDSAT_C2_ST_SCALE, LANDSAT_C2_ST_OFFSET)
    if name in SR_BAND_NAMES or canonical == "reflectance":
        return (LANDSAT_C2_SR_SCALE, LANDSAT_C2_SR_OFFSET)
    return None


def product_defaults(
    product: Optional[str], band_name: str, unit: Optional[str] = None
) -> Optional[Tuple[float, float]]:
    """Scale/offset defaults by declared product, or None.

    Covers the products the GeoDataEngine archive can contain:

    - ``landsat_c2_level2``  — Collection 2 SR/ST constants;
    - ``sentinel2_l2a``      — reflectance 0.0001 (no thermal);
    - ``hls`` / ``hls_l30`` / ``hls_s30`` — reflectance 0.0001,
      ``lwir11``/thermal 0.01 K.

    Only applied when a band carries no explicit scale/offset metadata
    (same once-only rules as :func:`landsat_c2_defaults`).
    """
    prod = (product or "").strip().lower()
    if prod == "landsat_c2_level2":
        return landsat_c2_defaults(band_name, unit)
    name = band_name.strip().lower()
    canonical = normalize_unit(unit)
    if prod == "sentinel2_l2a":
        # Band name wins over the generic unit: an ST-named band is never
        # silently scaled as reflectance (Sentinel-2 L2A has no thermal).
        if name in ST_BAND_NAMES or canonical == "kelvin":
            return None
        if name in SR_BAND_NAMES or canonical == "reflectance":
            return (SENTINEL2_L2A_SR_SCALE, SENTINEL2_L2A_SR_OFFSET)
        return None
    if prod in ("hls", "hls_l30", "hls_s30"):
        if name in ST_BAND_NAMES or canonical == "kelvin":
            return (HLS_ST_SCALE, HLS_ST_OFFSET)
        if name in SR_BAND_NAMES or canonical == "reflectance":
            return (HLS_SR_SCALE, HLS_SR_OFFSET)
        return None
    return None


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #


@dataclass
class CalibrationResult:
    """Calibrated float64 array (NaN for invalid) + its provenance record."""

    array: np.ndarray
    record: Dict[str, Any] = field(default_factory=dict)


def _is_integer_source(raw: np.ndarray, source_dtype: Optional[str]) -> bool:
    if source_dtype:
        dt = str(source_dtype).lower()
        return dt.startswith(("int", "uint"))
    return bool(np.issubdtype(np.asarray(raw).dtype, np.integer))


def apply_calibration(
    raw: np.ndarray,
    *,
    scale: float = 1.0,
    offset: float = 0.0,
    nodata: Optional[float] = None,
    source_dtype: Optional[str] = None,
    unit: Optional[str] = None,
    calibrated_on_disk: Optional[bool] = None,
    zero_is_nodata: Optional[bool] = None,
    validate: bool = True,
) -> CalibrationResult:
    """Calibrate a raw band array with explicit, recorded decisions.

    Parameters
    ----------
    raw:
        Array as stored on disk (integer DN or float physical values).
    scale, offset:
        From band metadata (tags/manifest) or product defaults.
    nodata:
        Explicit NoData sentinel (compared on raw DN values).
    source_dtype:
        Dtype string of the stored array (overrides inference from ``raw``).
    unit:
        Source unit string; normalized via :func:`normalize_unit`.
    calibrated_on_disk:
        ``False`` forces scale/offset application even for float sources;
        ``True`` forbids it; ``None`` uses the integer-source rule.
    zero_is_nodata:
        ``None`` keeps the repository convention: for integer sources with a
        physical unit (not flags) and no explicit nodata, DN 0 is treated as
        NoData. Set explicitly to override.
    validate:
        Run the physical-range validation for the unit.
    """
    raw_arr = np.asarray(raw)
    canonical_unit = normalize_unit(unit)
    problems: List[str] = []

    arr = np.asarray(raw_arr, dtype=np.float64)
    integer_source = _is_integer_source(raw_arr, source_dtype)

    # 1) NoData -> NaN, on raw DN values, before scaling.
    nodata_value: Optional[float] = nodata
    implicit_zero = False
    if nodata_value is None and integer_source and canonical_unit not in ("flag", "unitless"):
        if zero_is_nodata is None:
            finite_min = float(np.nanmin(arr)) if arr.size else 0.0
            implicit_zero = finite_min >= 0.0
            zero_is_nodata = implicit_zero
        if zero_is_nodata:
            nodata_value = 0.0
    if not np.isfinite(arr).all():
        arr = np.where(np.isfinite(arr), arr, np.nan)
    if nodata_value is not None:
        arr = np.where(raw_arr == nodata_value, np.nan, arr)

    # 2) Scale/offset — only for unscaled DN storage; never twice.
    has_transform = (scale != 1.0) or (offset != 0.0)
    scale_applied = False
    if canonical_unit == "flag" and has_transform:
        problems.append("scale_offset_ignored_for_qa_flag_band")
    elif has_transform:
        if calibrated_on_disk is True:
            problems.append("scale_offset_not_applied_band_declared_calibrated")
        elif calibrated_on_disk is False or integer_source:
            arr = arr * float(scale) + float(offset)
            scale_applied = True
        else:
            problems.append("scale_offset_not_applied_float_source_double_scaling_guard")
    elif canonical_unit == "flag":
        pass
    # scale == 1 and offset == 0 -> nothing to apply.

    # 3) Physical-range validation (records problems; never alters values).
    out_of_range_fraction = None
    if validate:
        bounds = VALID_RANGES.get(canonical_unit)
        if bounds is not None and arr.size:
            finite = arr[np.isfinite(arr)]
            if finite.size:
                lo, hi = bounds
                out_of_range_fraction = float(np.mean((finite < lo) | (finite > hi)))
                if out_of_range_fraction > 0:
                    problems.append(
                        f"out_of_range_values:{canonical_unit}:"
                        f"{out_of_range_fraction:.6f} outside [{lo}, {hi}]"
                    )

    n_total = int(arr.size)
    n_nan = int(np.count_nonzero(~np.isfinite(arr)))
    record: Dict[str, Any] = {
        "unit": canonical_unit,
        "source_dtype": str(source_dtype or raw_arr.dtype),
        "scale": float(scale),
        "offset": float(offset),
        "scale_applied": bool(scale_applied),
        "nodata": None if nodata_value is None else float(nodata_value),
        "implicit_zero_nodata": bool(implicit_zero),
        "n_pixels": n_total,
        "n_invalid": n_nan,
        "out_of_range_fraction": (
            None if out_of_range_fraction is None else round(out_of_range_fraction, 6)
        ),
        "problems": problems,
    }
    return CalibrationResult(array=arr, record=record)
