"""Explicit radiometric and thermal calibration.

Rules (openspec change ``scientific-validation-expert-review`` + ``hls-s1-cropstress-labeling``):

- NoData is converted to NaN **first**, on the raw digital numbers, before
  any scaling — scaling a NoData sentinel would move it out of reach.
- Scale/offset are applied only when the source values are stored as
  unscaled digital numbers (integer source dtype) or when metadata
  explicitly declares the band uncalibrated. Float rasters are assumed
  physically calibrated; a non-unit scale tag on a float source is recorded
  as a validation problem and **not** applied (double-scaling guard).
- QA/flag bands are never scaled.
- SAR backscatter (``db``) never drops 0.0 via implicit zero-is-nodata.
- Uncalibrated or mis-scaled ``lwir11``/thermal arrays (< 150 K) are quarantined
  to all-NaN with explicit ``quarantined=True`` metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Constants — Landsat Collection 2 Level-2 / Sentinel-2 / HLS
# --------------------------------------------------------------------------- #

LANDSAT_C2_SR_SCALE = 0.0000275
LANDSAT_C2_SR_OFFSET = -0.2
LANDSAT_C2_ST_SCALE = 0.00341802
LANDSAT_C2_ST_OFFSET = 149.0

SENTINEL2_L2A_SR_SCALE = 0.0001
SENTINEL2_L2A_SR_OFFSET = 0.0

HLS_SR_SCALE = 0.0001
HLS_SR_OFFSET = 0.0
HLS_ST_SCALE = 0.01
HLS_ST_OFFSET = 0.0

LWIR_MIN_VALID_KELVIN = 150.0

SR_BAND_NAMES: Tuple[str, ...] = (
    "blue",
    "green",
    "red",
    "nir",
    "nir_narrow",
    "rededge1",
    "rededge2",
    "rededge3",
    "swir1",
    "swir2",
)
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
    "db": "db",
    "backscatter": "db",
    "sigma0": "db",
    "gamma0": "db",
    "gamma0_linear": "gamma0_linear",
    "linear_power": "gamma0_linear",
    "linear power": "gamma0_linear",
    "power": "gamma0_linear",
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
    "db": (-50.0, 25.0),
    "gamma0_linear": (0.0, 1000.0),
    "flag": None,
    "unitless": None,
}


def normalize_unit(unit: Optional[str]) -> str:
    """Map a source unit string to the canonical unit vocabulary."""
    key = (unit or "").strip().lower()
    return UNIT_ALIASES.get(key, "unitless")


def landsat_c2_defaults(band_name: str, unit: Optional[str] = None) -> Optional[Tuple[float, float]]:
    """Collection 2 scale/offset defaults for a band, or None."""
    name = band_name.strip().lower()
    canonical = normalize_unit(unit)
    if name in ST_BAND_NAMES or canonical == "kelvin":
        return (LANDSAT_C2_ST_SCALE, LANDSAT_C2_ST_OFFSET)
    if name in SR_BAND_NAMES or canonical == "reflectance":
        return (LANDSAT_C2_SR_SCALE, LANDSAT_C2_SR_OFFSET)
    return None


def product_defaults(
    product: Optional[str], band_name: str, unit: Optional[str] = None
) -> Optional[Tuple[float, float]]:
    """Scale/offset defaults by declared product, or None."""
    prod = (product or "").strip().lower()
    if prod == "landsat_c2_level2":
        return landsat_c2_defaults(band_name, unit)
    name = band_name.strip().lower()
    canonical = normalize_unit(unit)
    if prod == "sentinel2_l2a":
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
    if prod in ("sentinel1_grd", "s1", "s1_grd"):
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
    band_name: Optional[str] = None,
    calibrated_on_disk: Optional[bool] = None,
    zero_is_nodata: Optional[bool] = None,
    validate: bool = True,
    quarantine_invalid_thermal: bool = True,
    product: Optional[str] = None,
    mtl_sr_scale: Optional[float] = None,
) -> CalibrationResult:
    """Calibrate a raw band array with explicit, recorded decisions."""
    raw_arr = np.asarray(raw)
    canonical_unit = normalize_unit(unit)
    problems: List[str] = []

    arr = np.asarray(raw_arr, dtype=np.float64)
    integer_source = _is_integer_source(raw_arr, source_dtype)

    # 1) NoData -> NaN, on raw DN values, before scaling.
    nodata_value: Optional[float] = nodata
    implicit_zero = False
    if nodata_value is None and integer_source and canonical_unit not in ("flag", "unitless", "db"):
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
    physical_quantity: Optional[str] = None
    calibration_method: Optional[str] = None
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

    # 2b) Sentinel-1 RTC linear power gamma0 -> backscatter in dB
    if canonical_unit == "gamma0_linear":
        nonpos = np.isfinite(arr) & (arr <= 0.0)
        if nonpos.any():
            arr = np.where(nonpos, np.nan, arr)
            problems.append(f"sar_linear_nonpositive_masked:{int(np.count_nonzero(nonpos))}")
        with np.errstate(divide="ignore", invalid="ignore"):
            arr = np.where(np.isfinite(arr), 10.0 * np.log10(arr), np.nan)
        canonical_unit = "db"
        physical_quantity = "gamma0_db"
        calibration_method = "mtl_radiometry_linear_to_db"
        scale_applied = True

    # 2c) Provenance-verified HLS L30 lwir11 TOA Brightness Temperature recovery:
    # HLS L30 B10 is distributed as int16 in 0.01 degC. When an upstream downloader
    # applies sr_scale (e.g. 0.0001) across all float32 bands, raw lies in (0, 2)
    # and (raw / sr_scale) * 0.01 + 273.15 recovers exact Kelvin TOA BT.
    bname = (band_name or "").strip().lower()
    prod_norm = (product or "").strip().lower()
    if (
        (bname in ST_BAND_NAMES or canonical_unit == "kelvin")
        and (not integer_source)
        and prod_norm in ("hls", "hls_l30")
        and mtl_sr_scale is not None
        and (0.0 < float(mtl_sr_scale) < 0.01)
    ):
        finite_pre = arr[np.isfinite(arr)]
        if finite_pre.size:
            med_pre = float(np.median(finite_pre))
            if 0.0 < med_pre < 2.0:
                cand_k = (arr / float(mtl_sr_scale)) * HLS_ST_SCALE + 273.15
                finite_cand = cand_k[np.isfinite(cand_k)]
                if finite_cand.size:
                    med_cand = float(np.median(finite_cand))
                    if LWIR_MIN_VALID_KELVIN <= med_cand <= 400.0:
                        arr = cand_k
                        canonical_unit = "kelvin"
                        physical_quantity = "toa_brightness_temperature"
                        calibration_method = "hls_l30_b10_sr_scale_recovery"
                        scale_applied = True

    # 3) Thermal quarantine: mis-scaled or uncalibrated lwir11 (< 150 K) must not pass as LST/BT.
    quarantined = False
    quarantine_reason: Optional[str] = None
    if quarantine_invalid_thermal and (bname in ST_BAND_NAMES or canonical_unit == "kelvin"):
        finite_t = arr[np.isfinite(arr)]
        if finite_t.size and float(np.median(finite_t)) < LWIR_MIN_VALID_KELVIN:
            quarantined = True
            quarantine_reason = "uncalibrated_lwir11_quarantined_below_150K"
            problems.append(quarantine_reason)
            arr = np.full(arr.shape, np.nan, dtype=np.float64)

    # 4) Physical-range validation (records problems; never alters non-quarantined values).
    out_of_range_fraction = None
    if validate and not quarantined:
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
    effective_scale = float(scale) if scale_applied else 1.0
    effective_offset = float(offset) if scale_applied else 0.0
    record: Dict[str, Any] = {
        "unit": canonical_unit,
        "physical_quantity": physical_quantity,
        "calibration_method": calibration_method,
        "source_dtype": str(source_dtype or raw_arr.dtype),
        "scale": effective_scale,
        "offset": effective_offset,
        "declared_scale": float(scale),
        "declared_offset": float(offset),
        "scale_applied": bool(scale_applied),
        "nodata": None if nodata_value is None else float(nodata_value),
        "implicit_zero_nodata": bool(implicit_zero),
        "quarantined": bool(quarantined),
        "quarantine_reason": quarantine_reason,
        "n_pixels": n_total,
        "n_invalid": n_nan,
        "out_of_range_fraction": (
            None if out_of_range_fraction is None else round(out_of_range_fraction, 6)
        ),
        "problems": problems,
    }
    return CalibrationResult(array=arr, record=record)
