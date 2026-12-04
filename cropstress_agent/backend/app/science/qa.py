"""Sensor-aware quality-assurance (QA) decoding.

Supports:
- ``landsat_c2_qa_pixel``: Landsat Collection 2 Level-2 QA_PIXEL (uint16 bitmask)
- ``hls_fmask_v2``: HLS v2.0 uint8 bitmask (bit1 cloud, bit2 adjacent,
  bit3 shadow, bit4 snow, bit5 water, bits6-7 AOT ignored, 255 nodata).
  Supports configurable ``qa_filter_mode`` (``flags_only`` default,
  ``strict_cloud``, ``spatial_outlier_cloud``); **snow (bit 4) is NEVER masked**.
- ``hls_fmask``: Legacy categorical HLS Fmask (0..5)
- ``sentinel2_scl``: Sentinel-2 SCL categorical (0..11)
- ``demo_categorical``: Synthetic demo categorical (0..3)
- ``none``: No QA band available (finite pixels valid)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Landsat Collection 2 QA_PIXEL bit layout
# --------------------------------------------------------------------------- #

LANDSAT_C2_BITS: Dict[str, int] = {
    "fill": 0,
    "dilated_cloud": 1,
    "cirrus": 2,
    "cloud": 3,
    "cloud_shadow": 4,
    "snow": 5,
    "clear": 6,
    "water": 7,
}

LANDSAT_C2_CONFIDENCE_FIELDS: Dict[str, Tuple[int, int]] = {
    "cloud": (8, 9),
    "cloud_shadow": (10, 11),
    "snow": (12, 13),
    "cirrus": (14, 15),
}

# HLS v2.0 uint8 bitmask layout (bits 6-7 AOT ignored; 255 = nodata)
HLS_FMASK_V2_BITS: Dict[str, int] = {
    "cirrus_reserved": 0,
    "cloud": 1,
    "cloud_adjacent": 2,
    "cloud_shadow": 3,
    "snow": 4,
    "water": 5,
}
HLS_FMASK_V2_NODATA = 255

CONFIDENCE_LEVELS: Dict[int, str] = {0: "none", 1: "low", 2: "medium", 3: "high"}
CONFIDENCE_RANK: Dict[str, int] = {"none": 0, "low": 1, "medium": 2, "high": 3}

S2_SCL_DEFAULT_INVALID: Tuple[int, ...] = (0, 1, 3, 8, 9, 10, 11)
DEMO_DEFAULT_INVALID: Tuple[int, ...] = (1, 2, 3)
HLS_FMASK_DEFAULT_INVALID: Tuple[int, ...] = (1, 2, 3, 4)

CATEGORICAL_WATER_CLASS: Dict[str, int] = {
    "demo_categorical": 3,
    "sentinel2_scl": 6,
    "hls_fmask": 5,
}

QA_CONVENTIONS: Tuple[str, ...] = (
    "landsat_c2_qa_pixel",
    "demo_categorical",
    "sentinel2_scl",
    "hls_fmask",
    "hls_fmask_v2",
    "none",
)

QA_FILTER_MODES: Tuple[str, ...] = (
    "flags_only",
    "strict_cloud",
    "spatial_outlier_cloud",
)


@dataclass(frozen=True)
class QAMaskConfig:
    """Configurable bitwise/categorical masking decisions."""

    convention: str = "landsat_c2_qa_pixel"
    invalid_bits: Tuple[str, ...] = (
        "fill",
        "dilated_cloud",
        "cirrus",
        "cloud",
        "cloud_shadow",
        "snow",
    )
    confidence_conditions: Tuple[str, ...] = ("cloud", "cloud_shadow", "cirrus")
    min_confidence: str = "medium"
    invalidate_water: bool = False
    invalid_classes: Tuple[int, ...] = ()
    qa_filter_mode: str = "flags_only"

    def __post_init__(self) -> None:
        if self.convention not in QA_CONVENTIONS:
            raise ValueError(
                f"Unknown QA convention '{self.convention}'. Known: {QA_CONVENTIONS}"
            )
        unknown = [b for b in self.invalid_bits if b not in LANDSAT_C2_BITS]
        if unknown:
            raise ValueError(f"Unknown Landsat QA_PIXEL conditions: {unknown}")
        unknown_c = [c for c in self.confidence_conditions if c not in LANDSAT_C2_CONFIDENCE_FIELDS]
        if unknown_c:
            raise ValueError(f"Unknown Landsat QA confidence conditions: {unknown_c}")
        if self.min_confidence not in CONFIDENCE_RANK:
            raise ValueError(
                f"min_confidence must be one of {sorted(CONFIDENCE_RANK)}, got '{self.min_confidence}'"
            )
        if self.qa_filter_mode not in QA_FILTER_MODES:
            raise ValueError(
                f"qa_filter_mode must be one of {QA_FILTER_MODES}, got '{self.qa_filter_mode}'"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "convention": self.convention,
            "invalid_bits": list(self.invalid_bits),
            "confidence_conditions": list(self.confidence_conditions),
            "min_confidence": self.min_confidence,
            "invalidate_water": bool(self.invalidate_water),
            "invalid_classes": list(self.invalid_classes),
            "qa_filter_mode": self.qa_filter_mode,
        }


def default_config(convention: str, qa_filter_mode: str = "flags_only") -> QAMaskConfig:
    """Sensible default mask configuration for a convention."""
    mode = (qa_filter_mode or "flags_only").strip().lower()
    if mode not in QA_FILTER_MODES:
        raise ValueError(f"Unknown qa_filter_mode '{qa_filter_mode}'. Known: {QA_FILTER_MODES}")
    if convention == "landsat_c2_qa_pixel":
        return QAMaskConfig(convention=convention, qa_filter_mode=mode)
    if convention == "sentinel2_scl":
        return QAMaskConfig(
            convention=convention, invalid_classes=S2_SCL_DEFAULT_INVALID, qa_filter_mode=mode
        )
    if convention == "demo_categorical":
        return QAMaskConfig(
            convention=convention, invalid_classes=DEMO_DEFAULT_INVALID, qa_filter_mode=mode
        )
    if convention == "hls_fmask":
        return QAMaskConfig(
            convention=convention, invalid_classes=HLS_FMASK_DEFAULT_INVALID, qa_filter_mode=mode
        )
    if convention == "hls_fmask_v2":
        return QAMaskConfig(
            convention=convention, invalid_bits=(), qa_filter_mode=mode
        )
    return QAMaskConfig(convention="none", qa_filter_mode=mode)


# --------------------------------------------------------------------------- #
# Landsat C2 QA_PIXEL bitwise decoder
# --------------------------------------------------------------------------- #


def decode_qa_pixel(qa: np.ndarray) -> Dict[str, np.ndarray]:
    """Decode a Landsat Collection 2 ``QA_PIXEL`` array into named flags."""
    arr = np.asarray(qa)
    nodata = ~np.isfinite(arr) if not np.issubdtype(arr.dtype, np.integer) else np.zeros(arr.shape, bool)
    valid_raw = ~nodata
    qa_int = np.where(valid_raw, np.asarray(arr, dtype=np.float64), 0).astype(np.int64)

    out: Dict[str, np.ndarray] = {"nodata": nodata, "qa_raw": qa_int}
    for name, bit in LANDSAT_C2_BITS.items():
        out[name] = valid_raw & (((qa_int >> bit) & 1).astype(bool))
    for name, (lo, _hi) in LANDSAT_C2_CONFIDENCE_FIELDS.items():
        out[f"{name}_confidence"] = np.where(valid_raw, (qa_int >> lo) & 3, 0)
    return out


# --------------------------------------------------------------------------- #
# HLS v2.0 uint8 bitwise Fmask decoder
# --------------------------------------------------------------------------- #


def decode_hls_fmask_v2(qa: np.ndarray) -> Dict[str, np.ndarray]:
    """Decode HLS v2.0 uint8 bitwise Fmask.

    Bits:
      1 (2)  : cloud
      2 (4)  : cloud_adjacent
      3 (8)  : cloud_shadow
      4 (16) : snow (never masked operationally; bright soil commission errors)
      5 (32) : water
      6-7    : AOT (ignored)
      255    : fill / nodata
    """
    arr = np.asarray(qa)
    finite = np.isfinite(arr) if not np.issubdtype(arr.dtype, np.integer) else np.ones(arr.shape, dtype=bool)
    qa_int = np.where(finite, np.asarray(arr, dtype=np.float64), float(HLS_FMASK_V2_NODATA)).astype(np.int64)
    nodata = (~finite) | (qa_int == HLS_FMASK_V2_NODATA)
    valid_raw = ~nodata

    out: Dict[str, np.ndarray] = {"nodata": nodata, "qa_raw": qa_int}
    for name, bit in HLS_FMASK_V2_BITS.items():
        out[name] = valid_raw & (((qa_int >> bit) & 1).astype(bool))
    out["any_cloud_flag"] = out["cloud"] | out["cloud_adjacent"] | out["cloud_shadow"]
    out["clear"] = valid_raw & (~out["any_cloud_flag"]) & (~out["snow"])
    return out


def spatial_cloud_outlier_mask(
    spectral_bands: Optional[Mapping[str, np.ndarray]],
    candidate_cloud: np.ndarray,
    clear_mask: np.ndarray,
    *,
    z_thresh: float = 3.0,
    min_clear: int = 5,
) -> np.ndarray:
    """Identify flagged cloud pixels that are true spectral outliers vs clear scene neighbors.

    Returns a boolean mask (True = outlier cloud to mask). If fewer than
    ``min_clear`` clear reference pixels exist or no spectral band matches,
    returns an all-False mask (preserving pixels like ``flags_only``).
    """
    cand = np.asarray(candidate_cloud, dtype=bool)
    clear = np.asarray(clear_mask, dtype=bool)
    if not spectral_bands or not np.any(cand) or int(np.count_nonzero(clear)) < min_clear:
        return np.zeros(cand.shape, dtype=bool)

    ref_names = [b for b in ("blue", "red", "swir1") if b in spectral_bands]
    if not ref_names:
        ref_names = [b for b in spectral_bands.keys()][:2]
    if not ref_names:
        return np.zeros(cand.shape, dtype=bool)

    max_z = np.zeros(cand.shape, dtype=np.float64)
    any_band_used = False
    for name in ref_names:
        arr = np.asarray(spectral_bands[name], dtype=np.float64)
        if arr.shape != cand.shape:
            continue
        clr_vals = arr[clear & np.isfinite(arr)]
        if clr_vals.size < min_clear:
            continue
        med = float(np.median(clr_vals))
        mad = float(np.median(np.abs(clr_vals - med)))
        scale = 1.4826 * mad
        if scale <= 1e-6:
            scale = float(np.std(clr_vals))
        if scale <= 1e-6:
            continue
        any_band_used = True
        with np.errstate(invalid="ignore"):
            z = np.abs(arr - med) / scale
        z = np.where(np.isfinite(z), z, 0.0)
        max_z = np.maximum(max_z, z)

    if not any_band_used:
        return np.zeros(cand.shape, dtype=bool)
    return cand & (max_z >= float(z_thresh))


def _hls_fmask_v2_valid_mask(
    qa: np.ndarray,
    config: QAMaskConfig,
    spectral_bands: Optional[Mapping[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    decoded = decode_hls_fmask_v2(qa)
    invalid = decoded["nodata"].copy()
    reasons: Dict[str, np.ndarray] = {"nodata": decoded["nodata"].copy()}

    if config.invalidate_water:
        invalid |= decoded["water"]
        reasons["water"] = decoded["water"]

    mode = config.qa_filter_mode
    if mode == "strict_cloud":
        cloud_cond = decoded["cloud"] | decoded["cloud_adjacent"] | decoded["cloud_shadow"]
        invalid |= cloud_cond
        reasons["cloud"] = decoded["cloud"]
        reasons["cloud_adjacent"] = decoded["cloud_adjacent"]
        reasons["cloud_shadow"] = decoded["cloud_shadow"]
    elif mode == "spatial_outlier_cloud":
        cand = decoded["cloud"] | decoded["cloud_adjacent"] | decoded["cloud_shadow"]
        clear_ref = (~decoded["nodata"]) & (~cand) & (~decoded["water"])
        outliers = spatial_cloud_outlier_mask(spectral_bands, cand, clear_ref)
        invalid |= outliers
        reasons["spatial_outlier_cloud"] = outliers
    # flags_only: only nodata (plus optional water) invalidated; snow NEVER masked in any mode.
    return ~invalid, {"masks": reasons, "decoded": decoded}


def _landsat_valid_mask(qa: np.ndarray, config: QAMaskConfig) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    decoded = decode_qa_pixel(qa)
    invalid = decoded["nodata"].copy()
    reasons: Dict[str, np.ndarray] = {"nodata": decoded["nodata"].copy()}

    for condition in config.invalid_bits:
        flag = decoded[condition]
        invalid |= flag
        reasons[condition] = flag
    if config.invalidate_water:
        invalid |= decoded["water"]
        reasons["water"] = decoded["water"]

    threshold = CONFIDENCE_RANK[config.min_confidence]
    if threshold > 0:
        for condition in config.confidence_conditions:
            conf = decoded[f"{condition}_confidence"]
            conf_invalid = conf >= threshold
            invalid |= conf_invalid
            reasons[f"{condition}_confidence>={config.min_confidence}"] = conf_invalid

    return ~invalid, {"masks": reasons, "decoded": decoded}


def _categorical_valid_mask(qa: np.ndarray, invalid_classes: Sequence[int]) -> Tuple[np.ndarray, Dict[str, Any]]:
    arr = np.asarray(qa)
    nodata = ~np.isfinite(arr) if not np.issubdtype(arr.dtype, np.integer) else np.zeros(arr.shape, bool)
    classes = np.where(~nodata, np.asarray(arr, dtype=np.float64), -1).astype(np.int64)
    invalid = nodata.copy()
    if invalid_classes:
        invalid |= np.isin(classes, list(invalid_classes))
    return ~invalid, {"masks": {"nodata": nodata}, "classes": classes}


def valid_mask(
    qa: Optional[np.ndarray],
    config: QAMaskConfig,
    *,
    spectral_bands: Optional[Mapping[str, np.ndarray]] = None,
) -> np.ndarray:
    """Boolean valid-observation mask for a QA array under ``config``."""
    if config.convention == "none":
        if qa is None:
            raise ValueError("valid_mask needs a QA array to derive its shape")
        arr = np.asarray(qa)
        if np.issubdtype(arr.dtype, np.integer):
            return np.ones(arr.shape, dtype=bool)
        return np.isfinite(arr)
    if qa is None:
        raise ValueError(f"QA array required for convention '{config.convention}'")
    if config.convention == "landsat_c2_qa_pixel":
        mask, _ = _landsat_valid_mask(qa, config)
        return mask
    if config.convention == "hls_fmask_v2":
        mask, _ = _hls_fmask_v2_valid_mask(qa, config, spectral_bands=spectral_bands)
        return mask
    # categorical conventions
    classes: Tuple[int, ...] = tuple(config.invalid_classes)
    if config.convention == "sentinel2_scl" and not classes:
        classes = S2_SCL_DEFAULT_INVALID
    if config.convention == "demo_categorical" and not classes:
        classes = DEMO_DEFAULT_INVALID
    if config.convention == "hls_fmask" and not classes:
        classes = HLS_FMASK_DEFAULT_INVALID
    if config.invalidate_water:
        water = CATEGORICAL_WATER_CLASS.get(config.convention)
        if water is not None and water not in classes:
            classes = classes + (water,)
    mask, _ = _categorical_valid_mask(qa, classes)
    return mask


def cloud_mask(qa: np.ndarray, convention: str) -> Optional[np.ndarray]:
    """Cloud/shadow mask under the declared QA convention."""
    arr = np.asarray(qa)
    if convention == "landsat_c2_qa_pixel":
        decoded = decode_qa_pixel(arr)
        return (
            decoded["dilated_cloud"]
            | decoded["cirrus"]
            | decoded["cloud"]
            | decoded["cloud_shadow"]
        )
    if convention == "hls_fmask_v2":
        decoded = decode_hls_fmask_v2(arr)
        return decoded["cloud"] | decoded["cloud_adjacent"] | decoded["cloud_shadow"]
    finite = np.isfinite(np.asarray(arr, dtype=np.float64))
    classes = np.where(finite, arr, -1).astype(np.int64)
    if convention == "demo_categorical":
        return finite & (classes == 1)
    if convention == "sentinel2_scl":
        return finite & np.isin(classes, (3, 7, 8, 9, 10))
    if convention == "hls_fmask":
        return finite & np.isin(classes, (2, 3))
    return None


def summarize_qa(
    qa: np.ndarray,
    config: QAMaskConfig,
    *,
    spectral_bands: Optional[Mapping[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Provenance summary: configuration + per-condition fractions."""
    arr = np.asarray(qa)
    n = int(arr.size)
    source_by_convention = {
        "landsat_c2_qa_pixel": "qa_pixel",
        "demo_categorical": "qa_categorical",
        "sentinel2_scl": "scl",
        "hls_fmask": "fmask",
        "hls_fmask_v2": "fmask_v2",
    }
    record: Dict[str, Any] = {
        "convention": config.convention,
        "config": config.to_dict(),
        "n_pixels": n,
        "cloud_fraction_source": source_by_convention.get(config.convention),
    }
    if n == 0:
        record["valid_fraction"] = None
        record["cloud_fraction"] = None
        return record
    if config.convention == "landsat_c2_qa_pixel":
        mask, detail = _landsat_valid_mask(arr, config)
        decoded = detail["decoded"]
        fractions = {}
        for name in LANDSAT_C2_BITS:
            fractions[name] = round(float(decoded[name].mean()), 6)
        fractions["nodata"] = round(float(decoded["nodata"].mean()), 6)
        for name in LANDSAT_C2_CONFIDENCE_FIELDS:
            levels, counts = np.unique(decoded[f"{name}_confidence"], return_counts=True)
            fractions[f"{name}_confidence"] = {
                CONFIDENCE_LEVELS[int(lv)]: round(float(c / n), 6) for lv, c in zip(levels, counts)
            }
        record["condition_fractions"] = fractions
        record["snow_fraction"] = fractions["snow"]
    elif config.convention == "hls_fmask_v2":
        mask, detail = _hls_fmask_v2_valid_mask(arr, config, spectral_bands=spectral_bands)
        decoded = detail["decoded"]
        fractions = {
            "cloud": round(float(decoded["cloud"].mean()), 6),
            "cloud_adjacent": round(float(decoded["cloud_adjacent"].mean()), 6),
            "cloud_shadow": round(float(decoded["cloud_shadow"].mean()), 6),
            "snow": round(float(decoded["snow"].mean()), 6),
            "water": round(float(decoded["water"].mean()), 6),
            "nodata": round(float(decoded["nodata"].mean()), 6),
        }
        record["condition_fractions"] = fractions
        record["snow_fraction"] = fractions["snow"]
    else:
        mask = valid_mask(arr, config)
        if config.convention != "none":
            finite = np.isfinite(np.asarray(arr, dtype=np.float64)) if not np.issubdtype(arr.dtype, np.integer) else np.ones(arr.shape, dtype=bool)
            finite_vals = np.asarray(arr[finite], dtype=np.int64)
            levels, counts = np.unique(finite_vals, return_counts=True)
            record["class_fractions"] = {int(lv): round(float(c / n), 6) for lv, c in zip(levels, counts)}
            nodata_count = int(n - finite_vals.size)
            if nodata_count > 0:
                record["nodata_fraction"] = round(float(nodata_count / n), 6)
    clouds = cloud_mask(arr, config.convention)
    record["cloud_fraction"] = (
        round(float(clouds.mean()), 6) if clouds is not None else None
    )
    record["valid_fraction"] = round(float(mask.mean()), 6)
    return record


# --------------------------------------------------------------------------- #
# Convention resolution (explicit, never guessed from values)
# --------------------------------------------------------------------------- #


def resolve_convention(
    *,
    explicit: Optional[str] = None,
    dataset_metadata: Optional[Dict[str, Any]] = None,
    band_name: Optional[str] = None,
    band_unit: Optional[str] = None,
    provider_default: Optional[str] = None,
) -> str:
    """Resolve the QA convention for a scene/dataset."""
    candidates = [
        explicit,
        (dataset_metadata or {}).get("qa_convention"),
        provider_default,
    ]
    for cand in candidates:
        if cand:
            cand_norm = str(cand).strip().lower()
            if cand_norm not in QA_CONVENTIONS:
                raise ValueError(
                    f"Unknown qa_convention '{cand}'. Known: {QA_CONVENTIONS}"
                )
            return cand_norm
    name = (band_name or "").strip().lower()
    unit = (band_unit or "").strip().lower()
    if name in ("qa_pixel", "qa_pixel_landsat") or unit in ("qa_bitmask", "bitmask", "qa_bitmask_landsat_c2"):
        return "landsat_c2_qa_pixel"
    if name == "scl" or unit == "scl_sentinel2":
        return "sentinel2_scl"
    if unit in ("fmask_hls_v2", "hls_fmask_v2"):
        return "hls_fmask_v2"
    if name == "fmask" or unit == "fmask_hls":
        return "hls_fmask"
    return "none"
