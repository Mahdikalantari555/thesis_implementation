"""Sensor-aware quality-assurance (QA) decoding.

The most important convention is Landsat Collection 2 Level-2 ``QA_PIXEL``,
which is a **bitmask** — not a categorical class value. This module provides
a dedicated bitwise decoder plus configurable masking, and keeps decoders for
other conventions strictly separate: Landsat bit rules must never be applied
to unrelated quality bands such as Sentinel-2 ``SCL`` or the synthetic demo
flag band.

Conventions
-----------
``landsat_c2_qa_pixel``
    Landsat Collection 2 Level-2 ``QA_PIXEL`` (uint16 bitmask).
    Bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow,
    5 snow, 6 clear, 7 water. Two-bit confidence fields (00 none, 01 low,
    10 medium, 11 high): cloud 8–9, cloud shadow 10–11, snow 12–13,
    cirrus 14–15.
``demo_categorical``
    Synthetic demo generator convention (uint8): 0 clear, 1 cloud,
    2 missing observation, 3 water/road (excluded from detection).
``sentinel2_scl``
    Sentinel-2 scene classification layer (uint8 categorical):
    0 no-data, 1 saturated/defective, 2 dark area, 3 cloud shadow,
    4 vegetation, 5 bare soil, 6 water, 7 cloud low probability,
    8 cloud medium probability, 9 cloud high probability, 10 thin cirrus,
    11 snow.
``none``
    No QA band available: every non-NoData pixel is valid.

All decoders return, alongside the boolean valid mask, a decision record
(convention, configuration, per-condition counts, valid fraction) that
callers persist as provenance metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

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

CONFIDENCE_LEVELS: Dict[int, str] = {0: "none", 1: "low", 2: "medium", 3: "high"}
CONFIDENCE_RANK: Dict[str, int] = {"none": 0, "low": 1, "medium": 2, "high": 3}

# Sentinel-2 SCL class codes considered invalid by default (no-data,
# saturated/defective, cloud shadow, medium/high cloud probability, thin
# cirrus, snow). Configurable via ``QAMaskConfig.invalid_classes``.
S2_SCL_DEFAULT_INVALID: Tuple[int, ...] = (0, 1, 3, 8, 9, 10, 11)

# Synthetic demo convention: only 0 (clear) is a valid observation.
DEMO_DEFAULT_INVALID: Tuple[int, ...] = (1, 2, 3)

# HLS Fmask (v4+) class codes considered invalid by default: 1 invalid,
# 2 cloud, 3 cloud shadow, 4 snow. Class 0 = valid; class 5 (water) stays
# valid by default — matching the bitmask conventions, where water is a
# real observation of a non-field surface and field masks handle exclusion
# (``invalidate_water=True`` adds class 5).
HLS_FMASK_DEFAULT_INVALID: Tuple[int, ...] = (1, 2, 3, 4)

# Water class per categorical convention (used when invalidate_water=True).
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
    "none",
)


@dataclass(frozen=True)
class QAMaskConfig:
    """Configurable bitwise/categorical masking decisions.

    Parameters
    ----------
    convention:
        One of :data:`QA_CONVENTIONS`.
    invalid_bits:
        Bitmask conditions that invalidate a pixel whenever the bit is set
        (Landsat convention only).
    confidence_conditions:
        Conditions whose 2-bit confidence field additionally invalidates a
        pixel when the confidence is >= ``min_confidence`` (applies even if
        the primary bit is not set — e.g. dilated cloud with high cloud
        confidence).
    min_confidence:
        Minimum confidence level name ("none"/"low"/"medium"/"high").
    invalidate_water:
        Whether the water bit/class invalidates a pixel. Default False:
        water is a valid observation of a non-field surface; field masks
        handle exclusion.
    invalid_classes:
        Explicit class codes invalidating a pixel for categorical
        conventions (``demo_categorical``, ``sentinel2_scl``).
    """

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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "convention": self.convention,
            "invalid_bits": list(self.invalid_bits),
            "confidence_conditions": list(self.confidence_conditions),
            "min_confidence": self.min_confidence,
            "invalidate_water": bool(self.invalidate_water),
            "invalid_classes": list(self.invalid_classes),
        }


def default_config(convention: str) -> QAMaskConfig:
    """Sensible default mask configuration for a convention."""
    if convention == "landsat_c2_qa_pixel":
        return QAMaskConfig(convention=convention)
    if convention == "sentinel2_scl":
        return QAMaskConfig(convention=convention, invalid_classes=S2_SCL_DEFAULT_INVALID)
    if convention == "demo_categorical":
        return QAMaskConfig(convention=convention, invalid_classes=DEMO_DEFAULT_INVALID)
    if convention == "hls_fmask":
        return QAMaskConfig(convention=convention, invalid_classes=HLS_FMASK_DEFAULT_INVALID)
    return QAMaskConfig(convention="none")


# --------------------------------------------------------------------------- #
# Landsat C2 QA_PIXEL bitwise decoder
# --------------------------------------------------------------------------- #


def decode_qa_pixel(qa: np.ndarray) -> Dict[str, np.ndarray]:
    """Decode a Landsat Collection 2 ``QA_PIXEL`` array into named flags.

    Returns a dict with:

    - one boolean array per bit condition (``fill`` … ``water``),
    - one integer array per confidence field (``cloud_confidence`` …
      ``cirrus_confidence``) with levels 0–3,
    - ``nodata``: True where the input was NaN (NoData in the QA band),
    - ``qa_raw``: the integer values used for decoding (NaN → 0).

    The input may be an integer or float array; float NaN (produced by the
    provider's nodata handling) is flagged as ``nodata`` and decoded as 0
    so downstream masks treat it as invalid regardless of bit logic.
    """
    arr = np.asarray(qa)
    nodata = ~np.isfinite(arr) if not np.issubdtype(arr.dtype, np.integer) else np.zeros(arr.shape, bool)
    qa_int = np.where(np.isfinite(np.asarray(arr, dtype=np.float64)), arr, 0).astype(np.int64)

    out: Dict[str, np.ndarray] = {"nodata": nodata, "qa_raw": qa_int}
    for name, bit in LANDSAT_C2_BITS.items():
        out[name] = ((qa_int >> bit) & 1).astype(bool)
    for name, (lo, _hi) in LANDSAT_C2_CONFIDENCE_FIELDS.items():
        out[f"{name}_confidence"] = (qa_int >> lo) & 3
    return out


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
    classes = np.where(np.isfinite(np.asarray(arr, dtype=np.float64)), arr, -1).astype(np.int64)
    invalid = nodata.copy()
    if invalid_classes:
        invalid |= np.isin(classes, list(invalid_classes))
    return ~invalid, {"masks": {"nodata": nodata}, "classes": classes}


def valid_mask(qa: Optional[np.ndarray], config: QAMaskConfig) -> np.ndarray:
    """Boolean valid-observation mask for a QA array under ``config``.

    ``qa=None`` (convention ``none`` / missing QA band) yields an all-True
    mask of unknown shape — callers must handle shape separately; pass an
    array whenever possible.
    """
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
    """Cloud/shadow mask under the declared QA convention.

    Returns ``None`` for ``none``/unknown conventions. The mapping is based on
    documented QA bits/classes, never inferred from observed values.
    """
    arr = np.asarray(qa)
    if convention == "landsat_c2_qa_pixel":
        decoded = decode_qa_pixel(arr)
        return (
            decoded["dilated_cloud"]
            | decoded["cirrus"]
            | decoded["cloud"]
            | decoded["cloud_shadow"]
        )
    finite = np.isfinite(np.asarray(arr, dtype=np.float64))
    classes = np.where(finite, arr, -1).astype(np.int64)
    if convention == "demo_categorical":
        return finite & (classes == 1)
    if convention == "sentinel2_scl":
        return finite & np.isin(classes, (3, 7, 8, 9, 10))
    if convention == "hls_fmask":
        return finite & np.isin(classes, (2, 3))
    return None


def summarize_qa(qa: np.ndarray, config: QAMaskConfig) -> Dict[str, Any]:
    """Provenance summary: configuration + per-condition fractions.

    Safe on empty arrays. Used for scene metadata, inspection panels, and
    export provenance records.
    """
    arr = np.asarray(qa)
    n = int(arr.size)
    source_by_convention = {
        "landsat_c2_qa_pixel": "qa_pixel",
        "demo_categorical": "qa_categorical",
        "sentinel2_scl": "scl",
        "hls_fmask": "fmask",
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
        for name in LANDSAT_C2_CONFIDENCE_FIELDS:
            levels, counts = np.unique(decoded[f"{name}_confidence"], return_counts=True)
            fractions[f"{name}_confidence"] = {
                CONFIDENCE_LEVELS[int(lv)]: round(float(c / n), 6) for lv, c in zip(levels, counts)
            }
        record["condition_fractions"] = fractions
    else:
        mask, _detail = valid_mask(arr, config), None
        if config.convention != "none":
            classes = arr if np.issubdtype(np.asarray(arr).dtype, np.integer) else np.nan_to_num(arr, nan=-1).astype(np.int64)
            levels, counts = np.unique(classes, return_counts=True)
            record["class_fractions"] = {int(lv): round(float(c / n), 6) for lv, c in zip(levels, counts)}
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
    """Resolve the QA convention for a scene/dataset.

    Precedence: explicit per-scene metadata (``qa_convention``) → provider /
    settings configuration → declared band hints (filename ``QA_PIXEL`` or a
    bitmask unit implies the Landsat C2 decoder) → ``none``.

    Value-based guessing is deliberately absent: a bitmask is never inferred
    from observed integers, so categorical bands can never be misread as
    Landsat QA_PIXEL.
    """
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
    # Declared band hints (metadata, not values).
    name = (band_name or "").strip().lower()
    unit = (band_unit or "").strip().lower()
    if name in ("qa_pixel", "qa_pixel_landsat") or unit in ("qa_bitmask", "bitmask", "qa_bitmask_landsat_c2"):
        return "landsat_c2_qa_pixel"
    if name == "scl" or unit == "scl_sentinel2":
        return "sentinel2_scl"
    if name == "fmask" or unit == "fmask_hls":
        return "hls_fmask"
    return "none"
