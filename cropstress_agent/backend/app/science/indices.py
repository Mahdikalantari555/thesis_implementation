"""Versioned spectral index registry — the single source of truth.

Every index definition carries its formula, required input bands, physical
assumptions, validity conditions, missing-data behavior, and a version
identifier. Missing-data behavior is uniform: **NaN in → NaN out**; invalid
or degenerate observations (NaN inputs, zero denominators) produce NaN,
never fabricated zeros or sentinel values. Finite results are clipped to
the definition's mathematical range only (clipping preserves NaN).

NDWI definition (documented choice): the default ``ndwi`` is the
**McFeeters (1996)** water index ``(GREEN − NIR) / (GREEN + NIR)``. The
Gao (1996) variant ``(NIR − SWIR1) / (NIR + SWIR1)`` is mathematically
identical to NDMI and ships separately as ``ndwi_gao`` with that
equivalence documented, so consumers can cite exactly which definition
they used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

REGISTRY_VERSION = "2.0.0"
EPS = 1e-10

BandDict = Dict[str, np.ndarray]


class MissingBandError(KeyError):
    """Raised when an index's required input band is absent.

    Subclasses ``KeyError`` so existing callers keep their exception type,
    while making the failure mode explicit: a missing scientific input is an
    error, never a silent zero substitution.
    """

    def __init__(self, index_name: str, band_name: str):
        self.index_name = index_name
        self.band_name = band_name
        super().__init__(
            f"index '{index_name}' requires band '{band_name}' which is not available"
        )


@dataclass(frozen=True)
class IndexDefinition:
    name: str
    version: str
    formula: str
    required_bands: Tuple[str, ...]
    valid_range: Tuple[float, float]
    assumptions: str
    fn: Callable[[BandDict, Dict[str, Any]], np.ndarray]
    params: Tuple[Tuple[str, Any], ...] = ()
    missing_data: str = "nan"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "formula": self.formula,
            "required_bands": list(self.required_bands),
            "valid_range": list(self.valid_range),
            "assumptions": self.assumptions,
            "missing_data": self.missing_data,
            "params": {k: v for k, v in self.params},
        }


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Safe band ratio: NaN wherever the denominator degenerates.

    NaN inputs propagate naturally through the arithmetic; additionally a
    (near-)zero denominator yields NaN instead of ±inf.
    """
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    safe = np.where(np.abs(den) > EPS, den, np.nan)
    with np.errstate(invalid="ignore"):
        return num / safe


# --------------------------------------------------------------------------- #
# Index implementations
# --------------------------------------------------------------------------- #

_CALIBRATED = "inputs must be calibrated surface reflectance in [0, 1]"


def _ndvi(b: BandDict, p: Dict[str, Any]) -> np.ndarray:
    return _ratio(b["nir"] - b["red"], b["nir"] + b["red"])


def _savi(b: BandDict, p: Dict[str, Any]) -> np.ndarray:
    L = float(p.get("L", 0.5))
    return (1.0 + L) * _ratio(b["nir"] - b["red"], b["nir"] + b["red"] + L)


def _ndmi(b: BandDict, p: Dict[str, Any]) -> np.ndarray:
    return _ratio(b["nir"] - b["swir1"], b["nir"] + b["swir1"])


def _ndwi_mcfeeters(b: BandDict, p: Dict[str, Any]) -> np.ndarray:
    return _ratio(b["green"] - b["nir"], b["green"] + b["nir"])


def _ndwi_gao(b: BandDict, p: Dict[str, Any]) -> np.ndarray:
    return _ratio(b["nir"] - b["swir1"], b["nir"] + b["swir1"])


def _evi(b: BandDict, p: Dict[str, Any]) -> np.ndarray:
    gain = float(p.get("gain", 2.5))
    c1 = float(p.get("c1", 6.0))
    c2 = float(p.get("c2", 7.5))
    L = float(p.get("L", 1.0))
    return gain * _ratio(b["nir"] - b["red"], b["nir"] + c1 * b["red"] - c2 * b["blue"] + L)


def _msi(b: BandDict, p: Dict[str, Any]) -> np.ndarray:
    return _ratio(b["swir1"], b["nir"])


REGISTRY: Dict[str, IndexDefinition] = {
    "ndvi": IndexDefinition(
        name="ndvi",
        version="1.0.0",
        formula="(NIR - RED) / (NIR + RED)",
        required_bands=("red", "nir"),
        valid_range=(-1.0, 1.0),
        assumptions=_CALIBRATED + "; denominator > 0 over vegetated/bright surfaces",
        fn=_ndvi,
    ),
    "savi": IndexDefinition(
        name="savi",
        version="1.1.0",
        formula="((1 + L) * (NIR - RED)) / (NIR + RED + L), default L = 0.5",
        required_bands=("red", "nir"),
        valid_range=(-1.5, 1.5),
        assumptions=_CALIBRATED + "; L is the soil-adjustment factor (configurable)",
        fn=_savi,
        params=(("L", 0.5),),
    ),
    "ndmi": IndexDefinition(
        name="ndmi",
        version="1.0.0",
        formula="(NIR - SWIR1) / (NIR + SWIR1)",
        required_bands=("nir", "swir1"),
        valid_range=(-1.0, 1.0),
        assumptions=_CALIBRATED + "; sensitive to canopy water content",
        fn=_ndmi,
    ),
    "ndwi": IndexDefinition(
        name="ndwi",
        version="1.0.0",
        formula="(GREEN - NIR) / (GREEN + NIR)   [McFeeters 1996]",
        required_bands=("green", "nir"),
        valid_range=(-1.0, 1.0),
        assumptions=(
            _CALIBRATED
            + "; McFeeters water definition — the Gao (1996) NIR/SWIR1 variant"
            " is provided separately as 'ndwi_gao' (identical to NDMI)"
        ),
        fn=_ndwi_mcfeeters,
    ),
    "ndwi_gao": IndexDefinition(
        name="ndwi_gao",
        version="1.0.0",
        formula="(NIR - SWIR1) / (NIR + SWIR1)   [Gao 1996; equals NDMI]",
        required_bands=("nir", "swir1"),
        valid_range=(-1.0, 1.0),
        assumptions=_CALIBRATED + "; mathematically identical to NDMI (kept for explicit citation)",
        fn=_ndwi_gao,
    ),
    "evi": IndexDefinition(
        name="evi",
        version="1.0.0",
        formula="2.5 * (NIR - RED) / (NIR + 6*RED - 7.5*BLUE + 1)",
        required_bands=("blue", "red", "nir"),
        valid_range=(-2.0, 3.0),
        assumptions=_CALIBRATED + "; requires blue for atmospheric resistance",
        fn=_evi,
    ),
    "msi": IndexDefinition(
        name="msi",
        version="1.0.0",
        formula="SWIR1 / NIR",
        required_bands=("nir", "swir1"),
        valid_range=(0.0, 15.0),
        assumptions=_CALIBRATED + "; moisture stress index — higher means drier canopy",
        fn=_msi,
    ),
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def compute_index_unclipped(
    name: str,
    bands: BandDict,
    params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Compute raw index values before registry-range clipping.

    This audit-facing API applies the same band and parameter validation as
    :func:`compute_index`. It exists so validation can detect calibration or
    scaling defects that the normal clipped product would otherwise conceal.
    """
    if name not in REGISTRY:
        raise KeyError(f"Unknown index '{name}'. Available: {sorted(REGISTRY)}")
    definition = REGISTRY[name]
    for band in definition.required_bands:
        if band not in bands or bands[band] is None:
            raise MissingBandError(name, band)
    merged: Dict[str, Any] = {k: v for k, v in definition.params}
    if params:
        unknown = set(params) - {k for k, _ in definition.params}
        if unknown:
            raise ValueError(f"index '{name}' has no parameters {sorted(unknown)}")
        merged.update(params)
    return np.asarray(definition.fn(bands, merged), dtype=np.float64)


def compute_index(name: str, bands: BandDict, params: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Compute and clip an index to its registry definition's valid range.

    Raises ``KeyError`` for an unknown index and :class:`MissingBandError`
    (also a ``KeyError``) when a required band is absent. NaN semantics per
    the module docstring. Validation code that must inspect values hidden by
    clipping uses :func:`compute_index_unclipped` first.
    """
    out = compute_index_unclipped(name, bands, params=params)
    lo, hi = REGISTRY[name].valid_range
    return np.clip(out, lo, hi)


def available_indices() -> list:
    """Sorted registry names."""
    return sorted(REGISTRY)


def index_definitions() -> Dict[str, Dict[str, Any]]:
    """Full registry metadata (formulas, versions) for provenance records."""
    return {name: d.to_dict() for name, d in sorted(REGISTRY.items())}


def required_bands(name: str) -> Tuple[str, ...]:
    if name not in REGISTRY:
        raise KeyError(f"Unknown index '{name}'. Available: {sorted(REGISTRY)}")
    return REGISTRY[name].required_bands


def indices_computable(band_names: Any) -> Dict[str, bool]:
    """Which registry indices are computable given a set of available bands."""
    have = set(band_names)
    return {name: set(d.required_bands) <= have for name, d in sorted(REGISTRY.items())}
