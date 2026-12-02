"""Extensible registry of spectral indices computed from raw bands.

Add a new index by appending an entry to INDEX_REGISTRY with a function
(bands: dict[str, np.ndarray]) -> np.ndarray. No other code changes needed.
"""
from __future__ import annotations

import numpy as np
from typing import Callable, Dict

IndexFn = Callable[[Dict[str, np.ndarray]], np.ndarray]


def _safe_div(a, b, eps=1e-8):
    return a / (b + eps)


def ndvi(b):
    return np.clip(_safe_div(b["nir"] - b["red"], b["nir"] + b["red"]), -1.0, 1.0)


def savi(b):
    return np.clip(1.5 * (b["nir"] - b["red"]) / (b["nir"] + b["red"] + 0.5), -1.5, 1.5)


def ndmi(b):
    return np.clip(_safe_div(b["nir"] - b["swir1"], b["nir"] + b["swir1"]), -1.0, 1.0)


def ndwi(b):
    return np.clip(_safe_div(b["green"] - b["nir"], b["green"] + b["nir"]), -1.0, 1.0)


INDEX_REGISTRY: dict[str, IndexFn] = {
    "ndvi": ndvi,
    "savi": savi,
    "ndmi": ndmi,
    "ndwi": ndwi,
}


def compute_index(name: str, bands: Dict[str, np.ndarray]) -> np.ndarray:
    if name not in INDEX_REGISTRY:
        raise KeyError(f"Unknown index '{name}'. Available: {sorted(INDEX_REGISTRY)}")
    return INDEX_REGISTRY[name](bands)


def available_indices() -> list[str]:
    return sorted(INDEX_REGISTRY)
