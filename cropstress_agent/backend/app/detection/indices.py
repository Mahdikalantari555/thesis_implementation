"""Compatibility re-export of the scientific index registry.

The single source of truth moved to :mod:`app.science.indices` (openspec
change ``scientific-validation-expert-review``): versioned definitions,
NaN missing-data semantics, configurable SAVI L, EVI and MSI. This module
keeps the historical import path working for the detection engine, tile
renderer, and provider computed bands.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from ..science.indices import (  # noqa: F401
    REGISTRY,
    REGISTRY_VERSION,
    IndexDefinition,
    MissingBandError,
    available_indices,
    compute_index,
    compute_index_unclipped,
    index_definitions,
    indices_computable,
    required_bands,
)

# Historical mapping name -> callable(bands) kept for any external consumer.
INDEX_REGISTRY: Dict[str, object] = {
    name: (lambda b, _d=definition: _d.fn(b, {k: v for k, v in _d.params}))
    for name, definition in REGISTRY.items()
}

__all__ = [
    "INDEX_REGISTRY",
    "REGISTRY",
    "REGISTRY_VERSION",
    "IndexDefinition",
    "MissingBandError",
    "available_indices",
    "compute_index",
    "compute_index_unclipped",
    "index_definitions",
    "indices_computable",
    "required_bands",
]
