"""GeoDataProvider package: normalized models, contract and implementations."""

from .base import (
    BandNotFoundError,
    GeoDataProvider,
    ProviderError,
    RasterAlignmentError,
    SceneNotFoundError,
)
from .factory import create_provider
from .geodataengine import GeoDataEngineAdapter
from .mock import MockGeoDataProvider
from .models import (
    CORE_BANDS,
    KNOWN_BANDS,
    OPTIONAL_BANDS,
    AlignmentReport,
    BandInfo,
    FieldInfo,
    ProviderInfo,
    RasterMeta,
    SceneMetadata,
    SceneQuality,
)

__all__ = [
    "GeoDataProvider",
    "MockGeoDataProvider",
    "GeoDataEngineAdapter",
    "create_provider",
    "ProviderError",
    "SceneNotFoundError",
    "BandNotFoundError",
    "RasterAlignmentError",
    "SceneMetadata",
    "BandInfo",
    "RasterMeta",
    "FieldInfo",
    "AlignmentReport",
    "ProviderInfo",
    "SceneQuality",
    "CORE_BANDS",
    "OPTIONAL_BANDS",
    "KNOWN_BANDS",
]
