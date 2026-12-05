"""Provider factory — selects the configured GeoDataProvider implementation."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..config import Settings
from ..logging_conf import get_logger
from .base import (
    BandArray,
    GeoDataProvider,
    LonLatBounds,
    ProviderError,
    SceneNotFoundError,
    Window,
)
from .geodataengine import GeoDataEngineAdapter
from .mock import MockGeoDataProvider
from .models import AlignmentReport, FieldInfo, ProviderInfo, SceneMetadata

log = get_logger("providers")


class UnconfiguredGeoDataProvider(GeoDataProvider):
    """Explicit unconfigured state when GEO_DATA_ENGINE_ROOT is unset.

    Never serves synthetic imagery; directs users to configure a real archive.
    """

    name = "unconfigured"
    is_synthetic = False
    is_configured = False

    def __init__(self, reason: str = "GEO_DATA_ENGINE_ROOT is not configured"):
        self.reason = reason

    def list_scenes(self) -> List[SceneMetadata]:
        return []

    def get_scene(self, date: str) -> SceneMetadata:
        raise SceneNotFoundError(self.reason)

    def list_fields(self) -> List[FieldInfo]:
        return []

    def get_field(self, field_id: str) -> FieldInfo:
        raise KeyError(f"Dataset not configured: {self.reason}")

    def provider_info(self) -> ProviderInfo:
        return ProviderInfo(
            name=self.name,
            root="",
            synthetic=False,
            configured=False,
            scene_count=0,
            field_count=0,
            description=self.reason,
        )

    def read_band(
        self,
        date: str,
        band: str,
        window: Optional[Window] = None,
        record: Optional[dict] = None,
    ) -> BandArray:
        raise ProviderError(self.reason)

    def field_mask(self, date: str) -> np.ndarray:
        raise ProviderError(self.reason)

    def window_from_lonlat(self, date: str, bounds: LonLatBounds) -> Optional[Window]:
        raise ProviderError(self.reason)

    def validate_alignment(self, date: str) -> AlignmentReport:
        raise ProviderError(self.reason)


def create_provider(settings: Settings) -> GeoDataProvider:
    """Instantiate the provider selected by ``DATA_PROVIDER``."""
    if settings.data_provider == "mock":
        provider: GeoDataProvider = MockGeoDataProvider(root=settings.demo_data_root)
        log.info("Data provider: mock (synthetic demo) @ %s", settings.demo_data_root)
        return provider

    if settings.data_provider == "geodataengine":
        root = (settings.geo_data_engine_root or "").strip()
        if not root:
            log.warning("Data provider unconfigured: GEO_DATA_ENGINE_ROOT is empty")
            return UnconfiguredGeoDataProvider(
                "No dataset root configured. Set GEO_DATA_ENGINE_ROOT (and optional FIELDS_GEOJSON) in Settings."
            )
        provider = GeoDataEngineAdapter(
            root=root,
            fields_path=(settings.fields_geojson or None),
            qa_convention=(settings.qa_convention or None),
            qa_filter_mode=(settings.qa_filter_mode or "flags_only"),
            product=(settings.data_product or None),
            io_max_workers=settings.io_max_workers,
        )
        log.info("Data provider: GeoDataEngineAdapter @ %s", root)
        return provider

    raise ProviderError(f"Unknown DATA_PROVIDER: {settings.data_provider}")


def create_provider_info(settings: Settings) -> dict:
    provider = create_provider(settings)
    return provider.provider_info().to_dict()
