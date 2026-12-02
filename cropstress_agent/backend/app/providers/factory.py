"""Provider factory — selects the configured GeoDataProvider implementation."""

from __future__ import annotations

from typing import Optional

from ..config import Settings
from ..logging_conf import get_logger
from .base import GeoDataProvider, ProviderError
from .geodataengine import GeoDataEngineAdapter
from .mock import MockGeoDataProvider

log = get_logger("providers")


def create_provider(settings: Settings) -> GeoDataProvider:
    """Instantiate the provider selected by ``DATA_PROVIDER``.

    * ``mock``           -> MockGeoDataProvider over ``demo_data/``
    * ``geodataengine``  -> GeoDataEngineAdapter over GEO_DATA_ENGINE_ROOT
    """
    if settings.data_provider == "mock":
        provider: GeoDataProvider = MockGeoDataProvider(root=settings.demo_data_root)
        log.info("Data provider: mock (synthetic demo) @ %s", settings.demo_data_root)
        return provider

    if settings.data_provider == "geodataengine":
        root = settings.geo_data_engine_root
        if not root:
            raise ProviderError(
                "DATA_PROVIDER=geodataengine requires GEO_DATA_ENGINE_ROOT. "
                "See docs/GEODATA_ENGINE_INTEGRATION.md."
            )
        provider = GeoDataEngineAdapter(
            root=root,
            qa_convention=(settings.qa_convention or None),
            product=(settings.data_product or None),
        )
        log.info("Data provider: GeoDataEngineAdapter @ %s", root)
        return provider

    raise ProviderError(f"Unknown DATA_PROVIDER: {settings.data_provider}")


def create_provider_info(settings: Settings) -> dict:
    provider = create_provider(settings)
    return provider.provider_info().to_dict()
