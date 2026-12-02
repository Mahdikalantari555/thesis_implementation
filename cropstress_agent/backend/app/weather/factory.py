"""Weather provider factory — Open-Meteo by default, offline-tolerant."""

from __future__ import annotations

from typing import Optional

from ..config import Settings
from ..logging_conf import get_logger
from .base import WeatherProvider
from .openmeteo import OpenMeteoProvider

log = get_logger("weather")


def create_weather_provider(settings: Settings, transport=None) -> Optional[WeatherProvider]:
    """Build the weather provider, or None when weather is disabled.

    ``transport`` is injectable for tests (httpx.MockTransport) — production
    callers leave it None and httpx uses the real network stack.
    """
    if not settings.weather_enabled:
        log.info("Weather provider disabled (WEATHER_ENABLED=false)")
        return None
    provider = OpenMeteoProvider(
        archive_url=settings.weather_archive_url,
        forecast_url=settings.weather_forecast_url,
        cache_dir=settings.cache_dir / "weather",
        timeout_s=settings.weather_timeout_s,
        max_retries=settings.weather_max_retries,
        max_age_days=settings.weather_max_age_days,
        transport=transport,
    )
    log.info("Weather provider: open-meteo (cache: %s)", provider.cache_dir)
    return provider
