"""Meteorological data acquisition (Open-Meteo) with caching and provenance.

The weather subsystem is deliberately separate from detection and annotation
modules: it supplies *observed/reanalysis* meteorological context aligned to
satellite acquisition dates. Reanalysis values are never presented as direct
field measurements, and derived quantities (e.g. VPD) are explicitly flagged
as derived.

See openspec change ``scientific-validation-expert-review``
(``cropstress-weather-integration`` delta spec).
"""

from .base import (  # noqa: F401
    DEFAULT_DAILY_VARIABLES,
    WeatherProvider,
    WeatherSeries,
    WeatherUnavailableError,
)
from .openmeteo import OpenMeteoProvider  # noqa: F401
from .aggregation import (  # noqa: F401
    ANTECEDENT_WINDOWS,
    aggregate_series_for_dates,
)

__all__ = [
    "DEFAULT_DAILY_VARIABLES",
    "WeatherProvider",
    "WeatherSeries",
    "WeatherUnavailableError",
    "OpenMeteoProvider",
    "ANTECEDENT_WINDOWS",
    "aggregate_series_for_dates",
]
