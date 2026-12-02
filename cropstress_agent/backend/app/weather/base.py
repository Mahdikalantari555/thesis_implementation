"""Weather provider abstraction + normalized series model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Default daily variable set (Open-Meteo naming). Subject to API/model
# availability; the provider records what it actually retrieved.
DEFAULT_DAILY_VARIABLES: Tuple[str, ...] = (
    "temperature_2m_min",
    "temperature_2m_max",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "wind_speed_10m_max",
    "shortwave_radiation_sum",
    "et0_fao_evapotranspiration",
)

# Derived variables computed by this package (never labeled observed).
DERIVED_VARIABLES: Dict[str, Dict[str, str]] = {
    "vpd_kpa": {
        "derived": "true",
        "formula": "es(T) * (1 - RH/100), es = 0.6108 * exp(17.27*T/(T+237.3)) [kPa]",
        "inputs": "temperature_2m_mean, relative_humidity_2m_mean",
    },
}


class WeatherUnavailableError(RuntimeError):
    """Weather could not be retrieved and no cached data exists.

    Carries a machine-readable ``reason``; API layers degrade gracefully
    (weather: null + reason) instead of failing the request.
    """

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        super().__init__(f"weather unavailable: {reason}" + (f" ({detail})" if detail else ""))


@dataclass
class WeatherProvenance:
    """Full retrieval record (source-request §5.2.B / §6)."""

    source: str = "open-meteo"
    endpoint: str = ""
    source_kind: str = "reanalysis"       # reanalysis | forecast
    model: Optional[str] = None           # e.g. best_match / era5 (as requested)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    timezone: str = "UTC"
    params: Dict[str, Any] = field(default_factory=dict)
    retrieved_at: Optional[str] = None    # actual network retrieval timestamp
    served_from_cache: bool = False
    stale: bool = False
    cache_key: Optional[str] = None
    units: Dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "source": self.source,
            "endpoint": self.endpoint,
            "source_kind": self.source_kind,
            "model": self.model,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "timezone": self.timezone,
            "params": dict(self.params),
            "retrieved_at": self.retrieved_at,
            "served_from_cache": self.served_from_cache,
            "stale": self.stale,
            "cache_key": self.cache_key,
            "units": dict(self.units),
        }
        if self.error:
            d["error"] = self.error
        return d


@dataclass
class WeatherSeries:
    """Daily weather aligned to explicit calendar dates.

    ``daily[variable]`` is a list parallel to ``dates`` with None for missing
    observations — gaps are never interpolated.
    """

    dates: List[str] = field(default_factory=list)
    daily: Dict[str, List[Optional[float]]] = field(default_factory=dict)
    units: Dict[str, str] = field(default_factory=dict)
    provenance: WeatherProvenance = field(default_factory=WeatherProvenance)
    derived: Dict[str, Any] = field(default_factory=dict)
    hourly_present: bool = False

    def n_dates(self) -> int:
        return len(self.dates)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dates": list(self.dates),
            "daily": {k: list(v) for k, v in self.daily.items()},
            "units": dict(self.units),
            "derived": dict(self.derived),
            "provenance": self.provenance.to_dict(),
        }


class WeatherProvider(ABC):
    """Abstract weather provider (default implementation: Open-Meteo)."""

    name: str = "abstract"

    @abstractmethod
    def daily_history(
        self,
        lon: float,
        lat: float,
        start_date: str,
        end_date: str,
        variables: Optional[List[str]] = None,
        derive_vpd: bool = True,
    ) -> WeatherSeries:
        """Daily weather for [start_date, end_date] at a lon/lat point.

        Raises :class:`WeatherUnavailableError` when the data cannot be
        retrieved and no cache exists. Implementations must cache responses
        and record full provenance.
        """

    def source_description(self) -> Dict[str, Any]:
        return {"name": self.name}
