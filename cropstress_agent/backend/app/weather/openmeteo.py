"""Open-Meteo weather provider — Historical (Archive) API first, cached.

Behavior (source-request §6):

- Historical meteorological data comes from the Open-Meteo **Archive /
  Historical Weather API** (reanalysis). The Forecast API is a separate,
  explicitly-labeled method for prospective monitoring only.
- Requests are cached on disk keyed by a hash of the normalized request;
  fresh cache entries avoid network calls entirely, stale entries are served
  with ``stale: true`` when the network fails — weather retrieval never
  blocks the application.
- Retries with exponential backoff; HTTP 429 respects ``Retry-After``.
- Units come from the API response (``daily_units``) and are persisted in
  provenance; missing observations stay ``null`` (never interpolated).
- Reanalysis values are labeled ``source_kind: "reanalysis"`` — they are
  model outputs, not field measurements.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..logging_conf import get_logger
from .base import (
    DEFAULT_DAILY_VARIABLES,
    DERIVED_VARIABLES,
    WeatherProvenance,
    WeatherSeries,
    WeatherUnavailableError,
    WeatherProvider,
)

logger = get_logger("weather")


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _valid_date(text: str) -> str:
    datetime.strptime(text, "%Y-%m-%d")  # raises ValueError when malformed
    return text


def _vpd_kpa(t_mean: Optional[float], rh_mean: Optional[float]) -> Optional[float]:
    """Saturation-deficit derivation (Tetens/Magnus). Derived, not observed."""
    if t_mean is None or rh_mean is None:
        return None
    if not (math.isfinite(t_mean) and math.isfinite(rh_mean)):
        return None
    es = 0.6108 * math.exp(17.27 * t_mean / (t_mean + 237.3))
    rh = min(max(rh_mean, 0.0), 100.0)
    return round(es * (1.0 - rh / 100.0), 4)


class OpenMeteoProvider(WeatherProvider):
    """Direct Open-Meteo client with disk cache and graceful degradation."""

    name = "open-meteo"

    def __init__(
        self,
        *,
        archive_url: str = "https://archive-api.open-meteo.com/v1/archive",
        forecast_url: str = "https://api.open-meteo.com/v1/forecast",
        cache_dir: Path | str,
        timeout_s: float = 20.0,
        max_retries: int = 3,
        max_age_days: int = 7,
        model: Optional[str] = None,
        transport: Any = None,
    ):
        self.archive_url = archive_url
        self.forecast_url = forecast_url
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.max_age_days = max(0, int(max_age_days))
        self.model = model  # None = API "best_match"; recorded in provenance
        self._transport = transport  # injectable for tests (httpx.MockTransport)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def daily_history(
        self,
        lon: float,
        lat: float,
        start_date: str,
        end_date: str,
        variables: Optional[List[str]] = None,
        derive_vpd: bool = True,
    ) -> WeatherSeries:
        """Archive-API daily history with caching and retries.

        Raises WeatherUnavailableError only when the network fails AND no
        cached response exists.
        """
        return self._history(
            endpoint=self.archive_url,
            source_kind="reanalysis",
            lon=lon, lat=lat, start_date=start_date, end_date=end_date,
            variables=variables, derive_vpd=derive_vpd,
        )

    def forecast_daily(
        self,
        lon: float,
        lat: float,
        start_date: str,
        end_date: str,
        variables: Optional[List[str]] = None,
        derive_vpd: bool = True,
    ) -> WeatherSeries:
        """Forecast-API daily data — prospective monitoring only.

        Explicitly labeled ``source_kind: "forecast"``; per the change
        request it is used only when its provenance/coverage is needed and
        never silently mixed into historical analysis.
        """
        return self._history(
            endpoint=self.forecast_url,
            source_kind="forecast",
            lon=lon, lat=lat, start_date=start_date, end_date=end_date,
            variables=variables, derive_vpd=derive_vpd,
        )

    def source_description(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "archive_url": self.archive_url,
            "forecast_url": self.forecast_url,
            "model": self.model or "best_match",
            "cache_dir": str(self.cache_dir),
            "max_age_days": self.max_age_days,
            "default_daily_variables": list(DEFAULT_DAILY_VARIABLES),
            "derived_variables": DERIVED_VARIABLES,
            "disclaimer": (
                "Open-Meteo historical data is reanalysis (model-derived), not "
                "direct field measurement. Derived variables are computed "
                "locally and flagged as derived."
            ),
        }

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _history(
        self,
        *,
        endpoint: str,
        source_kind: str,
        lon: float,
        lat: float,
        start_date: str,
        end_date: str,
        variables: Optional[List[str]],
        derive_vpd: bool,
    ) -> WeatherSeries:
        try:
            start_date = _valid_date(str(start_date))
            end_date = _valid_date(str(end_date))
        except ValueError as exc:
            raise WeatherUnavailableError("invalid_request", str(exc)) from exc
        if start_date > end_date:
            raise WeatherUnavailableError(
                "invalid_request", f"start_date {start_date} > end_date {end_date}"
            )
        lat = round(float(lat), 6)
        lon = round(float(lon), 6)
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise WeatherUnavailableError("invalid_request", "coordinates out of range")

        daily_vars = list(variables) if variables else list(DEFAULT_DAILY_VARIABLES)
        params: Dict[str, Any] = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "daily": ",".join(daily_vars),
            "timezone": "UTC",
        }
        if self.model:
            params["models"] = self.model

        cache_key = self._cache_key(endpoint, params)
        cache_path = self.cache_dir / f"{cache_key}.json"

        cached = self._read_cache(cache_path)
        if cached is not None and self._cache_fresh(cached):
            logger.debug("weather cache hit %s", cache_key)
            return self._to_series(
                cached["response"], endpoint=endpoint, source_kind=source_kind,
                params=params, cache_key=cache_key,
                retrieved_at=cached.get("retrieved_at"),
                served_from_cache=True, stale=False, derive_vpd=derive_vpd,
            )

        try:
            response = self._fetch(endpoint, params)
        except WeatherUnavailableError as exc:
            if cached is not None:
                logger.warning(
                    "weather network failed (%s); serving stale cache %s", exc.reason, cache_key
                )
                series = self._to_series(
                    cached["response"], endpoint=endpoint, source_kind=source_kind,
                    params=params, cache_key=cache_key,
                    retrieved_at=cached.get("retrieved_at"),
                    served_from_cache=True, stale=True, derive_vpd=derive_vpd,
                )
                series.provenance.error = f"{exc.reason}: {exc.detail}"[:500]
                return series
            raise

        self._write_cache(cache_path, response)
        return self._to_series(
            response, endpoint=endpoint, source_kind=source_kind,
            params=params, cache_key=cache_key,
            retrieved_at=_iso_now(), served_from_cache=False, stale=False,
            derive_vpd=derive_vpd,
        )

    def _fetch(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        import httpx

        attempts = self.max_retries + 1
        last_error = "unknown"
        with httpx.Client(transport=self._transport, timeout=self.timeout_s) as client:
            for attempt in range(attempts):
                try:
                    resp = client.get(endpoint, params=params)
                except httpx.HTTPError as exc:
                    last_error = f"network_error: {type(exc).__name__}: {exc}"
                    logger.warning("weather request failed (attempt %d): %s", attempt + 1, last_error)
                    if attempt < attempts - 1:
                        time.sleep(0.5 * (2 ** attempt))
                    continue
                if resp.status_code == 429:
                    retry_after = resp.headers.get("Retry-After")
                    wait = min(float(retry_after) if (retry_after or "").replace(".", "", 1).isdigit() else 2.0, 30.0)
                    last_error = "rate_limited (HTTP 429)"
                    logger.warning("weather rate limited; waiting %.1fs", wait)
                    if attempt < attempts - 1:
                        time.sleep(wait)
                    continue
                if resp.status_code >= 500:
                    last_error = f"server_error: HTTP {resp.status_code}"
                    if attempt < attempts - 1:
                        time.sleep(0.5 * (2 ** attempt))
                    continue
                if resp.status_code != 200:
                    raise WeatherUnavailableError(
                        "api_error", f"HTTP {resp.status_code}: {resp.text[:300]}"
                    )
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise WeatherUnavailableError("bad_response", str(exc)) from exc
                if not isinstance(data, dict) or "daily" not in data:
                    reason = str(data.get("reason", ""))[:300] if isinstance(data, dict) else ""
                    raise WeatherUnavailableError(
                        "bad_response", reason or "response has no 'daily' block"
                    )
                return data
        raise WeatherUnavailableError("unreachable", last_error)

    # ------------------------------------------------------------------ #
    # Cache
    # ------------------------------------------------------------------ #
    @staticmethod
    def _cache_key(endpoint: str, params: Dict[str, Any]) -> str:
        normalized = json.dumps(
            {"endpoint": endpoint, "params": params}, sort_keys=True, default=str
        )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]

    def _read_cache(self, path: Path) -> Optional[Dict[str, Any]]:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            if isinstance(doc, dict) and isinstance(doc.get("response"), dict):
                return doc
        except (OSError, json.JSONDecodeError):
            pass
        return None

    def _write_cache(self, path: Path, response: Dict[str, Any]) -> None:
        try:
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"retrieved_at": _iso_now(), "response": response}, fh)
            tmp.replace(path)
        except OSError as exc:  # cache is best-effort; never fatal
            logger.warning("weather cache write failed: %s", exc)

    def _cache_fresh(self, cached: Dict[str, Any]) -> bool:
        retrieved = cached.get("retrieved_at")
        if not retrieved:
            return False
        try:
            ts = datetime.strptime(str(retrieved), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            return False
        age_days = (datetime.now(timezone.utc) - ts).total_seconds() / 86400.0
        return age_days <= self.max_age_days

    # ------------------------------------------------------------------ #
    # Normalization
    # ------------------------------------------------------------------ #
    def _to_series(
        self,
        response: Dict[str, Any],
        *,
        endpoint: str,
        source_kind: str,
        params: Dict[str, Any],
        cache_key: str,
        retrieved_at: Optional[str],
        served_from_cache: bool,
        stale: bool,
        derive_vpd: bool,
    ) -> WeatherSeries:
        daily = response.get("daily") or {}
        units = dict(response.get("daily_units") or {})
        dates = [str(d) for d in daily.get("time") or []]

        series_daily: Dict[str, List[Optional[float]]] = {}
        for name, values in daily.items():
            if name == "time" or not isinstance(values, list):
                continue
            series_daily[name] = [
                None if v is None else (float(v) if isinstance(v, (int, float)) else None)
                for v in values
            ]

        derived_meta: Dict[str, Any] = {}
        if derive_vpd and "temperature_2m_mean" in series_daily and "relative_humidity_2m_mean" in series_daily:
            series_daily["vpd_kpa"] = [
                _vpd_kpa(t, rh)
                for t, rh in zip(series_daily["temperature_2m_mean"], series_daily["relative_humidity_2m_mean"])
            ]
            units["vpd_kpa"] = "kPa"
            derived_meta["vpd_kpa"] = DERIVED_VARIABLES["vpd_kpa"]

        units.pop("time", None)
        provenance = WeatherProvenance(
            source="open-meteo",
            endpoint=endpoint,
            source_kind=source_kind,
            model=str(response.get("model") or self.model or "best_match"),
            latitude=float(params["latitude"]),
            longitude=float(params["longitude"]),
            start_date=str(params["start_date"]),
            end_date=str(params["end_date"]),
            timezone=str(response.get("timezone") or params.get("timezone") or "UTC"),
            params={k: v for k, v in params.items()},
            retrieved_at=retrieved_at,
            served_from_cache=served_from_cache,
            stale=stale,
            cache_key=cache_key,
            units=units,
        )
        return WeatherSeries(
            dates=dates,
            daily=series_daily,
            units=units,
            provenance=provenance,
            derived=derived_meta,
        )
