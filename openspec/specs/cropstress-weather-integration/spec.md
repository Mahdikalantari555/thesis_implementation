# cropstress-weather-integration Specification

## Purpose

TBD - created by archiving change scientific-validation-expert-review. Update Purpose after archive.

## Requirements

### Requirement: Open-Meteo historical weather provider

The system SHALL acquire meteorological data directly from Open-Meteo,
using the Historical Weather (Archive) API for historical observations and
the Forecast API only when its provenance/temporal coverage is explicitly
needed, SHALL support daily and hourly variables (minimum: daily min/max/mean
temperature, precipitation, relative humidity, dew point, wind speed, solar
radiation, ET0; derived VPD marked as derived), SHALL normalize units and
record them, and SHALL clearly distinguish observed/reanalysis values from
modeled or forecast values in metadata and UI copy.

#### Scenario: Provenance of a retrieval

- **WHEN** weather is fetched for a coordinate and interval
- **THEN** the result carries requested coordinates, start/end dates,
  timezone, endpoint, model, variable list with units, retrieval timestamp,
  and `source_kind` (reanalysis or forecast)

#### Scenario: VPD flagged derived

- **WHEN** VPD is computed from temperature and relative humidity
- **THEN** the variable metadata marks it `derived: true` with the formula
  cited, never presented as an observed value

### Requirement: Acquisition-date alignment with antecedent windows

Weather SHALL be queryable at the exact coordinates of a selected pixel or a
field's centroid/representative point, SHALL align with satellite acquisition
dates, and SHALL support configurable antecedent windows (acquisition day,
previous 3, 7, 14, 30 days) with explicit per-window aggregation
(mean/min/max/sum per variable). Weather on the acquisition date alone SHALL
NOT be presented as sufficient evidence of crop response.

#### Scenario: 7-day window before acquisition

- **WHEN** a user requests the 7-day window for acquisition 2024-05-10
- **THEN** the response aggregates 2024-05-03..2024-05-09 (plus the
  acquisition-day entry separately) with the aggregation rule per variable

### Requirement: Caching, resilience, and offline access

Weather responses SHALL be cached locally keyed by the normalized request,
SHALL avoid repeated network calls within the cache validity window, SHALL
implement retries and rate-limit (HTTP 429) awareness, and SHALL serve
previously cached observations when Open-Meteo is unreachable — weather
retrieval SHALL NOT block or fail the application; consumers receive an
explicit unavailable status with reason instead.

#### Scenario: Network down, cache warm

- **WHEN** Open-Meteo is unreachable but a cached response covers the
  request
- **THEN** the cached data is returned with `stale: true` and the original
  retrieval timestamp preserved

#### Scenario: Network down, cache cold

- **WHEN** Open-Meteo is unreachable and no cache exists
- **THEN** the API returns the satellite/inspection payload with
  `weather: null` and a machine-readable reason — no 5xx, no fabricated
  values
