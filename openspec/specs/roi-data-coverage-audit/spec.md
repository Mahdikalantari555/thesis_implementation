# roi-data-coverage-audit Specification

## Purpose

Provides a reproducible, read-only way to quantify which archived satellite
scenes fall inside a study ROI from a chosen date onward and how many ROI
pixels in each scene are cloud-free, while keeping GeoDataEngine and raw
METRIC archive counts separate and recording full provenance.

## Requirements

### Requirement: Dry-run scene inventory

The audit SHALL support a dry-run mode that inventories scene directories,
parses acquisition dates from sidecar metadata or scene-id patterns, applies
the date filter, tests each raster footprint against the ROI, and writes a
plan. Dry-run SHALL NOT open raster pixel data or report cloud metrics.

#### Scenario: Dry-run over a five-scene archive

- **WHEN** `--dry-run --start-date 2015-01-01` is run against the GeoDataEngine
  root containing only five 2013 scenes
- **THEN** the plan lists five scenes, the from-2015 count is zero, and no QA
  raster is read

#### Scenario: Unparseable scene date

- **WHEN** a scene directory has neither a usable `MTL*.json` date nor a
  parseable `YYYY-MM-DD` / `YYYYMMDD` segment in its name
- **THEN** the scene is listed with `date_status: unparseable`, is excluded
  from the filtered set, and the exclusion is recorded in the plan

### Requirement: Source separation

The audit SHALL accept an explicit `--source` selecting the GeoDataEngine
adapter root or the raw METRIC scene archive. It SHALL NOT merge, deduplicate,
or substitute one archive for the other, and every output SHALL carry the
source name and its root path.

#### Scenario: Two archives, different counts

- **WHEN** the same ROI and date filter are applied once with `--source gde`
  and once with `--source raw`
- **THEN** each report states its own `data_source`, and the GDE report does
  not inherit scene counts from the raw archive

### Requirement: ROI-scoped cloud-free pixel accounting

For each scene intersecting the ROI, the audit SHALL read only the QA raster
window covering the ROI, rasterize the ROI polygon onto that window, and count
pixels whose Landsat Collection 2 `QA_PIXEL` bits 0–5 (fill, dilated cloud,
cirrus, cloud, cloud shadow, snow) are all clear. Water (bit 7) SHALL remain a
valid observation. The bit rule SHALL be written into the report.

#### Scenario: Clear and snow pixels

- **WHEN** a QA fixture contains values 21824 (clear) and 30048 (snow)
- **THEN** 21824 is counted clear and 30048 is counted invalid, with the
  counts recorded per scene

#### Scenario: Missing or unreadable QA raster

- **WHEN** a scene intersects the ROI but its QA raster is missing or cannot
  be decoded
- **THEN** that scene is recorded with `status: unmaskable`, is excluded from
  clear-pixel totals, and the audit does not treat the scene as cloud-free

### Requirement: Provenance and absence semantics

Every report SHALL record ROI sha256, archive root, manifest sha256 when
present, git SHA, script SHA, date range, QA rule, retrieval/generation time,
and wall time. Every numeric value SHALL originate from an inspected artifact
or be explicitly `absent`. A zero scene count or zero clear-pixel count SHALL
be reported as zero, never estimated or replaced by a default.

#### Scenario: No scenes in range

- **WHEN** no scene intersects the ROI within the requested date range
- **THEN** `summary.n_scenes_in_range = 0`, `summary.n_scenes_with_clear_pixels = 0`,
  and the report exits successfully with an explicit `absence_reason`

### Requirement: Output artifacts and progress

The audit SHALL write machine-readable `dry_run_plan.json` (dry run),
`per_scene.csv`, `summary.json`, and `progress.jsonl`, and SHALL print a final
summary line containing wall time, scene counts, clear-pixel totals, and
output paths. Writes SHALL stay under `reports/audits/gde_roi_coverage/`.

#### Scenario: Final summary line

- **WHEN** a non-dry-run audit finishes
- **THEN** stdout contains a single final line with counts, wall time and the
  output directory, and no count is NaN or negative

### Requirement: Optional online weather retrieval

The audit SHALL support an optional Open-Meteo historical archive lookup for
the ROI centroid over the selected date range, with requested coordinates,
dates, endpoint, model, variable list with units, retrieval timestamp and
`source_kind: reanalysis` recorded. Responses SHALL be cached locally. If the
network or API fails, the report SHALL contain `weather: null` with a reason
and SHALL NOT invent, interpolate, or forecast a replacement.

#### Scenario: Network unavailable

- **WHEN** Open-Meteo is unreachable during `--weather`
- **THEN** the satellite audit still completes and `weather` is null with a
  machine-readable `reason`

#### Scenario: Successful weather retrieval

- **WHEN** Open-Meteo returns daily temperature, precipitation and ET0 for
  the ROI centroid
- **THEN** the weather artifact records the exact endpoint, coordinates,
  date range, units, model and retrieval time, and marks the values as
  reanalysis rather than station observation

### Requirement: Smoke mode

The audit SHALL provide a smoke mode that runs the full chain on a small,
deterministic scene subset and asserts finite counts, documented shapes,
non-negative totals and a complete summary. Any missing QA band, NaN total,
or silent partial result SHALL fail the smoke run.

#### Scenario: Smoke passes

- **WHEN** `--smoke` runs against the configured archive and ROI
- **THEN** it processes at most three scenes end to end, prints the final
  summary line, and writes its artifacts under the reports directory

#### Scenario: Smoke detects a corrupt count

- **WHEN** any counted value is NaN or negative during smoke
- **THEN** the command exits non-zero and prints the offending scene id
