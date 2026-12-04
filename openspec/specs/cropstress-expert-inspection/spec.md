# cropstress-expert-inspection Specification

## Purpose

TBD - created by archiving change scientific-validation-expert-review. Update Purpose after archive.

## Requirements

### Requirement: Interactive pixel and field selection

The platform SHALL provide an interactive map displaying field boundaries,
satellite imagery, vegetation-index layers, anomaly-score layers, and expert
annotations, where the user can click an individual pixel or select a field
polygon; pixel inspection SHALL use the exact clicked pixel's row and column
(inverse affine), and field inspection SHALL aggregate only valid pixels
belonging to the selected field's mask.

#### Scenario: Pixel click loads that pixel

- **WHEN** the user clicks a point on the map in pixel mode
- **THEN** the panel shows the time series of the single pixel at the
  resolved row/col — not a field centroid or patch average

#### Scenario: Field selection aggregates valid pixels only

- **WHEN** a field polygon is selected
- **THEN** per-date statistics cover only pixels inside the field mask whose
  observations pass QA validity, with `n_valid` reported per date

### Requirement: Complete temporal evidence panel

Selecting a pixel or field SHALL display every available observation across
the historical timeline: spectral bands (blue, green, red, NIR, SWIR1,
SWIR2), derived indices (NDVI, SAVI, NDMI, NDWI, EVI, MSI when computable),
LST, QA validity, and — when weather is available — meteorological series
comparable on a common timeline. Users SHALL be able to select/toggle
multiple variables, zoom time intervals, inspect exact acquisition dates and
values, and see missing and cloud-contaminated observations explicitly.
Missing observations SHALL never be silently interpolated.

#### Scenario: Missing observation rendered as a gap

- **WHEN** a date has no valid observation for a variable
- **THEN** the chart shows a gap/marker for that date and the underlying
  data carries `null` with a validity flag — no interpolated value

#### Scenario: Cloud-contaminated observation identifiable

- **WHEN** an observation's QA decode flags cloud or shadow
- **THEN** the panel marks that date (icon/color + tooltip) and excludes it
  from aggregate statistics while keeping it visible in the raw series

### Requirement: Anomaly evidence alongside observations

The inspection panel SHALL display detection evidence with explicit
granularity and provenance — anomaly scores over time, method-specific
scores, historical percentile, temporal deviation, persistence, data-quality
status, detection timestamps — and SHALL NOT present anomaly scores as
causal explanations or as verified stress labels.

#### Scenario: Why-flagged is answerable

- **WHEN** an expert opens a flagged pixel/field
- **THEN** the panel lists which methods scored it, at what rank/percentile,
  with the detection run timestamp and the declared granularity (pixel-level
  observation vs patch-level method score)

### Requirement: Expert annotation workflow in-context

The inspection workspace SHALL let an authorized expert annotate the
selected pixel or field from the same context (label taxonomy, optional
cause kept separate, confidence, notes, temporal scope), SHALL preserve the
investigation context when switching between pixel and field inspection, and
SHALL show existing annotations and their revision history for the selected
entity.

#### Scenario: Annotate an interval

- **WHEN** an expert labels a pixel "possible vegetation stress" for
  2024-04-01..2024-06-30
- **THEN** the stored annotation records entity type, coordinates/row/col,
  both dates, label, annotator, timestamp, and dataset/feature versions —
  and appears in that pixel's history panel
