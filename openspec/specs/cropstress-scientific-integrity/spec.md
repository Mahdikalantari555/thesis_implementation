# cropstress-scientific-integrity Specification

## Purpose

TBD - created by archiving change scientific-validation-expert-review. Update Purpose after archive.

## Requirements

### Requirement: Bitwise Landsat Collection 2 QA_PIXEL decoding

The system SHALL decode Landsat Collection 2 `QA_PIXEL` as a bitmask — fill
(bit 0), dilated cloud (1), cirrus (2), cloud (3), cloud shadow (4), snow
(5), clear (6), water (7), and the 2-bit confidence fields for cloud (8–9),
cloud shadow (10–11), snow (12–13) and cirrus (14–15) — through a dedicated
decoder, SHALL support configurable bitwise masking (which conditions and
which minimum confidence level invalidate a pixel), SHALL exclude invalid
observations from statistical analysis, aggregation, and anomaly detection,
and SHALL store the QA convention, mask configuration, and resulting
valid-fraction as scene metadata for provenance.

#### Scenario: Known bitmask decoded exactly

- **WHEN** a pixel's QA_PIXEL value is `840` (cloud bit 3 + clear bit 6 +
  cloud confidence `high` in bits 8–9)
- **THEN** the decoder reports `cloud=true`, `clear=true`, cloud confidence
  `high`, and the default mask marks the pixel invalid

#### Scenario: Confidence threshold configurable

- **WHEN** the mask configuration requires cloud confidence ≥ high
- **THEN** pixels whose only cloud evidence is low/medium confidence remain
  valid, and the decision record shows the configured threshold

### Requirement: Sensor-aware QA interpretation

QA interpretation SHALL be selected by an explicit convention
(`landsat_c2_qa_pixel`, `demo_categorical`, `sentinel2_scl`, `none`)
resolved from dataset metadata or provider configuration, and the system
SHALL NOT apply Landsat bitwise rules to categorical quality bands such as
Sentinel-2 `SCL` or the synthetic demo QA band.

#### Scenario: SCL never gets Landsat rules

- **WHEN** a scene declares QA convention `sentinel2_scl`
- **THEN** decoding uses the SCL class table and the Landsat bit decoder is
  not invoked

### Requirement: Explicit reflectance and thermal calibration

The system SHALL apply scale and offset from source metadata (or declared
Landsat Collection 2 defaults: surface reflectance `scale=2.75e-5,
offset=-0.2`; surface temperature `scale=0.00341802, offset=149.0` Kelvin)
only when input values are stored as unscaled digital numbers, SHALL never
apply scaling twice, SHALL convert NoData to NaN before scaling, SHALL NOT
scale QA/flag bands, and SHALL validate physical value ranges, thermal
units, and missing bands, recording every calibration parameter and
validation problem in band/scene metadata. Missing scientific observations
SHALL NOT be silently substituted with zero.

#### Scenario: Collection 2 DN calibrated once

- **WHEN** a uint16 SR band stores DN `18182` with no scale tag and the scene
  is declared Collection 2 Level-2
- **THEN** the calibrated reflectance is `0.3000005` (≈0.3, ±1e-5) and
  re-reading the band does not rescale the value

#### Scenario: Thermal in Kelvin

- **WHEN** a uint16 ST band stores DN `45000`
- **THEN** the calibrated temperature is `45000 × 0.00341802 + 149.0 ≈ 302.8`
  Kelvin and the unit metadata says kelvin

#### Scenario: Missing band is absent, not zero

- **WHEN** SWIR2 is missing for a scene
- **THEN** consumers receive an explicit band-not-found result or NaN
  columns marked missing — never zeros presented as observations

### Requirement: Versioned, validated spectral index registry

All spectral indices SHALL be computed by one central registry whose entries
carry formula, required input bands, physical assumptions, validity
conditions, missing-data behavior, and a version identifier; SHALL support at
minimum NDVI, SAVI (calibrated reflectance, configurable soil factor
defaulting to L=0.5), NDMI, NDWI (definition explicitly documented), EVI
(when blue/red/NIR exist), and MSI; and SHALL produce NaN — never fabricated
values — for invalid or missing inputs. Index computations SHALL be covered
by unit tests against known numerical examples.

#### Scenario: Known NDVI value

- **WHEN** NIR=0.5 and RED=0.1 (calibrated reflectance)
- **THEN** NDVI = 0.666667 (±1e-6)

#### Scenario: NaN propagation

- **WHEN** any required input band is NaN at a pixel
- **THEN** every index depending on that band is NaN at that pixel

#### Scenario: EVI skipped without blue

- **WHEN** a scene lacks the blue band
- **THEN** EVI is reported as unavailable for that scene instead of being
  computed from substituted values

### Requirement: Spatial grid integrity and affine-correct coordinates

The system SHALL validate CRS, affine transform, raster dimensions, and
NoData consistency across all bands of a scene before combining them, SHALL
refuse to process misaligned rasters, SHALL compute pixel coordinates with
the actual affine transform (never linear interpolation of bounding-box
coordinates), SHALL reproject field geometries to the scene CRS before
rasterization, SHALL keep field IDs stable independent of feature ordering,
and SHALL include accurate pixel coordinates, CRS, row, column, field ID,
and acquisition date in exported data.

#### Scenario: Click resolves the exact pixel

- **WHEN** a user clicks lon/lat on a map backed by a scene in a projected
  CRS
- **THEN** the returned row/col is the inverse-affine pixel containing that
  point, and re-projecting its center round-trips within one pixel size

#### Scenario: Misalignment refused

- **WHEN** two bands of a scene differ in transform or size
- **THEN** scene assembly fails with an alignment error listing the
  mismatching bands — no silent resampling or truncation

### Requirement: Pixel exports never manufacture labels

Pixel exports SHALL NOT contain percentile-derived or otherwise automatic
`healthy/stress` ground-truth labels; the label field SHALL be null unless
an expert annotation exists for that pixel/field and date scope, in which
case the export cites the annotation id, scope, and confidence. Exports SHALL
include raw/calibrated band values with explicit naming, derived indices,
QA flags, observation validity, anomaly scores with their detection method
(null when unavailable), SHALL use windowed/chunked processing, and SHALL
report truncation and the exact exported extent instead of silently omitting
pixels.

#### Scenario: Unannotated export

- **WHEN** pixels are exported for a date with no expert annotations
- **THEN** every label cell is null and the response reports
  `annotated_pixels = 0`

#### Scenario: Truncation reported

- **WHEN** `max_pixels` cuts the export short
- **THEN** the response sets `truncated=true` with the exact exported row
  range and pixel count
