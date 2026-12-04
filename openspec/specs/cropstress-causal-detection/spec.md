# cropstress-causal-detection Specification

## Purpose

Makes temporal anomaly detection honest about the information available at each
date and ensures that anomaly type names describe the statistic actually computed,
not a phenological diagnosis the system cannot support.

## Requirements

### Requirement: Causal temporal normalization
For a detection at date D, the baseline used for normalization SHALL use only
observations from dates at or before D and SHALL exclude the value being scored from
its own baseline. Statistics computed over the full archive SHALL NOT be used to
score an earlier date in any early-warning or causal claim.

#### Scenario: Three-date archive
- **WHEN** an anomaly score is computed for the middle date of a three-date archive
- **THEN** its baseline uses only the first date (or earlier dates), not the third date, and its own NDVI value is excluded from that baseline

#### Scenario: Retrospective re-score
- **WHEN** the same date is re-scored after later scenes are added
- **THEN** its causal score is unchanged because later observations cannot enter its baseline

### Requirement: Invalid acquisitions fail explicitly
The detection engine SHALL NOT convert "no valid dates" into "all dates valid". When
no acquisition passes validity checks, temporal detection SHALL report
`absent` with a reason and SHALL NOT emit a temporal anomaly score.

#### Scenario: All scenes invalid
- **WHEN** every scene fails the validity check despite a quality flag being present
- **THEN** the temporal method reports absence with the reason and produces no temporal anomaly score

#### Scenario: Missing quality information
- **WHEN** a scene has no quality flag or cloud fraction
- **THEN** neither `missing` nor `clear` is assumed; validity is recorded as unknown and the scene is excluded from causal temporal scoring

### Requirement: Cloud fraction from quality data
For real Landsat archives, cloud fraction used by detection SHALL be derived from the
decoded QA band for that scene. A manifest-only default of zero SHALL NOT be treated
as an observation of a clear sky.

#### Scenario: Real archive with cloud flag
- **WHEN** a scene's QA pixel data indicate cloud while the manifest has no cloud fraction
- **THEN** detection uses the QA-derived cloud fraction and records its source as `qa_pixel`, not `manifest_default`

#### Scenario: QA band absent
- **WHEN** no QA band is readable for a scene
- **THEN** cloud fraction is recorded as unknown and the scene is not counted as confidently clear

### Requirement: Anomaly type names match the statistic
A magnitude or trend deviation SHALL NOT be named as a phenology-phase anomaly. The
`temporal_growth_anomaly` type, or its replacement, SHALL be documented as a
magnitude/trend rule and SHALL NOT imply a phase-aware or stress diagnosis. Slope
selection SHALL NOT be fitted exclusively on already-flagged regions without
disclosing that selection.

#### Scenario: Trend-only region
- **WHEN** a region is labelled with the temporal growth type because of a negative NDVI slope
- **THEN** the report describes it as a trend deviation and states that it is not a verified phenological phase or stress diagnosis

#### Scenario: Slope provenance
- **WHEN** a slope is computed only on regions previously flagged by another method
- **THEN** the report records that selection step so the slope is not presented as independent evidence
