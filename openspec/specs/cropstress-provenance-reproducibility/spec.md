# cropstress-provenance-reproducibility Specification

## Purpose

TBD - created by archiving change scientific-validation-expert-review. Update Purpose after archive.

## Requirements

### Requirement: Traceable analytical outputs

Every analytical output (export, inspection response, detection result
surface) SHALL carry or reference a provenance record covering: input
dataset and source imagery, acquisition date, sensor, input bands,
processing and calibration parameters, QA configuration, index definition
versions, detection algorithm and version with thresholds (or null when no
detection ran), weather source and retrieval metadata when used, and the
execution timestamp. The system SHALL distinguish raw data, calibrated data,
derived features, detection outputs, and expert annotations, and SHALL never
overwrite raw imagery or source observations.

#### Scenario: Export sidecar

- **WHEN** a pixel export completes
- **THEN** a provenance sidecar (JSON) records dataset, calibration, QA
  convention + mask config, index versions, detection method/version,
  annotation store state, and timestamp, and the API response references it

### Requirement: Honest real-vs-synthetic investigation records

An investigation's synthetic flag SHALL reflect the actual data provider at
run time; real-data investigations SHALL be recorded as real, synthetic
experiments SHALL remain explicitly identified, and reports SHALL store
dataset provenance (provider, dataset id, root, scene count) sufficient for
an investigator to reconstruct the evidence available when a decision or
annotation was made.

#### Scenario: Real provider recorded as real

- **WHEN** an investigation runs against a non-synthetic provider
- **THEN** the persisted investigation has `synthetic = false` and its
  report/dataset block does not claim synthetic demo data

#### Scenario: Synthetic provider still labeled

- **WHEN** an investigation runs against the synthetic demo provider
- **THEN** `synthetic = true` persists and the report keeps the synthetic
  disclaimer

### Requirement: Reproducible configurations and validation reporting

Processing/QA/index/detection/weather configurations SHALL be versioned and
recorded per run so experiments are reproducible; a real-dataset validation
workflow SHALL exercise scene discovery, calibration, alignment, QA masking,
field aggregation, pixel selection, export correctness, and runtime/RAM on a
representative subset (~20–30 acquisition dates across seasons and quality
conditions) and SHALL emit a machine-readable report plus a human-readable
summary. Software tests passing SHALL NOT be reported as scientific
validation, and synthetic fixtures SHALL NOT substitute for real-data
validation.

#### Scenario: Validation report distinguishes dataset kind

- **WHEN** the validation workflow runs against the synthetic demo tree in
  CI/sandbox
- **THEN** the report is stamped `dataset_kind: synthetic` and its summary
  states that real-archive validation remains outstanding
