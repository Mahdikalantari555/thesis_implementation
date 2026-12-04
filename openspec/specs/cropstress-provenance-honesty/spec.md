# cropstress-provenance-honesty Specification

## Purpose

Keeps every user-visible statement in CropStress Agent tied to the real provider,
the real export contract, and the computation actually performed, so no claim
overstates synthetic data, labels, evidence, or detector behaviour.

## Requirements

### Requirement: Provider-driven dataset wording
All UI copy that calls the dataset synthetic, demo, simulated, or real SHALL be
derived from the actual provider state reported by `/api/health`. When the provider
is `geodataengine`, no view SHALL claim that numbers, imagery, or regions come from
synthetic demo data. When the provider state is unavailable, the UI SHALL say the
provenance is unknown rather than choosing a default.

#### Scenario: Real archive open
- **WHEN** `/api/health` reports `synthetic: false` for the GeoDataEngine archive
- **THEN** Overview and Workspace describe the displayed regions as real observations with statistical anomaly scores, and contain no "demo provider" or "synthetic data" wording

#### Scenario: Synthetic demo open
- **WHEN** the mock provider is active and reports `synthetic: true`
- **THEN** Overview and Workspace label the data as seeded synthetic demonstration data, not real crop stress observations

#### Scenario: Provider state missing
- **WHEN** health has not loaded or has no `synthetic` field
- **THEN** the UI shows an explicit unknown-provenance state and makes no synthetic or real claim

### Requirement: Export-label contract is truthful
Documentation and UI text SHALL describe the actual pixel-export schema: `x`, `y`,
`lon`, `lat`, `crs`, `label_source`, and an empty `label` unless an expert annotation
exists. No document SHALL present heuristic percentile-derived `healthy`,
`low_stress`, `high_stress`, or `uncertain` classes as produced by the API.

#### Scenario: README check
- **WHEN** a reader follows the pixel-export section of `README.md`
- **THEN** the documented columns match the API header and the text states that labels are null unless expert-annotated

#### Scenario: Unannotated export
- **WHEN** a client exports pixels for a date with no expert annotations
- **THEN** every `label` value is empty and `label_source` is empty, with no percentile-derived class present

### Requirement: Evidence verdict does not overstate corroboration
The agent SHALL NOT describe tool-call coverage as `sufficient_evidence`. Coverage
SHALL be reported as trace completeness. A verdict of sufficient or corroborated
evidence SHALL require at least one independent evidence input that is not re-read
from the same detection output; otherwise the verdict SHALL be `partial_evidence`
with the independence gap named.

#### Scenario: Complete trace, no independent evidence
- **WHEN** all required tools call successfully but every evidence tool re-reads the same anomaly engine output
- **THEN** the report names trace completeness, gives a partial-evidence verdict, and does not label the investigation L4-validated

#### Scenario: Independent annotation supplied
- **WHEN** an expert annotation or independent agronomic observation is included as a separate evidence source
- **THEN** the report may describe the evidence as corroborated and must name that source explicitly

### Requirement: Detector fallback provenance
When a detector cannot be fitted and a zero-score or alternative-estimator fallback
is used, the export provenance SHALL record the affected method and fallback reason.
Provenance SHALL NOT list a method as nominal when its scores came from a fallback.

#### Scenario: LOF failure
- **WHEN** `score_samples` raises and the method returns all-zero scores
- **THEN** provenance records `method: lof, fallback: zero_scores` and the score field is not described as a fitted LOF score

#### Scenario: Covariance fallback
- **WHEN** Minimum Covariance Determinant fails and EmpiricalCovariance is used
- **THEN** provenance records the covariance estimator actually used, or marks the result absent if that also fails
