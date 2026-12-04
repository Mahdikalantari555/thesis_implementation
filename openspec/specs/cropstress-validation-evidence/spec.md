# cropstress-validation-evidence Specification

## Purpose

Makes CropStress Agent's software validation reproducible, non-vacuous, and backed
by committed evidence, so passing checks cannot be mistaken for scientific
validation of crop stress results.

## Requirements

### Requirement: Non-vacuous index range checks
Index range validation SHALL evaluate unclipped computed values against the
per-definition `valid_range` recorded in the versioned index registry. A generic
unit-level range SHALL NOT be applied after clipping, and a clipped gross scaling
error SHALL fail or warn rather than silently pass.

#### Scenario: Gross scaling error
- **WHEN** a wrong scale factor produces an NDVI value far outside the NDVI definition's range and `compute_index` clips it
- **THEN** validation reports the pre-clipping violation and does not report a clean pass

#### Scenario: Valid clipped value
- **WHEN** a value is clipped only at the definition's own boundary
- **THEN** validation reports the clip and does not fabricate a range violation

### Requirement: Reproducible validation report
Every validation report SHALL include the RNG seed, the exact command or argv, the
git SHA, dataset root, product, dates checked, n, and wall time. Missing values SHALL
be `null` with a reason; they SHALL NOT be invented or left out.

#### Scenario: Report inspection
- **WHEN** a validation run writes `validation_report.json`
- **THEN** a reader can reconstruct the exact run from seed, argv, git SHA, root, product, dates and n without consulting the console

#### Scenario: No git metadata
- **WHEN** git is unavailable while validation runs
- **THEN** `git_sha` is `null` with an explicit reason, not an empty string or a fabricated hash

### Requirement: Committed acceptance evidence
Acceptance claims in OpenSpec tasks SHALL be backed by artifacts committed under
`reports/`. Task counts SHALL match the current test collection, and cited numbers
SHALL be re-derivable from those artifacts.

#### Scenario: Validation evidence check
- **WHEN** a task cites a validation result such as a check count or peak RAM
- **THEN** the corresponding report exists under `reports/` and its values match the cited numbers

#### Scenario: Test count check
- **WHEN** a task states a test count for the backend suite or a named test file
- **THEN** `pytest --collect-only` yields the same count at the stated commit

### Requirement: No placeholder numbers in validation artifacts
Values that cannot be measured SHALL be serialized as `null` with a reason and the
number of contributing observations. NaN, zero-width confidence intervals presented
as estimates, and invented defaults are defects.

#### Scenario: Unmeasurable statistic
- **WHEN** a delay or confidence interval has too few detections to estimate
- **THEN** the JSON field is `null`, `n_detected` is reported, and a reason string explains the absence

#### Scenario: Software-check disclaimer
- **WHEN** a validation summary is read by a reviewer
- **THEN** it states that these are software checks only and are not scientific validation of crop stress results
