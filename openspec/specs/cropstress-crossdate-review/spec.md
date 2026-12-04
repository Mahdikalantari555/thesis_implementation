# cropstress-crossdate-review Specification

## Purpose

Makes Expert Inspection and Anomaly Detection useful on first load by showing a
cross-date summary derived from real API data, without presenting statistical
scores as diagnoses.

## Requirements

### Requirement: Expert cross-date overview
On first load, before any pixel or field is selected, Expert Inspection SHALL
display a cross-date table with one row per acquired date containing the scene's
QA/cloud state and the number of flagged anomaly regions for that date. Every
value SHALL come from `/api/scenes`, `/api/overview`, or `/api/anomalies`; a
missing or unmeasurable value SHALL be shown as an explicit gap, never inferred
or filled with zero. The instruction to click for full evidence SHALL remain.

#### Scenario: First load on the real archive
- **WHEN** Expert Inspection opens with the GeoDataEngine archive
- **THEN** a table with one row per acquired date is visible, including the fully clouded date marked as flagged rather than silently omitted, and the click-to-inspect guidance remains

#### Scenario: Provider unavailable
- **WHEN** the API responses needed for the overview fail
- **THEN** the panel says the data are unavailable and makes no claim about dates or counts

### Requirement: Anomaly cross-date overview
Anomaly Detection SHALL display all anomaly regions grouped by acquisition date
on first load, in addition to the single-date map view. Selecting a date SHALL
filter the map to that date while the cross-date list stays visible. Counts and
IDs SHALL come from the anomalies API only.

#### Scenario: First load on the real archive
- **WHEN** Anomaly Detection opens on a date with zero flagged regions
- **THEN** the cross-date list still shows the dates that do have flagged regions, and the map honestly states that the selected date has none

#### Scenario: No anomalies at all
- **WHEN** the anomalies API returns an empty collection
- **THEN** the panel says no regions were found, with no placeholder rows

### Requirement: Cross-date claims stay statistical
Cross-date summaries SHALL describe anomaly regions as unsupervised statistical
findings. No overview SHALL call them stress, verified, or causal, and reanalysis
weather SHALL remain labelled as reanalysis.

#### Scenario: Reviewer reads the overview
- **WHEN** a reviewer opens either cross-date panel in either locale
- **THEN** the disclaimer distinguishing anomaly scores from verified stress labels is present in that locale
