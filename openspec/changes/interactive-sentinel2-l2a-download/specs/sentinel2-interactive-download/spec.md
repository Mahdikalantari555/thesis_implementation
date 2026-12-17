# Sentinel-2 Interactive Download Specification

## Requirements

### Requirement: Pixel-level pre-download screening

The downloader SHALL use GeoDataEngine to search the Microsoft Planetary Computer Sentinel-2 L2A collection and SHALL screen each candidate using the SCL raster before downloading reflectance bands.

#### Scenario: Full ROI coverage

- GIVEN a candidate Sentinel-2 L2A item
- WHEN its footprint does not cover the complete ROI geometry
- THEN the item is excluded before SCL screening and download.

#### Scenario: SCL quality assessment

- GIVEN a scene whose footprint covers the complete ROI
- WHEN the SCL COG is read
- THEN cloud/shadow/cirrus/snow fraction SHALL be calculated from SCL classes 3, 8, 9, 10, and 11 over ROI pixel centres only
- AND the scene SHALL qualify only when that fraction is at or below the configured limit
- AND SCL class 0 and class 1 fractions SHALL both be zero.

### Requirement: Explicit interactive selection

The downloader SHALL display qualifying acquisition dates and scene identifiers in a terminal shortlist and SHALL NOT download any scene until the user selects one or more entries and confirms the action.

#### Scenario: User selects dates

- GIVEN multiple qualifying scenes
- WHEN the user enters row numbers, ranges, or ISO dates
- THEN all matching selected scenes SHALL be queued for download.

#### Scenario: User cancels

- GIVEN a displayed shortlist
- WHEN the user enters quit or declines confirmation
- THEN no reflectance bands SHALL be downloaded.

### Requirement: Auditable download provenance

The downloader SHALL record screening metrics for all fully covering candidates and final outcomes for every selected scene in machine-readable manifests.
