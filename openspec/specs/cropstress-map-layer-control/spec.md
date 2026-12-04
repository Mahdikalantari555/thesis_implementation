# cropstress-map-layer-control Specification

## Purpose

Lets the operator show or hide field boundaries on the map without touching the anomaly, raster, or basemap layers.

## Requirements

### Requirement: Field-boundary visibility toggle
The map UI SHALL provide a localized button that toggles the `field-fill`/`field-line` layer visibility while leaving the raster overlay, anomaly layer, and basemap unchanged. The default state SHALL be visible (field boundaries shown). The toggle state SHALL persist across route changes within the same session.

#### Scenario: Toggle off
- **WHEN** the operator opens the field-boundary toggle and switches it off
- **THEN** field polygons and field outlines disappear from the map; NDVI overlay, anomaly polygons, and basemap remain; toggling back on restores them

#### Scenario: Default visible
- **WHEN** the map loads for the first time
- **THEN** field boundaries are drawn over the raster overlay

### Requirement: Toggle is localized
The toggle label and title SHALL be rendered from the i18n dictionaries in the active locale (English or Persian), with no hardcoded English prose in markup.

#### Scenario: Persian toggle
- **WHEN** the active locale is `fa`
- **THEN** the toggle label and title read as Persian, with right-aligned placement consistent with the RTL layout
