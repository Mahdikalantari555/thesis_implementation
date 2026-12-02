# Spec Delta

## Purpose

Keeps the CropStress Agent map usable for real and synthetic archives by framing
scenes in the coordinate reference system MapLibre expects, and by rendering
basemap, raster overlays, field boundaries, and anomaly evidence in both locales.

## ADDED Requirements

### Requirement: WGS84 scene bounds in scene metadata
The scene metadata returned to the frontend SHALL include the scene extent as
WGS84 longitude/latitude bounds in addition to the original projected bounds and
CRS. Both representations SHALL describe the same raster extent and SHALL be marked
with their coordinate system.

#### Scenario: Real UTM archive
- **WHEN** a client requests `/api/scenes` for an `EPSG:32639` archive
- **THEN** each scene exposes projected bounds in metres and WGS84 bounds with longitude in [-180, 180] and latitude in [-90, 90]

#### Scenario: Already-geographic archive
- **WHEN** a scene's CRS is already `EPSG:4326`
- **THEN** the WGS84 bounds equal the source bounds and the CRS label remains explicit

### Requirement: Map framing uses geographic bounds
The map SHALL initialise and fit to the actual scene or field extent using WGS84
bounds. It SHALL NOT pass projected coordinates to MapLibre's camera or raster
source bounds, and SHALL NOT use a fixed default centre unrelated to the dataset.

#### Scenario: Map load on the real archive
- **WHEN** `/map` loads with the five-scene Khuzestan archive
- **THEN** the camera fits the scene extent in Iran, no `Invalid LngLat latitude` console error occurs, and the raster overlay is visible

#### Scenario: Missing or unreadable raster grid
- **WHEN** no scene has readable bounds
- **THEN** the map falls back to field-geometry extent if available, or to a neutral world view, and states that scene bounds are absent instead of inventing coordinates

### Requirement: Data layers render together
At a zoom covering the scene, the basemap, date/layer raster overlay, field polygons,
and anomaly polygons SHALL all request and render their respective sources. A tile
that does not intersect the scene extent SHALL be served as a valid transparent PNG.

#### Scenario: Overlay tile request
- **WHEN** the map requests `/api/tiles/ndvi/<date>/<z>/<x>/<y>.png` for a tile intersecting a scene
- **THEN** the API returns HTTP 200 with `image/png` and the tile renders over the basemap

#### Scenario: Outside-scene tile request
- **WHEN** a requested tile lies outside the scene extent
- **THEN** the API returns HTTP 200 with a transparent PNG and no error is logged

### Requirement: Map works identically in both locales
Map initialisation, tile loading, and layer switching SHALL behave the same in
English and Persian; only labels and text direction may differ.

#### Scenario: Map in Persian
- **WHEN** the map is opened or re-rendered while `dir="rtl"`
- **THEN** the same scenes, tiles, fields, and anomalies are visible as in English, with zero console errors

#### Scenario: Layer switch in either locale
- **WHEN** the owner changes layer or date in either locale
- **THEN** the overlay source refreshes and the selected layer is rendered without recreating the map

### Requirement: Browser verification evidence
The fix SHALL be verified with a recorded browser run in both locales, including
console output, and the evidence SHALL be committed under `reports/`.

#### Scenario: Verification artifact
- **WHEN** the map verification run completes
- **THEN** `reports/` contains a screenshot and a machine-readable record for `en` and `fa` showing zero page errors and zero console errors
