# cropstress-tile-geometry Specification

## Purpose

Keeps the raster overlay aligned with basemap and field/anomaly vectors at every
supported zoom level.

## Requirements

### Requirement: Full-canvas raster tiles
For every tile whose Web Mercator footprint lies inside the scene's WGS84
extent, the rendered PNG SHALL place raster content at tile-pixel scale so the
256×256 canvas is covered, apart from sub-pixel rounding at the scene edge.
Converting a crop to image pixels SHALL be reversed by scaling the crop back to
tile pixels before it is pasted.

#### Scenario: Interior tile at higher zoom
- **WHEN** an interior tile is requested at zoom 13 for a scene whose initial view is zoom 10.6
- **THEN** the PNG alpha bounding box spans at least 250 px in both axes and contains no transparent grid inside the scene, and the overlay aligns with field polygon lines

#### Scenario: Edge tile
- **WHEN** a tile intersects only part of the scene extent
- **THEN** raster content covers exactly that intersecting fraction and the remainder stays transparent, with no opaque frame hiding the basemap

#### Scenario: Outside tile
- **WHEN** a tile lies entirely outside the scene extent
- **THEN** a fully transparent PNG is returned, unchanged from current behaviour

### Requirement: Tile alignment regression test
The backend test suite SHALL include a test that reads real tile PNGs at two
different zoom levels and asserts interior coverage and edge transparency, so a
future change cannot silently reintroduce shrunken blocks.

#### Scenario: Regression guard
- **WHEN** the tile placement code is changed to paste an unscaled crop again
- **THEN** the test fails with the measured alpha bounding box
