# Proposal

## Why

Owner-reported defects on 2026-12-02 against the real archive:

- At zoom levels above the initial view the NDVI overlay breaks into isolated
  squares with transparent gaps while field polygons stay continuous. Root cause
  is in `backend/app/api/__init__.py:2085-2105`: crop coordinates are converted
  into *image* pixels with `sx = img.width / canvas_w`, then the crop is pasted
  into the 256×256 *tile* canvas without being scaled back. At higher zoom
  `sx < 1`, so a 256-pixel tile receives only ~137 pixels of content.
- Expert Inspection opens with only an instruction panel, and Anomaly Detection
  opens on the latest date, which has zero flagged regions. Both look empty to
  the owner. Owner chose **cross-date overview** as the desired first-load state.
- There is no control to show/hide field boundaries on the map.

## What Changes

- Scale the raster crop to tile-pixel dimensions before pasting, with a
  regression test asserting near-full alpha coverage for interior tiles at
  higher zoom (transparent only outside the scene extent).
- Add a localized MapLibre control that toggles the `field-fill`/`field-line`
  layer visibility; default visible, no geometry or data changes.
- Add a cross-date overview panel to Expert Inspection and to Anomaly Detection
  built from existing real API responses (scene/QA summaries and anomaly
  records). No invented values; unmeasurable cells remain explicit gaps.
- Add EN/FA keys, tests, and browser evidence for all three changes.

**BREAKING:** none. `/api/tiles` still returns 256×256 PNGs; only the placement
of raster content inside the tile changes. No scientific claim or ladder rung
changes.

## Capabilities

### New Capabilities
- `cropstress-tile-geometry`: raster tiles cover their full 256×256 canvas
  inside the scene extent at every supported zoom, aligned with vector layers.
- `cropstress-crossdate-review`: Expert and Anomaly Detection present a
  cross-date summary on first load, sourced from real API data.
- `cropstress-map-layer-control`: the operator can toggle field boundaries
  without changing anomaly, raster, or basemap layers.

### Modified Capabilities
- None.

## Impact

- `cropstress_agent/backend/app/api/__init__.py` (`_render_tile`) and
  `backend/tests/` (tile alpha regression).
- `cropstress_agent/frontend/src/lib/components/MapView.svelte`,
  `frontend/src/lib/i18n/{en,fa}.ts`,
  `frontend/src/routes/{expert,workspace}/+page.svelte`.
- `reports/cropstress-agent/map-crossdate/` browser evidence; existing
  validation gates unchanged.
