# Proposal

## Why

The CropStress Agent interactive map shows no crop data: on `/map` the browser raises
`Invalid LngLat latitude value: must be between -90 and 90` because
`sceneBounds` is passed in UTM metres (`EPSG:32639`, northing ≈ 3,428,850) where
MapLibre expects WGS84 longitude/latitude (observed on 2026-12-02 at
`http://127.0.0.1:8000/map`, real 5-scene archive). The same map is hardcoded to a
German centre (`[8.51, 50.98]`) and the whole UI has English-only literals and
`<html lang="en">`, so the owner's Persian-language workflow has no localised interface.
Both defects block the platform's role as an expert-review workspace.

## What Changes

- Expose WGS84 (`EPSG:4326`) scene bounds from the backend alongside the existing
  scene-CRS bounds; keep the original CRS and projected bounds for provenance.
- Make the map centre/zoom derive from the actual scene/field extent, pass WGS84
  bounds to the raster source and `fitBounds`, and verify that `/api/tiles/...`
  imagery, field polygons and anomaly polygons become visible with zero console errors.
- Add an English/Persian locale switcher covering all routes, navigation, labels,
  units, disclaimers, and validation/report summaries; set `lang` and `dir`
  (`rtl` for Persian, `ltr` for English) on the document root.
- Apply RTL-aware layout and Persian typography/numeral formatting without changing
  scientific semantics: `healthy`, `low_stress`, `high_stress`, `uncertain`, anomaly
  types and provenance chips retain their exact meanings in both languages.
- Add locale- and map-rendering regression tests plus browser verification evidence.

## Capabilities

### New Capabilities
- `cropstress-bilingual-interface`: Language selection, translation coverage, RTL
  layout, Persian orthography/numerals, and honest provenance labels in both locales.
- `cropstress-map-rendering`: Coordinate-system-correct map framing, basemap and
  data-layer rendering, and tile/overlay visibility on both locales.

### Modified Capabilities
- None. These are new capabilities for the CropStress Agent; the existing
  `platform-*` specs cover the separate research validation dashboard.

## Impact

- `cropstress_agent/backend/app/api/__init__.py` (scene metadata payload),
  `cropstress_agent/backend/tests/` (bounds/API tests).
- `cropstress_agent/frontend/src/` (MapView, map route, layout, app.html, app.css,
  new locale dictionaries and locale store), `frontend/package.json` (no new runtime
  dependency expected), frontend build.
- Docs: `cropstress_agent/docs/ARCHITECTURE.md`, `cropstress_agent/README.md`.
- No change to detection science, calibration, thresholds, or validation-ladder claims.
  Software map/localisation checks are not scientific validation of crop stress.
