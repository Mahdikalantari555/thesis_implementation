# Specification: HLS (`L30`/`S30`) + Sentinel-1 (`S1`) Provider

## Requirements

### REQ-HLS-01: MPC Archive Discovery & Coincident-Date Preservation
The `GeoDataEngineProvider` SHALL discover multi-sensor archives structured with `manifest.csv` and sensor directories (`L30/`, `S30/`, `S1/`) alongside legacy `scenes/` layouts. Coincident-date acquisitions from distinct sensors SHALL remain distinct entries keyed by `YYYY-MM-DD__<SENSOR>` (`L30`, `S30`, `S1`), while legacy single-sensor `scenes/` folders retain `YYYY-MM-DD` compatibility.

### REQ-HLS-02: Per-Scene Calibration Priority & Red-Edge / SAR Support
Calibration SHALL resolve per-scene `product` metadata ahead of global `DATA_PRODUCT` fallback. S30 bands `rededge05`/`06`/`07` and `nir08a` SHALL normalize cleanly and derive `ndre`. S1 bands `vv`, `vh`, and `vh_vv` SHALL carry `unit="db"` and NEVER drop `0.0` via implicit zero-is-nodata.

### REQ-HLS-03: Honest Unconfigured Startup & Explicit GeoJSON Configuration
When `DATA_PROVIDER` defaults to `"geodataengine"` and `GEO_DATA_ENGINE_ROOT` is unset/empty, the application SHALL boot into an explicit unconfigured state (`configured: false`) without falling back to synthetic/mock imagery. `FIELDS_GEOJSON` SHALL be configurable independently of the scene archive root.
