# anomaly-desk-maps-timelines Specification

## Requirements

### Requirement: AnomalyDesk provides multi-layer maps and synchronized multi-timelines
`platform/src/views/AnomalyDesk.tsx` SHALL pair a multi-layer interactive field/pixel map (`NDVI`, `NDMI`, `NDRE`, `TOA BT`, `SAR VH/VV`, `Pixel Anomaly M1..M4`, `Persistent Hotspot`, `QA`) with three synchronized timelines: (1) Multi-Sensor Phenology & Cycle Curves, (2) Multi-Method Anomaly & Persistent Hazard, and (3) Environmental Weather & QA Provenance.

### Requirement: Live CropStress Agent bridge with honest absent degradation
When a `cropstress_agent` backend URL is reachable, `AnomalyDesk` and `ModelComparison` SHALL display live persistent farm rankings, pixel annotations, and 4-method benchmark calibration/evaluation summaries; when unreachable or unconfigured, every missing metric or raster SHALL render explicitly as `absent` without synthesized numbers.

### Requirement: Platform-wide flexible field scope and M1–M5 model alignment
All 9 `platform/` views SHALL consume a reactive dataset registry supporting bundled fallback polygons, arbitrary uploaded GeoJSON subsets (e.g., 32 fields from `Farms_subset.geojson`), or live `cropstress_agent` synchronization without fixed 490-field assumptions, and SHALL expose the active `M1–M5` benchmark roster (`phenology_robust_z`, `isolation_forest`, `ssl_temporal_ae`, `olmoearth_phase_if`, `hitl_calibrated_meta`) with explicit `—` / `absent` rendering whenever time series or model outputs are missing.
