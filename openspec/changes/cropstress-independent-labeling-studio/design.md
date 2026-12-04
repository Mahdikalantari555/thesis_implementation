# Design: CropStress Agent — Independent Labeling Studio Architecture

## 1. Component Architecture in `platform/`

```
platform/src/
├── views/
│   └── LabelingStudio.tsx             # Dedicated workspace root
├── components/labeling/
│   ├── LabelingMap.tsx                # Spatial field polygon + pixel/patch grid + layer renderer
│   ├── TemporalEvidenceInspector.tsx  # Multi-indicator time series + seasonal baseline + delta chart
│   ├── TaxonomyEvidenceForm.tsx       # 6-class taxonomy + evidence tags + two-axis interpretations
│   ├── CriteriaRuleConfig.tsx         # Configurable, versioned threshold presets & criteria snapshot
│   └── AnnotationReviewDrawer.tsx     # Annotation table, filter, batch actions, CSV/GeoJSON export & sync
└── utils/
    ├── labelingTypes.ts               # Taxonomy, criteria, evidence tags, schema types
    └── labelingStorage.ts             # Persistence, CSV/GeoJSON serialization, backend API bridge
```

## 2. Evidence Pipeline & Missing-Value Invariants

- **Spectral & Thermal Evidence Layers**:
  - `NDVI`: `(nir - red) / (nir + red)`
  - `SAVI`: `1.5 * (nir - red) / (nir + red + 0.5)`
  - `EVI`: `2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1)`
  - `NDMI`: `(nir - swir1) / (nir + swir1)`
  - `MSI`: `swir1 / max(1e-4, nir)`
  - `LST`: Kelvin / °C surface temperature
  - `TVDI`: Temperature-Vegetation Dryness Index (when available)
  - `ETa`, `ETrF`, `CWSI_ET`: Energy/water balance indicators (when available)
- **Honest Absence**:
  - If a band or indicator is not available for the date/sensor, `value = null`, rendered as `absent` or `—`.
  - The UI explicitly informs the evaluator: "Missing indicators are recorded as data gaps; they are never evidence of crop stress."

## 3. Two-Axis Taxonomy & Evidence Snapshot

- Primary Classes:
  - `normal`, `growth_anomaly`, `low_vegetation_activity`, `moisture_related_anomaly`, `uncertain`, `nodata`
- Supporting Evidence Tags:
  - `canopy_stunting`, `chlorosis_yellowing`, `moisture_deficit`, `thermal_elevation`, `delayed_canopy_closure`, `accelerated_senescence`, `sar_roughness_drop`, `isolated_patch_drop`, `uniform_field_drop`, `historical_baseline_drop`
- Criteria Snapshot Schema:
  ```ts
  interface AnnotationCriteriaSnapshot {
    rule_id: string; // e.g. "rule_v1.2_standard"
    rule_version: string; // e.g. "1.2.0"
    indicators_used: string[];
    values_at_inspection: Record<string, number | null>;
    baseline_median: Record<string, number | null>;
    temporal_deviations: Record<string, number | null>;
    reference_period: { cycle_id: string; date_start: string; date_end: string };
    phenological_stage: { dsh: number; tau: number; stage_name: string };
    thresholds_applied: Record<string, number>;
  }
  ```
