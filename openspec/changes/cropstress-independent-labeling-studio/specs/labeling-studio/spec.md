# labeling-studio Specification

## Requirements

### Requirement: Dedicated Independent Labeling Workspace
`platform/src/views/LabelingStudio.tsx` SHALL provide a dedicated labeling workspace separate from `AnomalyDesk` and `ModelComparison`, accessible from top-level navigation, with pixel-level and patch-level selection, field-level context, acquisition date selection, growth cycle coordinates, and coordinate-based positioning.

### Requirement: Blind Labeling by Default
The labeling interface SHALL hide model anomaly scores, predictions, and detector rankings by default to eliminate confirmation bias. An unblinded view SHALL be explicitly marked as unblinded context (`blind_review: false`), while default annotations are recorded as `blind_review: true`.

### Requirement: Evidence Layers & Non-Causal Taxonomy
The interface SHALL provide configurable evidence layers grouped into:
1. Vegetation: NDVI, SAVI, EVI
2. Moisture & Surface: NDMI, MSI, LST, TVDI (when available)
3. Energy & Water-Balance: ETa, ETrF, CWSI_ET (when available)
4. Temporal & Phenological Context: Cycle boundaries, DSH/DAP, phenological stage $\tau$, historical seasonal baseline, and temporal deviations $\Delta$.

Missing indicators SHALL be explicitly rendered as `absent` and SHALL NEVER be silently replaced or treated as evidence of stress.

The taxonomy SHALL support:
- Primary classes: `normal`, `growth_anomaly`, `low_vegetation_activity`, `moisture_related_anomaly`, `uncertain`, `nodata`.
- Multiple evidence tags alongside one primary label.
- Descriptions that characterize observable evidence without asserting unverified causal diagnoses.

### Requirement: Version-Controlled Annotation Criteria & Batch Export
Each annotation SHALL record:
- Selected primary label and evidence tags.
- Consulted indicators and raw indicator value snapshot at time of inspection.
- Baseline median and temporal deviation statistics.
- Growth stage ($\tau$, DSH) and reference period.
- Versioned labeling criteria rule ID and decision thresholds.

The workspace SHALL support batch annotation for pixel clusters/patches, review and filtering of existing annotations, CSV and GeoJSON export, and live synchronization with `cropstress_agent` backend endpoints (`/api/annotations`, `/api/annotations/batch`) with offline `localStorage` fallback.
