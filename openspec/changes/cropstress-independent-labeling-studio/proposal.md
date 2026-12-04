# Proposal: CropStress Agent — Independent Labeling Studio & Evidence-Based Workflow

## Why
Model anomaly scores must not be used to generate or guide ground-truth labels for sugarcane crop stress. When human evaluators or automated pipelines inspect anomaly model outputs before labeling, confirmation bias inflates apparent performance and circularity invalidates committee defense (`AGENTS.md` §1–§3, §7).

To enable rigorous, reproducible scientific validation of unsupervised (M1 `phenology_robust_z`, M2 `isolation_forest`), self-supervised (M3 `ssl_temporal_ae`), and foundation (M4 `olmoearth_phase_if`) anomaly detectors on the 2020–2025 multi-sensor archive (`HLS L30/S30 + S1`), the platform requires an **independent, reproducible, and evidence-based labeling workflow**.

## What is Being Added

1. **Dedicated Workspace: Labeling Studio (`LabelingStudio.tsx`)**
   - Independent workspace in `platform/` separate from `AnomalyDesk` and `ModelComparison`.
   - Supports pixel-level and patch-level (3×3, 5×5, custom bounding box) annotations.
   - Spatial navigation across fields (e.g. 32-field subset), acquisition dates, growth cycles, and geographic coordinates (lon/lat, pixel row/col).
   - **Blind Review Active by Default**: Anomaly model scores, detector predictions, and model rankings are strictly hidden during annotation to eliminate confirmation bias.

2. **Multi-Category Evidence Layers (Vegetation, Moisture, Energy/ET, Phenology)**
   - **Vegetation indicators**: NDVI, SAVI, EVI
   - **Moisture & surface indicators**: NDMI, MSI, LST, TVDI (when available)
   - **Energy & water-balance indicators**: ETa, ETrF, CWSI_ET (when available)
   - **Temporal & phenological context**: Growth-cycle boundaries, Days after planting/regrowth (DAP/DSH), Phenological stage ($\tau \in [0, 1]$), Historical seasonal baseline, and Temporal deviations ($\Delta$).
   - Explicit identification of missing indicators (`absent`); missing observations or cloud gaps are never treated as evidence of stress.

3. **Observable Evidence Taxonomy & Uncertainty Preservation**
   - Configurable 6-class primary taxonomy:
     - `normal`: Normal — No meaningful growth anomaly detected
     - `growth_anomaly`: Growth Anomaly — Unusual vegetation or growth trajectory
     - `low_vegetation_activity`: Low Vegetation Activity — Abnormally low vegetation activity
     - `moisture_related_anomaly`: Moisture-related Anomaly — Evidence consistent with moisture-related abnormality
     - `uncertain`: Uncertain — Available evidence is insufficient
     - `nodata`: NoData — Insufficient valid observations for assessment
   - Multiple evidence tags alongside primary label (e.g. `canopy_stunting`, `chlorosis_yellowing`, `moisture_deficit`, `thermal_elevation`, `delayed_canopy_closure`, `sar_roughness_drop`, `isolated_patch_drop`, `historical_baseline_drop`).
   - Non-causal observable evidence principle: labels describe observable remote-sensing evidence, not speculative causal diagnoses (salinity or disease require independent ground-truth).

4. **Configurable & Version-Controlled Annotation Criteria**
   - Pre-registered labeling rule presets (e.g., `Rule v1.2 Standard`, `Strict Moisture-Thermal`, `Custom Thresholds`).
   - Every annotation records: selected label, evidence tags, consulted indicators, snapshot of indicator values and temporal statistics, reference period/phenological stage, and applied decision thresholds.
   - Batch annotation tool, review drawer/table, CSV + GeoJSON export, and live sync with `cropstress_agent` backend (`/api/annotations/batch`) + offline `localStorage` persistence.
   - Complete bilingual (English + Persian / فارسی) support with key parity across `en.ts` and `fa.ts`.
