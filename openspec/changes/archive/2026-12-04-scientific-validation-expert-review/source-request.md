OpenSpec Change: Scientific Validation & Expert-in-the-Loop Crop Monitoring

Change ID

"scientific-validation-expert-review"

1. Objective

Transform CropStress Agent into a scientifically reliable, reproducible, and expert-supervised agricultural remote sensing research platform.

The system must support:

- Scientifically correct processing of real Landsat imagery.
- Reliable spectral, vegetation, thermal, and meteorological feature extraction.
- Unsupervised anomaly detection without clustering-based classification.
- Interactive expert inspection of individual fields and pixels using complete temporal evidence.
- Manual expert annotation at both pixel and field levels.
- Historical weather acquisition directly from Open-Meteo.
- Complete data provenance, annotation history, reproducibility, and validation.

The platform must distinguish between:

1. Raw observations.
2. Derived scientific features.
3. Algorithmic anomaly scores.
4. Expert-provided interpretations and labels.

An anomaly score must never be presented as a verified crop stress label.

---

2. Scope

2.1 Scientific Data Integrity

Landsat QA_PIXEL interpretation

Replace all assumptions that treat Landsat QA_PIXEL as a categorical value.

Implement a dedicated Landsat Collection 2 QA_PIXEL decoder.

At minimum, support:

- Fill
- Dilated cloud
- Cirrus
- Cloud
- Cloud shadow
- Snow
- Clear
- Water
- Cloud confidence
- Cloud shadow confidence
- Snow confidence
- Cirrus confidence

Implement configurable bitwise masking.

Invalid observations must be excluded from statistical analysis and anomaly detection.

QA interpretation must be sensor-aware and must not apply Landsat-specific rules to unrelated quality bands such as Sentinel-2 SCL.

Store QA decoding metadata and masking decisions.

Reflectance and Thermal Calibration

Implement explicit scale and offset handling based on source metadata and sensor product specifications.

For Landsat Collection 2 Level-2:

- Surface reflectance: scale = 0.0000275, offset = -0.2.
- Surface temperature: scale = 0.00341802, offset = 149.0 Kelvin.

These transformations must only be applied when input values are stored as unscaled Collection 2 digital numbers.

Never apply scaling twice.

Support unit-aware band metadata.

Validate:

- Physical value ranges.
- NoData handling.
- Scale and offset metadata.
- Thermal units.
- Missing bands.
- Invalid reflectance values.

Do not silently substitute missing scientific observations with zero.

Spectral Index Validation

Centralize all spectral index calculations.

Support at least:

- NDVI
- SAVI
- NDMI
- NDWI (explicitly document the selected definition)
- EVI, when required source bands exist
- MSI
- Additional indices only when their input bands are available.

Each index must have:

- Formula.
- Required input bands.
- Physical assumptions.
- Validity conditions.
- Missing-data behavior.
- Version identifier.

SAVI must use calibrated reflectance and a configurable soil adjustment factor, defaulting to L = 0.5.

Use NaN for invalid observations rather than fabricated values.

Create unit tests against known numerical examples.

---

3. Spatial Integrity

The system must guarantee that all bands, derived indices, masks, and exported coordinates refer to the same spatial grid.

Validate:

- CRS.
- Affine transform.
- Raster dimensions.
- Pixel alignment.
- Resolution.
- NoData consistency.

Do not silently process misaligned rasters.

Pixel coordinates must be calculated using the actual affine transform, not linear interpolation of raster bounding-box coordinates.

Field geometries must be reprojected correctly before rasterization.

Field IDs must remain stable and must not depend on feature ordering.

Field-level and pixel-level queries must use the exact corresponding field mask.

Exported data must contain accurate pixel coordinates, CRS, row, column, field ID, and acquisition date.

---

4. Anomaly Detection Without Clustering

4.1 Architectural Rule

Clustering must not be used anywhere in the scientific detection or labeling pipeline.

Explicitly prohibit:

- K-Means.
- DBSCAN.
- Hierarchical clustering.
- Gaussian Mixture clustering.
- Automatic cluster-to-stress-class mapping.
- Cluster-derived Healthy/Stress labels.

The system may use unsupervised anomaly detection methods, statistical reference models, and temporal deviation analysis.

4.2 Detection and Interpretation Separation

The detection engine must produce continuous anomaly scores and supporting evidence.

It must not assign scientifically asserted labels such as:

- Healthy.
- Water stress.
- Salinity stress.
- Nutrient deficiency.

Those labels require expert evidence and must be explicitly assigned by authorized users.

Permitted outputs include:

- Anomaly score.
- Relative anomaly percentile.
- Temporal deviation.
- Spectral deviation.
- Spatial deviation.
- Persistence.
- Observation confidence.
- Data quality status.

Anomaly detection and expert interpretation must remain independent modules.

4.3 Detection Methods

Maintain a modular interface for CPU-friendly methods, including:

- Robust Z-Score.
- Robust Mahalanobis Distance.
- Isolation Forest.
- Local Outlier Factor.
- Temporal deviation detection.
- Seasonal or phenological reference deviation.

All methods must expose comparable, documented outputs without pretending that their raw scores share the same scale.

Provide method-specific calibration and threshold configuration.

No method may automatically convert an anomaly score into a ground-truth label.

---

5. Expert-in-the-Loop Inspection System

This is a central feature of the change.

5.1 Interactive Map

Provide an interactive geospatial map displaying:

- Field boundaries.
- Satellite imagery.
- Vegetation indices.
- Anomaly score layers.
- Detection results.
- Expert annotations.
- Field-level statistics.

The user must be able to click on:

1. An individual pixel.
2. A field polygon.

The system must identify the exact selected spatial entity and load its associated historical observations.

Pixel inspection must use the exact clicked pixel's row and column, not the nearest field centroid or patch average.

Field inspection must aggregate only valid pixels belonging to the selected field.

5.2 Pixel and Field Inspection Panel

When a pixel or field is selected, display a comprehensive temporal analysis panel.

The panel must support the following information.

A. Spectral and Vegetation Time Series

Display every available observation across the selected entity's historical timeline.

Include, where available:

- Blue.
- Green.
- Red.
- NIR.
- SWIR1.
- SWIR2.
- NDVI.
- SAVI.
- NDMI.
- NDWI.
- EVI.
- MSI.
- LST.
- Other available derived indices.

Users must be able to:

- Select multiple variables.
- Toggle individual series.
- Compare variables.
- Zoom into time intervals.
- Inspect exact acquisition dates.
- View missing observations.
- Identify cloud-contaminated observations.
- Inspect individual observation values.

Never interpolate missing observations silently.

B. Meteorological Time Series

Integrate Open-Meteo directly as the meteorological data source.

Use the Open-Meteo Historical Weather API for historical observations.

Use the Historical Forecast API only when its data provenance and temporal coverage are explicitly needed.

Meteorological variables should include, subject to API availability:

- Daily minimum temperature.
- Daily maximum temperature.
- Mean temperature.
- Precipitation.
- Relative humidity.
- Dew point.
- Wind speed.
- Solar radiation.
- Evapotranspiration.
- Reference evapotranspiration (ET0).
- Vapor pressure deficit (VPD), when derivable.
- Other relevant atmospheric variables.

Hourly data may be acquired when required, but the platform should support daily aggregation for efficient temporal analysis.

Weather must be queried using the selected field or pixel coordinates.

For field-level inspection, use the field centroid as the default location, with the option to configure a representative coordinate.

For pixel-level inspection, use the exact pixel center coordinates.

Weather data must be aligned with satellite acquisition dates and support configurable temporal windows, including:

- Acquisition day.
- Previous 3 days.
- Previous 7 days.
- Previous 14 days.
- Previous 30 days.

Do not treat weather conditions on the acquisition date as sufficient evidence of crop response.

Store the requested coordinates, time interval, timezone, API parameters, retrieval timestamp, units, and source metadata.

Cache weather responses to avoid unnecessary API calls.

Implement retry handling, rate-limit awareness, missing-data handling, and offline access to previously cached observations.

The platform must clearly distinguish observed meteorological values from modeled or reanalysis-derived values.

C. Anomaly Evidence

Display available detection evidence alongside the original observations:

- Anomaly scores over time.
- Method-specific scores.
- Historical percentile.
- Temporal deviation.
- Persistence.
- Data quality.
- Detection timestamps.

The expert must be able to inspect why a particular observation or pixel was flagged.

Do not present anomaly scores as causal explanations.

5.3 Expert Annotation Interface

Provide an explicit annotation workflow.

Experts must be able to label either a selected pixel or an entire field.

Initial annotation categories should be configurable and include:

- Normal / No apparent anomaly.
- Growth anomaly.
- Possible vegetation stress.
- Severe growth anomaly.
- Uncertain.
- Not assessable.

These categories are observational interpretations, not causal diagnoses.

Do not force users to assign a stress cause.

Provide optional fields for:

- Annotation notes.
- Confidence level.
- Suspected anomaly period.
- Evidence references.
- Reviewer identity.
- Annotation timestamp.

Support an optional evidence-based cause field, which must remain separate from the primary annotation label.

Examples of optional causes:

- Water-related.
- Salinity-related.
- Nutrient-related.
- Disease-related.
- Pest-related.
- Mechanical or management-related.
- Unknown.

Cause attribution must never be mandatory.

5.4 Temporal Annotation

Experts must be able to annotate:

- A specific acquisition date.
- A temporal interval.
- An entire pixel history.
- An entire field history.

Annotations must explicitly record their spatial and temporal scope.

A field-level annotation must not automatically be copied to all pixels as ground truth.

Similarly, a pixel annotation must not automatically become a field-level label.

Support multiple annotations and revisions without overwriting historical records.

5.5 Annotation Management

Implement a dedicated annotation database.

Each annotation must include:

- Unique annotation ID.
- Entity type (pixel or field).
- Field ID, when applicable.
- Pixel row and column, when applicable.
- Spatial coordinates.
- Start date.
- End date.
- Label.
- Optional cause.
- Confidence.
- Notes.
- Annotator ID.
- Created timestamp.
- Updated timestamp.
- Dataset and feature version.
- Annotation status.

Support:

- Annotation history.
- Reviewer comments.
- Annotation revision.
- Export to CSV and GeoJSON.
- Filtering by label, annotator, date, and field.
- Annotation quality-control workflows.

Annotations must remain independent from automatically generated detection outputs.

---

6. Open-Meteo Integration

Implement a dedicated weather provider abstraction.

The default implementation must query Open-Meteo directly.

Use:

- Historical Weather API for historical meteorological data.
- Forecast API only for prospective monitoring.
- Appropriate historical endpoint and source documentation for the requested period.

The integration must:

1. Retrieve weather using coordinates.
2. Support daily and hourly variables.
3. Normalize units.
4. Align weather with satellite acquisition dates.
5. Cache results locally.
6. Persist weather metadata.
7. Support missing observations.
8. Avoid repeated network calls.
9. Expose data-source information in the UI.

Weather retrieval must not block the entire application when Open-Meteo is unavailable.

Cached data must remain accessible.

Do not claim that reanalysis data represents direct field measurements.

---

7. Data Provenance and Reproducibility

Every analytical output must be traceable.

Record:

- Input dataset.
- Source imagery.
- Acquisition date.
- Sensor.
- Input bands.
- Processing parameters.
- Calibration parameters.
- QA configuration.
- Index definitions.
- Detection algorithm.
- Algorithm version.
- Thresholds.
- Weather source and retrieval metadata.
- Execution timestamp.

Every exported result must include a provenance record or reference to one.

The system must distinguish:

- Raw data.
- Calibrated data.
- Derived features.
- Detection outputs.
- Expert annotations.

Never overwrite raw imagery or source observations.

Maintain versioned configurations for reproducible experiments.

---

8. GeoMemory and Investigation Provenance

Fix the current hardcoded synthetic investigation behavior.

The investigation's synthetic flag must reflect the actual data provider.

Real-data investigations must be recorded as real-data investigations.

Synthetic experiments must remain explicitly identified.

Store links between:

- Investigation.
- Selected field or pixel.
- Satellite observations.
- Weather observations.
- Detection outputs.
- Expert annotations.
- Generated reports.

The system must allow an investigator to reconstruct the evidence available when a decision or annotation was made.

---

9. Pixel Export Redesign

Replace the existing percentile-based Healthy/Low Stress/High Stress labeling.

Pixel exports must not manufacture ground-truth labels.

The export should include:

- Field ID.
- Date.
- Pixel row and column.
- Pixel center coordinates.
- CRS.
- Raw or calibrated spectral bands, with explicit naming.
- Derived indices.
- Thermal observations.
- QA flags.
- Anomaly scores.
- Detection method.
- Observation validity.
- Expert annotation, if one exists.
- Annotation confidence.
- Annotation provenance.

When no expert annotation exists, the label field must be null.

Support both annotated and unannotated exports.

Use windowed or chunked processing to avoid unnecessary full-scene memory consumption.

Enforce export limits without silently omitting pixels; report truncation and the exact exported extent.

---

10. Scientific Validation and Testing

Implement a comprehensive automated validation suite.

10.1 Unit Tests

Test:

- QA_PIXEL bit decoding.
- Reflectance calibration.
- Thermal conversion.
- Index calculations.
- NoData propagation.
- Coordinate transformations.
- Pixel selection.
- Field masking.
- Weather aggregation.
- Temporal alignment.
- Annotation persistence.
- Provenance tracking.

10.2 Integration Tests

Test the complete pipeline using real GeoData Engine-compatible data.

Include:

- Real Landsat scenes.
- Multiple acquisition dates.
- Multiple fields.
- Missing optional bands.
- Cloudy observations.
- Invalid observations.
- Weather retrieval and caching.
- Pixel and field inspection.
- Expert annotation and export.

Synthetic fixtures may be used for deterministic unit tests but must never substitute for real-data validation.

10.3 Real Dataset Validation

Create a validation workflow using a representative subset of the actual METRIC archive.

The test should cover approximately 20–30 real acquisition dates, including different seasons and data-quality conditions.

Validate:

- Scene discovery.
- Band reading.
- Physical calibration.
- Spatial alignment.
- QA masking.
- Field boundaries.
- Index ranges.
- Weather alignment.
- Pixel selection.
- Field aggregation.
- Export correctness.
- Runtime and RAM consumption.

Generate a machine-readable validation report and a human-readable summary.

Do not report scientific validation as successful merely because software tests pass.

---

11. UI/UX Requirements

The platform should provide a polished research-oriented interface.

Suggested main navigation:

1. Overview.
2. Interactive Map.
3. Expert Inspection.
4. Anomaly Detection.
5. Annotation Management.
6. Investigations.
7. Data Sources.
8. Validation and Reports.

The Expert Inspection workspace should be the primary interface for manual scientific review.

Recommended layout:

- Main map.
- Selected pixel/field information.
- Interactive temporal chart.
- Spectral and vegetation features.
- Meteorological features.
- Anomaly evidence.
- Expert annotation controls.

The user must be able to switch between pixel and field inspection without losing the current investigation context.

Support responsive layouts and efficient interaction with large temporal datasets.

---

12. Performance and Architecture

Keep the system lightweight and CPU-friendly.

Do not introduce unnecessary deep learning dependencies.

Use:

- Lazy raster reads.
- Window-based processing.
- Local caching.
- Efficient temporal queries.
- Background weather acquisition.
- Incremental feature loading.
- Database indexing.
- Chunked exports.

Separate the following modules:

- Data Provider.
- Scientific Calibration.
- QA Processing.
- Spectral Feature Engine.
- Weather Provider.
- Anomaly Detection.
- Spatial Query Engine.
- Temporal Inspection.
- Annotation Management.
- Provenance and GeoMemory.
- API and UI.

The system must remain modular and compatible with future data providers.

---

13. Acceptance Criteria

The change is complete only when all the following conditions are satisfied.

Scientific correctness

- [ ] Landsat QA_PIXEL is decoded using bitwise logic.
- [ ] Collection 2 scale and offset are handled correctly.
- [ ] Thermal conversion produces physically meaningful Kelvin values.
- [ ] Spectral indices pass numerical unit tests.
- [ ] Missing values are never silently replaced with zero.
- [ ] Spatial alignment is validated before processing.
- [ ] Pixel coordinates are calculated using the true affine transform.

Detection

- [ ] No clustering is used in the detection or labeling pipeline.
- [ ] Detection scores are separate from expert labels.
- [ ] No automatic Healthy/Stress ground-truth labels are generated.
- [ ] Methods and thresholds are documented and reproducible.

Expert inspection

- [ ] Users can click individual pixels.
- [ ] Users can select entire fields.
- [ ] Exact pixel temporal observations are displayed.
- [ ] All available spectral bands and derived indices can be inspected.
- [ ] Meteorological observations are available through Open-Meteo.
- [ ] Satellite and weather observations can be compared on a common timeline.
- [ ] Missing and invalid observations are clearly indicated.
- [ ] Users can annotate pixels and fields.
- [ ] Temporal annotation scopes are supported.
- [ ] Annotation revisions and provenance are preserved.

Weather

- [ ] Historical weather is acquired directly from Open-Meteo.
- [ ] Weather data is cached and reusable.
- [ ] Units and temporal aggregation are explicit.
- [ ] Missing weather data does not break the application.
- [ ] Reanalysis and modeled values are not misrepresented as field measurements.

Reproducibility

- [ ] Real and synthetic investigations are correctly distinguished.
- [ ] Every output has traceable provenance.
- [ ] Exported labels are null when no expert annotation exists.
- [ ] CSV and GeoJSON exports preserve spatial and temporal metadata.

Validation

- [ ] Existing tests pass or are updated to reflect the new scientific behavior.
- [ ] Integration tests pass using actual raster data.
- [ ] A real-data validation report is generated.
- [ ] Performance and memory usage are documented.

---

14. Explicit Non-Goals

This change must NOT introduce:

- Clustering-based crop classification.
- Automatic causal stress diagnosis.
- Fabricated ground-truth labels.
- Automatic conversion of anomaly scores into biological classes.
- Mandatory LLM-based interpretation.
- Mandatory GPU dependencies.
- Unnecessary deep learning models.
- Automatic propagation of field annotations to all constituent pixels.

The objective is a reliable scientific research platform with transparent evidence and expert-controlled interpretation, not an autonomous system that invents biological explanations.

---

15. Implementation Strategy

Implement this change incrementally.

Recommended sequence:

Phase 1 — Scientific Integrity

- QA_PIXEL decoder.
- Reflectance and thermal calibration.
- Index validation.
- Spatial correctness.
- Pixel export redesign.

Phase 2 — Weather Integration

- Open-Meteo provider.
- Historical weather acquisition.
- Daily/hourly aggregation.
- Caching and provenance.

Phase 3 — Expert Inspection

- Interactive pixel/field selection.
- Temporal feature retrieval.
- Spectral and weather charts.
- Anomaly evidence visualization.

Phase 4 — Annotation System

- Annotation database.
- Pixel and field labeling.
- Temporal scope.
- Revision history.
- Export and review workflows.

Phase 5 — Reproducibility and Validation

- GeoMemory corrections.
- Provenance.
- Real-data integration tests.
- Validation report.
- Performance profiling.

Do not implement all phases as one large refactor.

Preserve existing functionality where scientifically valid, and document any breaking API or database changes.

Before implementation, inspect the existing OpenSpec specifications and repository architecture. Update the relevant specifications and create appropriate design and task documents.

The implementation must be tested against the actual GeoData Engine output structure rather than relying exclusively on synthetic fixtures.