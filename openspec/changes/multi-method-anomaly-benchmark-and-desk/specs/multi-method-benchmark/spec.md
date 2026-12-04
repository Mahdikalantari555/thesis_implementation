# multi-method-benchmark Specification

## Requirements

### Requirement: Four phenology-aware anomaly methods compared under uniform protocol
The detection benchmark SHALL compute comparable `[0, 1]` percentile-ranked scores (with `NaN` preserved for masked/absent inputs) for `phenology_robust_z` (M1), `isolation_forest` (M2), `ssl_temporal_ae` (M3), and `olmoearth_phase_if` (M4, returning explicit `absent` when weights are unmounted), conditioned on causal cycle stage `tau` from `cycle_extraction.py`.

### Requirement: Per-pixel per-date and whole-timeseries persistent farm anomaly outputs
For every evaluated archive, the pipeline SHALL expose both:
1. Per-pixel, per-date anomaly maps and tabular exports with `(date, sensor, row, col, field_id, tau, qa_valid, method_scores, ensemble)`.
2. Whole-timeseries persistent farm summaries (`persistent_score`, `persistence_fraction`, `max_streak_dates`, `severity_integral`, `cross_sensor_agreement`, `hotspot_pixel_fraction`) and a persistent pixel hotspot map.

### Requirement: Disjoint pixel-label calibration and held-out blind evaluation
Pixel annotations created in `cropstress_agent` SHALL be partitioned strictly by `field_id` into disjoint `calibration` and `evaluation` sets. Thresholds and meta-calibrator weights fitted on `calibration` SHALL only be scored on `evaluation` with `AUC-PR`, `ROC-AUC`, `F1@cal_thr`, and field-level block-bootstrap 95% CIs, returning `insufficient_labels` instead of fabricated metrics when either split lacks both positive and negative labels.
