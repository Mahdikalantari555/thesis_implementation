# Specification: Two-Axis & Blind Expert Labeling

## Requirements

### REQ-LBL-01: Blind Review Mode
`GET /api/inspect`, `GET /api/fields/{id}/timeseries`, and Expert Inspector UI SHALL support `blind=true`, stripping all statistical anomaly scores, ranks, flagged region badges, and tracklet alerts while keeping optical, SAR, QA, and weather trajectories inspectable.

### REQ-LBL-02: Two-Axis Annotation Schema & Migration
`AnnotationStore` SHALL migrate existing SQLite schemas additively (`ALTER TABLE`) to store `observed_status`, `agronomic_interpretation`, `evidence_source`, and `blind_review` alongside backward-compatible `label`, `cause`, `confidence`, and `status`.
