# Specification: Systematic Bug Audit Hardening (2026-12-03)

## Requirements

### REQ-AUD-01: Security, Auth & Secret Redaction (F1–F3, F21)
CORS SHALL restrict origins to configured localhost/allowed hosts (`CORS_ORIGINS`); `PUT /api/settings` SHALL redact stored API keys; `llm_base_url`/`vision_base_url` overrides over an existing stored key SHALL be rejected unless the caller supplies the key or matches `CROPSTRESS_API_TOKEN`; exports SHALL avoid exposing absolute local filesystem root strings.

### REQ-AUD-02: No Absent->0 Fabrication & Temporal Field Grid Integrity (Detection #1–#17, F15–F16)
`detect_temporal_field` SHALL evaluate per-date field masks and per-date grids consistently. Missing trends, neighbor-poor spatial scores, and unavailable anomaly methods SHALL propagate `NaN`/`None` rather than `0.0` and aggregate via `np.nanmean`. `AnomalyEngine.fingerprint()` SHALL hash all detection hyper-parameters and QA filter modes.

### REQ-AUD-03: SQLite Concurrency, Pipeline Honesty & Weather Provenance (F4–F32, Providers #1–#27)
`GeoMemory` and `AnnotationStore` SHALL enable SQLite WAL + `busy_timeout=5000`; `revise()` SHALL execute inside one transaction; `AgentRunner` SHALL propagate critical failures to `status="failed"`, record UTC ISO-8601 timestamps, and bound background jobs; `VisionService` SHALL guard `bundle_id` path traversal and return `source="error"` on malformed JSON; Open-Meteo caches SHALL separate `source_kind` and retain archive entries permanently when `max_age_days > 0`.
