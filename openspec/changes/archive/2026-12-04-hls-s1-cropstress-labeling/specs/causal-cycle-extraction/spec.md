# Specification: Causal Cycle Extraction v0.1

## Requirements

### REQ-CYC-01: Multi-Crop Configurable Extraction
`app/science/cycle_extraction.py` SHALL provide `CropCycleConfig` presets for `sugarcane`, `wheat`, and `rice` governing cycle duration limits, smoothing penalty `lambda_whittaker`, dormant NDVI ceiling, and causal confirmation horizon `k_confirm`.

### REQ-CYC-02: Causal Replay & Provisional/Final Boundaries
Cycle detection SHALL execute sequentially along timestamps without leaking future observations into earlier boundary states, emitting `provisional` boundaries until `k_confirm` post-transition valid observations confirm `final` status, paired with Track C (`S1` + `SWIR`) disambiguation and Track D within-cycle stage progress `tau`.
