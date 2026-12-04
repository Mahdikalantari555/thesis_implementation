# Design: Multi-Method Phenology-Aware Benchmark, Persistent Farm Scoring & AnomalyDesk

## 1. Phenology-Aware Multi-Method Pipeline (`cropstress_agent/backend/app/detection/benchmark.py`)
- Uses `cycle_extraction.py` (Track A Masked Whittaker + Track B Causal PELT + Track C S1+NDMI disambiguation + Track D causal stage `tau in [0, 1]`, crop-agnostic parameterization via `CropCycleConfig`).
- Extracts canonical 30 m aligned patch/pixel features per date: optical (`blue, green, red, nir, rededge1, swir1, swir2`), indices (`ndvi, ndmi, ndre, msi`), thermal (`lwir11` TOA BT Kelvin if not quarantined), SAR (`vv_db, vh_db, vh_vv_db` resampled via linear power), and local within-field spatial residual.
- Computes 4 comparable per-pixel / per-patch percentile-ranked anomaly scores `[0, 1]` (higher = more anomalous, `NaN` when absent/masked):
  - `phenology_robust_z`: Robust Z-score conditioned on current causal phase bin (`tau` quantized into 6 phenological windows) and prior QA-clear field observations.
  - `isolation_forest`: Deterministic `IsolationForest(seed=42)` on phase-normalized residuals (never trained on labels).
  - `ssl_temporal_ae`: PyTorch 1D/MLP masked temporal reconstruction autoencoder trained from scratch on unflagged train-split windows (falls back to deterministic NumPy ridge-autoencoder when PyTorch is absent, flagged honestly in `provenance.backend`).
  - `olmoearth_phase_if`: Reads pre-computed or live `OlmoEarth v1.2 Nano` embeddings conditioned by `tau` and scores via Isolation Forest; returns explicit `absent` array + `status="absent"` when `weights.pth` / `third_party/olmoearth_pretrain` is unavailable.

## 2. Dual Outputs: Per-Pixel Per-Date & Whole-Timeseries Persistent Farm Anomalies
- **Per-Pixel Per-Date**: Sparse/dense array keyed by `(date, sensor, row, col, field_id)` carrying `{tau, cycle_id, qa_valid, qa_mode, scores: {M1..M4}, ensemble, flagged}`.
- **Whole-Timeseries Persistent Farm Summary**: Aggregates per-pixel & field-level timelines over all QA-clear dates for each farm (`persistent_score`, `persistence_fraction`, `max_streak_dates`, `severity_integral`, `cross_sensor_agreement`, `cycle_phase_consistency`, `hotspot_pixel_fraction`, `candidate_status`), plus a per-pixel persistence raster (`mean_rank_clear_dates` / `exceedance_fraction`) across the entire timeseries.

## 3. Non-Leaky HITL Pixel Label Calibration & Held-Out Evaluation
- Partition pixel annotations by `field_id` (and optionally `year`) using deterministic hash/stratified split (`cal_fields` vs `eval_fields`, guaranteed disjoint).
- Positive target definition is explicit and configurable (`possible_vegetation_stress | growth_anomaly | severe_growth_anomaly` or `observed_status in {gradual_decline, abrupt_drop, delayed_emergence}`; `not_assessable` excluded).
- On `cal_fields`: fit per-method optimal thresholds (Youden J / target FPR <= 0.05) + L2-regularized logistic meta-calibrator (`cal_weights`).
- On `eval_fields`: evaluate M1–M4 + calibrated meta-scorer strictly out-of-sample with `AUC-PR`, `ROC-AUC`, `F1@cal_thr`, `Precision@10%`, and 1,000-draw field-level block bootstrap 95% CIs.
- CLI `scripts/run_mpc_benchmark.py` runs `--smoke` (<= 2 min) and full-archive evaluation with `progress.jsonl`, seed tracking, and RFC-8259 strict JSON reports (`allow_nan=False`).

## 4. Upgraded `AnomalyDesk` (Maps + Multi-Timelines + CropStress Agent Bridge)
- `platform/src/views/AnomalyDesk.tsx` integrates:
  - Interactive Leaflet multi-layer map (`DeskMap.tsx`) supporting tile server (`/scenes` + `/tiles`) AND live `cropstress_agent` raster/tile/pixel-inspection API (`http://127.0.0.1:8000` configurable, defaulting gracefully to `absent` when backend is offline).
  - Three synchronized timeline panels (`DeskMultiTimelines.tsx`):
    1. Multi-Sensor Phenology & Cycle Timeline (`NDVI`, `NDMI`, `NDRE`, `S1 VV/VH`, `lwir11 TOA BT`, `Whittaker`, `Cycle Boundaries`, `tau`).
    2. Multi-Method Anomaly & Persistent Hazard Timeline (`M1..M4`, `Persistent Cumulative Streak`, `Calibrated Threshold`).
    3. Weather & QA Provenance Strip (`ET0`, `VPD`, `Precip`, `Tmean`, `L30/S30/S1` badges, `qa_mode`).
  - Persistent Farm Leaderboard & Live CropStress Pixel Annotation / Benchmark Calibration drawer.
