# Physics-Guided Hybrid Neural Network for Sugarcane Growth Anomaly Detection

## Why

Test whether incorporating process-based canopy physics — specifically thermal time (GDD) and intercepted-radiation / Radiation Use Efficiency (fPAR × PAR × environmental scalars) canopy dynamics — improves label-free growth anomaly detection over purely data-driven temporal neural networks and statistical baselines under matched splits, capacity, and evaluation protocols.

## What Changes

- Add an isolated, CPU-friendly research study (`src/ssl_anomaly/physics_hybrid/` and `scripts/run_physics_hybrid_study.py`) that consumes QC-filtered polygon zonal statistics (`stats.zarr`), cycle boundaries (`cycles_490_v3.parquet` or explicit path), daily ERA5 reanalysis (`weather_shared.parquet`), and the frozen training-holdout manifest (`holdout_manifest.json` + `splits_locked.json`) without modifying ingest, frozen checkpoints, or the platform.
- Implement **Option 2 (Radiation Interception / RUE Canopy Growth Model)** as the primary process-based branch (`Branch A`): Beer–Lambert / linear `fPAR(NDVI, SAVI)` × daily photosynthetically active radiation (`PAR` from shortwave radiation) × cardinal temperature response `f_T(T_mean)` × thermal-senescence modifier `g_sen(GDD_cum)`, fitted solely on contamination-trimmed training observations via bounded non-linear least squares. Include a piecewise thermal-time (`GDD–NDVI`) curve comparator for modular physics inspection.
- Implement **Branch B (Lightweight Neural Residual Learner)** (`widehat_NDVI = NDVI_phys + f_theta(X)`): a compact unidirectional GRU (`d_model=32`, 1 layer, CPU-fast) for the **causal** primary protocol and a bidirectional capacity-matched GRU for the **retrospective** offline comparator protocol. Keep `LST` and `ETa` out of model inputs and targets by default to prevent circularity when optional `CWSI` or `ETa` agreement is evaluated later.
- Implement **Physics-Guided Regularization** on observed targets only: trimmed Huber observation loss (`10%` per-batch high-loss trimming for contamination resistance) + physical range bounds `[-0.2, 0.95]` + stage-gated phenological monotonicity penalty (active only in Tillering / Grand Growth `GDD_cum` window, zero in Maturation / Harvest so true drops and harvests are never smoothed away) + interval-normalized rate smoothness penalty.
- Run the five pre-registered study arms (**E1** Seasonal DOY Climatology + GDD PhaseZ reference, **E2** Data-driven GRU + Random-Init GRU control, **E3** Pure RUE Physical Growth Model, **E4** Physics-Guided Hybrid RUE + GRU, **E5** Hybrid RUE + GRU without physics loss constraints `[λ1=λ2=λ3=0]`) across 3 seeds (`13, 42, 2026`) in both `causal` and `retrospective` protocols.
- Score anomalies via calibration-scaled heteroscedastic uncertainty (`A_{f,t} = |NDVI - widehat_NDVI| / (sigma_stage + eps)`), calibrate alarm thresholds strictly on the calibration partition (`95th` percentile), evaluate paired multi-family synthetic growth perturbations (abrupt drop, gradual decline, radiation-decoupled canopy stall, phenological delay) with AUPRC, AUROC, F1, Detection Delay (acquisitions from onset to first alarm), ECE-style score calibration diagnostics, RAM/wall-time, and support optional pixel-level GeoTIFF anomaly map export for single scenes when scene rasters are present.

## Capabilities

### New Capabilities

- `physics-hybrid-growth-anomaly-study`: Isolated process-based RUE canopy growth modeling, physics-guided residual GRU learning, causal vs retrospective evaluation, and uncertainty-scaled anomaly scoring under the frozen holdout invariant.

### Modified Capabilities

None.

## Impact

New isolated package `src/ssl_anomaly/physics_hybrid/`, CLI `scripts/run_physics_hybrid_study.py`, unit tests `tests/unit/test_physics_hybrid_study.py`, and runbook `docs/physics_hybrid_growth_study.md`. Zero new Python dependencies, zero modifications to existing models, checkpoints, platform data contracts, or locked splits. Claims remain strictly bounded at **L1–L2** (temporal growth representation and sensitivity to controlled synthetic departures) unless independent agronomic ground truth is later joined; outputs explicitly describe **growth anomaly** (`stress_ground_truth: "absent"`), never causal water or salinity stress.
