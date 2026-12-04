# physics-hybrid-growth-anomaly-study Specification

## Purpose

Provide an isolated, scientifically defensible study testing whether process-based canopy radiation-interception physics (Option 2: GDD + fPAR × PAR × temperature/VPD RUE dynamics) combined with a lightweight physics-guided residual GRU improves unsupervised sugarcane growth anomaly detection over classical statistical, pure process-based, and pure data-driven neural baselines.

## Requirements

### Requirement: Fail-closed archive admission and holdout isolation

The study SHALL consume `stats.zarr`, `weather_shared.parquet`, `cycles.parquet`, `holdout_manifest.json`, and `splits_locked.json` in read-only mode without modifying production pipelines or checkpoints. Whole-field spatial holdouts and post-cutoff dates SHALL be excluded prior to any physical curve fitting, feature normalization, neural training, or threshold calibration.

#### Scenario: Missing archive or holdout manifest in real mode
- **WHEN** `run_physics_hybrid_study.py` is invoked without `--smoke` and any required archive, weather, cycle, or holdout file is missing or hash-mismatched
- **THEN** execution aborts immediately with a non-zero exit code and diagnostic message, without generating substitute data or falling back to `--smoke`

#### Scenario: Zero thermal/evaporative input circularity
- **WHEN** Branch A and Branch B features and targets are constructed
- **THEN** neither `LST`, `ETa`, nor `CWSI` enters model inputs, targets, or threshold calibration, preserving independence for optional external indicator consistency checks

### Requirement: Process-based RUE canopy growth baseline (Branch A)

The study SHALL implement a daily-integrated Radiation Use Efficiency canopy model driven by cumulative thermal time (`GDD_cum` from `t_start`), intercepted PAR (`fPAR × PAR`), cardinal temperature response, VPD modifier, and late-cycle thermal senescence, fitted solely on trimmed non-censored training cycles.

#### Scenario: Physical bounds and monotonic radiation response
- **WHEN** daily weather and initial canopy state are integrated forward
- **THEN** predicted `NDVI_phys` remains strictly within `[V_min, V_max] ⊂ [-0.1, 0.95]` with zero `NaN`/`Inf` values, and higher `PAR` under optimal temperature during vegetative stages (`GDD_cum < GDD_sen`) yields non-decreasing canopy growth relative to zero `PAR`

### Requirement: Strict causal vs retrospective separation

In the `causal` protocol, physical trajectories, neural features, hidden states, and anomaly scores at date `t` SHALL NOT depend on any satellite acquisition or meteorological value strictly after `t`, nor on future cycle end date `t_end`. The `retrospective` protocol MAY use full-cycle context within its split partition (with current-step target optical values masked) and SHALL be labelled `operational: false`.

#### Scenario: Future perturbation invariance in causal mode
- **WHEN** optical observations and weather strictly after date `t` are arbitrarily modified while training/calibration artifacts remain fixed
- **THEN** the causal `NDVI_phys(t)`, neural prediction `widehat_NDVI(t)`, and anomaly score `A(t)` at date `t` are bitwise/numerically identical (`max |diff| < 1e-6`)

### Requirement: Controlled five-arm experimental matrix (E1–E5)

The study SHALL evaluate five arms on identical train/calibration/evaluation splits and target masks across multiple seeds:
- `E1`: Statistical baselines (`E1_climatology` DOY median/MAD and `E1_gdd_phase` GDD-binned median/MAD)
- `E2`: Pure data-driven GRU (`E2_gru`) + untrained random-init encoder control (`E2_random_init`)
- `E3`: Pure process-based RUE growth model (`E3_physical_rue`) + piecewise GDD curve comparator (`E3_physical_gdd`)
- `E4`: Physics-guided hybrid residual GRU (`E4_hybrid_physics_gru`) with stage-gated phenology, bounds, and smoothness regularization
- `E5`: Ablation hybrid residual GRU (`E5_hybrid_no_phys_loss`) with identical residual architecture and `lambda_phen = lambda_smooth = lambda_bounds = 0`

#### Scenario: Stage-gated phenology loss preserves harvest and maturation drops
- **WHEN** `L_phen` is evaluated on observations in late maturation or harvest (`GDD_cum > 1450 °C·d`)
- **THEN** negative NDVI slopes incur zero phenological monotonicity penalty

### Requirement: Calibrated uncertainty scoring, paired L2 perturbations, and GeoTIFF export

Anomaly scores SHALL normalize absolute prediction residuals by calibration-only stage-conditioned MAD scales (`sigma_stage`), with alarm thresholds fixed at the calibration `95th` percentile. Evaluation SHALL report L1 clean reconstruction error and L2 sensitivity (`AUPRC`, `AUROC`, `F1`, `Detection Delay`, calibration error, wall time, RAM) across four synthetic growth-anomaly families, plus a pixel-level GeoTIFF export utility.

#### Scenario: Complete publication-ready report and resumability
- **WHEN** `--smoke` or real execution completes (including after `--resume`)
- **THEN** `summary.json`, `progress.jsonl`, and per-seed checkpoints/manifests contain `data_source`, `git_sha`, `seeds`, `n_fields`, `n_observations`, `date_range`, `validation_ladder_rung: "L2"`, `stress_ground_truth: "absent"`, and finite `mean ± std` metrics
