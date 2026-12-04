## Context

The repository already provides:
- `src/ssl_anomaly/io/stats_zarr.py` and `src/ssl_anomaly/decomposition_study/data.py`: QA-filtered polygon zonal optical statistics (`490` fields × `538` usable Landsat dates, `2022-08-07` excluded) with fail-closed `holdout_manifest.json` + `splits_locked.json` admission.
- `growth_anomaly/working/cycles_490_v3.parquet`: `5,271` segmented field cycles (`t_start`, `t_end` indices on the Landsat axis, `censored`, `kind`, `ratoon_no`).
- `Data/Processed/weather/weather_shared.parquet`: gap-free daily ERA5 reanalysis (`2013-01-01` → `2026-09-11`, `temperature_mean/min/max`, `solar_radiation_mean/sum`, `precipitation_sum`, `vpd_mean`, `et0_sum`).
- `src/ssl_anomaly/models/gru_ae.py`: unidirectional `CausalGRUAE` design pattern.

Prior exploratory scripts (`growth_anomaly/`) had documented review defects (single seed, random field split, Gaussian noise used for phase-shift injection). Meanwhile, pure data-driven SSL models on short irregular Landsat sequences (`~20–35` clear overpasses per cycle) struggle with cloud gaps and cross-year planting-date shifts. Injecting explicit canopy radiation-interception physics provides a low-variance inductive prior while keeping the neural network small enough for CPU execution on the owner's i7-12700H machine.

## Goals / Non-Goals

- **Goals:**
  1. Test **H_phys**: Does a process-based RUE canopy trajectory (`E3`) outperform calendar DOY climatology (`E1_doy`) and match/approach GDD empirical binning (`E1_gdd`) with only `7` global physiological parameters?
  2. Test **H_hybrid**: Does residual learning over the RUE physical trajectory (`E4`) improve held-out causal NDVI prediction and synthetic anomaly AUPRC / detection delay over a matched data-driven GRU (`E2`)?
  3. Test **H_loss**: Does stage-gated physics regularization (`E4` vs `E5` where `λ_phen=λ_smooth=λ_bounds=0`) provide measurable gains beyond the residual architecture alone?
  4. Compare **causal** (past-only up to `t`, unnormalized `GDD_cum` from `t_start`) against **retrospective** (full-cycle context within each split partition, marked non-operational) on identical target masks.
- **Non-Goals:**
  - Do not claim causal attribution to salinity, water deficit, or disease (`stress_ground_truth: "absent"`).
  - Do not feed `LST`, `ETa`, or `CWSI` into the model inputs, preserving strict non-circularity for optional external indicator agreement checks.
  - Do not modify `train_main.py`, frozen checkpoints, or platform bundles.

## Architectural Decisions

### 1. Data Admission, Cycle Alignment & Anti-Leakage
- Real-mode execution requires `stats.zarr`, `weather_shared.parquet`, `cycles.parquet`, `holdout_manifest.json`, and `splits_locked.json`. Missing files fail closed with a clear diagnostic; `--smoke` uses an explicitly labelled synthetic agro-meteorological fixture (`data_source: "simulated_smoke"`).
- Whole-field spatial holdouts (`holdout_farms`) and dates at or after `holdout_date_start` (`2024-01-01` by default) are excluded before any parameter fitting, normalization, or calibration.
- Admitted dates are partitioned chronologically into **train** (`< train_before`, default `2021-01-01`), **calibration** (`[train_before, evaluate_from)`, default `2021`), and **evaluation** (`>= evaluate_from`, default `2022-01-01` up to `holdout_cutoff`).
- Optical channels used are `NDVI`, `SAVI`, and `NDMI` computed from QA-filtered polygon medians (`valid_frac >= 0.50`), rejecting non-physical ratios (`|idx| > 1.5`) as `NaN` rather than clipping outliers into valid range.
- **Causal cycle anchoring:** At acquisition `t`, `t_start` of the active cycle (`t_start <= t`) is known from the preceding harvest trough, so cumulative degree-days `GDD_cum(t)` and intercepted radiation `APAR_cum(t)` from `t_start` to `t` use strictly past/current daily weather (`<= date[t]`). Neither `t_end` nor total cycle length is ever read in the causal protocol.

### 2. Branch A — Process-Based RUE Canopy Growth Model (Option 2 Primary)
Daily meteorological integration on `[date[t_{k-1}], date[t_k]]`:
- **Thermal time:** `GDD_d = clip(T_mean,d - T_base, 0, T_cap - T_base)` with sugarcane defaults `T_base = 12.0 °C`, `T_cap = 36.0 °C`. Cumulative `GDD_cum(t) = sum_{d=t_start}^t GDD_d`.
- **Photosynthetically Active Radiation:** `PAR_d = 0.48 * R_s,d` (`MJ m^-2 d^-1`, converted cleanly from `W m^-2` mean shortwave irradiance via `× 0.0864`).
- **Canopy fraction of absorbed PAR (Beer–Lambert / SAVI-stabilized):**
  `fPAR(V) = clip(alpha_fpar * V + beta_fpar, 0.02, 0.95)` where `V` is canopy greenness state.
- **Cardinal temperature scalar (`f_T`):** bell/trapezoidal response zero below `T_base = 12 °C` and above `T_max = 42 °C`, peaking around `T_opt = 30 °C`:
  `f_T(T) = clip(((T - T_base)/(T_opt - T_base)) * ((T_max - T)/(T_max - T_opt))^((T_max - T_opt)/(T_opt - T_base)), 0, 1)`.
- **Atmospheric / moisture scalar (`f_W`):** VPD + precipitation water-supply modifier `f_W(VPD, P) = 1 / (1 + k_vpd * max(0, VPD - vpd_0))`.
- **Discrete ODE canopy state trajectory integrated daily from `t_start`:**
  Starting at bare/ratoon floor `V(t_start) = V_min`:
  `V(d+1) = clip(V(d) + eps_rue * fPAR(V(d)) * PAR_d * f_T(T_d) * f_W(VPD_d) * (1 - V(d)/V_max) - gamma_sen * sigmoid((GDD_cum(d) - GDD_sen) / s_sen) * (V(d) - V_min), V_min, V_max)`.
- **Contamination-resistant fitting:** Fit the `7` bounded scalar parameters `(V_min, V_max, eps_rue, k_vpd, gamma_sen, GDD_sen, s_sen)` on **train-only** observations using two-pass trimmed non-linear least squares (`scipy.optimize.least_squares` with Huber loss on pass 1, dropping top `15%` highest-residual cycles before pass 2 so anomalous historical cycles do not warp the physical reference).
- Also retain a 5-parameter **Piecewise GDD–NDVI Curve** (`Option 1` reference helper) in `physics.py` so users can inspect or swap process complexity cleanly.

### 3. Branch B — Neural Residual Learner (`Causal` vs `Retrospective`)
- Target at observed acquisition `k`: `NDVI_{f,k}`. Physical prior: `NDVI_phys(f,k)` from Branch A.
- Residual formulation (`E4`, `E5`):
  `widehat_NDVI_{f,k} = NDVI_phys(f,k) + head(h_k)`.
- Pure data-driven comparator (`E2`) uses the **exact same architecture, hidden dimension, parameter budget, optimizer, and masking**, predicting `widehat_NDVI_{f,k} = mu_train + head(h_k)` directly without `NDVI_phys`. Include `E2_rand` (untrained random-init encoder + Ridge/linear readout or zero-epoch network) as mandatory §7 control.
- **Causal features predicting step `k` (strictly `<= k` weather + `<= k-1` optical):**
  `[GDD_cum(k), delta_GDD(k), PAR_int(k), P_sum_14d(k), VPD_mean_14d(k), NDVI_phys(k), sin_DOY(k), cos_DOY(k), prev_NDVI(k-1), prev_SAVI(k-1), prev_NDMI(k-1), prev_residual(k-1), delta_days(k), obs_mask_prev]`.
  Notice optical observations at step `k` are **never** visible when predicting step `k` in causal mode — zero self-reconstruction shortcut!
- **Retrospective comparator features:** Bidirectional GRU over the sequence with step `k`'s own optical channels `[NDVI(k), SAVI(k), NDMI(k)]` masked out during leave-block/token prediction (MAE-style), allowing past and future cycle context (`k-1, k+1`) within the permitted partition while keeping `NDVI(k)` withheld. Marked `operational: false` in all outputs.

### 4. Physics-Guided Loss (`E4` vs `E5` Ablation)
Computed strictly on observed target acquisitions (`obs_mask == 1`), with top `10%` sample loss trimming per batch during training to resist unlabeled training anomalies:
- `L_obs`: Huber (`SmoothL1`, `beta=0.08`) between `widehat_NDVI` and `NDVI_obs`.
- `L_bounds`: `relu(-0.1 - widehat_NDVI)^2 + relu(widehat_NDVI - 0.95)^2`.
- `L_phen` (Stage-gated monotonicity): For consecutive observed steps `(k-1, k)` in the **same cycle** where both `GDD_cum` lie inside active vegetative growth `[250, 1450] °C·d` (Tillering → Grand Growth) and `delta_GDD >= 50`:
  `relu(-(widehat_NDVI_k - widehat_NDVI_{k-1}) / delta_days - tol_slope)^2`.
  Explicitly **zero** outside `[250, 1450] °C·d` so maturation, lodging, senescence, and harvest drops are never penalized.
- `L_smooth`: `relu(|widehat_NDVI_k - widehat_NDVI_{k-1}| / max(delta_days, 1) - r_max)^2` within the same cycle (`r_max = 0.025 d^-1`, above maximum plausible canopy expansion rate, penalizing only non-physical oscillations).
- **E5 Ablation:** Identical hybrid residual network trained with `lambda_phen = lambda_smooth = lambda_bounds = 0.0`.

### 5. Uncertainty-Aware Anomaly Scoring & Evaluation
- Stage-conditioned residual scale `sigma_stage(s)` is estimated on the **calibration** partition (`1.4826 * MAD` of residuals per `GDD_cum` stage bin `S1..S4`, floored at `0.025`).
- Acquisition anomaly score:
  `A_{f,k} = |NDVI_{f,k} - widehat_NDVI_{f,k}| / (sigma_stage(s_{f,k}) + 1e-6)`
  (and signed deficit score `A^-_{f,k} = max(0, widehat_NDVI_{f,k} - NDVI_{f,k}) / (sigma_stage + 1e-6)` reported alongside bidirectional `A_{f,k}`).
- Alarm threshold `tau_95`: empirical `95th` percentile of `A_{f,k}` on **calibration** acquisitions only (`score > tau_95`).
- **Four paired synthetic perturbation families** injected into held-out **evaluation** cycles only (never seen in train or calibration):
  1. `abrupt_canopy_drop`: sudden canopy loss (`-0.12, -0.20` NDVI & SAVI/NDMI consistent reduction) sustained to cycle end.
  2. `gradual_growth_stall`: progressive ramp deficit (`0 -> -0.18` over `60` days during Grand Growth) — tests early detection delay.
  3. `radiation_decoupled_senescence`: premature canopy decline during peak solar radiation / warm weather while `NDVI_phys` expects plateau.
  4. `phenological_delay`: genuine thermal-time shift (`GDD` trajectory lagged by `350 °C·d` via interpolation along the field's clean curve — not Gaussian noise!).
- **Metrics reported (`mean ± std` + 95% bootstrap/t-interval across 3 seeds):**
  - Held-out clean prediction `RMSE` and `MAE` (L1).
  - Paired synthetic `AUPRC` (primary), `AUROC`, `F1 @ cal_p95`, and **Detection Delay** (mean acquisitions and days from perturbation onset to first `score > tau_95`) (L2).
  - Score calibration diagnostics (empirical calibration alarm rate vs nominal `5%`, clean evaluation alarm rate, Brier / quantile calibration error on calibration split).
  - Parameter count, peak RSS / RAM delta, and wall-clock training + inference seconds.
- **Pixel-level GeoTIFF mapper (`pixel_map.py`):** Given a single Landsat scene's `NDVI` + `SAVI` (+ `NDMI`) GeoTIFFs and `field_mask_full.tif`, evaluates the fitted `E3`/`E4` expected canopy trajectory per pixel (using field-cycle `t_start` + pixel optical history if provided, or scene-date physical expectation) and writes a compressed `EPSG:32639` float32 GeoTIFF anomaly map (`nodata=NaN`) + field-level zonal aggregation CSV. Tested end-to-end on a synthetic GeoTIFF raster in unit/smoke tests.

## Risks / Trade-offs

- **Shared weather across the 142 km² RoI:** `weather_shared.parquet` is a single ERA5 grid point inside the district. Therefore `E3` captures temporal/phenological thermal-radiation dynamics across planting dates, while spatial micro-climate or irrigation differences appear in the residual — which is actually desirable for anomaly detection, provided we disclose that meteorology is district-scale reanalysis (`provenance: reanalysis`).
- **Uncertain cycle `t_start` on censored initial cycles:** Censored first cycles (`censored == True` and `t_start == 0`) have unknown true planting dates. We mark `censored_start` explicitly, exclude censored cycles from Branch A parameter fitting, and handle fallback cleanly via trailing `90`-day radiation/thermal accumulation + explicit binary flag in Branch B.
