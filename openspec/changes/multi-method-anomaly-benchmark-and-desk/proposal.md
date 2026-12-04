# Proposal: Multi-Method Phenology-Aware Anomaly Benchmark, HITL Calibration & Upgraded AnomalyDesk

## Why
Evaluating a single detector or fitting Isolation Forest *on* UI-flagged labels creates confirmation bias and fails thesis committee scrutiny. Instead, the thesis requires a **pre-registered multi-method experimental architecture** on the MPC multi-sensor archive (`L30 + S30 + S1`, 2020–2025, `Farms_subset.geojson`) that:
1. Compares four genuinely distinct, phenology-aware (`tau in [0, 1]` from Track A–D causal cycle extraction) anomaly detection families under identical splits and QA rules:
   - **M1 (`phenology_robust_z`)**: Zero-SSL causal-stage-aligned statistical `median + 1.4826 * MAD`.
   - **M2 (`isolation_forest`)**: Classical unsupervised Isolation Forest (+ Robust Mahalanobis) on phenology-normalized optical, red-edge, thermal TOA BT, SAR dB, and spatial neighborhood contrast features.
   - **M3 (`ssl_temporal_ae`)**: Lightweight self-supervised masked temporal autoencoder trained from scratch exclusively on normal/unflagged training cycles (zero test/label leakage).
   - **M4 (`olmoearth_phase_if`)**: Frozen `OlmoEarth v1.2 Nano` phase/context representation + Isolation Forest (`ADAPT` verdict from `olmoearth_eval/REPORT.md`; honest `absent` degradation if weights are unmounted).
2. Produces both primary deliverables and scientific farm outputs:
   - **Per-pixel, per-date anomaly maps & exports** (`method_scores`, `ensemble_score`, `tau`, `qa_valid`, `sensor`).
   - **Whole-timeseries persistent farm anomaly scores** (plus persistent pixel hotspot maps, `persistence_fraction`, `max_streak_dates`, `severity_integral`, `cross_sensor_agreement`, `cycle_phase_consistency`).
3. Uses pixel-level expert labels from `cropstress_agent` in **both** valid roles with strict **field/year disjoint leakage control** (`cal_fields != eval_fields`):
   - **Calibration (`cal_fields`)**: Youden-F1 / target-FPR threshold fitting + optional regularized logistic meta-calibrator combining M1–M4.
   - **Evaluation (`eval_fields`)**: Held-out blind `AUC-PR`, `ROC-AUC`, `F1@cal_thr`, `Precision@k`, and field-level block-bootstrap 95% CIs (`L2–L4` strictly labeled).
4. Upgrades `platform/src/views/AnomalyDesk.tsx` into a **Maps + Multi-Timeline + Benchmark & CropStress Agent Bridge** workspace, migrates **all 9 `platform/` views** to a flexible GeoJSON / live-CropStress field registry (removing fixed 490-field and METRIC assumptions), and retires legacy `B0`/`B1`/`STS-Net`/`Tiny-CNN-Mamba`/`Time2Agri` slots in favor of `M1–M5`.
