# Decision Record: MPC Multi-Sensor Workflow, Honest HITL Calibration & Platform Modernization

**Date:** 2026-12-04  
**Status:** Active (Code & Platform implemented; real-archive execution tasks `2.1..2.4` pending owner run)  
**Change:** `openspec/changes/multi-method-anomaly-benchmark-and-desk`

---

## 1. Architectural & Data Transition Decisions

1. **Discontinuation of Legacy METRIC Primary Dependency**
   - The primary analysis and labeling pipeline transitions from the legacy 2013–2026 Landsat/METRIC 490-field archive (`stats.zarr`) to the Microsoft Planetary Computer (MPC) multi-sensor archive (`HLS.L30`, `HLS.S30`, and Sentinel-1 RTC `S1` GRDH, 2020–2025).
   - Temporal UI defaults (`platform/src/views/Temporal.tsx`) no longer default to METRIC `ETa` / `TVDI`, defaulting instead to `ndvi`, `ndmi`, `lst`, and `cwsi` (`ETa` remains an optional auxiliary indicator slot).

2. **Coincident Multi-Sensor Keying & Dynamic ROI Projection**
   - Coincident acquisitions on the same calendar date across distinct sensors are stored under composite keys (`YYYY-MM-DD__L30`, `YYYY-MM-DD__S30`, `YYYY-MM-DD__S1`) rather than overwriting one another.
   - Field boundaries are no longer locked to 490 polygons; the pipeline and `platform` ingest arbitrary field subsets dynamically (e.g., 32 polygons from `Farms_subset.geojson` or live `/api/fields` from `cropstress_agent`).

3. **QA Ablation & Calibrated Thermal Retention**
   - Default QA mode supports `flags_only` (preserving observations flagged in `Fmask` alongside provenance/confidence until visually inspected by the researcher rather than aggressively masking pixels silently), with `strict_fmask` and `none` retained for QA ablation experiments.
   - Landsat `lwir11` thermal observations are retained when finite and quarantined strictly below physical `150 K` (`qa-ablation-and-lwir-guard`).

4. **Multi-Family Phenology-Aware Benchmark & Retirement of Legacy `platform` Model Roster**
   - Retired legacy `platform/src/data/{channels,data}.ts` detector IDs (`b0_calendar`, `b1_dsh`, `b1_cusum`, `masked_transformer`, `gru_ae`, `sts_net`, `tiny_cnn_mamba`, `time2agri`) across selectors, comparisons, and i18n (`en.ts`, `fa.ts`).
   - Replaced with the active 5-slot phenology-aware (`tau in [0, 1]` from Track A–D causal cycle extraction) roster:
     - **M1 (`phenology_robust_z`)**: Statistical stage-conditioned `median + 1.4826 * MAD` robust z-score (`zero-SSL`).
     - **M2 (`isolation_forest`)**: Unsupervised Isolation Forest over phase-normalized multi-sensor residuals and within-field spatial contrast.
     - **M3 (`ssl_temporal_ae`)**: Lightweight self-supervised masked temporal autoencoder trained from scratch on unflagged/normal windows only (`PyTorch` with deterministic NumPy ridge-AE fallback).
     - **M4 (`olmoearth_phase_if`)**: Adapter for frozen `OlmoEarth v1.2 Nano` spatial/context embeddings conditioned by causal phase `tau` + Isolation Forest (`absent` when embeddings are unmounted).
     - **M5 (`hitl_calibrated_meta`)**: Disjoint-field (`cal_fields != eval_fields`) L2 logistic meta-combiner over available M1–M4 pixel scores.

5. **Whole-Timeseries Persistent Farm & Pixel Outputs**
   - Both per-pixel, per-date anomaly scores and whole-timeseries persistent summaries (`persistent_anomaly_rate`, `max_consecutive_flagged`, `persistent_hotspot_pixel_count`, severity integral) are produced by `cropstress_agent/backend/app/detection/benchmark.py` and exposed on `/api/fields/{field_id}/persistent-anomalies`, `/api/benchmark/persistent-farms`, and `/api/export/pixel-anomalies`, rendered in `AnomalyDesk.tsx` (`DeskMap`, `DeskMultiTimelines`, `CropStressBridgePanel`).

6. **Flexible Field Scope Across All 9 `platform` Views**
   - `platform/src/utils/datasetLoader.ts` and `AnalysisContext.tsx` replace static 490-field module imports with reactive dataset state supporting three modes via `DatasetScopeControl.tsx` in the topbar:
     1. **Fallback registry** (bundled polygons, honest `absent` series when bundled series JSON is absent),
     2. **Custom GeoJSON** (e.g., 32-field `Farms_subset.geojson` parsed client-side with Polygon/MultiPolygon centroid, area in ha, and nearest-4 neighbour graph),
     3. **Live CropStress Agent sync** (`GET /api/fields`, `GET /api/scenes`, and `GET /api/fields/{id}/persistent-anomalies`).

---

## 2. Honest End-to-End Status Audit of the 32-Field Workflow

As verified directly against `cropstress_agent/backend/app/detection/benchmark.py`, `scripts/run_mpc_benchmark.py`, and `cropstress_agent/backend/app/api/__init__.py`:

| Workflow Stage | Status | Implementation Evidence & Caveats |
|---|---|---|
| **1. Unsupervised / From-Zero SSL Pixel Scoring (M1–M3)** | **Code complete; NOT yet executed on 32-field archive** | Implemented in `benchmark.py` (`BENCHMARK_METHODS`, lines 39–44) and `scripts/run_mpc_benchmark.py`. Tasks `2.1` (`--smoke`) and `2.2` (full 2020–2025 extract) remain `[ ]` pending local execution in `geo`. |
| **2. Foundation Model M4 (`olmoearth_phase_if`)** | **Adapter implemented; weight runner absent** | `benchmark.py` accepts externally extracted `olmoearth_embeddings` and returns `absent` when unmounted. Local/Colab OlmoEarth v1.2 Nano extraction is not wired into `run_mpc_benchmark.py` yet. |
| **3. Pixel Labeling in `cropstress_agent` UI** | **Human blind queue implemented; LLM auto-labeling NOT implemented** | Blind stratified sampling queue (`/api/annotations/sampling-queue?blind=true`) and pixel batch save (`/api/annotations/batch`) exist. **Automated LLM labeling into ground truth is intentionally absent** (`AGENTS.md` §1–2, §7: model/LLM labels are circular and cannot establish independent L4 ground truth). |
| **4. Final Model Adjustment on Labels (M5 Meta-Calibrator vs. Neural Fine-Tuning)** | **Disjoint Logistic Meta-Calibration implemented; Neural weight fine-tuning NOT implemented** | `calibrate_from_pixel_labels()` (`benchmark.py:750–831`) fits per-method Youden thresholds + L2 `LogisticRegression` meta-weights (`hitl_calibrated_meta`) strictly on `cal_fields`, and `evaluate_on_held_out_labels()` (`benchmark.py:834–926`) computes held-out `eval_fields` `AUC-PR` + 400-rep field-block bootstrap 95% CIs (`L3_pilot` / `L4_blind_pilot`). **End-to-end supervised/DeepSAD fine-tuning of M3/M4 weights on raw pixel trajectories + labels does not exist yet.** |
| **5. Whole-Timeseries Persistent Anomalies on `platform`** | **Implemented** | Rendered in `AnomalyDesk` (`DeskMap` + `DeskMultiTimelines` + `CropStressBridgePanel`); flexible field scope (32-field GeoJSON or live sync) propagates across all 9 `platform` views. |

---

## 3. Anti-Circularity Guardrails (Committee Defense)

- `cal_fields` and `eval_fields` are separated at **field level** (`split_fields_disjoint`, deterministic hash by `field_id`), preventing same-field spatial/pixel autocorrelation leakage between calibration and held-out evaluation.
- Any future LLM-assisted pre-screening in `cropstress_agent` MUST be tagged `provenance: "model_triage"`, kept isolated from `annotations` ground-truth tables, and NEVER passed into `evaluate_on_held_out_labels()`.
- Validation claims remain strictly capped by `benchmark.py:918` (`L2` before independent labels, `L3_pilot` if non-blind, `L4_blind_pilot` only on blind-reviewed disjoint `eval_fields`).
