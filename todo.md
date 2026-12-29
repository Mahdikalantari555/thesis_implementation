# Project To-Do & Open Questions (`thesis_implementation`)

**Last updated:** 2026-12-05  
**Active OpenSpec change:** `openspec/changes/cropstress-independent-labeling-studio`  
**Decision record:** `docs/decisions/2026-12-04_mpc_workflow_and_platform_modernization.md`

---

## 1. Completed Recently (2026-12-04)

- [x] Implemented dedicated **Labeling Studio** workspace (`platform/src/views/LabelingStudio.tsx` + `platform/src/components/labeling/*`) for independent, reproducible, evidence-based pixel & patch sugarcane anomaly labeling.
- [x] Enforced **Blind Review Mode by default**: detector predictions, anomaly scores, and model rankings are strictly hidden to eliminate confirmation bias during annotation, with optional unblind toggle clearly tagging records as non-blind.
- [x] Integrated comprehensive multi-sensor evidence layers:
  - Vegetation (`NDVI`, `SAVI`, `EVI`)
  - Moisture & Surface (`NDMI`, `MSI`, `LST`, `TVDI`)
  - Energy & Water Balance (`ETa`, `ETrF`, `CWSI_ET` where available)
  - Temporal & phenological inspection: historical baseline curve, field mean, inspection date marker, stage $\tau$, and temporal deviation $\Delta$.
  - Honest missing observation rendering (`absent`): missing data is never substituted or interpreted as evidence of stress.
- [x] Standardized 6-class non-causal observable taxonomy (`normal`, `growth_anomaly`, `low_vegetation_activity`, `moisture_related_anomaly`, `uncertain`, `nodata`), 10 supporting evidence tags, two-axis status (`observed_status` + `agronomic_interpretation`), and criteria rule snapshot recording (`rule_id`, version, thresholds, consulted indicators).
- [x] Built review drawer with class counts, filters, criteria snapshot inspector, CSV + GeoJSON export, and live sync with `cropstress_agent` backend (`/api/annotations/batch`).
- [x] Verified full bilingual key parity (`en.ts` / `fa.ts`), 16/16 passing unit tests (`labelingStorage.test.ts`, `datasetLoader.test.ts`, `deskBenchmark.test.ts`), clean build & lint, and headless Playwright visual verification in EN and FA RTL.
- [x] Implemented multi-method phenology-aware pixel benchmark (`M1 phenology_robust_z`, `M2 isolation_forest`, `M3 ssl_temporal_ae`, `M4 olmoearth_phase_if` adapter) and disjoint-field HITL calibration/evaluation (`M5 hitl_calibrated_meta`) in `cropstress_agent/backend/app/detection/benchmark.py` + `scripts/run_mpc_benchmark.py`.
- [x] Added backend endpoints (`/api/benchmark/*`, `/api/fields/{field_id}/persistent-anomalies`, `/api/export/pixel-anomalies`) and upgraded `platform/src/views/AnomalyDesk.tsx` with multi-layer pixel/field maps (`DeskMap`), 3 synchronized timelines (`DeskMultiTimelines`), and live `CropStressBridgePanel`.
- [x] Implemented and verified `cropstress-agent-frontend-expert-labeling` in `cropstress_agent/frontend`:
  - Added inspected pixel pin rendering with cyan pulse ring (`inspected-pixel-pulse` and `inspected-pixel-dot`) in `MapView.svelte`.
  - Added interactive multi-pixel patch expansion modes (`1×1`, `3×3 [9px]`, `5×5 [25px]`) for spatial patch labeling in `/expert`.
  - Added interactive bi-directional date sync in `SeriesChart.svelte` with dashed vertical line at `currentDate` and clickable observation points dispatching `selectDate` to switch map rasters and readouts.
  - Added at-a-glance date metrics banner on inspected pixel (active value, 30-day baseline median, $\Delta$ deviation, QA validity).
  - Aligned 6-class taxonomy colors and bilingual dictionaries (`en.ts` / `fa.ts`), verified with `npm test` (8/8 tests pass), `npm run check` (0 errors, 0 warnings), and `npm run build` (SvelteKit static build exit 0).
- [x] Modernized all 9 `platform/` views onto reactive dataset state (`platform/src/utils/datasetLoader.ts` + `AnalysisContext.tsx` + `DatasetScopeControl.tsx`): supports custom GeoJSON upload (e.g., 32-field `Farms_subset.geojson`), live `cropstress_agent` sync, or fallback registry with zero fabricated `0.000` fallbacks.
- [x] Retired legacy METRIC / `B0`/`B1`/`STS-Net`/`Tiny-CNN-Mamba`/`Time2Agri` catalog in `platform/src/data/{channels,data}.ts` and bilingual dictionaries (`en.ts`, `fa.ts`) in favor of `M1–M5`.
- [x] Verified `platform` build, lint, 9/9 Node unit tests (`datasetLoader.test.ts` + `deskBenchmark.test.ts`), and headless Chromium Round-2 visual verification (EN + FA RTL, 32-field GeoJSON upload, zero console/page errors).

---

## 2. Immediate Owner Execution Queue (Real 32-Field Archive — Local `geo` Env)

These tasks correspond to `openspec/changes/multi-method-anomaly-benchmark-and-desk/tasks.md` (`2.1`–`2.4`) and **must run on the local MPC archive** (`/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025`):

- [ ] **T1 (`2.1`) Smoke-test benchmark script (~1 min, 3 sample fields):**
  ```bash
  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 scripts/run_mpc_benchmark.py \
    --root /home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025 \
    --smoke --out reports/mpc_benchmark
  ```
  Verify `reports/mpc_benchmark/smoke_metrics.json` has finite metrics where computed, explicit `null`/`absent` where uncomputed, zero `NaN`/`Inf`, and complete run manifest fields.

- [ ] **T2 (`2.2`) Full-archive M1–M3 extraction & persistent farm scoring (32 fields, 2020–2025):**
  ```bash
  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 scripts/run_mpc_benchmark.py \
    --root /home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025 \
    --qa-mode flags_only --train-ssl --ssl-epochs 25 --workers 6 \
    --out reports/mpc_benchmark
  ```
  `--workers` only changes speed, not results (parity is unit-tested). `benchmark_metrics.json` must carry the manifest (`git_sha`, `date_range`, `device`, `ssl`, `timings`), and `methods.ssl_temporal_ae.batch` should read `chunked(262144)`.
  Expected on this machine: about 5–6 minutes and a peak near 3 GB (extrapolated from a measured 200-date run: 1640 MB, and the SSL stage measured at full scale: +1860 MB). The first attempt on 2026-12-05 (08:42–09:30, before `mpc-benchmark-runner-long-job-contract`) died in swap without writing output.
  Inspect per-pixel anomaly exports, `persistent_anomaly_rate`, `max_consecutive_flagged`, and QA flag breakdown before proceeding to labeling.

- [ ] **T3 (`2.3`) Collect `>= 40` blind stratified pixel labels in `cropstress_agent` UI:**
  Start `cropstress_agent` pointing at `/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025`, open the blind review queue (`/api/annotations/sampling-queue?blind=true`), and label pixels across both calibration and evaluation field splits (`cal_fields != eval_fields`).

- [ ] **T4 (`2.4`) Run disjoint HITL calibration (`M5`) + held-out blind evaluation:**
  ```bash
  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 scripts/run_mpc_benchmark.py \
    --root /home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025 \
    --qa-mode flags_only --train-ssl --ssl-epochs 25 --workers 6 --resume \
    --annotations-db cropstress_agent/backend/var/annotations.sqlite \
    --out reports/mpc_benchmark
  ```
  Keep the SSL flags identical to T2. Without `--train-ssl` the runner falls back to 12 epochs, so the evaluated M3 would be a different model from the one run in T2, and the same `--out` would overwrite T2's report. `--resume` reuses the T2 extraction cache only when its key (inputs + source fingerprint) matches; otherwise it recomputes and says so in `cache.lookup`.
  Record `AUC-PR`, `ROC-AUC`, `F1@cal_thr`, and 400-rep field-block bootstrap 95% CIs strictly on `eval_fields`, then sync live `cropstress_agent` in `platform` topbar (`DatasetScopeControl`).

---

## 3. Engineering Backlog (Requested Workflow Extensions Not Yet Implemented)

1. **OlmoEarth v1.2 Nano Embedding Extractor (M4 runtime wiring):**
   - `benchmark.py` consumes `olmoearth_embeddings` when passed, but no offline/batch script extracts OlmoEarth v1.2 Nano embeddings over the 32-field HLS+S1 patches yet.
   - Decision needed on whether extraction runs in Colab (`bundle -> Drive -> local`) or CPU-bounded local batches.
2. **True Supervised / DeepSAD Weight Fine-Tuning on `cal_fields` Pixel Labels (beyond M5 logistic meta-calibration):**
   - Currently `calibrate_from_pixel_labels()` fits only thresholds + a 4-weight logistic meta-combiner (`hitl_calibrated_meta`) over frozen M1–M4 scores.
   - Adding a fine-tuned neural head (e.g., semi-supervised DeepSAD / binary fine-tuning head on `ssl_temporal_ae` or OlmoEarth features, trained strictly on `cal_fields` and evaluated strictly on `eval_fields`) is a distinct future OpenSpec change.
3. **Segregated LLM Triage Pre-Screener (Optional):**
   - Must **never** auto-insert ground-truth annotations (`AGENTS.md` §1–2, §7 circularity prohibition).
   - If implemented, store suggestions solely as `provenance: "model_triage"` candidates ranked for human verification inside blind/assisted UI workflows, excluded from `evaluate_on_held_out_labels()`.
4. **Offline Static Export Bridge for `platform` (`export_mpc_to_platform.py`):**
   - Enable exporting benchmark CSV/JSON results directly into bundled `platform` snapshots so all 9 views show full 32-field time series & M1–M5 curves offline without running the FastAPI backend.
5. **Review UI of `cropstress_agent` (sensor-aware timeline, chart-first evidence, visible labeling entry):**
   - Recorded 2026-12-05 as `openspec/changes/cropstress-sensor-timeline-chart-review-ui` (0/20) after the first session on the real archive: date dropdown → data-type-first slider, layers filtered by scene, time series as charts, a visible labeling mode, pixel-history latency budget.
   - Already fixed and committed: anomaly-layer freeze (`99d2ecb`), field-mask cache (`94272b3`), `run_all.sh` starts the dev server (`f1adad5`).
6. **MPC Benchmark Runner Long-Job Contract:**
   - Recorded 2026-12-05 as `openspec/changes/mpc-benchmark-runner-long-job-contract` after the first full-archive run: parallel per-scene extraction, progress with ETA, stage timings, complete report manifest, and `--resume` for `scripts/run_mpc_benchmark.py`.
   - Open there: whether to move `pixel_records` to a columnar/streaming format before any archive larger than the 32-field subset (measured 848 B per record, about 7 GiB at 9.0 M rows).

---

## 4. Open Questions (Awaiting Owner Confirmation Before Building)

1. **Role of the LLM Agent in Labeling:** Should an LLM agent be restricted strictly to *advisory candidate triage / visual inspection notes* (human makes final ground-truth label), or excluded from labeling UI altogether so L4 blindness remains airtight?
2. **Depth of Post-Label Fine-Tuning:** Is post-hoc disjoint logistic meta-calibration (`M5 hitl_calibrated_meta`) + Youden thresholds sufficient for the thesis benchmark against M1–M4, or do you want a separate OpenSpec change for gradient-based DeepSAD/MLP weight fine-tuning on `cal_fields`?
3. **OlmoEarth M4 Target Scope:** Do you already have pre-extracted OlmoEarth v1.2 Nano `.npz`/`.parquet` embeddings for the 32 fields, or should we build a standalone batch extractor script (`scripts/extract_olmoearth_embeddings.py`)?
4. **Per-Field Calibration vs. Evaluation Split Budget:** Across the 32 subset fields (`cal_fraction = 0.4` ≈ 13 `cal_fields` / 19 `eval_fields`), what minimum labeled pixels per stratum (`normal` vs. `stressed`) do you want enforced before M5 calibration activates?

---

## 5. Validation Ladder Status (`AGENTS.md` §2)

| Rung | Criterion | Current Status |
|---|---|---|
| **L1** | Models learn temporal phenology/growth structure | Code ready (`M1–M3` phase-conditioned via causal Track A–D `tau`); run `T1`–`T2` |
| **L2** | Detects controlled/statistical deviations (`FAR` / Youden controlled) | Code ready (`benchmark.py`); pending real-archive metrics |
| **L3** | Generalizes across held-out fields/years (`eval_fields != cal_fields`) | Split harness ready (`split_fields_disjoint`); awaiting run |
| **L4** | Agreement with blind independent agronomic/expert pixel evidence | Queue ready (`T3`); `AUC-PR` + field-block bootstrap CIs awaiting `>= 40` blind labels (`T4`) |
| **L5** | Outperforms simpler baselines (`M1` Robust Z, `M2` IF) on accuracy/efficiency | Awaiting `T4` comparison table (cannot be claimed before `L4`) |

---

## 6. Completed 2026-12-05 — HLS farms-extent zarr (owner-requested scope)

- [x] Built `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr` (zarr v2, 259 MB) from the 315 `L30` + 317 `S30` scenes in `Data/mpc_clear_farms_subset_2020_2025` via `scripts/build_hls_farms_zarr.py`.
- [x] Owner-confirmed clip rule: one rectangular bounding box of all 32 `Farms_subset.geojson` polygons (gaps between boundaries included), buffered by 7 HLS pixels and snapped outwards to the 30 m grid. Result: window `(rows 4:104, cols 2:166)` → `(time, band, 100, 164)`, EPSG:32639; minimum margin 7.11 px (all sides ≥ 7 px).
- [x] Owner-confirmed value rule: reflectance/brightness temperature and raw Fmask stored verbatim; no rescaling, no derived NDVI/NDMI; NaN preserved. `lwir11` has no unit conversion applied (source values as-is).
- [x] Two source pixel grids (30.0 m and 29.9055 m) unified on one canonical 30 m grid; 63 `L30` + 80 `S30` scenes nearest-neighbour resampled (no interpolated values), flagged per scene in `resampled_to_grid`.
- [x] Verified: 632/632 scenes written, zero NaN/non-finite reflectance, 4 source-vs-zarr parity spot checks exact, xarray opens both groups, `.progress.jsonl` and `.build_report.json` committed beside the store.
- [ ] Open: decide whether downstream consumers should read this cube instead of the per-scene GeoTIFF directory; no existing script was switched over.

---

## 7. Open 2026-12-05 — HLS cycle boundaries are NOT validated (owner critique)

Owner review of `PINN/cycles/pngs/field_191_R11-18.png` and
`field_192_R11-16.png` rejected the current SAVI-led boundary interpretation:
a sharp NDVI/SAVI drop can be an **anomaly to preserve**, not a cycle to cut.

Evidence added (spatial check, no labels claimed):
`PINN/cycles/spatial_check.py` + `spatial_check_191_192.{md,parquet,png,json}`,
`spatial_check_191_192_windows.parquet`, `spatial_check_zoom_{191,192}.{parquet,png}`.
- Field 191, 2022-11-01: the dip appears on the same S30 scene in all five
  adjacent farms, then the target recovers within 5–20 days; the real
  asynchronous harvest of neighbours 190/192/234 happens in December. The
  detector boundary is not defensible as a cycle end.
- Field 192, 2021-05-05: the dip is matched by active neighbour 191 and both
  recover by 2021-05-15…05-30; L30 and S30 agree (not a single-sensor artifact).
  Looks like a temporary within-cycle dip, not harvest.

Open questions (surface before any detector/model change):
1. **Architecture**: replace hard cycle segmentation as a prerequisite with
   Soft Phenology + Anomaly Detection — per-date stage probabilities
   `P(Dormant/Greenup/Development/Peak/Senescence/Harvest)`, anomaly as robust
   temporal residual conditioned on those probabilities. Owner's proposed
   components: robust Whittaker, derivative features, Hidden Semi-Markov state
   durations, persistent change-points for harvest, min-duration +
   cumulative-greenness for short cycles, Huber residual for anomalies.
   Durations must come from real sugarcane data / management calendar, not
   arbitrary constants.
2. **Physics loss**: add a robust temporal residual term
   `L_temporal = Σ m_i,t ρ(ΔB_pred − ΔB_obs)` with validity/phenology gate `m`
   and Huber `ρ`; do not smooth away unexpected drops — preserve residuals for
   the stress model.
3. **Decision needed**: do we keep the 2026-12-05 cycle tables at all? They are
   currently only L2 candidate boundaries; no L4 harvest agreement, and the two
   reviewed examples are now contradicted by the spatial evidence above.
4. No detector change, no retraining and no commit has been made on this critique.

## Heuristic phase index — open (2026-12-29)
Registered from biospectra Exp39: `cropstress_agent/backend/app/detection/phase_index.py`,
doc `docs/heuristic-phase-index-fa.md`. Left open for continuation:
- [ ] Non-harvest declines as stress candidates (decline inside growth/peak
  without harvest pattern -> field-visit priority).
- [ ] Complete the signal: meteorology (ERA5), LST and soil indices
  (BSI/salinity/brightness) beside combined cover.
- [ ] Dust-day false-alarm check, smaller injection sweep, ratoon separation.
