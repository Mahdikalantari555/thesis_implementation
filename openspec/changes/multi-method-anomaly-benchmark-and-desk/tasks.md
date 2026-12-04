# Tasks: multi-method-anomaly-benchmark-and-desk

## Code & Implementation Tasks
- [x] 1.1 Implement `cropstress_agent/backend/app/detection/benchmark.py` (M1 `phenology_robust_z`, M2 `isolation_forest`, M3 `ssl_temporal_ae`, M4 `olmoearth_phase_if` adapter, whole-timeseries persistent farm & pixel aggregator, disjoint field-split HITL calibration + held-out block-bootstrap evaluation)
- [x] 1.2 Expose API endpoints in `cropstress_agent/backend/app/api/__init__.py` (`/api/benchmark/methods`, `/api/benchmark/pixel-anomalies`, `/api/benchmark/persistent-farms`, `/api/benchmark/calibrate`, `/api/benchmark/evaluate`, `/api/fields/{field_id}/persistent-anomalies`, `/api/export/pixel-anomalies`)
- [x] 1.3 Add `scripts/run_mpc_benchmark.py` with `--smoke` mode, `--qa-mode`, `--train-ssl`, `--use-olmoearth`, `--calibrate-from-db`, `progress.jsonl`, and strict JSON (`allow_nan=False`) output under `reports/mpc_benchmark/`
- [x] 1.4 Build pure TypeScript helpers + `node:test` suite (`platform/src/utils/deskBenchmark.ts` & `deskBenchmark.test.ts`) for persistent farm aggregation, synchronized multi-timeline assembly, and CropStress bridge `absent` normalization
- [x] 1.5 Upgrade `platform/src/components/DeskMap.tsx`, add `DeskMultiTimelines.tsx` + `CropStressBridgePanel.tsx`, and upgrade `platform/src/views/AnomalyDesk.tsx` + `ModelComparison.tsx` with EN/FA i18n parity
- [x] 1.6 Verify frontend builds (`cropstress_agent/frontend` + `platform/`), TypeScript unit tests (`node --test --experimental-strip-types`), `py_compile`, and Playwright visual checks
- [x] 1.7 Modernize all 9 `platform/` views onto flexible GeoJSON / live-CropStress field scope (`platform/src/utils/datasetLoader.ts`, `AnalysisContext.tsx`, `DatasetScopeControl.tsx`), retire legacy `B0`/`B1`/`STS-Net`/`Tiny-CNN-Mamba`/`Time2Agri` model catalog in favor of `M1–M5`, and document decisions + `todo.md`

## Owner-Gated Real-Archive Execution Tasks (Must Remain Active)
- [ ] 2.1 Smoke-test `scripts/run_mpc_benchmark.py --smoke` on 3 sample fields in `geo` env (~1 min) and inspect `reports/mpc_benchmark/smoke_metrics.json`:
  `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scripts/run_mpc_benchmark.py --root /home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025 --smoke --out reports/mpc_benchmark`
- [ ] 2.2 Run full-archive M1–M3 (+ M4 OlmoEarth if weights present) multi-sensor anomaly extraction & persistent farm scoring across all 32 fields / 2020–2025:
  `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scripts/run_mpc_benchmark.py --root /home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025 --qa-mode flags_only --train-ssl --out reports/mpc_benchmark`
- [ ] 2.3 Collect >= 40 blind stratified pixel labels in `cropstress_agent` UI (using `/api/annotations/sampling-queue?blind=true`) across `cal` and `eval` fields
- [ ] 2.4 Run final disjoint HITL calibration + held-out blind evaluation (`AUC-PR`, 95% block-bootstrap CI) and export platform artifacts:
  `/home/mahdi/micromamba/envs/geo/bin/python -X utf8 scripts/run_mpc_benchmark.py --root /home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025 --annotations-db cropstress_agent/backend/var/annotations.sqlite --out reports/mpc_benchmark`
