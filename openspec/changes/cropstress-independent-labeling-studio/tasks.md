# Tasks: cropstress-independent-labeling-studio

## Code & Specification Tasks
- [x] 1.1 Pre-register OpenSpec change, spec, design, and tasks for Independent Labeling Studio
- [x] 1.2 Update `cropstress_agent/backend/app/annotations/store.py` and `benchmark.py` with expanded taxonomy classes (`low_vegetation_activity`, `moisture_related_anomaly`, `nodata`)
- [x] 1.3 Create pure TypeScript types and utility helpers (`platform/src/utils/labelingTypes.ts`, `platform/src/utils/labelingStorage.ts`) with unit tests
- [x] 1.4 Implement Labeling Studio components:
  - `platform/src/components/labeling/LabelingMap.tsx` (pixel/patch selection, field geometry, multi-indicator layer visualizer)
  - `platform/src/components/labeling/TemporalEvidenceInspector.tsx` (time series, baseline curves, delta stats)
  - `platform/src/components/labeling/TaxonomyEvidenceForm.tsx` (6 primary classes, evidence tags, two-axis status, blind review guard)
  - `platform/src/components/labeling/CriteriaRuleConfig.tsx` (rule presets, threshold configuration, criteria recorder)
  - `platform/src/components/labeling/AnnotationReviewDrawer.tsx` (annotations table, batch delete, CSV & GeoJSON export, backend sync)
- [x] 1.5 Implement `platform/src/views/LabelingStudio.tsx` and integrate into `App.tsx` top-level navigation
- [x] 1.6 Add complete bilingual i18n key set in `platform/src/i18n/en.ts` and `platform/src/i18n/fa.ts` with 100% key parity
- [x] 1.7 Verify unit tests, TypeScript compile (`tsc --noEmit`), Vite production build, linter, and Playwright visual verification

## Owner-Gated Verification Tasks (Must Remain Active)
- [ ] 2.1 Collect initial pilot batch of >= 30 pixel and patch annotations in Labeling Studio across 32 fields under blind review mode
- [ ] 2.2 Sync annotations with `cropstress_agent/backend/var/annotations.sqlite` via `POST /api/annotations/batch`
- [ ] 2.3 Run held-out evaluation using `scripts/run_mpc_benchmark.py --annotations-db ...` to benchmark M1–M5 detectors against independent evidence
