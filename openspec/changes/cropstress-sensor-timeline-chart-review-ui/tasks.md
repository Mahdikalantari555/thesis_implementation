# Tasks: cropstress-sensor-timeline-chart-review-ui

Status 2026-12-05: PROPOSED, 0/20. Not started. Found by code review on the real
32-field MPC archive; see `proposal.md` for file:line evidence.

## 1. Sensor-aware timeline (REQ-SST-01…06)
- [ ] 1.1 Add pure helper `cropstress_agent/frontend/src/lib/sceneTimeline.ts` (data-type grouping, `layersFor`, `nearestScene`) with a `node:test` suite: 315/317/364 fixture counts, same-day L30+S30 collapse, `nearestScene` ties, layer availability per sensor (S30 has no `lst`, S1 has no optical layer).
- [ ] 1.2 Add `SceneTimelineControl.svelte` (data-type control + range slider + optional L30/S30 chip + layer list from `layersFor`), keyboard stepping and RTL layout.
- [ ] 1.3 Replace the scene `<select>` and full layer list on `/expert` (`+page.svelte:592-597`), `/workspace` (`:172-189`) and `/map` (`:173-179`) with the control; fall back to the first available layer when the scene changes.
- [ ] 1.4 `/workspace`: comparison date from the same model; preview requests `/api/preview/{layer}/{date}.png` with the selected layer (`:327`).
- [ ] 1.5 Verify zero 404 tile requests while stepping through both data types (network log kept in `reports/cropstress-agent/timeline/`).

## 2. Chart-first evidence (REQ-CTE-01…05)
- [ ] 2.1 `/expert`: move charts above all tables; collapse the cross-date list, per-date observations, weather and detection tables; page or virtualize the cross-date list (`:665-693`).
- [ ] 2.2 `SeriesChart.svelte`: time-proportional x axis with year/month ticks; per-(variable, data type) series so S1 dates are not "missing" optical observations (`:41-44`, `:143-153`).
- [ ] 2.3 `/workspace` and `/map`: render `SeriesChart` sets for the selected pixel or field from the existing history endpoints; keep numbers on hover and in collapsed tables.
- [ ] 2.4 Unit tests for the chart point assembly: no interpolation across gaps, QA-invalid excluded, no false missing markers.

## 3. Visible labeling entry (REQ-VLE-01…03, 05)
- [ ] 3.1 Add labeling mode (URL-reachable, nav entry) with the annotation form always visible beside the map and charts; blind-queue candidates open in it with date and pixel preset.
- [ ] 3.2 `MapView.svelte`: crosshair cursor in pixel and patch modes, hand cursor only in field mode (`:320`); inspected pixel outlined with its native footprint from the raster transform.
- [ ] 3.3 Replace the fixed `0.00027°` patch step (`expert/+page.svelte:103`) with the scene's native pixel size; test that 3×3 and 5×5 members map to distinct (row, col) on 30 m and 10 m grids.
- [ ] 3.4 EN/FA copy: queue guidance states score stratification (`i18n/en.ts:444` and `fa.ts`); Persian text through the `persian-writing` skill; `npm test` parity passes.

## 4. Inspection latency (REQ-VLE-04)
- [ ] 4.1 Decide and implement the approach in `inspect_pixel_history` (concurrent per-scene reads, or a bounded open-dataset cache in the provider); record the choice here.
- [ ] 4.2 Add a measurement script and record p50/p95, n, date range and commit in `reports/cropstress-agent/inspection_latency/`; target p95 ≤ 5 s on the owner's machine.
- [ ] 4.3 Progress indicator while a history request is in flight (`/expert`, `/workspace`, `/map`).

## 5. Verification gates
- [ ] 5.1 `cropstress_agent/frontend`: `npm run check` (0 errors), `npm test`, `npm run build`.
- [ ] 5.2 Backend tests covering any touched endpoint: `PYTHONPATH=cropstress_agent/backend /home/mahdi/micromamba/envs/geo/bin/python -X utf8 -m pytest cropstress_agent/backend/tests -q`.
- [ ] 5.3 Browser evidence EN + FA RTL on the real archive, zero console/page errors (no browser installed on this machine; owner runs it).
- [ ] 5.4 Update `openspec/changes/INDEX.md` row to APPLIED and archive.

## Open questions (owner decides before 1.2)
1. **Data-type granularity**: two types (optical = L30 + S30, SAR = S1) as specified, or three (L30 / S30 / S1)? Two is recommended; S30 lacks thermal and L30 lacks red-edge, which the per-scene layer list already handles.
2. **Labeling home**: extend `/expert` with a labeling mode (specified), or a separate `/labeling` route? Extending keeps one inspection code path.
3. **Latency approach** (4.1): concurrent reads change nothing on disk; an open-dataset cache holds file handles. Either meets the budget; the first is the default.
4. **Detection yield on this archive is near zero and is not a UI defect**: the warm-up cache holds 18 regions over 632 dates because a scene has 68 valid 8×8 patches and `MIN_PATCHES = 3` (`engine.py:50`). Until that is revisited, the anomaly layer and region counts on these pages will be almost empty. Should a separate change adjust the detector for small cropped scenes?

## Already fixed (context, not tasks)
- `99d2ecb` anomaly-layer freeze; `94272b3` field-mask cache (pixel history 56 s → 18-23 s); `f1adad5` `run_all.sh` starts the dev server.
