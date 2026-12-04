# Tasks: cropstress-agent-frontend-expert-labeling

## Tasks
- [x] 1.1 Update `cropstress_agent/frontend/src/lib/api.ts` with `low_vegetation_activity`, `moisture_related_anomaly`, and `nodata` in `LABEL_COLORS` and `LABEL_TEXT`.
- [x] 1.2 Update `cropstress_agent/frontend/src/lib/i18n/{en,fa}.ts` with matching bilingual keys under `labels.*` and patch controls.
- [x] 1.3 Add `inspectedPixel` pin rendering in `cropstress_agent/frontend/src/lib/components/MapView.svelte`.
- [x] 1.4 Enhance `cropstress_agent/frontend/src/lib/components/SeriesChart.svelte` with `currentDate` vertical reference line and clickable `selectDate` dispatch.
- [x] 1.5 Update `cropstress_agent/frontend/src/routes/expert/+page.svelte` with patch mode grid expansion (1×1, 3×3, 5×5), `inspectedPixel` wiring, `selectDate` map synchronization, and at-a-glance date metrics.
- [x] 1.6 Verify `cropstress_agent/frontend` checks via `bun run check` and production build via `bun run build`.

