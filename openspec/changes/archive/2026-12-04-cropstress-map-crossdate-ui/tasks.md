# Tasks

## 1. Tile geometry fix (backend)

- [x] 1.1 Fix `_render_tile` in `backend/app/api/__init__.py:2085-2105` so the scene-image crop is scaled back to tile pixels (256/sx × 256/sy) before being pasted into the 256×256 tile canvas; verify edge tiles stay partial/transparent and outside tiles stay fully transparent.
- [x] 1.2 Add a backend regression test that requests scene tile PNGs at z=11–14, checks alpha against the exact scene/tile intersection with no transparent holes, and checks outside-scene tiles are fully transparent; this guards against the unscaled-crop regression. The small deterministic fixture has no fully interior z=11 tile, so the test asserts correct full/partial intersection geometry rather than requiring every tile to be opaque edge-to-edge.

## 2. Field-boundary toggle (frontend)

- [x] 2.1 Add a localized button in `MapView.svelte` that toggles `field-fill`/`field-line` layer visibility without affecting raster, anomaly, or basemap layers; default visible; persist state within the session.
- [x] 2.2 Add EN/FA keys for the toggle label/title; verify the no-hardcoded-prose test still passes and set RTL direction on the Persian control. Visual confirmation remains part of blocked browser task 4.1.
- [x] 2.3 Wire the toggle into `map/+page.svelte`, `expert/+page.svelte`, and `workspace/+page.svelte` so all map instances share the control (shared `MapView` implementation).

## 3. Cross-date overview (frontend)

- [x] 3.1 Add a cross-date summary panel to Expert Inspection (`expert/+page.svelte`) showing one row per acquired date with QA/cloud state and anomaly-region count, sourced from `/api/scenes` + `/api/anomalies` only; missing/unmeasurable values shown as explicit gaps; click-to-inspect guidance retained; statistical wording only (not stress/diagnosis).
- [x] 3.2 Add a cross-date anomaly list to Anomaly Detection (`workspace/+page.svelte`) grouping all regions by acquisition date on first load; keep the single-date map view filterable by date; show "no regions" honestly when a date has none.
- [x] 3.3 Verify both panels in EN and FA with the i18n parity test and the no-hardcoded-prose test.

## 4. Evidence and gates

- [ ] 4.1 Add browser screenshots + console/page-error records for map (z=11–14), expert cross-date panel, anomaly cross-date list, and field toggle off/on in both locales to `reports/cropstress-agent/map-crossdate/`; verify zero console errors and no separated raster squares. **Blocked:** no browser executable is installed in this sandbox; real-archive visual verification is also unavailable here. No substitute or synthetic screenshots were created.
- [x] 4.2 Run the full software gate: backend pytest suite (235 passed), `npm run check`, frontend tests (8 passed), `npm run build`, and `run_all.sh --checks-only` (47 validation checks: 45 pass, 2 warn, 0 fail). Browser runtime verification remains tracked separately in 4.1.
- [ ] 4.3 Update `openspec/changes/INDEX.md` row to `APPLIED` with the change description once the above are committed. **Open pending 4.1 browser evidence.**
