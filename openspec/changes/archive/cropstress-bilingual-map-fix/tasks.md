# Tasks

## 1. Backend geographic extent

- [x] 1.1 Add a helper that derives WGS84 bounds from `scene.raster.bounds` and `raster.crs` by transforming all four corners with `pyproj` (`always_xy=True`), and returns `null` plus a machine-readable reason when reprojection fails; verify with a unit test using the real `EPSG:32639` extent (`233010, 3428850, 247890, 3443010`) and an `EPSG:4326` scene, asserting longitude/latitude limits and no silent assumption.
- [x] 1.2 Add the WGS84 extent as an additive field in `/api/scenes` (and any scene summary in `/api/overview`) while preserving the original `bounds` and `crs`; verify via an API test that parses the payload for the real archive and checks both representations describe the same extent.

## 2. Map rendering fix

- [x] 2.1 Change `MapView.svelte` to accept the WGS84 extent, use it for raster-source `bounds` and `map.fitBounds`, remove the hardcoded `[8.51, 50.98]` centre, and fall back to field-geometry extent or a neutral world view when scene bounds are absent; verify with `npm run check` and a browser load of `/map` that records zero page/console errors.
- [x] 2.2 Pass the new extent from `routes/map/+page.svelte` and keep the source CRS/ projected bounds visible as provenance text; verify in the browser that the camera frames Khuzestan, the CRS label matches `/api/scenes`, and no `Invalid LngLat latitude` error appears.
- [x] 2.3 Verify the four layers together at a scene-covering zoom: NDVI overlay tile returns HTTP 200 `image/png`, an outside-scene tile returns a transparent PNG, field polygons and anomaly polygons render; verify by reading the tile responses and a browser screenshot under `reports/cropstress-agent/bilingual-map/`.

## 3. Bilingual interface

- [x] 3.1 Create `frontend/src/lib/i18n/{en,fa}.ts` and `index.ts` with a shared typed key set, a writable `locale` persisted in `localStorage`, and `t(key, vars)`; verify with a dictionary-parity unit test (equal keys, no empty values) and a browser check that switching to Persian sets `lang="fa"` and `dir="rtl"` and survives reload.
- [x] 3.2 Convert `+layout.svelte`, navigation, and every route (`/`, `/map`, `/expert`, `/workspace`, `/annotations`, `/history`, `/data-sources`, `/validation`, `/console`, `/memory`, `/settings`) to locale keys, including known backend error codes; verify by a source scan that no authored English prose remains in route/component markup and by opening each route in both locales without missing-key placeholders.
- [x] 3.3 Apply RTL-safe layout with Tailwind logical utilities and add a Vazirmatn-first font stack; verify screenshots at desktop and narrow viewports in `fa` show right-aligned text, on-screen controls, and an unobstructed map canvas.
- [x] 3.4 Translate provenance chips, unit labels, anomaly-vs-diagnosis disclaimers, and validation summaries with scientific meaning preserved; verify by a key-by-key review against `cropstress-scientific-integrity` requirements and a test asserting the synthetic/real and anomaly wording is present in both dictionaries.
- [x] 3.5 Keep `app.html` English-safe for first paint and set `lang`/`dir` reactively from the store; verify a cold load in either locale has no wrong-direction flash and no hydration mismatch in the browser console.

## 4. Verification, evidence, and docs

- [x] 4.1 Run the map and a representative expert route in both `en` and `fa` using the available browser tooling, committing screenshots plus a machine-readable console/page-error record to `reports/cropstress-agent/bilingual-map/`; verify zero errors in both locales and that the same tiles, fields, and anomalies are visible.
- [x] 4.2 Update `cropstress_agent/docs/ARCHITECTURE.md` and `cropstress_agent/README.md` for the scene-bounds field, locale selection, RTL behaviour, and the verification commands; verify every documented command runs as written.
- [x] 4.3 Run the local gates — backend pytest suite, `npm run check`, `npm run build`, and `scripts/run_all.sh --checks-only` — and verify all pass with no NaN/placeholder output and the validation report written under `var/validation/`.

## Workflow follow-up

- Review the artifacts, then apply this change explicitly (`/opsx-apply` or "apply this change") before any production use.
- Archive the change only after the browser evidence and gates above are committed.
