# Map geometry and cross-date UI change — verification record

Date: 2026-12-02

## Implemented

- `_render_tile()` resizes each scene-image crop into tile-pixel dimensions before
  pasting. The backend test requests z=11–14 tiles, checks the alpha extent against
  the scene/tile intersection (including transparent partial edges), checks for
  holes inside covered pixels, and verifies outside-scene tiles remain transparent.
- `MapView.svelte` exposes a default-visible, EN/FA field-boundary toggle. Its
  session-only shared state changes only the `field-fill` and `field-line` layers.
- Expert Inspection shows per-acquisition QA/cloud values and anomaly-record counts.
  Anomaly Detection groups returned regions by acquisition date while retaining a
  date-filtered map. Missing measurements/API responses remain gaps; zero means the
  API returned no regions for that acquisition. Copy describes statistical records,
  not agronomic diagnoses.

## Software gates executed

- Backend target: `.venv/bin/python -X utf8 -m pytest backend/tests/test_scene_bounds.py -q` — **10 passed**.
- Backend suite: `.venv/bin/python -X utf8 -m pytest backend/tests -q` — **235 passed**.
- Frontend: `npm run check` — **0 errors, 0 warnings** (after SvelteKit generated its
  `.svelte-kit/tsconfig.json`).
- Frontend: `npm test` — **8 tests passed** (EN/FA parity + prose scan).
- Frontend: `npm run build` — **passed**. Existing toolchain warnings included missing
  Svelte exports (`untrack`, `fork`, `settled`) from the installed dependency set and
  an 802 kB chunk-size notice; the build still exited successfully.
- `GEO_ENV=/home/user/thesis_implementation/cropstress_agent/.venv DATA_PROVIDER=mock
  ./scripts/run_all.sh --checks-only` — **passed**, backend suite passed, dataset
  software validation **47 checks: 45 pass, 2 warn, 0 fail**. This run used the
  deterministic mock data, not the real METRIC archive. The warnings were emitted
  in validation JSON under ignored `var/validation/` and are not thesis evidence.

## Visual/runtime gate — not completed

No Chromium/Chrome/Firefox executable is installed in this sandbox, so browser
screenshots and console/page-error records could not be generated or truthfully
verified. The real archive is also outside this sandbox. No mock screenshot has been
substituted for requested real-archive visual evidence. See OpenSpec task 4.1; the
change must not be marked fully applied until that owner-side visual gate is run.

No scientific validation rung is upgraded by these software checks.
