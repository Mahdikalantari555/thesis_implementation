# Design

## Context

See `proposal.md` for motivation. Observed state on 2026-12-02, commit `1c72bdd`:

- `/api/scenes` reports `raster.crs = "EPSG:32639"` and
  `raster.bounds = [233010, 3428850, 247890, 3443010]` (metres).
- `frontend/src/routes/map/+page.svelte:41` takes `first.raster.bounds` as `sceneBounds`;
  `frontend/src/lib/components/MapView.svelte:45,116` give those metres to a MapLibre
  raster source `bounds` and to `map.fitBounds`. A Playwright run on `/map` records
  `Error: Invalid LngLat latitude value: must be between -90 and 90`, which aborts the
  `load` handler before `ready = true`, so `syncAll()` never sets fields, anomalies,
  or the overlay tiles. The camera also stays at the hardcoded German centre
  `[8.51, 50.98]` (`MapView.svelte:106`).
- The backend already reprojects scene bounds correctly for tile rendering
  (`backend/app/api/__init__.py:2002-2011`, `pyproj` 3.7.2 in the `geo` env), so the
  projection capability exists but is not exposed to the frontend.
- `cropstress_agent/frontend/src/app.html:2` fixes `lang="en"`, and all route and
  component strings are English literals; there is no locale module in this app.
  The separate `platform/` app has its own `i18n/{en,fa}.ts` pattern, which is useful
  as a precedent but is not shared code.

## Goals / Non-Goals

**Goals:**
- One authoritative geographic extent per scene that both the API and map can use.
- A map that renders all four source types in both locales with zero console errors.
- Full authored-string EN/FA parity, correct `lang`/`dir`, RTL-safe layout, and
  Persian orthography using the locally installed Vazirmatn font where available.

**Non-Goals:**
- No change to detection, calibration, QA conventions, thresholds, labels, or the
  validation-ladder claims made by the agent.
- No machine translation of LLM-generated report prose, expert annotations, or
  arbitrary backend exception text; these are shown verbatim with localized framing.
- No new basemap provider or online font dependency; the existing OSM raster source
  stays, and a failed basemap request must not hide the data overlay.

## Decisions

1. **Reproject in the backend, not the browser.** Add a WGS84 extent field to each
   scene's metadata in `/api/scenes` (and `/api/overview` if that payload includes
   scene summaries), computed from `raster.bounds` + `raster.crs` with
   `pyproj.Transformer.from_crs(..., always_xy=True)`. Keep `bounds` and `crs` as
   they are. *Alternative:* add `proj4` to the frontend — rejected because it
   duplicates the projection already used by the tile renderer and adds a runtime
   dependency. When reprojection fails, report `bounds_wgs84: null` and a reason;
   never fall back to "assume already lon/lat" in the metadata payload.
2. **Frontend consumes the geographic extent only for camera/source bounds.**
   `MapView` accepts `sceneBoundsWgs84` and uses it for `fitBounds` and raster-source
   `bounds`. The initial centre becomes a helper derived from that extent, with a
   fallback to the field GeoJSON extent and finally a neutral world view; the German
   hardcoded centre is removed. *Alternative:* clamp/transform UTM in the browser —
   rejected because it would silently misframe data if the CRS changes.
3. **Svelte-native locale store.** Add `frontend/src/lib/i18n/{en,fa}.ts` with a
   shared typed key set, `index.ts` exposing a writable `locale` and `t(key, vars)`
   helper, and persist the choice in `localStorage`. `+layout.svelte` applies
   `document.documentElement.lang/dir` reactively; `app.html` keeps a safe English
   default for first paint. *Alternative:* a route-prefixed `/fa/...` tree — rejected
   because it duplicates every route and breaks deep links used by expert review.
4. **RTL via logical CSS, not duplicated layouts.** Tailwind 3.4 logical utilities
   (`ps-*`, `pe-*`, `ms-*`, `me-*`, `text-start`, `text-end`, `start-*`, `end-*`)
   mirror panels and nav under `dir="rtl"`. MapLibre canvas and tile math stay LTR
   by nature; only chrome/labels are localized. *Alternative:* two sets of templates
   — rejected as a maintenance hazard and likely to diverge.
5. **Text provenance is never translated away.** Synthetic/real chips, proxy vs
   checkpoint wording, units, and "anomaly ≠ diagnosis" statements are treated as
   scientific claims in both dictionaries and checked by a parity test. In Persian
   prose use Persian digits and punctuation; keep exact API values in monospace
   readouts unchanged.

## Risks / Trade-offs

- **WGS84 extent of a rotated raster** → the four transformed corners may not be the
  true axis-aligned extent; mitigate by transforming all four corners and taking
  min/max, and stating that it is an extent, not a reprojected raster.
- **OSM basemap unreachable offline** → data overlay, fields, and anomalies must
  remain visible on the neutral background; basemap failure is reported, not hidden.
- **RTL map chrome overlap** → verify nav/scale/attribution controls at tested
  viewports in both locales; adjust offsets with logical utilities rather than
  duplicating control instances.
- **Locale drift** → a dictionary parity test and a source scan for authored prose
  must fail the build when a key or literal is missing.
- **Stored locale vs URL sharing** → a shared link opens in the recipient's stored
  locale; this is acceptable because the locale choice is a UI preference, not data.

## Migration Plan

1. Add backend bounds payload and tests first; existing clients ignore the new field.
2. Update `MapView`/map route to consume WGS84 bounds; verify in a browser against
   the real five-scene archive and the synthetic demo before touching locale work.
3. Introduce the locale store and dictionaries, then convert routes incrementally,
   verifying each route in both locales.
4. Rebuild the frontend, run the browser verification in `en` and `fa`, commit
   screenshots and console evidence under `reports/`, then update docs.
5. Rollback is independent per layer: revert frontend locale conversion or map
   bounds change separately; the additive API field needs no data migration.

## Open Questions

None that affect the specs, design, or task breakdown. Free-text translation is
explicitly out of scope above, so no unresolved decision is baked into the tasks.
