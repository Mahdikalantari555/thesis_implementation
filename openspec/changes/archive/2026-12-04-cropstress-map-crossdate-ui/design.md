# Design

## Context

Reproduced on the real GeoDataEngine archive (`cropstress_scenes`, 5 dates / 490 fields) at HEAD `357e75f`:

1. **Tile-separation bug at higher zoom.** Raster tiles break into isolated squares with transparent gaps above the initial view (zoom 10.6). Root cause: `backend/app/api/__init__.py:2085-2105` converts crop coordinates into *image* pixels (`sx = img.width / canvas_w`) but pastes the unscaled crop into the 256×256 *tile* canvas. At zoom ≥ 11, `sx < 1`, so each tile receives only ~137 px of content with transparent margins. Verified by reading tile PNGs at z=11–14: interior tiles have alpha bounding boxes around 137×136 px instead of spanning the canvas; MapLibre renders them as separated rectangles.
2. **Expert Inspection opens empty.** It shows only the instruction panel until a pixel/field is clicked; no cross-date summary exists.
3. **Anomaly Detection opens on the latest date.** It defaults to `2013-06-03`, which has zero flagged regions, so the page looks empty; dates `2013-03-30` … `2013-05-25` do have flagged regions.
4. **No field-boundary toggle.** There is no control to show/hide field polygons without affecting anomaly or raster layers.

## Goals / Non-Goals

**Goals:**
- Fix tile geometry so raster covers its full canvas at every zoom and stays aligned with field/anomaly vectors.
- Add a localized field-boundary toggle (default visible).
- Add a cross-date overview to Expert Inspection and Anomaly Detection, built only from real API responses; gaps explicit, never invented.
- Keep every provenance/anomaly wording statistical (not stress/diagnosis) in both locales.

**Non-Goals:**
- No change to `/api/tiles` response size/format (still 256×256 PNG); only the placement of content inside changes.
- No new API endpoints, no backend scene data changes.
- No validation-ladder rung upgrades; software checks only.
- No map re-framing, no tile-cache changes, no basemap changes.

## Decisions

1. **Fix `_render_tile` by scaling the crop back to tile pixels.** After cropping `ix0..ix1 × iy0..iy1` from the full-res scene image, resize that crop to `round(256/sx) × round(256/sy)` tile pixels before pasting at `(tx, ty)`. Edge tiles remain partial with transparent margins; outside tiles stay fully transparent. *Alternatives:* render each tile from scratch at tile scale (rejected: throws away the full-res scene cache, slower), or clamp the overlay bounds (rejected: hides data).
2. **Cross-date overview reads existing API data only.** Expert builds one row per date from `/api/scenes` QA state + `/api/anomalies` counts; Anomaly lists all regions grouped by date. No new backend calls. Missing/unmeasurable values shown as explicit gaps. *Alternative:* fetch a dedicated summary endpoint (rejected: adds API surface for data already available).
3. **Field-boundary toggle as a MapLibre HTML control overlaying the map canvas.** Default visible; stores state in a writable store keyed by locale-independent field id; persists within session. *Alternatives:* bind to locale storage (rejected: toggle UI state shouldn't roam across devices), or a legend chip (rejected: a button is clearer for an on/off control).

## Risks / Trade-offs

- **Tile fix changes rendered pixels at higher zoom.** This is the intended correction; the regression test locks alpha coverage at z=11–14.
- **Cross-date overview may list a date with 0 regions.** That is honest, not a defect; the single-date view still shows "none."
- **Field toggle state is in-memory only.** Acceptable for a dashboard; documented as session-scoped.

## Migration Plan

1. Land the tile fix + regression test first (pure backend, no UI change).
2. Add the field-boundary toggle + cross-date panels + i18n keys.
3. Run gates: pytest, svelte-check, frontend tests, build, browser check on both locales.
4. Rollback is per-file; no data migration.

## Open Questions

None. The tile fix is unambiguous, and the owner chose cross-date overviews explicitly.
