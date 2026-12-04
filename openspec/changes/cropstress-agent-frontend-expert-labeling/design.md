# Design: cropstress-agent-frontend-expert-labeling

## Architectural Context
`cropstress_agent/frontend/` is a SvelteKit application using MapLibre GL for raster and GeoJSON visualization and pure SVG components (`SeriesChart.svelte`) for timeline inspection. The backend serves raster tiles (`/api/tiles/{layer}/{date}/{z}/{x}/{y}.png`), pixel histories (`/api/inspect/pixel/history`), field boundaries, and annotations.

## Detailed Component Changes

### 1. `src/lib/api.ts`
- Extend `LABEL_COLORS` and `LABEL_TEXT` maps with `low_vegetation_activity`, `moisture_related_anomaly`, and `nodata`.

### 2. `src/lib/i18n/{en,fa}.ts`
- Add translation keys under `labels.*` for `low_vegetation_activity`, `moisture_related_anomaly`, `nodata`.
- Add UI labels for patch selection: `patch1x1`, `patch3x3`, `patch5x5`.

### 3. `src/lib/components/MapView.svelte`
- Add `export let inspectedPixel: { lon: number; lat: number } | null = null;`.
- Add source `inspectedPixelSrc` (`type: 'geojson'`) and layers:
  - `inspected-pixel-pulse`: outer circle ring with radius 10, cyan `#06b6d4`, opacity 0.8, stroke white.
  - `inspected-pixel-dot`: inner dot with radius 4, cyan `#0891b2`.
- Update `syncAll()` to push `inspectedPixel` coordinates to `inspectedPixelSrc`.

### 4. `src/lib/components/SeriesChart.svelte`
- Add `export let currentDate = '';`.
- Compute `currIdx = points.findIndex(p => p.date === currentDate)`.
- If `currIdx >= 0`: render vertical reference line at `x(currIdx)` with dashed stroke `#38bdf8` and an active indicator ring.
- Make points clickable with cursor pointer and dispatch `selectDate` with `p.date`.

### 5. `src/routes/expert/+page.svelte`
- Add `patchSize: '1x1' | '3x3' | '5x5' = '1x1'`.
- In patch mode click handler, expand clicked `[lon, lat]` into $1 \times 1$, $3 \times 3$, or $5 \times 5$ grid coordinates using $\Delta \approx 0.00027^\circ$ step.
- Pass `inspectedPixel={hist?.entity?.type === 'pixel' ? { lon: hist.entity.lon, lat: hist.entity.lat } : null}` to `MapView`.
- Pass `currentDate={date}` to `SeriesChart` and listen for `on:selectDate={(e) => { date = e.detail; }}`.
- Render a compact quick-stats bar above the time series when inspecting a pixel at the active scene date.
