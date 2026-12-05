# Design: cropstress-sensor-timeline-chart-review-ui

## Architectural Context
`cropstress_agent/frontend/` is a SvelteKit 2 + MapLibre app. Three routes embed
`MapView.svelte` (`/expert`, `/workspace`, `/map`) and each keeps its own copy of
the layer list and scene dropdown. Rasters come from
`/api/tiles/{layer}/{date}/{z}/{x}/{y}.png`; `/api/scenes` already returns, per
scene, `sensor`, `date` (composite `YYYY-MM-DD__L30|S30|S1`), `acquisition_date`
and `band_names`. No backend endpoint change is required for B1-B6.

## 1. Shared timeline model (pure TypeScript, unit-tested)
`src/lib/sceneTimeline.ts`
- Input: the `/api/scenes` payload. Output, per data type:
  - `optical`: calendar dates of L30 ∪ S30, ascending; each entry keeps the
    scene keys present that day (`2025-12-30__L30`, `2025-12-30__S30`).
  - `sar`: S1 scene keys, ascending.
- `layersFor(scene)`: a layer is offered when its required names are all in
  `scene.band_names` (verified on the live API: L30 reports `blue, qa, green,
  lst, nir, red, swir1, swir2, ndvi, savi, ndmi, ndwi, evi, msi`; S30 adds
  `nir_narrow, rededge1-3, ndre` and has no `lst`; S1 reports `vh, vv, vh_vv`).
  Required names: `rgb`→red, `false_color`→nir, each index→itself, `lst`→lst,
  `fmask`→qa, `vv`→vv, `vh`→vh, `vh_vv`→vh_vv, `s1_rgb`→vv+vh, `anomaly`→ndvi.
- `nearestScene(type, currentDate)`: same calendar date if present, else the
  nearest date of that type. Used when the data type changes.

## 2. `SceneTimelineControl.svelte`
- Data-type segmented control (optical / SAR), then `<input type="range">` over
  the selected type's dates with the date label under the thumb; keyboard arrows
  step one date. A sensor chip (L30 / S30) appears only when both exist that day.
- The layer control is rendered from `layersFor(currentScene)`; a layer that the
  new scene lacks falls back to the first available one, so no 404 tile is ever
  requested.
- Replaces the three `<select>` blocks. `/workspace` compare-date and preview
  (`/api/preview/{layer}/{date}.png`) use the same model and the selected layer.

## 3. Chart-first evidence
- `/expert` panel order becomes: entity header → date readout → charts →
  collapsed `<details>` for cross-date list, observations-per-date, weather and
  detection tables. The cross-date list is virtualized or paged; it no longer
  renders 996 rows.
- `SeriesChart.svelte`: x position = acquisition time (ms), ticks at year or
  month boundaries; one series per (variable, data type), so S1 dates never
  appear as missing optical observations. Missing markers stay for gaps inside a
  series and QA-invalid points stay excluded from the line.
- `/workspace` and `/map`: on pixel or field selection call the existing
  `/api/inspect/pixel/history` or `/api/inspect/field/history` and render the
  same `SeriesChart` set. Numeric values remain available on hover and in the
  collapsed tables.

## 4. Labeling mode
- `/expert?mode=label` (and a nav entry): the map takes the leading column, a
  sticky annotation panel sits beside the charts, and the form is always visible
  for the inspected pixel, patch or field. Queue candidates open with the date
  and pixel preset.
- `MapView.svelte` gains a `cursor` prop: crosshair in pixel and patch modes.
  The inspected pixel is drawn as a square outline sized by the scene's native
  pixel (transform `a`, `e`) and rotated by `b`/`d`; the fixed `0.00027°` step in
  `expandPatch` is replaced by the same transform.
- Blind mode is unchanged: the timeline control, layer list and charts expose
  observations only, and the region count and anomaly layer stay hidden while
  blind.

## 5. Inspection latency
- Budget: p95 ≤ 5 s for a whole-archive pixel history on the owner's machine,
  measured by a script and recorded with n, date range and commit.
- Candidate implementation (to be chosen in task 4.1): concurrent per-scene reads
  in `inspect_pixel_history` (GDAL releases the GIL), or keeping band datasets
  open in a bounded per-provider cache. Remaining cost after `94272b3` is one
  `rasterio.open` per band read (≈4.8 ms × 3,256 reads) plus first-build
  `get_scene` metadata (≈20 s once per process).
- The UI shows a determinate progress indicator for the duration.

## 6. Copy
`samplingQueueGuidance` (EN/FA) states that candidates are stratified by
detector score and are therefore not a prevalence sample.

## Risks and guards
- **Blindness**: all new controls read scene metadata and observations only. A
  unit test asserts no detection field is referenced by the timeline, layer list
  or chart modules.
- **Honest gaps**: the time-proportional axis must not interpolate across gaps;
  the existing "connect only consecutive valid points" rule is kept.
- **RTL**: slider direction and labels follow `$locale`; Persian copy passes the
  `persian-writing` skill and the i18n parity test.
- **Patch geometry**: pixel outlines use the scene CRS transform; coordinates
  stay WGS84 on the map.
