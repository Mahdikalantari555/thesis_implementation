# Proposal: cropstress-sensor-timeline-chart-review-ui

## Problem & Motivation

Owner report 2026-12-05 after the first session on the real 32-field MPC archive
(`Data/mpc_clear_farms_subset_2020_2025`: 315 L30 + 317 S30 + 364 S1 = 996 scenes):
there is no usable place to label, the time series are shown as numbers instead of
charts, dates are a dropdown, and the layers do not follow the data type. Every
item below was located in code at commit `f1adad5`; nothing here is inferred.

### B1. No visible labeling entry
- The only annotation form is `expert/+page.svelte:1302-1361`, the last block of
  the evidence panel. It renders only after a successful inspect and sits below a
  996-row table, the sampling queue, the charts and four numeric tables.
- `/annotations` (nav "annotation management") lists, filters and revises; it
  does not create labels.
- Blind-queue candidates are collected in a section at `expert/+page.svelte:701`
  that has no "open in labeling mode" path to a chart + form view.

### B2. Time series are numeric-first
- `/expert`: `SeriesChart` is used (`:917`, `:936`, `:973`) but below a
  cross-date table with one `<tr>` per scene, all 996 of them (`:675`), and above
  "observations per date" (`:1048`), weather (`:1100`) and detection tables
  (`:1147`) that print numbers.
- `/workspace` ("anomaly discovery") has no `SeriesChart` import at all. The pixel
  inspector prints the current date's values in a two-column grid
  (`workspace/+page.svelte:401`); the field panel shows area and region count.
- `/map` likewise shows numbers (`map/+page.svelte:276`) with a link to `/expert`.
- `SeriesChart.svelte:41-44` places points by array index, not acquisition time,
  so a 1-day and a 5-month gap get the same width. The pixel timeline also feeds
  all 996 scenes into one series, so an optical chart carries 364 "missing
  observation" markers on S1 dates (`:143-153`) where nothing is missing.

### B3. Dates are a dropdown over all sensors
- `<select>` with one `<option>` per scene: `expert/+page.svelte:595-597`,
  `workspace/+page.svelte:172-178` and `:213-216`, `map/+page.svelte:179`.

### B4. Layers ignore the data type
- Every page offers every layer for every scene (`expert:17-32`, `workspace:8-20`).
  On the real archive this produces guaranteed 404 tiles: `ndvi` on
  `2025-12-30__S1` → 404, `vv` and `lst` on `2025-12-30__S30` → 404 (measured
  against the running API). S1 dates are listed beside optical ones.
- `/workspace` before/after preview is hard-coded to NDVI
  (`workspace/+page.svelte:327`) whatever layer is selected.

### B5. Pixel selection gives no feedback and is slow
- `MapView.svelte:320` sets a hand cursor over fields in every mode, including
  pixel mode; there is no crosshair and no outline of the selected pixel.
- A pixel click is pixel-level in the API (996 observations with row/col), but
  `/api/inspect/pixel/history` took 56 s before commit `94272b3` and 18-23 s
  after it (measured in-process while the live server competed for CPU). With no
  progress indicator this reads as "only field data".
- 3×3 / 5×5 patches are expanded with a fixed `0.00027°` step
  (`expert/+page.svelte:103`), which is 25.8 m in longitude at 31°N and three
  pixels wide on the 10 m S1 grid.

### B6. Copy overstates the sampling design
- `samplingQueueGuidance` (`i18n/en.ts:444`) calls the queue "Unbiased candidate
  pixels" while the strata are defined by detector score (`api/__init__.py:1711`).
  A score-stratified queue is an enriched sample, not an unbiased one.

## Proposed Solution

1. **Sensor-aware timeline control** shared by `/expert`, `/workspace`, `/map`:
   choose the data type (optical / SAR), move with a slider over that type's
   acquisition dates, and offer only the layers the current scene has.
2. **Chart-first evidence**: charts first, numeric tables collapsed on demand;
   `SeriesChart` gets a time-proportional axis and per-sensor series; `/workspace`
   and `/map` get the same pixel/field time-series charts.
3. **Visible labeling entry**: a labeling mode with a sticky annotation panel
   beside the map and charts, a crosshair cursor and pixel outline, and a direct
   path from blind-queue candidates.
4. **Responsive inspection**: a stated latency budget for pixel history and a
   progress indicator.
5. **Honest copy**: the queue guidance describes score stratification.

## Already fixed outside this change (context only)
- `99d2ecb`: the `anomaly` layer rebuilt a cache-less engine per tile request
  and re-warmed all 632 optical scenes; the server's worker pool saturated and
  the browser reported `NetworkError` (the "freeze" the owner saw).
- `94272b3`: field mask cached per raster grid (56 s → 18-23 s per pixel query).
- `f1adad5`: `run_all.sh` starts the frontend dev server.
- Not reproduced: the `NotGeoreferencedWarning` in the owner's terminal. A scan
  of all 996 scenes with warnings promoted to errors found no scene without a
  geotransform and no `field_mask` failure.

## Non-Goals
- Changing detectors, thresholds or the benchmark (M1-M5).
- Any LLM or model output entering the ground-truth annotations.
- Server-side precomputation of per-pixel histories (listed as an open question).
