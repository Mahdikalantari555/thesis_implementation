# Proposal: cropstress-agent-frontend-expert-labeling

## Problem & Motivation
In `cropstress_agent/frontend/`, the Expert Inspection workspace (`/expert`) provides tools for inspecting pixel and field histories, but has key usability and scientific integrity limitations that hinder accurate and efficient manual labeling:
1. **Taxonomy & Color Desynchronization**: The frontend `LABEL_COLORS` and `LABEL_TEXT` in `src/lib/api.ts` and i18n dictionaries (`en.ts`, `fa.ts`) only include legacy labels and omit the 3 newly standardized non-causal classes: `low_vegetation_activity`, `moisture_related_anomaly`, and `nodata`.
2. **Missing Inspected Pixel Map Pin**: In single-pixel mode (`mode === 'pixel'`), clicking on the map or navigating from the queue loads history, but does not display a glowing, unambiguous pin/marker on the exact coordinate on the MapLibre canvas, leaving the user unsure which pixel was selected.
3. **Patch Generation Tooling**: In `mode === 'patch'`, the user must click each pixel one-by-one with no 1×1, 3×3, or 5×5 spatial grid expansion, making batch annotation of crop patches tedious.
4. **Interactive Timeline Inspection**: `SeriesChart.svelte` displays line charts and missing observation markers, but does not indicate the currently viewed scene date (`date`) with a vertical reference line or marker, nor does clicking an observation point in the chart switch the map to that date.
5. **Observation Summary at Inspected Date**: The user cannot quickly see the exact value, historical 30-day baseline median, and temporal deviation $\Delta$ for the selected pixel at the active scene date without hunting through tabular rows.

## Proposed Solution
1. **Synchronize Taxonomy**:
   - Update `LABEL_COLORS`, `LABEL_TEXT`, and `labels.*` translations in `en.ts` and `fa.ts` to include `low_vegetation_activity`, `moisture_related_anomaly`, and `nodata` alongside `normal`, `growth_anomaly`, and `uncertain`.
2. **Interactive Pixel Pin & Visual Feedback in `MapView.svelte`**:
   - Add `inspectedPixel: { lon: number; lat: number } | null` prop to `MapView.svelte`.
   - Add GeoJSON source `inspectedPixelSrc` with a pulsing target ring (`#06b6d4`, width 3, halo `#ffffff`) so the inspected point is immediately visible.
3. **Patch Selection Modes (1×1, 3×3, 5×5)**:
   - Add patch size selection buttons (`1×1`, `3×3 (9px)`, `5×5 (25px)`) in `/expert`.
   - Clicking the map in patch mode generates the full $k \times k$ grid (using ~30m spatial step derived from raster affine or $\sim 0.00027^\circ$) and registers them into `selectedPixels`.
4. **Bi-directional Time-Series Synchronization**:
   - Add `currentDate` prop to `SeriesChart.svelte` with a dashed vertical line and active point highlight.
   - Dispatch `selectDate` on clicking any point in the SVG chart so clicking a date switches the scene date across map layers and data readouts.
5. **At-a-Glance Inspection Stats**:
   - Add an at-a-glance evidence strip showing: Value at Date, Baseline Median, Temporal $\Delta$, and QA status for the currently selected index (e.g. NDVI, NDMI, LST).

## Non-Goals
- Altering the backend API endpoints or database schema (which already support batch creation, blind reviews, and expanded labels).
- Generating synthetic or simulated pixel points.
