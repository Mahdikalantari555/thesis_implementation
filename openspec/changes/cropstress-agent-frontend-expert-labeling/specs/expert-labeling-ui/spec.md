# Specification: expert-labeling-ui

## Capability: Expert Inspection and Labeling UI in CropStress Agent

### REQ-ELUI-01: Taxonomy & Color Synchronization
1. `src/lib/api.ts` MUST include color codes and display names for all six core non-causal observable classes:
   - `normal` (`#35d0a5`)
   - `growth_anomaly` (`#fbbf24`)
   - `low_vegetation_activity` (`#fb923c`)
   - `moisture_related_anomaly` (`#38bdf8`)
   - `uncertain` (`#94a3b8`)
   - `nodata` (`#64748b`)
   as well as backwards-compatible fallbacks (`possible_vegetation_stress`, `severe_growth_anomaly`, `not_assessable`).
2. Both English (`en.ts`) and Persian (`fa.ts`) i18n dictionaries MUST define matching `labels.*` translations.

### REQ-ELUI-02: Map Inspected Pixel Visualization
1. In `MapView.svelte`, when `inspectedPixel` has coordinates `[lon, lat]`, a visible map layer MUST render a pin or target circle at that position on top of raster layers and field boundaries.
2. In single pixel mode, clicking on the map MUST update `inspectedPixel` and trigger pixel history loading.

### REQ-ELUI-03: Multi-Pixel Patch Expansion (1×1, 3×3, 5×5)
1. In patch mode, the user MUST be able to choose patch footprint:
   - `1×1`: single pixel (1 coordinate)
   - `3×3`: 9 pixels centered on clicked location
   - `5×5`: 25 pixels centered on clicked location
2. Coordinates MUST be generated with ~30m spatial resolution grid spacing ($0.00027^\circ$).
3. All selected patch coordinates MUST render in `selectedPixelsSrc` with visual point count feedback.

### REQ-ELUI-04: Bi-directional Time Series Interactive Sync
1. In `SeriesChart.svelte`, passing `currentDate` MUST render a vertical marker line indicating the currently inspected scene date on the temporal axis.
2. Clicking on an observation point in `SeriesChart.svelte` MUST dispatch `selectDate` with that point's ISO date string.
3. The parent route `/expert` MUST update `date` upon receiving `selectDate`, immediately causing the raster layer and map overlay to synchronize to that date.
