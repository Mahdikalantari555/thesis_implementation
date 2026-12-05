# Specification: visible-labeling-entry

## Capability: A visible place to label, with selection feedback and honest copy

### REQ-VLE-01: Labeling entry
1. A labeling mode SHALL be reachable from the navigation on every route and by URL.
2. In labeling mode the annotation form SHALL be visible without scrolling past lists or charts, beside the map and the time-series charts.
3. A candidate from the blind sampling queue SHALL open in labeling mode with its date and pixel preset.

### REQ-VLE-02: Pixel selection feedback
1. In pixel and patch modes the map cursor SHALL be a crosshair; the hand cursor over fields SHALL be used only in field mode.
2. The inspected pixel SHALL be outlined on the map with the scene's native pixel footprint (size and rotation from the raster transform).

### REQ-VLE-03: Patch expansion uses the native pixel
1. 3×3 and 5×5 patch expansion SHALL step by the scene's pixel size in the scene CRS, not by a fixed angular step.
2. Each expanded member SHALL resolve to a distinct (row, col) on the current scene grid.

### REQ-VLE-04: Inspection latency is visible and bounded
1. While a pixel or field history is loading, the UI SHALL show a progress indicator.
2. A whole-archive pixel history SHALL complete within p95 ≤ 5 s on the owner's machine; the measurement script, n, date range and commit SHALL be recorded in `reports/`.

### REQ-VLE-05: Honest copy
1. The sampling-queue guidance (EN and FA) SHALL state that candidates are stratified by detector score and are not a prevalence sample; the word "unbiased" SHALL NOT be used for it.
2. Persian copy SHALL follow the `persian-writing` skill and keep EN/FA key parity.
