# Specification: sensor-aware-scene-timeline

## Capability: Sensor-aware scene timeline and layer selection

### REQ-SST-01: Data type is chosen before the date
1. The timeline control on `/expert`, `/workspace` and `/map` SHALL present the data types `optical` (HLS L30 + S30) and `sar` (Sentinel-1) before any date can be chosen.
2. The date control SHALL be a slider over the acquisition dates of the selected data type, sorted ascending, and SHALL NOT be a `<select>` of scene keys.
3. Slider movement SHALL be possible with the keyboard, one acquisition date per step.

### REQ-SST-02: Optical dates are calendar dates
1. An optical slider position SHALL be one calendar date, even when L30 and S30 were both acquired that day.
2. When both sensors exist for the selected date the control SHALL offer a sensor choice (`L30` / `S30`); otherwise the available scene is used.

### REQ-SST-03: Layers follow the current scene
1. The layer control SHALL list only layers whose required band names are all present in the current scene's `band_names` (as returned by `/api/scenes`).
2. When the scene changes and the active layer is no longer available, the control SHALL switch to the first available layer and state that it switched.
3. No request SHALL be made to `/api/tiles/...` for a (layer, scene) pair the scene does not support.

### REQ-SST-04: Changing the data type keeps the nearest date
1. Switching data type SHALL select the scene of the new type with the same calendar date as the current one, or the nearest earlier date, or else the nearest later date.

### REQ-SST-05: Workspace comparison follows the selection
1. The `/workspace` before/after preview SHALL request `/api/preview/{layer}/{date}.png` with the currently selected layer, not a hard-coded one.
2. The comparison date SHALL be chosen from the same timeline model as the current date.

### REQ-SST-06: Blindness is preserved
1. The timeline control, the layer list and the sensor choice SHALL read only scene metadata and observations; while blind mode is active they SHALL NOT display detector scores, region counts or the anomaly layer.
