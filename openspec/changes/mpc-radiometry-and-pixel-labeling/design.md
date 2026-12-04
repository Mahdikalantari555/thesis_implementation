# Design: MPC Radiometry Recovery, Canonical Grid Alignment & Pixel-Level Labeling

## 1. Sentinel-1 Linear Power -> dB & NoData Semantics
- `_parse_gde_mtl()` parses optional `"radiometry"` block (`measure`, `scale`, `provider_nodata`, `output_nodata`) and `"sr_scale"` / `"PROCESSING.SR_SCALE"` from `MTL*.json`.
- When a SAR band (`vv`, `vh`) has `radiometry.scale` indicating `"linear"` / `"linear power"` (or declared unit `"gamma0_linear"` / `"linear_power"`):
  1. Mask `raw <= 0` and any declared `output_nodata` (`0.0`) / `provider_nodata` (`-32768.0`) to `NaN` **before** log transform (`-inf` prevention).
  2. Convert `db = 10.0 * np.log10(linear_power)` in `apply_calibration(...)`, setting output `unit="db"`, `calibration_source="mtl_radiometry_linear_to_db"`.
- When a SAR band is *already* in `"db"`, preserve `zero_is_nodata=False` so physical `0.0 dB` backscatter is never dropped.

## 2. HLS L30 `lwir11` TOA Brightness Temperature Recovery
- HLS L30 v2.0 distributes Band 10 (TIRS) as `int16` TOA Brightness Temperature in `0.01 °C`.
- When `product == "hls_l30"` (or L30 metadata) has `float` `lwir11` whose finite median lies in `(0.0, 2.0)` AND `MTL.json` declares `sr_scale` (default `0.0001`, `(0, 0.01)`):
  - Recover `kelvin = (raw / sr_scale) * 0.01 + 273.15`.
  - Record `calibration_source="hls_l30_b10_sr_scale_recovery"`, `physical_quantity="toa_brightness_temperature"`, `assumed_source_scale=0.01`.
- If the resulting Kelvin median falls outside `[150.0, 400.0]`, the existing `< 150 K` / physical-range quarantine triggers fail-closed (`all-NaN`, `quarantined=True`).

## 3. Canonical Multi-Sensor Grid Resampling
- Native pixel inspection (`/api/inspect`, `/api/tiles`) continues to read each scene's native grid (including 10 m S1).
- Multi-sensor fusion (`resampler.py` / `AnomalyEngine`) projects S1 linear-power `gamma0` (`np.power(10.0, db / 10.0)` if already dB, or raw linear power directly!) via bilinear/average resampling onto the canonical 30 m optical grid (`S30` / optical anchor) **before** converting averaged power back to dB, and resamples `29.91 m` L30 scenes to exact `S30` shape/transform when extents overlap.

## 4. Pixel-Level Batch Labeling & Stratified Blind Sampling
- Add `POST /api/annotations/batch` (transactional SQLite insert) accepting a list of resolved `(pixel_row, pixel_col, lon, lat, field_id)` coordinates (e.g., from map box/polygon selection or multi-pixel brush in `cropstress_agent`), assigning `entity_type="pixel"` with shared two-axis blind taxonomy fields.
- Add `GET /api/annotations/sampling-queue` returning stratified candidate pixels (`high_anomaly`, `model_disagreement`, `moderate_candidate`, `low_score_control`), stripping numeric detector scores when `blind=true` so labeling avoids confirmation bias.
- Update `cropstress_agent/frontend/src/routes/expert/+page.svelte` + `MapView.svelte` to support toggling **Single Pixel** vs **Pixel Patch / Polygon Select** mode so the expert can paint/box-select pixels inside a field and submit verified pixel-level labels in one step.
