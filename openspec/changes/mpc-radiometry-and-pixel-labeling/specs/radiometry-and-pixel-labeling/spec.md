# radiometry-and-pixel-labeling Specification

## Requirements

### Requirement: Sentinel-1 linear power to dB conversion preserves NoData semantics
When an `S1` scene's `MTL*.json` declares `radiometry.scale = "linear power"` (or equivalent linear unit), the provider SHALL mask `<= 0.0` and declared `output_nodata` / `provider_nodata` to `NaN` first and convert finite positive linear power to decibels (`10 * log10(gamma0)`) with `unit = "db"`, while preserving `zero_is_nodata = False` when source arrays are already in `"db"`.

#### Scenario: Linear power S1 scene converts cleanly to dB
- **WHEN** an `S1` scene has `MTL.json` `radiometry.scale = "linear power"`, `output_nodata = 0.0`, `VV` in `[0.008, 192.4]`, and `VH` in `[0.0009, 7.56]`
- **THEN** `read_band("vv")` returns finite dB values in `[-21, +23]` with `0.0` pixels mapped to `NaN` and `vh_vv` equals `vh_dB - vv_dB`.

### Requirement: Provenance-verified HLS L30 lwir11 recovery with fail-closed quarantine
For HLS L30 scenes where `lwir11` is stored as float scaled by `sr_scale` (`0.0001`) instead of `0.01 °C`, calibration SHALL recover TOA Brightness Temperature in Kelvin via `(raw / sr_scale) * 0.01 + 273.15`, label `physical_quantity = "toa_brightness_temperature"`, and quarantine any resulting median outside `[150 K, 400 K]` to all-`NaN`.

#### Scenario: Sample L30 lwir11 recovers valid TOA brightness temperature
- **WHEN** `lwir11` has float values `[0.1208, 0.1698]` and `MTL.json` declares `product = "L30"` and `sr_scale = 0.0001`
- **THEN** `read_band("lwir11")` returns Kelvin values `[285.23, 290.13]` with `quarantined = False` and `calibration_source = "hls_l30_b10_sr_scale_recovery"`.

#### Scenario: Unrecoverable thermal values stay quarantined
- **WHEN** a thermal band has no recoverable scale provenance and median `< 150 K`
- **THEN** calibration returns all-`NaN` with `quarantined = True`.

### Requirement: Canonical optical grid alignment for cross-sensor fusion
Multi-sensor fusion SHALL align `10 m` Sentinel-1 (averaging in linear power domain before dB conversion) and `29.91 m` L30 rasters onto the canonical `30 m` optical grid without failing on sub-pixel edge differences, while native single-scene inspection preserves native resolution.

### Requirement: Pixel-level multi-pixel labeling and stratified blind queue
`cropstress_agent` SHALL support creating `entity_type = "pixel"` annotations both for single-pixel clicks and multi-pixel polygon/box selections (`POST /api/annotations/batch`), and SHALL provide a stratified blind sampling queue (`GET /api/annotations/sampling-queue`) spanning top anomalies, disagreements, moderate candidates, and low-score controls with detector scores hidden under `blind = true`.
