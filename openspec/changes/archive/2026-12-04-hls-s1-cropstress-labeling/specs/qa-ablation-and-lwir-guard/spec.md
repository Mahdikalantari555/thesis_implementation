# Specification: QA Ablation & Thermal (`lwir11`) Quarantine

## Requirements

### REQ-QA-01: HLS v2.0 Bitmask Decoding & Snow Retention
`hls_fmask_v2` SHALL decode uint8 Fmask bits (`bit1` cloud, `bit2` cloud adjacent, `bit3` cloud shadow, `bit4` snow, `bit5` water, `255` nodata) while ignoring AOT bits `6-7`. Bit 4 (snow/ice) SHALL NEVER be masked as invalid in any `qa_filter_mode`.

### REQ-QA-02: Configurable QA Ablation Modes
The pipeline SHALL expose `qa_filter_mode` with three modes:
- `flags_only` (default): mask only fill/nodata (`255`); preserve cloud/adjacent/shadow/snow pixels while reporting flag fractions.
- `strict_cloud`: mask `cloud | cloud_adjacent | cloud_shadow | nodata`.
- `spatial_outlier_cloud`: mask `nodata` and mask `cloud | cloud_adjacent | cloud_shadow` pixels only when their spectral z-score against clear spatial neighbors (`n >= 5`) exceeds threshold.

### REQ-QA-03: Uncalibrated `lwir11` Quarantine
Whenever calibrated `lwir11`/`lst` finite pixel medians fall below `150.0 K`, calibration SHALL set `quarantined=True`, return all-`NaN` arrays, and exclude the band from valid thermal statistics and `lst` exports.
