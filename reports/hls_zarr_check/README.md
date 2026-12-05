# HLS farms-extent zarr — visual check and out-of-range audit (2026-12-05)

Artifact: `Data/Processed/satellite/hls_farms_subset_2020_2025.zarr`
Builder: `thesis_implementation/scripts/build_hls_farms_zarr.py`

## Images

- `clip_oor_diagnostic.png` — 2×2: L30 2020-01-05 with farm polygons, L30 2025-06-04
  and S30 2024-03-10 with out-of-range pixels ringed in magenta, and the raw
  Fmask bit map for 2025-06-04. Extent is UTM 39N (EPSG:32639); cyan lines are
  the 32 `Farms_subset.geojson` polygons.
- `sample_L30_2020-01-05_RGB.png` — 4× nearest-neighbour enlargement of the
  true-colour clip (164×100 → 656×400 px) for a quick visual check.

## Out-of-[0,1] reflectance values (verbatim from source, not introduced by the build)

| | L30 | S30 |
|---|---|---|
| values outside [0,1] | 651 / 30,996,000 (0.0021%) across 64 scenes | 114 / 51,988,000 (0.0002%) across 12 scenes |
| negative / >1 | 175 / 476 | 31 / 83 |
| bands | swir22 327, swir16 186, blue 124, nir08 7, red 5, green 2 | swir22 83, blue 30, green 1 |
| interior (not window edge) | 631 / 651 | 111 / 114 |
| Fmask cloud/adjacent/shadow bit **set** | 53 / 651 (8.1%) | 52 / 114 (45.6%) |
| Fmask clear of those bits | 598 / 651 (91.9%) | 62 / 114 (54.4%) |

Fmask interpretation (NASA HLS V2.0 bit layout, as implemented in
`GeoDataEngine/src/data_engine/preprocess/cloud_mask.py:365-439`): bits 1/2/3 =
cloud / adjacent / shadow are the bad flags; bits 6-7 are informational AOT
level only. Most out-of-range pixels are labelled clear land with AOT high,
medium or low, or water. A minority coincide with cloud/adjacent/shadow flags,
concentrated in S30 swir22 on 2024-03-10 (41 of 54 values on that date).

Worst dates: L30 2025-06-04 (204 values, all Fmask-clear, swir16/swir22),
L30 2023-08-26 (106, all Fmask-clear), L30 2021-11-23 (81, 51 Fmask-flagged);
S30 2024-03-10 (54, 41 Fmask-flagged), S30 2025-11-05 (26, all Fmask-clear).

Source parity: eight spot checks (both products, exact-grid and resampled
scenes) reproduced the exact stored value from the source GeoTIFF. The values
therefore originate in the source archive; the zarr does not clamp or alter
them, and no synthetic values were introduced.

**Rule in force:** none. The cube preserves source values and raw Fmask bits.
Any downstream masking/clamping must be an explicit, recorded rule; the raw
cube remains the source of truth. Correlation of these pixels with visual
bright urban surfaces at the top-right of the clip is an observation, not a
validated agronomic interpretation.
