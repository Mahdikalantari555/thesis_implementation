# Sentinel-2 (10m/20m) vs Landsat (30m/100m TIRS) Sub-Field Spatial Sharpening Audit

**Validation rung:** `L2 relative (satellite thermal proxy only; NO field ground truth)` | **ERA5 used:** `False` | **Wall:** `168.66s`

> Landsat 8/9 C2 L2 ST_B10 (lwir11.tif) is cubic-resampled to 30m from native 100m TIRS pixels. Therefore Experiment A/B compare against PSF-blurred 100m thermal observations; Experiment C tests cross-date persistence of true 20m/10m optical spatial patterns independent of TIRS blur.

## Exp A — Within-Field Spearman ρ vs `ST_B10` (all 489 farms, 10 exact `Δt=0d` scenes)

| Covariate | `dense_ge_050` (n) | `partial_030_050` (n) | `bare_lt_030` (n) |
|---|---:|---:|---:|
| `s2_ndvi_20m` | 0.2676 (2815) | 0.2523 (542) | 0.1961 (1521) |
| `s2_ndvi_10m` | 0.2851 (2815) | 0.2779 (542) | 0.2494 (1521) |
| `s2_ndmi_20m` | 0.3246 (2815) | 0.4036 (542) | 0.4014 (1521) |
| `s2_poly2_a100` | 0.462 (2815) | 0.3165 (542) | 0.2909 (1479) |
| `s2_noblue_mlp3` | 0.4719 (2815) | 0.3133 (542) | 0.2918 (1520) |
| `s2_noblue_mlp3_p20agg` | 0.4616 (2815) | 0.3142 (542) | 0.295 (1521) |
| `s2_noblue_mlp3_blur90` | 0.4943 (2806) | 0.3363 (541) | 0.3399 (1517) |
| `s2_mlp13_3seed` | 0.4607 (2815) | 0.3004 (542) | 0.2868 (1521) |
| `l30_ndvi` | 0.3046 (2815) | 0.2654 (542) | 0.2208 (1521) |
| `l30_ndmi` | 0.3037 (2815) | 0.3937 (542) | 0.3774 (1521) |
| `l30_noblue_mlp3` | 0.4892 (2815) | 0.3669 (542) | 0.3521 (1521) |

## Exp B — Simulated `90m → 30m` Sharpening (Unseen East, 149 farms, fit strictly on West 300)

| Method | `RMSE (K)` | `MAE (K)` | `Within-field RMSE (K)` | `Dense RMSE (K)` | `Dense WF RMSE (K)` |
|---|---:|---:|---:|---:|---:|
| `B0_unsharpened_bilinear` | 0.2973±0.1297 | 0.2116 | 0.2744 | 0.2908 | 0.2672 |
| `B1_tsharp_ndvi_L` | 0.365±0.1887 | 0.2665 | 0.3488 | 0.3616 | 0.3512 |
| `B2_tsharp_ndvi_S2` | 0.3692±0.1908 | 0.269 | 0.3522 | 0.3586 | 0.3477 |
| `B3_tsharp_ndmi_S2` | 0.369±0.179 | 0.2712 | 0.3535 | 0.3702 | 0.3609 |
| `B4_tsharp_otvdi_L` | 0.4459±0.2469 | 0.3034 | 0.4352 | 0.4505 | 0.4384 |
| `B5_tsharp_otvdi_S2_nb3` | 0.4435±0.2305 | 0.3049 | 0.432 | 0.4241 | 0.4101 |
| `B6_tsharp_otvdi_S2_mlp13` | 0.4449±0.2348 | 0.3085 | 0.4332 | 0.4232 | 0.4095 |
| `B7_tsharp_otvdi_S2_poly2` | 0.4488±0.2602 | 0.3048 | 0.4363 | 0.3881 | 0.3755 |

Win counts (`B5_tsharp_otvdi_S2_nb3`): `0/10` vs B0 unsharpened, `1/10` vs B2 S2-NDVI, `0/10` vs B1 L-NDVI.

## Exp C — Cross-Date Persistence (Dense `NDVI ≥ 0.50`, independent dates)

| Scale | Signal | Same-season `ρ` (n, %+) | Cross-year `ρ` (n, %+) |
|---|---|---:|---:|
| `10m_highpass_lt30m` | `S2_ndvi_10m` | 0.6138 (1315, 99.8%) | 0.47 (250, 100.0%) |
| `20m_highpass_lt60m` | `S2_mlp13_3seed` | 0.1048 (1362, 76.3%) | 0.1136 (250, 78.8%) |
| `20m_highpass_lt60m` | `S2_ndmi` | 0.7034 (1362, 99.6%) | 0.4875 (250, 100.0%) |
| `20m_highpass_lt60m` | `S2_ndvi` | 0.7373 (1362, 99.7%) | 0.5661 (250, 99.2%) |
| `20m_highpass_lt60m` | `S2_noblue_mlp3` | 0.1656 (1362, 85.9%) | 0.1257 (250, 79.6%) |
| `20m_within_field` | `S2_mlp13_3seed` | 0.2229 (1362, 72.9%) | 0.1081 (250, 62.4%) |
| `20m_within_field` | `S2_ndmi` | 0.6897 (1362, 95.6%) | 0.2855 (250, 75.6%) |
| `20m_within_field` | `S2_ndvi` | 0.7793 (1362, 99.0%) | 0.4649 (250, 92.8%) |
| `20m_within_field` | `S2_noblue_mlp3` | 0.2906 (1362, 75.9%) | 0.0901 (250, 58.8%) |
| `30m_within_field` | `L30_l_otvdi` | 0.2003 (1357, 68.3%) | 0.0177 (249, 52.2%) |
| `30m_within_field` | `L30_st_k` | 0.6904 (1357, 96.6%) | 0.3553 (249, 77.1%) |
| `30m_within_field` | `S2_30m_otvdi` | 0.3043 (1357, 74.2%) | 0.0686 (249, 57.4%) |

## Exp D — Pure-Pixel Interior Geometry (1-px erosion across 490 farms)

| Sensor Grid | Retained ≥20 px | Total Eroded px | Median px/farm | Area Retained (%) | `R08-46` px |
|---|---:|---:|---:|---:|---:|
| `landsat_30m` | 489/490 | 97,322 | 203 | 72.56% | 8 |
| `s2_20m` | 490/490 | 246,011 | 515 | 81.52% | 29 |
| `s2_10m` | 490/490 | 1,093,899 | 2286 | 90.62% | 165 |
