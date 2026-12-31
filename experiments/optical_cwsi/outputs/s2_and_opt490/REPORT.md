# Zero-ERA5 490-Farm Optimization + Sentinel-2 Cross-Sensor Validation

**Validation rung:** `L2 relative (satellite thermal proxy only; NO field ground truth)` | **ERA5 used:** `False` | **Wall:** `442.27s`
**S2 champion (`Δt=0d`, ZERO 2020–2021 in train):** `pc_opt_h1_lgbm` via `s2_harm_lodo_n8a` (`TVDI RMSE=0.2033`)

## 1. Landsat 489 Farms (Random 1/3×20% 3-seed vs Strict East+Future)

| Model | #F | ms/10k | Rand RMSE | Rand `dense wd` | Strict RMSE | Strict `ρ` | Strict `dense wd` | Strict `Raw ST wd` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `optram_exp_ref` | 2 | 0.44 | 0.314±0.0082 | 0.3924±0.0132 | 0.3281 | 0.5027 | 0.3601 | 0.6362 |
| `opt_poly2_nodoy` | 11 | 1.819 | 0.207±0.0041 | 0.3677±0.0256 | 0.2258 | 0.6184 | 0.2277 | 0.7234 |
| `pc_opt_h1_poly2` | 13 | 1.9207 | 0.1995±0.004 | 0.4507±0.0318 | 0.2148 | 0.6647 | 0.364 | 0.6992 |
| `pc_opt_h1_poly2_a100` | 13 | 1.917 | 0.2038±0.0024 | 0.4402±0.0188 | 0.2158 | 0.6578 | 0.4006 | 0.7083 |
| `pc_opt_h1_pw_poly2` | 13 | 2.7717 | 0.1946±0.0061 | 0.4784±0.0153 | 0.2103 | 0.6812 | 0.4207 | 0.698 |
| `pc_opt_h1_pw_a100` | 13 | 2.7353 | 0.1967±0.0053 | 0.4717±0.0103 | 0.2113 | 0.6787 | 0.422 | 0.7047 |
| `pc_opt_noblue_h1_pw_poly2` | 12 | 2.7543 | 0.195±0.0066 | 0.4707±0.0105 | 0.2105 | 0.6802 | 0.4249 | 0.7024 |
| `pc_opt_nolog_h1_pw_poly2` | 11 | 2.6587 | 0.1966±0.0067 | 0.4661±0.0166 | 0.2117 | 0.6773 | 0.4269 | 0.7001 |
| `pc_opt_noblue_nolog_h1_poly2` | 10 | 1.571 | 0.2032±0.0052 | 0.4146±0.0053 | 0.2164 | 0.6579 | 0.3397 | 0.7119 |
| `pc_opt_h1_lgbm` | 13 | 298.138 | 0.1996±0.0061 | 0.4554±0.011 | 0.2126 | 0.6724 | 0.4256 | 0.6902 |
| `pc_opt_noblue_h1_lgbm` | 12 | 243.7983 | 0.2009±0.0056 | 0.4365±0.0139 | 0.2121 | 0.6731 | 0.4117 | 0.7037 |
| `pc_opt_h1_mlp_np` | 13 | 20.973 | 0.1948±0.0072 | 0.4784±0.0059 | 0.2071 | 0.6963 | 0.4605 | 0.7005 |
| `pc_opt_noblue_h1_mlp_np` | 12 | 19.9547 | 0.1934±0.0068 | 0.4697±0.0058 | 0.208 | 0.6909 | 0.4413 | 0.7123 |

## 2. Dense-Canopy Specialists (`NDVI ≥ 0.50`)

| Model | Rand `TVDI dense RMSE` | Rand `TVDI dense wd` | Rand `Raw ST dense wd` | Strict `Raw ST dense wd` |
|---|---:|---:|---:|---:|
| `dense_spec_poly2_tvdi` | 0.198 | 0.4667 | 0.4175 | 0.4574 |
| `dense_spec_lgbm_tvdi` | 0.2034 | 0.4602 | 0.3707 | 0.4265 |
| `dense_spec_poly2_strank` | 0.2421 | 0.293 | 0.5932 | 0.4877 |
| `dense_spec_lgbm_strank` | 0.2529 | 0.2847 | 0.5929 | 0.4757 |

## 3. Exact `Δt=0d` S2 Cross-Sensor Transfer (`10` dates, `n=4,839`, ZERO 2020–2021 in train)

| Model | Landsat RMSE | S2 raw `n8` RMSE | S2 raw `n8a` RMSE | S2 harm `n8a` RMSE | Landsat `RawST wd` | S2 best `RawST wd` | S2 best `dense wd` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `optram_exp_ref` | 0.3087 | 0.354 | 0.3562 | 0.3058 | 0.5458 | 0.4949 | 0.3385 |
| `opt_poly2_nodoy` | 0.2193 | 0.2919 | 0.284 | 0.2325 | 0.7155 | 0.6107 | 0.3511 |
| `pc_opt_h1_poly2` | 0.2051 | 0.3908 | 0.38 | 0.2286 | 0.708 | 0.5834 | 0.4103 |
| `pc_opt_h1_poly2_a100` | 0.208 | 0.2805 | 0.2789 | 0.2123 | 0.7016 | 0.6218 | 0.4451 |
| `pc_opt_h1_pw_poly2` | 0.2043 | 0.4261 | 0.4282 | 0.2584 | 0.7269 | 0.59 | 0.3012 |
| `pc_opt_h1_pw_a100` | 0.2061 | 0.3723 | 0.3607 | 0.2255 | 0.7284 | 0.6718 | 0.3677 |
| `pc_opt_noblue_h1_pw_poly2` | 0.2043 | 0.3514 | 0.3314 | 0.2244 | 0.7275 | 0.6541 | 0.3551 |
| `pc_opt_h1_lgbm` | 0.2112 | 0.2083 | 0.2081 | 0.2033 | 0.6516 | 0.644 | 0.2905 |
| `pc_opt_noblue_h1_lgbm` | 0.2117 | 0.2091 | 0.2083 | 0.2033 | 0.6524 | 0.653 | 0.3376 |
| `pc_opt_h1_mlp_np` | 0.1995 | 0.2884 | 0.292 | 0.2048 | 0.7025 | 0.6378 | 0.5293 |

## 4. Red-Edge Ablation (LODO CV, West train → East test)

| Setting | Model | RMSE | `RawST wd` (all) | `RawST wd` (dense) |
|---|---|---:|---:|---:|
| `dt=0d` (10d) | `poly2_base` | 0.259 | 0.6636 | 0.3741 |
| `dt=0d` (10d) | `poly2_plus_re` | 0.2732 | 0.6686 | 0.2511 |
| `dt=0d` (10d) | `lgbm_base` | 0.2518 | 0.4754 | 0.3046 |
| `dt=0d` (10d) | `lgbm_plus_re` | 0.2554 | 0.4838 | 0.2754 |
| `dt<=1d` (35d) | `poly2_base` | 0.2267 | 0.5921 | 0.3055 |
| `dt<=1d` (35d) | `poly2_plus_re` | 0.2217 | 0.6085 | 0.2466 |
| `dt<=1d` (35d) | `lgbm_base` | 0.236 | 0.6229 | 0.2371 |
| `dt<=1d` (35d) | `lgbm_plus_re` | 0.2357 | 0.6142 | 0.2354 |
