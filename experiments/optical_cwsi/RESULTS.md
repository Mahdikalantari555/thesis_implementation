# Optical CWSI / `oTVDI` — Consolidated Results (Zero-ERA5, 489 Farms + Sentinel-2)

> **Validation rung ceiling:** `L2 relative (satellite thermal proxy only; NO field ground truth)`.
> All results below are benchmarked against satellite thermal proxies (`ST_B10` / `TVDI_scene` / `ST_norm_scene`) and **never** against independent field measurements (soil ECe/moisture, irrigation logs, yield, or field surveys). Do not describe `oTVDI` as field-validated crop water stress.

**Base Git SHA:** `f2c8ad2` | **Python env:** `geo` (3.11.18, CPU only) | **ERA5 used (main 489-farm & S2 pipelines):** `False` (zero ERA5 in features AND zero ERA5 in targets)

---

## 1. Data & Leakage-Control Protocol

| Archive | Coverage | Spatial Grid | QA / Deduplication |
|---|---|---|---|
| **Landsat 8/9 C2 L2** (`Data/Metric/scenes/`) | `599/606` scenes, `2013-03-30 → 2026-09-10`, **`n = 278,524`** farm-date rows | `472 × 496`, `EPSG:32639`, `30 m` (native TIRS thermal: `100 m` cubic-resampled to `30 m`) | QA bits `{0,1,2,3,4,5,7}` excluded; SR in `[-0.05, 1.0]`; ST in `[250, 370] K`; **7 empty/corrupt `lwir11.tif` scenes dropped** (`20130423`, `20140512`, `20160119`, `20161204`, `20221204`, `20230606`, `20251017`); 1-px erosion retains **`489/490`** farms (`R08-46` dropped, `8 px`). |
| **Sentinel-2 L2A** (`Data/s2_output/`) | `96` unique dates, `2020-01-06 → 2021-12-26`, **`n = 46,524`** farm-date rows | `10 m` (`blue, green, red, nir08`) + `20 m` (`nir08a, re05–07, swir16, swir22, scl`) | SCL clear classes `{4, 5, 7}`; duplicate `sentinel_20211226_39RTQ_8T121313` (PB04.00 `+1000` DN offset) dropped; `6T182320` verified `offset=0` (`offsets_nonzero={}`). |
| **Exact `Δt=0d` Overlap** | `10` exact same-day dates (`2020-04-10, 06-29, 07-24, 09-17, 10-12, 12-31, 2021-05-15, 06-09, 08-28, 12-26`), `n = 4,839` QA-paired | Joint Landsat `30 m` + S2 `10m/20m` | `86` S2-only dates (`41,681` rows) + `25` `Δt=±1d` sensitivity dates (`11,562` pairs). |

**Evaluation splits (always paired to expose spatial/temporal leakage optimism):**
- **Random 3-seed (`[42, 137, 2026]`):** random `1/3` farms × random `20%` dates (seed-42 counts: `train=126,772`, `val=22,135`, `test_sp_tm=18,378`).
- **Strict contiguous-block + chronological audit:** `West` (`300` train farms) + `R04/R05` (`40` buffer farms) → unseen `East` blocks (`L02, L04, L06, L08, R01, R02, R03`, **`149` farms, `0% R11` overlap**) × future `20%` dates (`2025-01-02 → 2026-09-10`).
- **Scene targets (zero ERA5):** `TVDI_scene` (edges fitted strictly on `train_field_ids` pixels per date), `ST_norm_scene` (q05..q95 `ST_B10` on train pixels only), and raw within-date `ST_B10` Spearman `ρ`.
- **Zero-leakage `L→S2` transfer:** trained strictly on Landsat years **excluding `2020–2021`** (`train=161,918`, `val=2024` `n=25,344`); `S2→Landsat` affine harmonization fitted strictly **leave-one-date-out (LODO)** on `West-300` train farms of the other `9` exact `Δt=0d` dates.

---

## 2. Landsat 489-Farm Zero-ERA5 Benchmark (2013–2026)

Source artifacts: [`outputs/full490_no_era5/report.json`](outputs/full490_no_era5/report.json), [`outputs/s2_and_opt490/report.json`](outputs/s2_and_opt490/report.json).

| Model | #F | Params | ms/10k | Rand `RMSE` (3-seed) | Rand `dense wd` | Strict `RMSE` | Strict `ρ` | Strict `dense wd` | Strict `Raw ST wd` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `optram_exp_ref` | 2 | 4 | 0.44 | `0.3140±0.0082` | `0.3924±0.0132` | `0.3281` | `0.5027` | `0.3601` | `0.6362` |
| `opt_poly2_nodoy` | 11 | 78 | 1.82 | `0.2070±0.0041` | `0.3677±0.0256` | `0.2258` | `0.6184` | `0.2277` | **`0.7234`** |
| `pc_opt_h1_poly2` (`α=1`, `max\|w\|=1.4956`) | 13 | 105 | 1.92 | `0.1995±0.0040` | `0.4507±0.0318` | `0.2148` | `0.6647` | `0.3640` | `0.6992` |
| `pc_opt_h1_poly2_a100` (`α=100`, `max\|w\|=0.2084`) | 13 | 105 | 1.92 | `0.2038±0.0024` | `0.4402±0.0188` | `0.2158` | `0.6578` | `0.4006` | `0.7083` |
| `pc_opt_h1_pw_poly2` (`NDVI=0.40`, `max\|w\|=0.9492`) | 13 | 210 | 2.77 | `0.1946±0.0061` | `0.4784±0.0153` | `0.2103` | `0.6812` | `0.4207` | `0.6980` |
| `pc_opt_h1_pw_a100` (`α=100`, `max\|w\|=0.3114`) | 13 | 210 | 2.74 | `0.1967±0.0053` | `0.4717±0.0103` | `0.2113` | `0.6787` | `0.4220` | `0.7047` |
| `pc_opt_noblue_h1_pw_poly2` | 12 | 182 | 2.75 | `0.1950±0.0066` | `0.4707±0.0105` | `0.2105` | `0.6802` | `0.4249` | `0.7024` |
| `pc_opt_h1_lgbm` | 13 | — | 298.1 | `0.1996±0.0061` | `0.4554±0.0110` | `0.2126` | `0.6724` | `0.4256` | `0.6902` |
| **`pc_opt_h1_mlp_np`** (pure NumPy) | 13 | 5,121 | 21.0 | `0.1948±0.0072` | **`0.4784±0.0059`** | **`0.2071`** | **`0.6963`** | **`0.4605`** | `0.7005` |
| `pc_opt_noblue_h1_mlp_np` | 12 | 5,057 | 20.0 | **`0.1934±0.0068`** | `0.4697±0.0058` | `0.2080` | `0.6909` | `0.4413` | `0.7123` |

**Key diagnostics (`full490_no_era5`):**
- **Random vs Strict optimism gap:** `RMSE` is `+0.012..+0.019` worse and global `ρ` drops under contiguous East + future holdout; always report both.
- **`ST_norm_scene` contrast trap:** `pc_opt_h1_pw_poly2` reaches `CCC=0.9001±0.0036` and `AUC-PR=0.9312±0.0074` on `ST_norm_scene`, inflated by bare-soil vs canopy thermal contrast. Judge canopy stress on `dense_ge_050` and `Raw ST_B10 wd ρ`.
- **DOY confounding control (`pc_opt_rot_only_poly2`):** pure DOY captures ~85% of the `TVDI_scene` RMSE gain over `opt_poly2_nodoy` (`0.2070 → 0.2007` vs `0.1995` full `H1`).
- **Dense-canopy specialists (`NDVI ≥ 0.50`):** `dense_spec_poly2_strank` achieved the highest `Raw ST dense wd` (`0.5932` rand / `0.4877` strict) at worse `TVDI RMSE=0.2421`.

---

## 3. Zero-Leakage `Landsat → Sentinel-2` Cross-Sensor Transfer (`Δt=0d`)

Source artifact: [`outputs/s2_and_opt490/s2_mlp_upgrade_report.json`](outputs/s2_and_opt490/s2_mlp_upgrade_report.json) (`10` exact `Δt=0d` dates, `n = 4,839`, **ZERO 2020–2021 in train**).

Affine `S2 (nir08a) → Landsat` LODO harmonization (`harm_params_full` fitted on West-300 `Δt=0d` pairs):
`blue: 0.7908x + 0.0005` (**−21% Sen2Cor vs LaSRC shift!**), `green: 0.8760x + 0.0101`, `red: 0.8865x + 0.0111`, `nir08a: 0.9545x + 0.0177`, `swir16: 0.9549x + 0.0059`, `swir22: 0.9324x − 0.0019`.

| Mode | Model | `RMSE` | `CCC` | `ρ` | `wd` | `dense wd` | `RawST wd` | `RawST dense wd` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `s2_raw_n8` (10m) | `pc_opt_h1_mlp_np_3seed` | `0.2831` | `0.4685` | `0.5763` | `0.6398` | `0.3813` | `0.7464` | **`0.5888`** |
| `s2_raw_n8` (10m) | **`pc_opt_noblue_h1_mlp_np_s42`** | **`0.2236`** | **`0.6339`** | **`0.6414`** | **`0.6974`** | **`0.5073`** | `0.7345` | `0.4746` |
| `s2_raw_n8a` (20m) | `pc_opt_h1_lgbm` | `0.2081` | `0.6486` | `0.6413` | `0.6652` | `0.4440` | `0.6917` | `0.3167` |
| `s2_raw_n8a` (20m) | `pc_opt_noblue_h1_mlp_np_3seed` | `0.2358` | `0.6014` | `0.6265` | `0.7063` | `0.5001` | `0.7513` | `0.5559` |
| `s2_harm_lodo_n8a` | `pc_opt_h1_poly2_a100` | `0.2123` | `0.6032` | `0.6436` | `0.6743` | `0.4764` | `0.6218` | `0.4451` |
| `s2_harm_lodo_n8a` | `pc_opt_h1_lgbm` | `0.2033` | `0.6590` | `0.6462` | `0.6671` | `0.4205` | `0.6440` | `0.2905` |
| `s2_harm_lodo_n8a` | `pc_opt_h1_mlp_np_3seed` | `0.2058` | `0.6527` | `0.6413` | `0.6736` | `0.4596` | `0.6425` | **`0.5610`** |
| `s2_harm_lodo_n8a` | `pc_opt_noblue_h1_mlp_np_s42` | **`0.1980`** | **`0.6828`** | `0.6724` | **`0.6980`** | **`0.5014`** | `0.6543` | `0.4543` |
| `s2_harm_lodo_n8a` | **`pc_opt_noblue_h1_mlp_np_3seed`** | **`0.1988`** | **`0.6789`** | **`0.6729`** | **`0.6939`** | **`0.4891`** | **`0.6643`** | `0.4648` |
| `s2_harm_lodo_n8a` | `blend_noblue_mlp3_lgbm` | `0.1986` | `0.6745` | `0.6713` | `0.6911` | `0.4630` | `0.6469` | `0.4275` |

- **Key finding:** Dropping `blue` eliminated the `-21%` cross-sensor shift impact on `MLP-np` — cutting raw `s2_raw_n8` RMSE by **`−0.0595`** (`0.2831 → 0.2236`) and delivering the best harmonized `TVDI` RMSE (`0.1988` 3-seed; `0.1993 ± 0.0013` mean ± std across seeds `[42, 137, 2026]`, `dense RMSE = 0.1984 ± 0.0006`) while outperforming `LGBM` by **`+0.174`** on `RawST dense wd` (`0.4648` vs `0.2905`).
- **Trade-off:** `pc_opt_h1_mlp_np_3seed` (with `blue`) reaches higher `RawST dense wd` (`0.5610` harm; `0.5888` raw `n8`) at slightly worse `RMSE` (`0.2058`) and larger seed variance (`0.5309 ± 0.0587` vs `0.4655 ± 0.0162` for `noBlue`).
- **CPU latency (`ms / 10k rows`):** `Poly2=0.816`, `MLP-np (1-seed)=19.596`, `noBlue MLP-np (3-seed)=58.605`, `LGBM=124.785`.
- **Negative `Δt=±1d` caveat (`25` dates):** Global harmonization fit on `±1d` pairs hurts `RawST wd` (`noBlue MLP-3seed`: `0.6425 → 0.4962`; `RMSE` `0.2403` raw / `0.2256` harm vs `LGBM` `0.2183 / 0.2164`). Always fit harmonization strictly on exact `Δt=0d` pairs.
- **Exported gap-fill dataset (local parquet, not committed):** `96` dates (`46,524` rows) = `10` overlap (`4,843` rows) + **`86` S2-only dates (`41,681` rows)**, `0` NaNs, labelled `model_inference_optical_tvdi_L2_relative`.

---

## 4. Sub-Field Spatial Resolution & Thermal Sharpening Audit (10 × `Δt=0d`)

Source artifact: [`outputs/s2_and_opt490/spatial/spatial_sharpening_report.json`](outputs/s2_and_opt490/spatial/spatial_sharpening_report.json).

1. **Pure-pixel interior geometry (Exp D, 1-px erosion across `490` farms):**
   - `Landsat 30m`: `489/490` farms (`R08-46` lost, `8 px`), `97,322` px, median `203 px/farm`, **`72.56%`** interior area.
   - `S2 20m`: **`490/490`** (`R08-46=29 px`), `246,011` px, median `515 px/farm` (**`2.54×`**), **`81.52%`** interior area.
   - `S2 10m`: **`490/490`** (`R08-46=165 px`), `1,093,899` px, median `2,286 px/farm` (**`11.3×`**), **`90.62%`** interior area.

2. **Within-field Spearman `ρ` vs `ST_B10` (Exp A, `10` exact `Δt=0d` scenes, LODO harm):**

   | Covariate | `dense ≥ 0.50` (`n=2,815`) | `dense` East unseen (`n=873`) | `partial` (`n=542`) | `bare` (`n=1,521`) |
   |---|---:|---:|---:|---:|
   | `S2 NDVI (20m, -sign)` | `0.2676` | `0.2375` | `0.2523` | `0.1961` |
   | `S2 NDMI (20m, -sign)` | `0.3246` | `0.3099` | **`0.4036`** | **`0.4014`** |
   | `S2 Poly2 (α=100)` | `0.4620` | `0.4557` | `0.3165` | `0.2909` |
   | **`S2 oTVDI (noBlue MLP3)`** | **`0.4719`** | **`0.4589`** | `0.3133` | `0.2918` |
   | **`S2 oTVDI (90m blur)`** | **`0.4943`** | **`0.4805`** | `0.3363` | `0.3399` |
   | `Landsat 30m oTVDI` | `0.4892` | `0.4585` | `0.3669` | `0.3521` |

   - Confirmed on **strictly homogeneous dense farms** (`NDVI_q10 ≥ 0.50`, `2020-07-24`, `n=349`, East `106`): `S2 oTVDI=0.5039` (`East: 0.4633`) vs `S2 NDVI=0.3651 (0.3400)` and `S2 NDMI=0.3703 (0.3564)`.
   - On `partial/bare` farms, simple `S2 NDMI` outperforms `oTVDI` within-field.

3. **Simulated `90m → 30m` TsHARP sharpening (Exp B, unseen East `149` farms, negative result):**
   - `B0_unsharpened_bilinear`: **`0.2973 ± 0.1297 K`** (`wf=0.2744 K`)
   - `B1_tsharp_ndvi_L`: `0.3650 ± 0.1887 K` | `B2_tsharp_ndvi_S2`: `0.3692 ± 0.1908 K` | `B3_tsharp_ndmi_S2`: `0.3690 ± 0.1790 K`
   - `B4_tsharp_otvdi_L`: `0.4459 ± 0.2469 K` | `B5_tsharp_otvdi_S2_nb3`: `0.4435 ± 0.2305 K` (beats `B0` in **`0/10`**, `B2` in `1/10`).
   - **Root cause:** Landsat `30m ST_B10` is cubic-resampled from native `100m` TIRS (`true_ST_res_std = 0.218 K` on `2020-07-24`), and blurring `S2 oTVDI` to `90m` *increases* `ρ` (`0.4719 → 0.4943`); global West slope slightly over-amplifies `oTVDI` (`1.28×`). Sub-`100m` thermal sharpening **cannot** be validated with Landsat `ST_B10` (requires UAV/airborne TIR, ECOSTRESS, or `L3 field` data).

4. **Cross-date sub-field persistence (Exp C, dense `NDVI ≥ 0.50`, independent dates `≥25d` apart):**
   - Same-season (`25–80d`) / cross-year (`2020 vs 2021`):
     - `S2 NDVI 10m (<30m HP)`: **`0.6138`** (`99.8%+`) / **`0.4700`** (`100.0%+`)
     - `S2 NDVI 20m (<60m HP)`: **`0.7373`** (`99.7%+`) / **`0.5661`** (`99.2%+`)
     - `S2 NDMI 20m (<60m HP)`: **`0.7034`** (`99.6%+`) / **`0.4875`** (`100.0%+`)
     - `S2 oTVDI 20m (<60m HP)`: `0.1656` (`85.9%+`) / `0.1257` (`79.6%+`)
     - `S2 oTVDI 20m within-field`: `0.2906` (`75.9%+`) vs `L30 oTVDI`: `0.2003` (`68.3%+`) vs `L30 ST_B10`: `0.6904` (`96.6%+`).

---

## 5. Honest Negative Results (Retained for Thesis Rigor)

1. **Red-Edge ablation hurts dense-canopy thermal ranking** (`outputs/s2_and_opt490/report.json`, LODO West→East):
   - `dt=0d` (`10d`): `Poly2` `RMSE 0.2590 → 0.2732`, `RawST dense wd 0.3741 → 0.2511 (−0.123)`; `LGBM` `0.2518 → 0.2554`, `dense wd 0.3046 → 0.2754`.
   - `dt≤1d` (`35d`): `Poly2` `0.2267 → 0.2217`, `dense wd 0.3055 → 0.2466 (−0.059)`; `LGBM` `0.2360 → 0.2357`, `dense wd 0.2371 → 0.2354`.
2. **`Opt-JEPA` temporal encoder did not meaningfully beat random-init or `FoldedPoly2`** (`outputs/v3_r11/jepa_confound_audit.json`, `32`-farm R11 subset, `3` seeds `[42, 137, 2026]`):
   - Causal `cwsi_th`: `pc_opt_h1_poly2` `RMSE=0.2167` (`ρ=0.6763`) vs `jepa_full_opt_ridge` `0.2363±0.0048` (`0.6005±0.0208`) vs **untrained `rand_jepa_opt_ridge`** `0.2434±0.0085` (`0.5792±0.0380`).
   - Bidir `cwsi_th`: `pc_opt_h1_poly2` `RMSE=0.2169` (`ρ=0.6764`) vs `jepa_full_opt_ridge` `0.2267±0.0060` (`0.6465±0.0263`) vs `rand_jepa_opt_ridge` `0.2322±0.0085` (`0.6329±0.0402`) — `<1σ` separation over untrained encoder!
3. **TsHARP `90m → 30m` sharpening against Landsat `ST_B10` loses `0/10` to bilinear unsharpened baseline** (§4.3).
4. **Bare-soil rapid irrigation events:** On fallow Field `ID=0/1` (`L08`, summer 2021 median `NDVI_s2 = 0.120/0.119` vs summer 2020 `0.648/0.586`), `oTVDI` correctly plateaus near `0.9` in summer, but misses abrupt single-date `TVDI=0` drops in Oct 2021 without thermal imagery.

---

## 6. Committed Accuracy Artifacts

- [`outputs/full490_no_era5/REPORT.md`](outputs/full490_no_era5/REPORT.md) & [`outputs/full490_no_era5/report.json`](outputs/full490_no_era5/report.json)
- [`outputs/s2_and_opt490/REPORT.md`](outputs/s2_and_opt490/REPORT.md) & [`outputs/s2_and_opt490/report.json`](outputs/s2_and_opt490/report.json)
- [`outputs/s2_and_opt490/S2_MLP_UPGRADE.md`](outputs/s2_and_opt490/S2_MLP_UPGRADE.md) & [`outputs/s2_and_opt490/s2_mlp_upgrade_report.json`](outputs/s2_and_opt490/s2_mlp_upgrade_report.json)
- [`outputs/s2_and_opt490/spatial/SPATIAL_SHARPENING.md`](outputs/s2_and_opt490/spatial/SPATIAL_SHARPENING.md) & [`outputs/s2_and_opt490/spatial/spatial_sharpening_report.json`](outputs/s2_and_opt490/spatial/spatial_sharpening_report.json)
- [`outputs/v3_r11/jepa_confound_audit.json`](outputs/v3_r11/jepa_confound_audit.json)

Local-only (not committed): Python scripts & tests (`experiments/optical_cwsi/*.py`, `tests/`), `.cache/` (`37 MB`), exported `.parquet` predictions, `.npz`/`.txt` weights, and `.png` figures.
