# Optical CWSI — Zero-ERA5 Full 490-Farm Run (2013–2026)

**Validation rung:** `L2 relative (satellite thermal proxy only; NO field ground truth)`
**ERA5 used:** `False` (zero ERA5 in features AND zero ERA5 in targets)
**Git SHA:** `f2c8ad2` | **Seeds:** `[42, 137, 2026]` | **Wall:** `1288.83s`
**Archive:** `489/490` farms × `599` scenes (`2013-03-30` → `2026-09-10`), `n=278,524` farm-date rows
**Seed-42 split counts:** train=`126,772`, val=`22,135`, test_sp_only=`74,475`, test_tm_only=`36,764`, **test_sp_tm=`18,378`**

> **Leakage note:** Random 1/3 farms × random 20% dates suffers from spatial adjacency and ±8-day temporal autocorrelation leakage. Both the requested random 3-seed summary AND a strict contiguous-block (`L02,L04,L06,L08,R01,R02,R03`, 0% R11 overlap, `R04,R05` buffer) + future-20% chronological check are reported side by side below.
> **Target circularity & contrast notes (§8):** `TVDI_scene` removes linear canopy-cover (`NDVI`) thermal slope per date, so it avoids scoring bare soil as stressed, but uses `NDVI` inside the target (mild circularity with optical models seeing `NDVI`). `ST_norm_scene` removes optical bands from the target completely, so global `ρ`/`AUC-PR` are inflated by bare-soil vs canopy thermal contrast — judge canopy water-stress sensitivity primarily on **`dense_ndvi_ge_050`** and **`active_dense`** slices plus **raw `ST_B10` within-date `ρ`**.

## 1. Primary Holdout — Random 1/3 Farms × 20% Dates (3 Seeds, Mean ± Std, Target: `TVDI_scene`)

| Model | #F | Params | RMSE | CCC | ρ (all) | ρ (dense) | `wd ρ` (TVDI) | `AUC-PR` | Raw `ST_B10 wd ρ` | ms/10k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `optram_exp_ref` | 2 | 4 | 0.314±0.0082 | 0.3835±0.026 | 0.511±0.0269 | 0.2396±0.0075 | 0.5447±0.0065 | 0.4643±0.0125 | 0.58±0.0058 | — |
| `opt_linear_nodoy` | 11 | 12 | 0.2222±0.006 | 0.5604±0.0221 | 0.5791±0.0162 | 0.2295±0.0283 | 0.6635±0.0163 | 0.6993±0.0164 | 0.6715±0.0225 | 0.677 |
| `opt_poly2_nodoy` | 11 | 78 | 0.207±0.0041 | 0.6454±0.0117 | 0.6611±0.0126 | 0.35±0.0199 | 0.6524±0.0198 | 0.7053±0.019 | 0.7148±0.0188 | 1.5077 |
| `pc_opt_rot_only_poly2` | 13 | 100 | 0.2007±0.0044 | 0.6741±0.0108 | 0.686±0.0065 | 0.4053±0.0305 | 0.6885±0.0138 | 0.7335±0.03 | 0.6957±0.0149 | 1.3457 |
| `pc_opt_h1_poly2` | 13 | 105 | 0.1995±0.004 | 0.6789±0.009 | 0.6914±0.008 | 0.4156±0.0317 | 0.7012±0.0135 | 0.736±0.0302 | 0.6839±0.0165 | 1.3987 |
| `pc_opt_h1_pw_poly2` | 13 | 210 | 0.1946±0.0061 | 0.6992±0.0153 | 0.706±0.0021 | 0.4413±0.0247 | 0.714±0.0051 | 0.752±0.0262 | 0.6759±0.0185 | 2.645 |
| `pc_opt_all17_h1_poly2` | 19 | 210 | 0.1956±0.0057 | 0.6951±0.0143 | 0.7012±0.0043 | 0.4186±0.03 | 0.7065±0.0055 | 0.7415±0.0345 | 0.6765±0.0077 | 2.0467 |

## 2. Zero-Optical-in-Target Check — Target: `ST_norm_scene` (Random 1/3 × 20%, 3 Seeds)

| Model | RMSE | CCC | ρ (all) | ρ (dense) | `wd ρ` (`ST_norm`) | `AUC-PR` | Raw `ST_B10 wd ρ` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `opt_linear_nodoy` | 0.1509±0.0039 | 0.86±0.0074 | 0.7425±0.0112 | 0.1884±0.0103 | 0.7183±0.0299 | 0.9085±0.0061 | 0.7088±0.0289 |
| `opt_poly2_nodoy` | 0.1354±0.0026 | 0.8921±0.0028 | 0.8057±0.0151 | 0.4425±0.026 | 0.7806±0.0084 | 0.9264±0.0042 | 0.7729±0.0085 |
| `pc_opt_rot_only_poly2` | 0.1339±0.0011 | 0.895±0.002 | 0.8168±0.0113 | 0.4873±0.0166 | 0.7967±0.0165 | 0.9291±0.001 | 0.7828±0.0105 |
| `pc_opt_h1_poly2` | 0.1322±0.0025 | 0.8981±0.0039 | 0.8217±0.0109 | 0.5082±0.0292 | 0.8116±0.0071 | 0.9315±0.0036 | 0.8056±0.0085 |
| `pc_opt_h1_pw_poly2` | 0.1317±0.0022 | 0.9001±0.0036 | 0.823±0.0105 | 0.5185±0.0259 | 0.8194±0.0118 | 0.9312±0.0074 | 0.815±0.0124 |
| `pc_opt_all17_h1_poly2` | 0.1283±0.0031 | 0.9052±0.0038 | 0.825±0.0115 | 0.5118±0.0261 | 0.8142±0.0043 | 0.9365±0.003 | 0.8075±0.0049 |

## 3. Strict Leakage Audit — Contiguous East Blocks (`0% R11`, `n=149` farms) × Future Dates (`2025-01-02` → `2026-09-10`, Target: `TVDI_scene`)

| Model | RMSE | CCC | ρ (all) | ρ (dense) | `wd ρ` (TVDI) | Raw `ST_B10 wd ρ` | Raw `ST_B10 dense wd ρ` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `optram_exp_ref` | 0.3281 | 0.3562 | 0.5027 | 0.1388 | 0.6015 | 0.6362 | 0.3885 |
| `opt_linear_nodoy` | 0.233 | 0.5539 | 0.572 | 0.1343 | 0.6445 | 0.7063 | 0.3134 |
| `opt_poly2_nodoy` | 0.2258 | 0.602 | 0.6184 | 0.2087 | 0.5873 | 0.7234 | 0.4787 |
| `pc_opt_rot_only_poly2` | 0.2169 | 0.6596 | 0.6523 | 0.2933 | 0.6569 | 0.6966 | 0.4637 |
| `pc_opt_h1_poly2` | 0.2148 | 0.6687 | 0.6647 | 0.3228 | 0.6679 | 0.6992 | 0.4557 |
| `pc_opt_h1_pw_poly2` | 0.2103 | 0.685 | 0.6812 | 0.3541 | 0.6882 | 0.698 | 0.454 |
| `pc_opt_all17_h1_poly2` | 0.2116 | 0.6786 | 0.676 | 0.3285 | 0.6654 | 0.6925 | 0.4091 |

## 4. Figures

- `fig1_random_vs_strict_tvdi.png`
- `fig2_tvdi_vs_stnorm_490.png`
