# Physics-Guided Hybrid Neural Network for Sugarcane Growth Anomaly Detection

Isolated research study implementing **Option 2 (Radiation Interception / RUE Canopy Growth ODE)** coupled with a lightweight **Physics-Guided Residual GRU** across both strictly **causal** (primary) and **retrospective** (offline comparator) protocols.

OpenSpec change: [`physics-guided-hybrid-growth-ad`](../openspec/changes/physics-guided-hybrid-growth-ad/proposal.md)  
Code package: `src/ssl_anomaly/physics_hybrid/`  
CLI entry point: `scripts/run_physics_hybrid_study.py`

---

## 1. Scientific Formulation

### 1.1 Branch A — Daily Radiation Interception / RUE Canopy Growth Model (Option 2 Primary)

For each crop cycle anchored at harvest/planting start date $t_{\text{start}} \le t$, daily meteorological drivers from `Data/Processed/weather/weather_shared.parquet` are integrated forward day-by-day on $d \in [t_{\text{start}}, t]$:

1. **Thermal time (Growing Degree Days):**
   $$GDD_d = \operatorname{clip}(T_{\text{mean}, d} - T_b,\; 0,\; T_{\text{cap}} - T_b), \qquad GDD_{\text{cum}}(t) = \sum_{d=t_{\text{start}}}^{t} GDD_d$$
   with sugarcane cardinal thresholds $T_b = 12^\circ\text{C}$, $T_{\text{opt}} = 30^\circ\text{C}$, $T_{\max} = 42^\circ\text{C}$, $T_{\text{cap}} = 36^\circ\text{C}$.
2. **Intercepted Photosynthetically Active Radiation ($\text{APAR}$):**
   $$PAR_d = 0.48 \times R_{s,d}\;(\text{MJ m}^{-2}\text{ d}^{-1}), \qquad fPAR(V_d) = \operatorname{clip}(\alpha_{f} V_d + \beta_{f},\; 0.02,\; 0.95)$$
3. **Environmental scalars:**
   - Cardinal temperature scalar $f_T(T_d) \in [0, 1]$ (Yan & Hunt beta response peaking at $T_{\text{opt}}$).
   - Vapour-pressure deficit scalar $f_W(VPD_d) = \bigl(1 + k_{\text{vpd}} \max(0, VPD_d - 1.2)\bigr)^{-1}$.
   - Thermal maturation/senescence gate $g_{\text{sen}}(GDD_{\text{cum}}) = \sigma\!\bigl((GDD_{\text{cum}} - GDD_{\text{sen}}) / s_{\text{sen}}\bigr)$.
4. **Daily canopy trajectory update ($V_d \equiv NDVI_{\text{phys}, d}$):**
   $$V_{d+1} = \operatorname{clip}\!\Bigl(V_d + \varepsilon_{\text{rue}}\, fPAR(V_d)\, PAR_d\, f_T(T_d)\, f_W(VPD_d)\Bigl(1 - \frac{V_d}{V_{\max}}\Bigr) - \gamma_{\text{sen}}\, g_{\text{sen}}\bigl(GDD_{\text{cum}}(d)\bigr)(V_d - V_{\min}),\; V_{\min},\; V_{\max}\Bigr)$$

**Contamination-resistant fitting:** The 7 physiological parameters $(V_{\min}, V_{\max}, \varepsilon_{\text{rue}}, k_{\text{vpd}}, \gamma_{\text{sen}}, GDD_{\text{sen}}, s_{\text{sen}})$ are estimated strictly on **non-censored training cycles** via two-pass Huber non-linear least squares (`scipy.optimize.least_squares`), trimming the top $15\%$ highest-RMSE cycles after pass 1 so unlabeled historical anomalies do not distort the reference growth trajectory. A 5-parameter double-logistic **Piecewise GDD–NDVI** curve (`E3_physical_gdd_curve`) is fitted alongside as an Option-1 reference comparator.

### 1.2 Branch B — Lightweight Neural Residual Learner (`Causal` vs `Retrospective`)

$$\widehat{NDVI}_{f,t} = NDVI_{\text{phys}}(f,t) + f_\theta(X_{f, \le t})$$

- **Anti-circularity invariant:** Neither `LST`, `ETa`, nor `CWSI` enters Branch A or Branch B inputs or targets. Only optical vegetation/moisture indices (`NDVI`, `SAVI`, `NDMI`) and district meteorology (`T`, `PAR`, `Precipitation`, `VPD`) are used.
- **Causal protocol (`operational: true`, primary):** Unidirectional 1-layer GRU (`d_model=32`) where step $t$ sees meteorological/physical states up to `date[t]` and optical observations strictly prior to $t$ ($t_{\text{prev}} < t$ within the same cycle). Step $t$'s own optical observation is algebraically absent from the input vector.
- **Retrospective protocol (`operational: false`, offline comparator):** Capacity-matched two-stream forward/backward GRU (`d_dir=16` each) combining hidden states strictly before $t$ ($h_{\text{fwd}, t-1}$) and strictly after $t$ ($h_{\text{bwd}, t+1}$) with exogenous weather/physics at $t$.

### 1.3 Stage-Gated Physics Loss (`E4` vs `E5` Ablation)

$$\mathcal{L} = \mathcal{L}_{\text{obs}}^{\text{trimmed}} + \lambda_{\text{phen}}\mathcal{L}_{\text{phen}} + \lambda_{\text{smooth}}\mathcal{L}_{\text{smooth}} + \lambda_{\text{bounds}}\mathcal{L}_{\text{bounds}}$$

- $\mathcal{L}_{\text{obs}}^{\text{trimmed}}$: Huber loss ($\beta=0.08$) on observed `NDVI` targets with top $10\%$ per-batch loss trimming.
- $\mathcal{L}_{\text{phen}}$: Penalizes negative canopy slopes **only** inside active vegetative thermal time $GDD_{\text{cum}} \in [250, 1450]\;^\circ\text{C}\cdot\text{d}$ (Tillering → Grand Growth). Explicitly **zero** for $GDD_{\text{cum}} > 1450\;^\circ\text{C}\cdot\text{d}$ so natural ripening, lodging, and harvest drops are never suppressed.
- $\mathcal{L}_{\text{smooth}}$: Penalizes only non-physical step slopes exceeding $0.025\;\text{d}^{-1}$ within the same cycle.
- $\mathcal{L}_{\text{bounds}}$: Quadratic penalty outside $[-0.10, 0.95]$.

### 1.4 Pre-Registered Experimental Matrix (`E1`–`E5`)

| Arm | Description | Role |
|---|---|---|
| `E1_climatology` | 15-day DOY median NDVI | Calendar baseline |
| `E1_gdd_phase` | $150\;^\circ\text{C}\cdot\text{d}$ cumulative-GDD binned median NDVI | Empirical thermal-time baseline |
| `E2_random_init` | Untrained random-init GRU + Ridge readout | Mandatory `AGENTS.md` §7 control |
| `E2_gru` | Pure data-driven GRU (weather + calendar + optical history, no Branch A) | Temporal neural baseline |
| `E3_physical_rue` | Pure process-based Option 2 RUE canopy ODE (+ `E3_physical_gdd_curve`) | Process-only baseline |
| `E4_hybrid_physics_gru` | RUE prior + Residual GRU + stage-gated physics loss | **Proposed method** |
| `E5_hybrid_no_phys_loss` | RUE prior + Residual GRU with $\lambda_{\text{phen}}=\lambda_{\text{smooth}}=\lambda_{\text{bounds}}=0$ | Physics-loss ablation |

---

## 2. Verification & Execution Commands

### 2.1 Smoke Test (Synthetic Agro-Meteorological Fixture, ~10–15 s on CPU)

```bash
PYTHONPATH=src /home/mahdi/micromamba/envs/geo/bin/python -X utf8 \
  scripts/run_physics_hybrid_study.py --smoke
```

### 2.2 Full Real-Archive Study on the Owner's Machine (`geo` environment)

Requires `/home/mahdi/RS/Thesis/Data/Processed/satellite/stats.zarr`, `/home/mahdi/RS/Thesis/Data/Processed/weather/weather_shared.parquet`, `growth_anomaly/working/cycles_490_v3.parquet`, `data/processed/holdout_manifest.json`, and `data/processed/splits_locked.json`. Whole-field spatial holdouts and post-cutoff (`>= 2024-01-01`) dates are excluded fail-closed before any fitting.

```bash
cd /home/mahdi/RS/Thesis/thesis_implementation

PYTHONPATH=src /home/mahdi/micromamba/envs/geo/bin/python -X utf8 \
  scripts/run_physics_hybrid_study.py \
  --protocol both \
  --epochs 20 \
  --seeds 13 42 2026 \
  --threads 4 \
  --out data/studies/physics_hybrid_growth/real_v1
```

- **Expected wall time on i7-12700H (4 threads, CPU):** ~4–7 minutes total across all 5 arms × 3 seeds × 2 protocols.
- **Resumable:** Pass `--resume` with the identical `--out` directory to resume cleanly from per-seed checkpoints.
- **Optional pixel-level GeoTIFF export:** Add `--scene-ndvi-tif ../Data/Metric/products/NDVI/NDVI_L8_L2SP_165039_2023-06-15_AOI.tif --field-mask-tif ../Data/Processed/interim/field_mask_full.tif --scene-date 2023-06-15`.

---

## 3. Claim Boundaries (`AGENTS.md` §2 & §7)

- **Validation Ladder Ceiling:** Results from `run_physics_hybrid_study.py` sit at **L1** (held-out clean temporal reconstruction RMSE/MAE) and **L2** (sensitivity and detection delay on paired synthetic growth anomalies).
- **No Causal Stress Attribution:** High $A_{f,t}$ indicates a statistically and physiologically unexpected canopy growth trajectory given observed thermal time and solar radiation (`stress_ground_truth: "absent"`). It does **not** distinguish water deficit, soil salinity, pests, or unrecorded management actions without independent L4 field records.
