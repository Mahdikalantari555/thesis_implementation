# Cycle Extraction & Multi-Sensor Crop Stress Labeling Protocol (v0.1)

**Status:** Experimental Protocol v0.1 (`PROPOSED` — open questions `R1–R5` explicitly tracked)  
**Scope:** Multi-sensor HLS (`L30` Landsat-8/9, `S30` Sentinel-2) + Sentinel-1 (`S1` IW GRDH) time series, causal within-cycle phenological extraction, QA-ablation without snow masking, `lwir11` quarantine, and two-axis blind expert labeling.  
**Transfer Target:** Generalizable configuration across **Sugarcane** (Khuzestan reference domain), **Wheat**, and **Rice** cropping systems (`CropCycleConfig`).

---

## 1. Data Foundation & Provenance Contract

1. **Archive Root (`MPC clear-farm subset 2020–2025`):**
   - Root layout: `<GEO_DATA_ENGINE_ROOT>/{manifest.csv, L30/, S30/, S1/}`.
   - Field geometries: `FIELDS_GEOJSON` (e.g., `Farms_subset.geojson`), auto-discovered if omitted or configured explicitly.
   - Multi-sensor preservation on coincident dates: scene keys encode sensor (`YYYY-MM-DD__L30`, `YYYY-MM-DD__S30`, `YYYY-MM-DD__S1`) whenever multiple sensors occupy the archive; single-sensor legacy `scenes/` folders retain `YYYY-MM-DD` compatibility. Weather queries strip sensor suffixes (`scene_key[:10]`) and cache historical Open-Meteo Archive reanalysis permanently while keying caches with `source_kind`.

2. **Optical Bands & Indices:**
   - Observed: `blue`, `green`, `red`, `nir` (`nir08`), `nir_narrow` (`nir08a`), `rededge1` (`rededge05`), `rededge2` (`rededge06`), `rededge3` (`rededge07`), `swir1` (`swir16`), `swir2` (`swir22`), `fmask`.
   - Derived indices (explicitly flagged `derived: true` in provenance, never conflated with raw observations): `ndvi`, `evi`, `savi`, `ndmi`, `ndwi`, `ndre` (`(NIR - REDEDGE1) / (NIR + REDEDGE1)`).

3. **SAR Backscatter (`S1`):**
   - Observed in decibels (`unit: "db"`): `vv`, `vh`, and derived cross-pol ratio `vh_vv` (`vh - vv` in dB).
   - Never passed through zero-is-nodata inference (0 dB is a valid physical backscatter value).
   - Charted on an independent dB axis separated from dimensionless optical reflectance/vegetation indices.

4. **LWIR (`lwir11`) Quarantine Policy:**
   - HLS L30 `lwir11` is top-of-atmosphere brightness temperature (not emissivity- and atmospherically corrected LST), and archived tiles scaled with `0.0001` produce physically impossible Kelvin values (`~0.10–0.80 K`, well below `150 K`).
   - Any thermal read yielding finite medians `< 150 K` is **quarantined** (`quarantined: true`, array masked to `NaN`, omitted from `lst` exports/anomaly features) until atmospheric/METRIC LST products replace raw TOA brightness temperature.

---

## 2. QA Masking Philosophy & Ablation (`qa_filter_mode`)

Lowland Khuzestan sugarcane scenes under the MPC `<10%` cloud screen exhibit frequent Fmask bit-4 (`snow`) commission errors on bright soil/residue (199 snow-flag-only scenes) and visually subtle cloud flags. To avoid discarding valid acquisitions:

1. **Bitwise HLS v2.0 Decoder (`hls_fmask_v2`):**
   - Bit 1 (`2`): cloud
   - Bit 2 (`4`): cloud adjacent
   - Bit 3 (`8`): cloud shadow
   - Bit 4 (`16`): snow/ice — **NEVER masked** in any operational mode
   - Bit 5 (`32`): water (tracked separately via `qa_water_mask`)
   - Bits 6–7: AOT (ignored)
   - `255`: fill / nodata (always invalid)

2. **Three Ablation Modes:**
   - `flags_only` *(default)*: Only fill/nodata (`255`) is masked. Cloud, adjacent, shadow, and snow bits are decoded into `flags` and diagnostics (`cloud_fraction`, `shadow_fraction`, `snow_fraction`) without removing pixels from inspection or modeling.
   - `strict_cloud`: Masks `cloud | cloud_adjacent | cloud_shadow | nodata`; **snow (bit 4) still retained**.
   - `spatial_outlier_cloud`: Masks `nodata`, and masks `cloud | cloud_adjacent | cloud_shadow` pixels **only where** their spectral deviation (`|z_blue|` or `|z_red|` or `|z_swir1|`) relative to clear field/scene neighbors exceeds a robust spatial z-score threshold (`z >= 3.0`, fallback to flags-only where neighborhood sample size `< 5`).

---

## 3. Causal Within-Cycle Growth Extraction (`CycleExtraction v0.1`)

### 3.1 Multi-Crop Config (`CropCycleConfig`)

| Parameter | Sugarcane (default) | Wheat | Rice |
|---|---:|---:|---:|
| Expected cycle length (days) | 270–420 | 140–230 | 100–170 |
| Minimum cycle length (days) | 180 | 100 | 75 |
| Smoothing penalty (`lambda_whittaker`) | 12.0 | 8.0 | 6.0 |
| Dormant/bare NDVI ceiling | 0.25 | 0.22 | 0.22 |
| Confirmation points (`k_confirm`) | 2 | 2 | 2 |

### 3.2 Processing Tracks (A–D)
- **Track A (Masked Whittaker Smoothing):** Operates strictly on finite, QA-permitted optical composite points (interpolated onto uniform grid weights `w_t = 0` at gaps; missing steps are never forward-filled as observed).
- **Track B (Causal Replay Change-Point / PELT + Min-Drop Guard):** Simulates sequential real-time availability `t = 1..T`. A cycle boundary candidate (senescence/harvest drop followed by bare-soil/emergence trough) requires `>= min_separation_days` since prior boundary and emits `boundary_status: "provisional"` at first detection, upgrading to `"final"` only once `k_confirm` subsequent valid observations confirm post-harvest regrowth or bare baseline.
- **Track C (Multi-Sensor Disambiguation — S1 + SWIR):** Evaluates coincident `S1` (`vh`, `vv`, `vh_vv`) and `ndmi`/`swir` drops at candidate boundaries to distinguish true mechanical harvest/canopy removal from transient cloud/haze artefacts (`disambiguation_label`: `harvest_confirmed_multisensor` | `possible_cloud_or_moisture_artefact` | `single_sensor_optical_only` | `insufficient_evidence`).
- **Track D (Within-Cycle Stage Normalization):** Expresses elapsed time within each cycle as causal progress fraction `tau in [0, 1]` relative to cycle start and crop expected duration (clipped/marked `overlong` when exceeding `max_cycle_days`, never leaking future end dates into earlier timestamps before boundary confirmation).

---

## 4. Two-Axis Expert Labeling & Blind Review

To guarantee L4 agronomic validation remains independent of anomaly detector outputs:
1. **Blind Review Mode (`blind=true`):** API and Expert Inspector omit all statistical anomaly scores, rankings, flagged tiles, and tracklets while displaying multisensor optical indices, SAR backscatter, weather context, QA diagnostics, and field history.
2. **Axis 1 — `observed_status` (What is visible in data):** e.g., `normal_trajectory`, `gradual_decline`, `abrupt_drop`, `harvest_or_cutoff`, `delayed_emergence`, `noisy_or_artefact`, `not_assessable`.
3. **Axis 2 — `agronomic_interpretation` (Field/domain hypothesis, optional):** e.g., `possible_water_stress`, `possible_salinity_stress`, `lodging_or_canopy_damage`, `harvest_management`, `soil_background_or_cloud_artefact`, `unknown`.
4. **Provenance — `evidence_source`:** `blind_expert_multisensor`, `field_visit_or_log`, `expert_with_detector_context`, `external_agronomy_record`.
5. **Backward Compatibility:** Existing `label`, `cause`, `confidence`, and `status` fields remain validated against `DEFAULT_LABELS`/`DEFAULT_CAUSES` so existing exports and downstream consumers remain compatible.

---

## 5. Open Research Questions (`OPEN` — Thesis Committee Decisions)

- **`OPEN R1`:** Optimal spatial outlier z-threshold (`2.5` vs `3.0` vs `3.5`) and target bands for `spatial_outlier_cloud` mode on Khuzestan sugarcane vs winter wheat.
- **`OPEN R2`:** Exact harvest-vs-lodging decision boundary in `(ΔVH, ΔNDMI)` space using paired Khuzestan ratoon harvest logs.
- **`OPEN R3`:** Inter-sensor harmonization bias (`L30` vs `S30` NIR/Red-Edge bandpass adjustment) before fitting shared phenology curves.
- **`OPEN R4`:** Cross-crop transfer priors for `CropCycleConfig` when target wheat/rice fields have < 1 full historical season.
- **`OPEN R5`:** Whether `lwir11` should be re-enabled exclusively through downstream METRIC/SEBAL ETa/LST exports rather than direct TOA brightness calibration.
