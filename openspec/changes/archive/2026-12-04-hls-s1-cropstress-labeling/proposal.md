# Proposal: HLS (L30/S30) + Sentinel-1 Support, QA Ablation, Causal Cycle Extraction, Two-Axis Blind Labeling & Audit Hardening

## Why

1. **Archive Migration to MPC HLS + Sentinel-1 Subset (`2020–2025`):**
   Research shifted from legacy METRIC products to `/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025/` (`manifest.csv` + `L30/`, `S30/`, `S1/` subdirectories; 996 scenes) paired with `/home/mahdi/RS/Thesis/Data/RoI/Farms_subset.geojson`, while keeping the inspector schema-agnostic so METRIC or custom archives can still be loaded by configuration.
2. **QA & Thermal Integrity:**
   Independent audit of the 632 optical scenes showed 199 scenes carry snow-bit commission errors on hot lowland sugarcane soil and visually subtle cloud flags. Snow (bit 4) must NEVER be masked, and cloud/adjacent/shadow bits must NOT be masked by default (`flags_only`), with configurable ablation (`strict_cloud`, `spatial_outlier_cloud`). Furthermore, HLS `lwir11` is TOA brightness temperature (`0.0001`-mis-scaled to `~0.1–0.8 K` on disk) and must be quarantined when `< 150 K` rather than labeled valid Kelvin LST.
3. **Label-Efficient Multi-Sensor Inspection & Cross-Crop Transfer:**
   Supporting cross-crop transfer (sugarcane → wheat/rice) requires separated SAR (`vv`, `vh`, `vh_vv` dB) vs optical reflectance/red-edge (`ndre`, `rededge*`) visualization, a causal growth-cycle extraction module (`CycleExtraction v0.1`), permanent historical weather caching, unconfigured clean-room UI (no synthetic mock fallbacks), and a **Blind Review Mode** + **two-axis labeling** workflow (`observed_status` vs `agronomic_interpretation` + provenance).
4. **Systematic Bug Audit (2026-12-03):**
   Remediate confirmed P0/P1/P2 findings across `cropstress_agent` (security F1–F3, temporal field masking detection #1, absent→0.0 score fabrication, cache fingerprint omissions, SQLite concurrency/migrations, swallowed tool/export errors, global `DATA_PRODUCT` override, zarr/CRS guards).

## What Changes

- **Provider & Calibration:** Discover MPC `L30/`, `S30/`, `S1/` + `manifest.csv` and `FIELDS_GEOJSON`; preserve coincident-date acquisitions via scene keys (`YYYY-MM-DD__L30`, `YYYY-MM-DD__S30`, `YYYY-MM-DD__S1`); honor per-scene product metadata ahead of global `DATA_PRODUCT`; add S30 red-edge (`rededge05`..`07`, `nir08a`, `ndre`) and S1 backscatter (`vv`, `vh`, `vh_vv`, `unit="db"`, never zero-as-nodata); quarantine invalid `lwir11`.
- **QA Bitmask & Ablation:** Add `hls_fmask_v2` uint8 bitwise decoder and `qa_filter_mode` (`flags_only` default, `strict_cloud`, `spatial_outlier_cloud`) across API, provider, detection, and frontend.
- **Causal Cycle Extraction:** Add `app/science/cycle_extraction.py` with crop presets (`sugarcane`, `wheat`, `rice`), masked Whittaker smoothing, causal replay PELT (`provisional`/`final`), stage normalization, S1+SWIR disambiguation, and QA ablation helper, exposed via `/api/cycles/extract` and CLI.
- **Two-Axis Blind Expert Review:** Extend `AnnotationStore` with SQLite WAL + schema migration + `observed_status`, `agronomic_interpretation`, `evidence_source`, `blind_review`; add `blind=true` parameter to inspect endpoints and toggle + two-axis form in Expert Inspector.
- **Security & Audit Hardening:** Restrict CORS, redact API keys in settings PUT response, block unauthenticated base URL redirection over stored keys, fix `detect_temporal_field`, propagate `NaN`/`None` instead of `0.0`, enrich `AnomalyEngine.fingerprint()`, handle unconfigured provider gracefully without mock fallback, separate `source_kind` weather cache keys and cache historical reanalysis permanently.

**BREAKING:** None on existing single-sensor `scenes/` test archives (`YYYY-MM-DD` keys and `hls_fmask` categorical convention remain compatible). Default `DATA_PROVIDER` changes from `"mock"` to `"geodataengine"` when unset (`pytest` fixtures continue setting `"mock"` explicitly).
