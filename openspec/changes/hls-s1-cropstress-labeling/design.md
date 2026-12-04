# Design: HLS + Sentinel-1 Support, QA Ablation, Causal Cycle Extraction & Audit Remediation

## Architecture Decisions

### 1. Multi-Sensor Scene Identity & Backward Compatibility
- Legacy single-sensor `scenes/<date>/` archives keep bare date keys (`YYYY-MM-DD`) so existing test suites and single-sensor tools work unchanged.
- Multi-sensor MPC archives (`L30/`, `S30/`, `S1/` + `manifest.csv`) emit composite scene keys `YYYY-MM-DD__L30`, `YYYY-MM-DD__S30`, `YYYY-MM-DD__S1` when distinct sensors are present, preventing same-date overwrites (`providers #3`).
- `SceneRecord` records `date` (pure `YYYY-MM-DD`), `scene_key` (`YYYY-MM-DD__SENSOR`), `sensor` (`L30|S30|S1|...`), and `product` per scene. Weather helpers always parse `scene_key[:10]`.
- Per-scene calibration resolves `record.get("product") or self.product` (`providers #1`), never letting global `DATA_PRODUCT` corrupt non-matching sensors.

### 2. QA Conventions & Three-Mode Ablation
- Keep `"hls_fmask"` for legacy categorical `[0..5]` test archives and add `"hls_fmask_v2"` for uint8 HLS v2.0 bitwise `fmask.tif`:
  - `bit 1 (2)`: cloud, `bit 2 (4)`: adjacent, `bit 3 (8)`: shadow, `bit 4 (16)`: snow (retained clear in all modes), `bit 5 (32)`: water (`qa_water_mask`), `bits 6-7`: AOT (ignored), `255`: nodata.
- `qa_filter_mode`:
  - `flags_only` (default): only `255`/nodata masked; all cloud/adjacent/shadow/snow bits stay valid while fractions are reported.
  - `strict_cloud`: masks `cloud | adjacent | shadow | nodata`; snow stays unmasked.
  - `spatial_outlier_cloud`: masks `nodata` plus cloud/adjacent/shadow pixels whose robust spatial z-score across `blue`/`red`/`swir1` clear neighbors exceeds threshold (`>= 3.0` when `n_clear >= 5`).

### 3. Thermal (`lwir11`) Quarantine & S1 Backscatter Units
- Calibration computes finite stats after scaling; if `band in ("lwir11", "lst")` has finite median `< 150.0` (e.g. `0.0001`-scaled TOA brightness ~0.1–0.8 K), `CalibrationResult.quarantined=True`, array becomes all `NaN`, and `lst` responses mark it absent/quarantined.
- S1 `vv`, `vh`, `vh_vv` use `unit="db"`; `calibrate_band` explicitly skips implicit zero-is-nodata when `unit in ("db", "backscatter")`.

### 4. Unconfigured Provider Startup & Zero Synthetic UI Policy
- Default `Settings.data_provider` is `"geodataengine"`. If `GEO_DATA_ENGINE_ROOT` is unset/empty, `create_provider()` returns `None` (`Unconfigured` state) and `/api/health`, `/api/overview`, `/api/fields`, `/api/scenes`, `/api/data-sources` return structured `configured: false` metadata rather than falling back to `MockGeoDataProvider` or crashing startup.
- Settings UI allows configuring/persisting `geo_data_engine_root`, `fields_geojson`, and `qa_filter_mode`.

### 5. Security & Data Integrity Hardening (2026-12-03 Audit)
- **CORS & Auth (F1/F2/F3):** Localhost CORS defaults (`CORS_ORIGINS`), redacted secrets in `PUT /api/settings` response, and SSRF/key-exfil guard blocking `llm_base_url`/`vision_base_url` mutation when a stored key exists unless the key is re-provided or `CROPSTRESS_API_TOKEN` matches.
- **Detection Correctness (#1–#17):** Evaluate field validity per date in `detect_temporal_field`; propagate `NaN` for insufficient history/neighbors/variance; aggregate ranks with `np.nanmean`; hash full hyper-parameters + `qa_filter_mode` in `AnomalyEngine.fingerprint()`.
- **SQLite & Pipeline Honesty (F4–F32):** Enable WAL + `busy_timeout=5000`; atomic `revise()` transaction; additive `ALTER TABLE` migration for new annotation columns; honor `fatal` in `AgentRunner`; ISO-8601 UTC timestamps; bounded `JobManager` eviction; `VisionService` bundle path-traversal & JSON-error handling; permanent historical weather cache (with `max_age_days=0` force-stale override preserved for tests).

### 6. Causal Cycle Extraction (`CycleExtraction v0.1`)
- Standalone pure-NumPy/SciPy module `app/science/cycle_extraction.py` supporting `CropCycleConfig` presets (`sugarcane`, `wheat`, `rice`), masked Whittaker smoothing, causal replay PELT change-points (`provisional` -> `final`), stage progress `tau`, S1+SWIR disambiguation, and `run_qa_ablation()`.
