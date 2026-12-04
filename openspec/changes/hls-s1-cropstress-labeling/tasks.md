# Tasks: hls-s1-cropstress-labeling

## 1. Specification & Protocol
- [ ] 1.1 Write OpenSpec proposal, design, tasks, and capability specs under `openspec/changes/hls-s1-cropstress-labeling/` and register in `openspec/changes/INDEX.md`
- [ ] 1.2 Write `docs/protocols/cycle_extraction_protocol_v0_1.md` documenting Tracks A–D, crop presets, QA ablation, `lwir11` quarantine, two-axis blind labeling, and `OPEN` questions `R1–R5`

## 2. Config, QA, Calibration, Indices & GeoDataEngine Provider
- [ ] 2.1 Update `config.py` (default `geodataengine`, `fields_geojson`, `qa_filter_mode`, `cors_origins`, `api_token`, `_env_bool` validation, resilient runtime overlay)
- [ ] 2.2 Add `hls_fmask_v2` bitwise decoder and `qa_filter_mode` (`flags_only`, `strict_cloud`, `spatial_outlier_cloud`) to `science/qa.py`; fix float NaN / `-1` class leak
- [ ] 2.3 Add `quarantine_uncalibrated_lwir11` and SAR `db` zero-preservation in `science/calibration.py`; add S30 red-edge `ndre` and SAR ratio `vh_vv` metadata in `science/indices.py`
- [ ] 2.4 Upgrade `providers/models.py`, `providers/geodataengine.py`, `providers/factory.py` for MPC `L30`/`S30`/`S1` + `manifest.csv` + `Farms_subset.geojson`, coincident-date scene keys, per-scene product priority, `derived` provenance, zarr/CRS/unparseable-date guards, and unconfigured startup state

## 3. Detection, Weather, Annotations, Memory, Agent & API Hardening
- [ ] 3.1 Fix `detect_temporal_field` per-date field grid (#1), NaN propagation (#2–#6, #14–#17), `fingerprint()` config hashing (#7), QA exception isolation (#9), and GeoDataEngine multi-sensor optical+SAR handling
- [ ] 3.2 Update `weather/openmeteo.py` & `aggregation.py` (`source_kind` cache key, permanent archive cache when `max_age_days > 0`, `NaN` filter, `-237.3` guard, `YYYY-MM-DD` date extraction from scene keys)
- [ ] 3.3 Upgrade `annotations/store.py` & `memory/__init__.py` (WAL + `busy_timeout`, atomic `revise()`, schema migration, two-axis columns `observed_status`/`agronomic_interpretation`/`evidence_source`/`blind_review`, `GeoMemory.set_settings`/`get_settings`)
- [ ] 3.4 Harden `agent/{runner.py,planner.py,report.py,tools.py,vision.py}` and `demo/generate.py` (F6–F8, F11–F12, F16, F18–F20, F23–F25, F27–F28)
- [ ] 3.5 Upgrade `perception/__init__.py` & `api/__init__.py` (`fmask`, `ndre`, `vv`, `vh`, `vh_vv`, `s1_rgb` tiles, F1–F3 security fixes, F9/F13–F15/F21/F26/F31–F32, `blind=true`, `/api/cycles/extract`, unconfigured endpoints)

## 4. Causal Cycle Extraction Module
- [ ] 4.1 Implement `cropstress_agent/backend/app/science/cycle_extraction.py` (`CropCycleConfig` for sugarcane/wheat/rice, Whittaker smoother, causal replay PELT, `provisional`/`final`, S1+SWIR disambiguation, `run_qa_ablation`)
- [ ] 4.2 Add CLI runner `cropstress_agent/backend/scripts/run_cycle_extraction.py`

## 5. Frontend (`cropstress_agent/frontend/`)
- [ ] 5.1 Update EN/FA i18n dictionaries with strict key parity, ZWNJ, and Persian digits
- [ ] 5.2 Add unconfigured dataset guidance & Settings controls (`geo_data_engine_root`, `fields_geojson`, `qa_filter_mode`) with zero mock UI assumptions
- [ ] 5.3 Update Map view (`fmask`, `ndre`, `vv`, `vh`, `vh_vv`, `s1_rgb` layers, sensor badges, QA mode selector, blind mode toggle)
- [ ] 5.4 Update Expert Inspection & Workspace (`blind=true` toggle, two-axis labeling form, separated SAR dB vs optical index charts, `lwir11` quarantine badge, cycle boundaries panel)

## 6. Tests & Verification
- [ ] 6.1 Add unit tests (`test_hls_s1_mpc.py`, `test_cycle_extraction.py`, `test_audit_fixes.py`) and verify existing backend tests remain compatible
- [ ] 6.2 Verify `cropstress_agent/frontend` (`npm test`, `npm run check`, `npm run build`), Python syntax (`py_compile`), and root `platform/` (`compile_applet`, `lint_applet`)
