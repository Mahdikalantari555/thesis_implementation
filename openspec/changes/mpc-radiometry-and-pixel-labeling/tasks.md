# Tasks: mpc-radiometry-and-pixel-labeling

## Code & Specification Tasks
- [x] 1.1 Audit sample `MTL*.json` and `.tif` metadata (`S1` linear power, `L30` `lwir11` `0.1208..0.1698`, `S30` `hls_fmask_v2`, cross-sensor `10m/29.91m/30m` extents)
- [x] 1.2 Parse `radiometry` and `sr_scale` in `cropstress_agent/backend/app/providers/geodataengine.py` and convert S1 `linear power` $\gamma^0 \to \text{dB}$ cleanly in `calibration.py`
- [x] 1.3 Implement provenance-verified HLS L30 `lwir11` TOA Brightness Temperature recovery (`150-400 K` quarantine preserved) in `calibration.py`
- [x] 1.4 Implement energy-conserving cross-sensor resampling (`resampler.py`) aligning S1 10m & L30 29.91m onto canonical 30m S30 optical grid
- [x] 1.5 Add `POST /api/annotations/batch` and `GET /api/annotations/sampling-queue` in `cropstress_agent` (`annotations/store.py` & `api/__init__.py`)
- [x] 1.6 Upgrade `cropstress_agent/frontend/src/routes/expert/+page.svelte` & `MapView.svelte` with Box/Polygon multi-pixel selection tool + stratified blind queue UI

## Owner-Gated Real-Archive Verification Tasks (Must Remain Active)
- [ ] 2.1 Run backend unit tests against real sample scenes (`MPC_ROOT=/home/mahdi/RS/Thesis/Data/mpc_clear_farms_subset_2020_2025`):
  `PYTHONPATH=cropstress_agent/backend /home/mahdi/micromamba/envs/geo/bin/python -X utf8 -m pytest cropstress_agent/backend/tests -q`
- [ ] 2.2 Verify radiometry & QA summary on full 996-scene archive (`flags_only`, `strict_cloud`, `spatial_outlier_cloud`) via CLI dry run
- [ ] 2.3 Collect >= 40 stratified blind pixel-level annotations in `cropstress_agent` across `high_anomaly`, `disagreement`, `moderate`, and `low_score_control` strata
