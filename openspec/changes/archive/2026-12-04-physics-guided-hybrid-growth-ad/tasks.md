## 1. OpenSpec & Scope Registration

- [x] 1.1 Create OpenSpec change `physics-guided-hybrid-growth-ad` (`proposal.md`, `design.md`, `specs/physics-hybrid-growth-anomaly-study/spec.md`, `tasks.md`) and register in `openspec/changes/INDEX.md` and `todo.md`.

## 2. Isolated Physics-Hybrid Package (`src/ssl_anomaly/physics_hybrid/`)

- [x] 2.1 Implement `data.py`: read-only archive/cycle/weather loader enforcing `holdout_manifest.json` + `splits_locked.json` (`assert_train_only`), optical index derivation (`NDVI`, `SAVI`, `NDMI` without `LST`/`ETa`), causal cycle anchoring (`t_start` only in causal mode), chronological `train / calibration / evaluation` splits, and explicit `--smoke` agro-meteorological simulator.
- [x] 2.2 Implement `physics.py`: daily RUE canopy ODE (`GDD_cum`, `fPAR × PAR`, cardinal `f_T`, VPD `f_W`, thermal senescence `g_sen`) with two-pass contamination-trimmed least-squares fitting on non-censored training cycles, plus piecewise `GDD–NDVI` curve comparator (`Option 1` reference).
- [x] 2.3 Implement `models.py`: capacity-matched Causal GRU and Retrospective BiGRU architectures for `E2` (pure data-driven), `E2_random_init` (random-init control), `E4` (physics-guided hybrid residual), and `E5` (hybrid residual without physics loss), plus stage-gated physics loss (`L_obs` trimmed Huber + `L_phen` + `L_smooth` + `L_bounds`), per-seed checkpointing, and `--resume`.
- [x] 2.4 Implement `scoring.py` & `evaluate.py`: `E1` baselines (DOY climatology & GDD PhaseZ), calibration-only stage-conditioned `sigma_stage` uncertainty scaling, `95th`-percentile calibration alarm threshold, four paired evaluation-only synthetic anomaly families (`abrupt_canopy_drop`, `gradual_growth_stall`, `radiation_decoupled_senescence`, `phenological_delay`), AUPRC / AUROC / F1 / Detection Delay / calibration diagnostics, and optional external indicator consistency hook.
- [x] 2.5 Implement `pixel_map.py`: streaming scene-level pixel anomaly GeoTIFF exporter + field-level zonal aggregation CSV (`EPSG:32639`, `nodata=NaN`, bounded RAM).

## 3. CLI, Verification Gates & Documentation

- [x] 3.1 Implement `scripts/run_physics_hybrid_study.py` with `--smoke`, `--protocol {causal,retrospective,both}`, `--resume`, `tqdm` progress bars, `progress.jsonl`, and complete §7 `summary.json` provenance.
- [x] 3.2 Add unit tests `tests/unit/test_physics_hybrid_study.py` covering physical bounds, causal prefix invariance (zero future leakage), stage-gated loss behaviour, fail-closed real-data admission, E1–E5 execution, `--resume` idempotence, and pixel GeoTIFF export.
- [x] 3.3 Write runbook `docs/physics_hybrid_growth_study.md` with exact mathematical equations, E1–E5 protocol, local `geo` commands, and §7 scientific caveats.
- [x] 3.4 Run unit tests, `--smoke` end-to-end (plus `--resume` verification), inspect all generated metrics/manifests, and run checkout verification gates.
- [ ] 3.5 Owner-gated real-archive execution on `/home/mahdi/RS/Thesis/Data/Processed/` (blocked in sandbox without external archive; exact handover command provided in runbook and chat).
