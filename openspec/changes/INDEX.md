# OpenSpec changes index — triage 2026-11-23, updated 2026-11-29 (WP-5 row; closing-sync recount of the capstone row)

Maintained by the owner's triage decision of 2026-11-23 (recorded in
`todo.md`): **the v1-era patch line and the GRU-prediction line are
superseded by the v2 fixed-protocol chain** (`cycles_490_v2.parquet` —
3,478 non-censored cycles / 490 fields; `splits_locked_v2.json` sha
`30ecbe10…`; `holdout_manifest_v2.json` sha `d501bf81…`) **and by finding 25**
(`docs/findings/25_patch_full_v2_fixed_protocol.md`), which voided the v1
verdicts (finding 23/24 headlines) and froze the patch direction. Findings
numbers are immutable; superseded folders are kept as historical record only.

**Superseded ≠ completed.** `openspec/changes/archive/` also contains
superseded changes archived as historical records with explicit owner approval;
those changes and their delta specs are not current evidence or requirements.
**Dormant** = not voided, but blocked on an explicit owner decision before any
application.

## Active / proposed

| Change | Tasks | Status | Notes |
|---|---|---|---|
| `interactive-sentinel2-l2a-download` | 5/8 | ACTIVE — script implemented; owner-side syntax, live MPC probe, and real download pending | Interactive GeoDataEngine Sentinel-2 L2A downloader; ROI pixel-centre SCL screening (cloud/shadow/cirrus/snow ≤20%, no class-0 nodata or class-1 defective pixels), explicit terminal selection/confirmation, per-scene manifests |
| `continual-hybrid-representation-design` | 23/55 | ACTIVE — WP-2 infrastructure done 2026-11-28 (0A.1-0A.5, 1.1-1.6, 2.1-2.4, 3.1); owner-gated open: 0.4 δ-values (after E5) + regression-set cells (after E1); 4.x-8.x unscoped | Owner requirements: SSL + continual representation learning and anomaly discovery; hybrid pixel+context, dual-path phenology, statistical discovery + active learning, regression-set gated updates; plateau-driven CPU training with mandatory checkpoints and verdicts. Feeds the capstone; does not edit its gates |
| `regional-ssl-representation-evaluation` | 37/45 | PROPOSED — the capstone | Level-1/Level-2 evaluation of a light regional SSL representation; five-level ladders; pre-registered gates G-A…G-E; owner decisions registered 2026-11-23 (advantage = undecided; priority = both + applied ambition; Madeline path = tracked future change). Count recounted 2026-11-29 (closing sync): WP-4's row said 35/45 but its own commit `1193b74` had already ticked 37 — open boxes are 3.3, 6.2, 7.4, 7.5, 8.1–8.4 (all real-run/acceptance, owner-gated) |
| `benchmark-latent-reconstruction-prediction-architectures` | 37/37 | PROPOSED — heavy counterpart; agent-side complete (WP-5 2026-11-28, commits `4a5f55d`+`0e55b5b`+`824e63e`+`730007e`+`284e13b`) | Architecture/suppression/synthetic breadth benchmark (Colab T4, budget-aware); feeds the capstone, no capstone gate depends on it. WP-5 closed the 11 open lines: 4.9 combined scenarios, 7.1–7.7 calibration pooling (C1 farm / C2 farm×stage / C3 global) + holdout-optimism check, 8.3 BL-RPCA as real PCP robust PCA consuming `lam`/`iters` (HPO no longer SKIPPED, selection loop verified), 9.18 `block_bootstrap_by_field_year` + notebook §14 agreement wiring, 10.7 interaction analyses (Kendall's W + suppression sign consistency, report §3.4); benchmarking suite 178 passed, smoke + bundle audit complete. Real runs owner-gated: owner-prep **#3 weather sidecar + #5 v2 patch store** (blocking minimum), notebook §9→§10 (3 seeds, `--resume`), 13.6 clean-Colab dry run, 15.6 human §7 review; the 14.2 results finding takes the next number when real numbers exist (handovers in `.scratch/workflow_2026-11-27/entries/WP-5-handovers.md`) |
| `cycle-detection-v3-multindex` | 26/27 | ACTIVE — v2 producer; nearly closed | Only open item is an optional follow-up: the gate FAILED, so no switch; production path stays off; owner call whether to re-gate with `--sweep` after the v2 store completes |
| `cycle-detection-vi-repair` | 11/14 | ACTIVE — artifacts regenerated 2026-11-27; owner verdict PENDING | NDVI+SAVI detector repair landed 2026-11-26 with `overlong_unresolved`/`short_unresolved` flags kept. WP-1 2026-11-27: vi_review4 artifacts regenerated (§7 addendum in `docs/audits/cycle_gap_diagnosis_2026-11-26.md`), retention flags surfaced fail-closed in all mini cycle consumers (b9d5583), E0 cycle-completeness audit written (`docs/audits/e0_cycle_completeness_2026-11-27.md`; alias verified IoU 1.0 on all 490 fields; v2 GO/v1 NO-GO for completeness). Open: 2.3 owner visual review, 2.4 verdict + canonical mini phenology rebuild decision, 3.4 PARKED literature-stage replacement (owner-gated). Path B stays blocked until 2.3 closes positively |
| `time2agri-pretext-architectures` | 7/8 | ACTIVE — phases 1–3.1 done; 3.2 deferred | Faithful Gupta & Sobti 2025 TD/FP/FF arms + benchmark adapters A11–A13 landed; L1 pretext-only gate. Open item 3.2 (2D patch/ViT path) deferred — blocked on the date-centric raw store (HELD) |
| `data-fix-and-colab-prep` | 22/33 | ACTIVE — WP-6 2026-11-29 (commits 68607ae+b26ab2b): canonical v2 mirror done + sha-verified, six patch_sigma sidecars verified + seed-42 mirrored, native Rust parity 6 passed, platform pytest 51 passed + tsc/vite green; runtime gate failed verbatim (no browser). Open: 3.4 owner binding amendment (D-WP6-1), 5.1/0.4 byte-compare (owner re-download H-WP6-3), 1.x/2.x owner uploads, 7.3 browser (H-WP6-2) | Data fixes, Colab bundle prep and platform/Rust verification gates. Rust tasks 6.x were WSL-era, reinterpreted native Fedora per AGENTS §13; `platform/node_modules` reinstalled via `bun install` before the tsc/vite gates |
| `date-centric-raw-store` | 0/28 | PROPOSED — HELD (owner decision; do not build) | Full-temporal/pixel-fidelity raw store with cycle-centric view derived. Phase-0 gates are owner-side: full `Data/Processed/` backup, owner reviews `figures_perfield/` and selects the 5–10 farm subset. Consumers stay deferred (`farm-subset-anomaly-probe`, time2agri 3.2) |
| `farm-subset-anomaly-probe` | 15/20 | ACTIVE — harness done + smoke-passed 2026-11-28 (WP-3, commits c56c394+5c57153) | Full-scale artifacts pending owner runs: H-1 extraction (≈12 min) → H-2 parity → H-3 probe ×3 seeds (see .scratch/workflow_2026-11-27/entries/WP-3-handovers.md). Date-epoch bug fixed (stats.zarr time = days since 2013-03-30; old script misaligned 370/538 dates); membership from pixels parquet with the WP-1-verified fid alias; onnxruntime 1.32.0 installed (D-2). E1 ΔAUC-PR arm blocked on proxy-label decision D-3 |
| `evaluate-olmoearth-nano-sugarcane` | 16/16 | COMPLETE (2026-11-27) — external model evaluation | Verdict **ADAPT**: strong phase backbone (probe 0.854 vs raw 0.627; cross-year margin +0.197) at trivial CPU cost (79 s full store), but no anomaly-detection advantage over the spectral baseline (AUC-PR 0.078 vs 0.075); report at `experiments/olmoearth_eval/REPORT.md`; L1–L2 only; integration would need a future change |
| `validate-olmoearth-temporal-transfer` | 10/13 | ACTIVE — T1/T2 executed + owner amendments round 2 applied 2026-11-27: temporal-confound REJECTED (OE−timestamp +0.239 [0.200,0.279]); unseen-year generalization holds WITHIN-REGION/WITHIN-CROP only (pooled ≥2024 Δ+0.289 [0.242,0.336]; 42 block fields after attrition 4,943/204→965/42; 2025 low-n by field count; ≥2024 margin not estimable — 1 pair); field-level bootstrap throughout; T3 data-gated; T4 Deferred (`date-centric-raw-store` HELD) |
| `code-audit-2026-11-21-deferred` | 4/5 | ACTIVE — 3 P1 latent defects fixed + re-verified 2026-11-27 (WP-9); P2/perf pickup task 3.1 open | Deferred list of `docs/audits/code_audit_2026-11-21.md`. P1: farm_own shrinkage no-op → adae60d (explicit `pooled_reference`, κ acts, fail-closed); absorption polarity → d7432a9 (`share_absorbed = a`, E7 rule = LOWEST `a_patch`); GRU `weight_hh` init slice → b082283 (pre-fix checkpoints: deviation recorded in finding 25, no retrain). Defects re-reproduced on the pre-fix parents (2026-11-27); 88 tests pass at HEAD. P2/perf backlog recorded in the change; still open: #7/#13/#14/#18/#27 + perf 1,3,4,6,7,8,9,10; the `eval_dev.py` deferral gate stands |

| `scientific-validation-expert-review` | 0/27 | ACTIVE — created 2026-12-02 from the owner's `cropstresschange.md` request (copied verbatim as `source-request.md`); Phase 1 implementation starting | CropStress Agent scientific-integrity overhaul: bitwise Landsat C2 QA_PIXEL decoding, explicit calibration (no double-scaling), versioned NaN-semantics index registry, affine-correct pixel coordinates, pixel-export redesign (null labels unless expert-annotated), Open-Meteo weather, expert temporal inspection, annotation DB, GeoMemory synthetic-flag/provenance fixes. Real-data (METRIC archive) validation and live weather smoke are owner-gated (no archive/network in the Arena sandbox) |
| `cropstress-bilingual-map-fix` | 13/13 | COMPLETE (2026-12-02) — applied on explicit owner request and archived to `changes/archive/` | CropStress Agent: additive WGS84 scene extents (`bounds_wgs84`, four-corner `pyproj`, explicit failure reasons), MapLibre framed from the data extent, transparent outside-scene tiles, and a full English/Persian UI with RTL/Vazirmatn and exact provenance wording. Evidence in `reports/cropstress-agent/bilingual-map/`; gates: 224 backend tests, svelte-check, build, `run_all.sh --checks-only` (47/47 checks → `var/validation/`) |
| `cropstress-scientific-bug-fixes` | 12/12 | APPLIED 2026-12-02 in `391a018` (PR #23); real-archive validation executed and committed at `reports/cropstress-agent/validation/` with a disclosed `status=fail` (1 QA failure on a genuinely 100%-cloud scene; owner decision pending) | CropStress Agent provenance and integrity fixes: provider-driven synthetic/real copy, truthful export-label docs, trace-completeness instead of evidence overclaim, detector fallback records, causal temporal normalization with QA-derived validity, magnitude-only trend naming, non-vacuous index range checks, reproducible committed validation evidence. Software checks only; no validation-ladder rung upgraded |
| `cropstress-map-crossdate-ui` | 9/11 | ACTIVE — implementation and software gates complete 2026-12-02; browser evidence (4.1) and final APPLIED sync (4.3) remain owner/environment-blocked because no browser or real archive is available in this sandbox | CropStress Agent: scaled tile-crop placement + alpha regression, shared EN/FA field-boundary toggle, and API-backed cross-date Expert/Anomaly views. Backend 235 tests, frontend check/tests/build, and mock `run_all.sh --checks-only` passed; no visual or scientific validation claim |
| `gde-roi-coverage-audit` | 18/18 | COMPLETE 2026-12-02 — read-only ROI coverage/cloud audit; dry run + GDE/raw evidence committed | Owner request: audit coverage over `Data/RoI/Extent.geojson` from 2015, cloud-free counts, online Open-Meteo weather. CLI `scripts/audit_gde_coverage.py` with `--source gde\|raw` (archives never merged), QA_PIXEL bits 0–5 decode, dry-run plan; 14 unit tests pass, smoke PASS. Evidence `reports/audits/gde_roi_coverage/`: GDE from 2015 = 0 scenes (all 5 are 2013); raw = 543 in range, 539 with clear pixels. L0 inventory only — no validation rung claimed |
| `hls-s1-cropstress-labeling` | 0/13 | ACTIVE — HLS (`L30`/`S30`) + Sentinel-1 (`S1`) support, QA ablation, `lwir11` quarantine, two-axis blind labeling, Causal Cycle Extraction v0.1, and 2026-12-03 systematic bug audit remediation | Upgrade `cropstress_agent` for `mpc_clear_farms_subset_2020_2025` + `Farms_subset.geojson`, bitwise `hls_fmask_v2` (snow never masked; `flags_only` default), `lwir11` `<150K` quarantine, S30 red-edge/NDRE + S1 SAR (`vv`/`vh`/`vh_vv` dB), permanent historical Open-Meteo cache, blind/two-axis expert labeling, multi-crop `cycle_extraction.py`, and P0/P1/P2 audit fixes |
| `mpc-radiometry-and-pixel-labeling` | 1/9 | ACTIVE — sample data audit fixes + multi-pixel batch labeling (`2026-12-04`) | Converts `MTL.json` S1 `linear power` $\gamma^0 \to \text{dB}$ + `output_nodata=0.0`, recovers HLS L30 `lwir11` TOA Brightness Temperature (`sr_scale=0.0001` -> `0.01 °C` -> Kelvin `[150, 400 K]`), aligns `10m S1` & `29.91m L30` onto canonical `30m S30` grid in linear power domain, adds batch pixel-level labeling + stratified blind sampling queue (`cropstress_agent`). Owner real-archive tasks 2.1–2.3 active |
| `multi-method-anomaly-benchmark-and-desk` | 0/10 | ACTIVE — finalizing multi-method benchmark + persistent farm scoring + upgraded `AnomalyDesk` (`2026-12-04`) | Compares M1 `phenology_robust_z`, M2 `isolation_forest`, M3 `ssl_temporal_ae` (from zero on normal cycles), M4 `olmoearth_phase_if` (`ADAPT` backbone; honest `absent` fallback) conditioned on causal stage `tau`; exports per-pixel per-date + whole-timeseries persistent farm anomalies; uses `cropstress_agent` pixel labels cleanly for both disjoint `cal_fields` calibration and `eval_fields` block-bootstrap evaluation; upgrades `platform/` `AnomalyDesk` with multi-layer maps, 3 synchronized timelines, and live `cropstress_agent` bridge. Owner real-archive runs 2.1–2.4 active |
| `cropstress-independent-labeling-studio` | 1/10 | ACTIVE — independent evidence-based pixel/patch labeling workspace (`2026-12-04`) | Dedicated `Labeling Studio` workspace in `platform/` separate from AnomalyDesk and ModelComparison; pixel/patch annotation; blind review active by default; 4-category evidence layers (vegetation, moisture, energy/ET, phenology); non-causal 6-class taxonomy + evidence tags; version-controlled criteria rule presets; CSV/GeoJSON export and live `cropstress_agent` sync. Owner labeling tasks 2.1–2.3 active |
| `cropstress-agent-frontend-expert-labeling` | 0/6 | ACTIVE — expert labeling UI enhancement in `cropstress_agent/frontend` (`2026-12-04`) | Align 6-class taxonomy in `cropstress_agent/frontend`, inspected pixel pin in `MapView.svelte`, patch grid expansion (1×1, 3×3, 5×5), bi-directional `SeriesChart` date sync, and at-a-glance date metrics |
| `cropstress-sensor-timeline-chart-review-ui` | 0/20 | PROPOSED 2026-12-05 — from the owner's first session on the real 32-field MPC archive; not started | Review UI of `/expert`, `/workspace`, `/map`: data-type-first date slider (optical / SAR) with layers filtered by the scene's `band_names` (today every layer is offered for every scene → guaranteed 404 tiles); chart-first time series with a time-proportional axis and per-sensor series (`/workspace` has no charts at all); a visible labeling mode with crosshair cursor, native pixel outline and patch step; pixel-history latency budget p95 ≤ 5 s (56 s before `94272b3`, 18-23 s after); honest queue copy ("unbiased" → score-stratified). Evidence with file:line in the change's `proposal.md`; 4 open owner questions in `tasks.md` |
| `mpc-benchmark-runner-long-job-contract` | 12/15 | ACTIVE — code complete 2026-12-05; owner full-archive run pending | Why: the first full-archive run of `run_mpc_benchmark.py` (08:42–09:30, code `5103fac`) died in swap without output; the SSL stage held about 15 GB worth of small buffers and the per-row dict table about 7 GiB. Now: bounded memory with unchanged results (SSL windows by gather + chunked full-batch step, columnar `PixelRecordSet`, column-formatted JSONL, indexed annotation join, columnar labeling queue; smoke JSONL byte-identical to the 08:16 reference), progress with ETA, stage timings, complete manifest, extraction cache + `--resume`, parallel extraction. Measured: SSL stage +1860 MB at full scale; 200-date probe peak 1640 MB, export 106k rows/s. Also fixes T2/T4 config drift (T4 lacked `--train-ssl --ssl-epochs 25`) and ignores the ≈ 4.5 GB export. Open: 3 owner-run tasks (full run, T4, T3 queue) and 3 questions in `tasks.md` |

## Dormant — unapplied, await owner decision

| Change | Tasks | Notes |
|---|---|---|
| `oracle-floor-audit` | 14/15 | Post-finding-25 pool-V audit (σ-floor verdict); analysis stands, but it restates the voided patch direction; needs owner review before any follow-up |
| `patch-alarm-statistic-e1` | 0/11 | Unapplied child of oracle-floor-audit (channel-max residual aggregation; power 0.30–0.67 vs committed 0.06–0.46); blocked on a patch-revival decision |

## Archive (`openspec/changes/archive/`)

19 changes archived previously (2026-11-07 → 2026-11-15). Archived
2026-11-23 (tasks verified complete; main specs created/updated by
`/opsx:archive`):

| Change | Archived spec (new) |
|---|---|
| `2026-11-23-decomposition-aware-ssl-study` | `decomposition-aware-anomaly-study` (+7 requirements) |
| `2026-11-23-training-holdout-invariant` | `training-holdout` (+2 requirements) |
| `2026-11-23-separate-verification-gates` | `research-verification` (+1 requirement) |

Archived 2026-11-24 with owner approval: gating work completed; the deferred
items remain unchecked in the archived task files.

| Change | Archived spec (new) | Deferred tasks |
|---|---|---|
| `2026-11-24-optional-rust-acceleration` | `optional-rust-acceleration` (+6 requirements) | 3 (9/12 complete) |
| `2026-11-24-eval-artifact-cache` | `eval-artifact-cache` (+5 requirements) | 2 (12/14 complete) |

Archived 2026-11-27 (tasks verified complete before the move; specs synced
manually into `openspec/specs/` — the openspec CLI is unavailable on this
machine):

| Change | Archived spec (new) | Note |
|---|---|---|
| `add-thesis-inspector` | `thesis-inspector` (+12 requirements) | Local read-only research-artifact inspector; 25/25 |
| `field-id-provenance-fix` | `field-id-provenance` (5 requirements) | 6/6. **Follow-up stays OWNER-GATED:** whether to correct the canonical 490-field archive's off-by-one field id (its splits/findings are hash-bound — no silent re-index; todo.md "field-id-provenance-fix" entry) |
| `mini-research-dataset` | `mini-research-dataset` (+12 requirements) | 28/28. Executed lab farms are **L02-02/R12-08/R15-18** (`RoI/3farms-dev.geojson`, 538 scene dates); task 0.1's R12-06/08/10 list described the proposal, not the executed selection |

## Superseded historical changes archived 2026-11-24

At the owner's request, these changes were archived as historical records,
without syncing their superseded delta specs. Their task counts do not imply
that unfinished work was completed; they SHALL NOT be applied or cited as
current evidence. The original proposal, specs, and tasks remain in each archive.

| Change | Tasks | Supersession note |
|---|---|---|
| `2026-11-24-patch-level-controlled-trial` | 17/17 | v1 PoC; verdict MDM80=S1 void per finding 25 |
| `2026-11-24-patch-full-run-and-ablations` | 4/15 | v1 full run; finding 24 void |
| `2026-11-24-patch-data-pipeline` | 9/12 | v1 `patches.zarr` superseded; pipeline code lives on for v2 re-extraction |
| `2026-11-24-patch-generalization-suite` | 2/8 | Never completed; re-specced (temporal rolls / leave-block-out) in the capstone and the benchmark change |
| `2026-11-24-patch-independent-indicators` | 4/7 | Voided patch context; environmental validation re-specced (proxy-only) |
| `2026-11-24-patch-scoring-ensemble` | 2/12 | Voided patch context |
| `2026-11-24-patch-contamination-absorption` | 2/8 | Voided patch context; field-level absorption closed (findings 20/23) |
| `2026-11-24-patch-xai-attribution` | 3/6 | Voided patch context |
| `2026-11-24-farm-local-anomaly-scoring` | 6/14 | Voided patch context |
| `2026-11-24-platform-patch-scorer-wiring` | 0/15 | Blocked on owner approval + a frozen winner; the winner is void (finding 25) |
| `2026-11-24-consistent-spectral-injection` | 9/10 | Code fix retained; evidence context void |
| `2026-11-24-gradual-severity-shape` | 4/7 | Gradual family absorbed into the benchmark change |
| `2026-11-24-anomaly-definition-path-b` | 4/7 | Trigger condition met (both path-C trials failed); absorbed into the benchmark change |
| `2026-11-24-compare-spatial-representation-strategies` | 2/24 | Never completed; void patch premise |
| `2026-11-24-predictive-ssl-controlled-trial` | 6/13 | gru_pred negative (findings 22/23); path C closed; v1 protocol |
| `2026-11-24-score-semantics-realignment` | 8/10 | Residual-semantics fix for the voided patch path; audit trail |
