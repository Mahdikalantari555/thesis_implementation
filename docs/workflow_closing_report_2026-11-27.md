# Workflow closing report — workflow_2026-11-27 (closed 2026-11-29)

Nine work packages (WP-0…WP-9; WP-7 HELD) ran as a dynamic workflow over
2026-11-27 → 2026-11-29, plus a reconciler ledger, a verifier pass, a
unit-battery repair round, and this closing consolidation. This report is the
single owner-facing summary of what was done, what is handed over, what is
blocked on a decision, and what remains held. Registers:
`DECISION_REQUESTS.md` (owner-gated decisions, one section per item) and
`HANDOVERS.md` (owner-run commands with local-gate evidence), both under
`.scratch/workflow_2026-11-27/`. Per-package evidence:
`.scratch/workflow_2026-11-27/entries/WP-*-{report,decisions,handovers}.md`.

**Claim discipline:** every number below is either a file/commit-state fact
verified by a command quoted in the entries, or a test/build result recorded
verbatim. No model-quality, generalization, or stress-detection claim is made
anywhere in this workflow; the highest rung any package touched is L2
(controls/sensitivity evidence), and most work is L0/L1 plumbing and
verification. See "Validation-ladder rungs" below.

---

## 1. DONE (with evidence)

### WP-0 — housekeeping and registers
- `.scratch/` gitignored (`.gitignore:23`; verified `git check-ignore -v`) —
  commit `5a180f2`.
- Three completed changes archived after verifying 100 % checkbox completion
  (add-thesis-inspector 25/25, field-id-provenance-fix 6/6,
  mini-research-dataset 28/28; openspec CLI absent — manual date-prefixed
  archive convention, delta specs synced into `openspec/specs/`): commits
  `346adb3`, `29b62a3`, `421ef5f`. Owner-gated canonical re-index follow-up
  recorded.
- `openspec/changes/INDEX.md` triage refresh (5 missing rows added, counts
  corrected) — commit `d37846a`.
- Research deliverables relocated (MOVE) from `.tmp/research/ssl-hierarchical-agri-model/`
  into `thesis_research/SSL_Proposal/ssl-hierarchical-agri-model/` (10 files,
  1046 insertions) — commits `e37dcef` (thesis_research) + `f1e7894` (todo.md
  reference); `.tmp/research` verified gone.
- `DECISION_REQUESTS.md` + `HANDOVERS.md` seeded; `todo.md` archived-entry and
  header sync — commit `8ccd01b`.

### WP-1 — cycle repair evidence + E0 audit (cycle-detection-vi-repair 11/14)
- `/tmp/opencode/vi_review4/` review artifacts regenerated with the repaired
  NDVI+SAVI detector (36 rows = 32 normal / 3 `overlong_unresolved` /
  1 `short_unresolved`); new `--skip-archive-fields` flag so the documented
  layout regenerates exactly — commit `13c718c`; audit addendum §7 — commit
  `91f2b4e`.
- Retention flags surfaced fail-closed in every mini cycle-table consumer
  (`src/ssl_anomaly/phenology/mini.py`, `mini_lab/data.py`,
  `scripts/label_mini_suspected_stress.py`, `scripts/visualize_mini_timeline.py`;
  8 new tests in `tests/unit/test_cycle_status_consumers.py`) — commit `b9d5583`.
- E0 cycle-completeness audit: v1 1,755 rows/478 fields vs v2 4,458/490
  (3,478 non-censored); alias `archive_fid = reference_fid + 1` verified on
  ALL 490 fields at IoU 1.0 (best-is-own 490/490); pixel parquet
  corner-coordinate convention documented; verdict v2 GO / v1 NO-GO for the
  completeness arm (`docs/audits/e0_cycle_completeness_2026-11-27.md`,
  `reports/e0_cycle_completeness/e0_results_2026-11-27.json`) — commit `9816aaa`.
- Scope bookkeeping — commit `9a30efe`. Local gate: 48 mini-chain tests
  passed; detector scripts exit 0 with summaries read; audit script 4.6 s
  read-only.

### WP-2 — trainer infrastructure (continual-hybrid-representation-design 23/55)
- 0A.1–0A.5 data contract (LSDS-1619 v5.0 pins + feature manifest,
  per-observation `sensor_id` in the mini store with measured L8/L9
  same-phase consistency, min_obs exclusion + QA ingestion path, N0–N4
  normalization arms with versioned sidecars) — commits `983d74c`, `da84a40`,
  `50987ef`, `469c5d0`, `cd36003`.
- 1.1–1.6 convergence-controlled trainer (PlateauMonitor verdicts,
  representation monitors + probes, eligibility-filtered `best.pt`, atomic
  checkpoints with exact-resume, EvalLogger/progress.jsonl/resume semantics,
  CPU throughput probe script) — commits `94d3f22`, `c4fa12f`, `3848692`,
  `70b3caa`.
- 2.1–2.4 model hygiene (distinct `_mamba`/`_cnn_mamba` + duplicate guard;
  JEPA/Barlow full-field failures ROOT-CAUSED to a batch-1 NaN biased-std
  `_barlow_loss` and the double-counted diagonal — fixed `206deab` + `83b7a78`;
  per-observation token channels 2F+1 — `20e22f0`; ±20 % capacity matcher —
  `1534b31`).
- 3.1 alias verification folded in from WP-1's E0 audit; state docs — commit
  `dc2f32e`. Local gate: WP-2 battery **169 passed**; platform gate 1 green;
  real-store smokes read (runner verdict fields, sweep cut step 102,
  probe 6/6 arms ok).

### WP-3 — 32-farm CPU anomaly-probe harness (farm-subset-anomaly-probe 15/20)
- Subset extraction rebuilt with the date-epoch fix (stats.zarr `time` = days
  since **2013-03-30**; the pre-repair script misaligned 370/538 dates) +
  archive-parity membership + completeness-verified `--resume` — commit
  `c56c394`; probe package (B2 phenology baseline, pixel CNN-AE 197,895
  params, Barlow Twins trajectories, GRU-AE wrapper, persistence + cold-LST
  gates, event framing with no-"stress"-wording test, Stage-2 ONNXRuntime
  CPU with torch↔ORT parity 3.4e-7, full provenance.json with
  `claim_rung: L2`) — commit `5c57153`; state docs — commit `dffb2ce`.
- End-to-end `--smoke`: PROBE COMPLETE 2.0 s, outputs read (no zero-filled
  scores, gate distribution plausible, provenance complete). Local gate: 17
  probe + 24 mini_lab + 15 model tests passed. onnxruntime 1.32.0 + onnx
  1.23.2 installed into `geo` (env change acknowledged → DECISION_REQUESTS).

### WP-4 — capstone harness (regional-ssl-representation-evaluation 37/45 agent-side)
- Artifact bindings fail-closed (manifest-mode JSON + `.zarr` tree digest) +
  preregistration freeze record EXIT=0 verdict "bound" — commits `acd1f53`,
  `5f43146`.
- Pre-registered B1–B5 INPUT ladder (B1 `ndvi_lst_rule` FAR-matched control
  first, causality-tested builders, capacity manifest, common scoring
  bridge) — commits `b8caa48`, `3c35d16`.
- Research arms folded in (additive scope recorded first), 3-seed screening
  aggregation + `screening_report.json` — commit `c95878a`; downstream suite
  T1–T5 (frozen-table injection pools, two-track T3 + near_matches,
  cut-based T4, exploratory T5) — commit `4361496`; rolls verified; state
  docs — commit `1193b74`. Local gate: `pytest tests/evaluation -q` → **438
  passed**; four smoke scripts run and read.

### WP-5 — architecture benchmark (37/37 agent-side complete)
- The 11 open task lines closed (combined scenarios, calibration pooling
  C1/C2/C3 + holdout-optimism check, BL-RPCA as real PCP consuming
  `lam`/`iters` — commit `4a5f55d`, `block_bootstrap_by_field_year` —
  `730007e`, interaction analyses Kendall's W — `284e13b`, notebook
  regeneration, verification pass) — final state `4c7f9cc`; 2026-11-29
  re-verification — commit `1c68290`. Local gate: `pytest tests/benchmarking
  -q` → **178 passed**; `make_colab_notebook.py --check` → current; findings
  + pre-registration byte-identical.

### WP-6 — data fixes, platform/Rust gates (data-fix-and-colab-prep 22/33 agent-side)
- Canonical v2 mirror completed additively and sha-verified (5 files;
  `patches.zarr` parity 12,900/12,900 byte-identical); six checkpoint
  `patch_sigma.npz` sidecars verified and seed-42 mirrored canonically —
  commit `68607ae` (`reports/data_gaps/canonical_mirror_v2_2026-11-29.md`).
- Rust reinterpreted native Fedora: build 17.34 s, `maturin develop --release`
  installed `ssl_anomaly_rs-0.1.0`, parity **6 passed** (rtol 1e-6);
  `rust/README.md` rewritten — commit `b26ab2b`.
- Platform: pytest gate 1 **51 passed**, tsc RC=0, vite build ✓ (14.27 s
  WP-6; 10.50 s verifier); runtime screenshot gate FAILED verbatim (no
  browser) — never faked; state docs — commit `75c73e5`.

### WP-8 — novelty prior-art verification (research repo)
- Liu/Klucik 2017 (RSE 202:75-87) + Kakoulli 2026 (Sci Rep,
  doi:10.1038/s41598-026-76069-9) verified ABSENT from the 84-paper matrix
  (greps → 0 0); novelty rephrased as a COMBINATION HYPOTHESIS (pending
  verification, never stated as proven) in `method_design_ssl.md` §7 +
  symmetric EN/FA proposal paragraphs — commit `caba388` (thesis_research).

### WP-9 — three P1 latent defects re-verified (code-audit-2026-11-21-deferred)
- All three were ALREADY fixed 2026-11-22 (`adae60d` farm_own pooled
  reference, `d7432a9` absorption polarity, `b082283` GRU `weight_hh` slice);
  WP-9 verified defect-first — each reproduced on its pre-fix parent in a
  detached worktree (5 failed / 2 failed / 1 failed respectively) and green
  at HEAD; item 24's own commit identified as `e9221cd`. Change created
  manually (CLI absent) — commit `f45e405`. Local gate: 88 + 42 + 51 tests
  green; scratch worktrees removed.

### Unit-battery repair round (2026-11-29, commit `66c607d`)
- 5 stale/latent failures repaired (NDVI-admission hard pin restored in
  `monitor/zonal_dist.py`; dev_log schema drift fail-closed + 4 rows
  migrated value-preserving; `test_real_archive` invariant restored to the
  design-decision-3 absent⇒NaN rule; stale `_temporal_units` unpacking in
  `test_cycle_status_consumers.py`; `spread` preset dropped from
  `run_zonal_dist_study.py` defaults). Full battery after repair:
  `pytest tests/unit -q` → **1525 passed, 206 warnings in 414.88s**;
  parity → **2 passed**.

### Closing consolidation (this pass, 2026-11-29)
- `DECISION_REQUESTS.md` and `HANDOVERS.md` consolidated from all package
  entries (deduplicated; superseded sections updated in place).
- Cross-check of all 12 active + 2 dormant changes: every open task is now
  either checked-with-evidence or parked with a DECISION_REQUESTS entry —
  except the items listed in §5 (Remaining gaps), which are stated, not
  hidden.
- Stale rows fixed: `regional-ssl-representation-evaluation` recounted
  **37/45** (WP-4's row said 35/45 but its own commit `1193b74` had already
  ticked 37) in `INDEX.md` + `todo.md`; todo.md's stale "NEXT: owner runs
  the local extraction handover" line marked SUPERSEDED-do-NOT-run (v2 chain
  complete, hashes verified); the In-progress continual-hybrid "Next: tasks
  0A/1.x/2.x" line updated (those tasks are DONE, 23/55).
- **Correction found during closing:** the "data-architecture analysis"
  document WP-0 reported as not-found DOES exist — untracked, at the PROJECT
  ROOT: `/home/mahdi/RS/Thesis/data_architecture_analysis.md` (21,212 B,
  2026-11-23). Its §14 item 5 contains the 48×48 recommendation ("حفظ 48×48
  — پوشش بیشتر مزرعه") and §8.2 the `(D=538,F=490,K=7,S=48,S=48)` schema the
  change docs inherited. The patch-size DECISION_REQUESTS section was
  updated with this anchor; the change's internal chunking inconsistency is
  now attributable to stale draft remnants predating the owner's 2026-11-24
  variable-bbox decision.

---

## 2. HANDED TO OWNER (commands with local-gate evidence — full text in `HANDOVERS.md`)

| # | Handover | ETA | Gate evidence |
|---|---|---|---|
| H1 | Benchmark notebook §9→§10 on Colab T4 (3 seeds, `--resume`) + `--collect` bundle | `budget.t4_hours` (default 6 h) | benchmarking 178 passed; notebook `--check` current; smoke+bundle audits read |
| H-WP1-1 | Visual review of `/tmp/opencode/vi_review4/` (mini + fields + summaries) | minutes | artifacts regenerated, exit 0, summaries read |
| H-WP1-2 | `scripts/build_mini_phenology.py` (after a positive verdict) | < 1 min | 48 mini-chain tests green; smoke 0.94 s read |
| H-WP2-1 | `scripts/probe_mini_throughput.py` (8 models × 3 units) | ~2–4 min | agent smoke 6/6 arms ok read (mlp 277–422 steps/s; mamba 12–13; peak ~0.99 GB) |
| H-WP2-2 | `scripts/add_sensor_ids_mini.py --dry-run` (optional) | < 1 s | write + idempotent re-read verified |
| H-WP2-3 | `run_mini_experiment.py --to-plateau` smoke-config shape (optional) | minutes | real-store smoke verdict fields read |
| H-WP3-1 | `scripts/build_raw_satellite_subset.py --resume` (32 farms × 538 dates) | ≈11–13 min | builder smoke 5.3 s exit 0; parity smoke PASS |
| H-WP3-2 | `scripts/probe/parity_subset_stats.py` full store | ≈2–4 min | checker smoke 0 failures read |
| H-WP3-3 | `run_probe.py` × seeds 2026/2027/2028 | ≈15–25 min | probe smoke 2.0 s read; ORT parity 3.4e-7 |
| H-WP4-0..6 | Capstone real runs: freeze refresh, screening, input ladder, transfer curves, downstream suite, rolls, gates + findings 26 | 10–40 s … several hours | `pytest tests/evaluation` 438 passed; 4 smoke scripts run and read |
| H-WP5-2 | After first real benchmark run: 13.6 clean-Colab dry run + 15.6 human §7 review | minutes | fixture conventions documented (SMOKE FIXTURE stamp, L0) |
| H-WP6-1 | `benchmark_config.yaml` amendment binding `patch_store_v2.sha256_prefix` + matrix re-gen + tests | 10–15 min | binding facts sha-verified (12,900/12,900; σ sidecars) |
| H-WP6-2 | `bunx playwright install chromium` + re-run runtime gate 7.3 (en + fa) | ~10 min | tsc/vite green; gate failure verbatim twice; server verified serving |
| H-WP6-3 | Re-download the two v2 bundles + sha256/zipfile check | ~285 MB download | verbatim `sha256sum` RC=1 recorded |

Upload requests folded into the decisions (Prep-3/4/5/8): weather sidecar,
ground labels, patch-store disposition, STL features.

---

## 3. BLOCKED-ON-OWNER (decisions, with recommendations — full text in `DECISION_REQUESTS.md`)

Advisor-gated: **A1** stress magnitudes/durations (fallback pre-recorded);
**A2** L4 evidence availability (plan caps at L3); **A3** honest-negative
framing + M1/M2/M3 sign-off.

User-gated: **B1** authoritative daily METRIC product + which platform
candidates start (recommendation: interpolation authoritative for continuous
views, start `visualize-metric-products` first); **B2** completeness-stat
semantics (keep); **B3** rust crate (parity now verified 6 passed; keep only
with a measured speedup, else remove); **B5** skill adoption.

Data-prep: **Prep-3** weather sidecar (blocking minimum); **Prep-4** ground
labels; **Prep-5** patch store — NARROWED by WP-6: the local store is
verified, so the decision is bind (recommended) vs re-extract vs defer;
**Prep-7/10** T4 budgets; **Prep-8** STL features; **Prep-9** incumbent
binding; **Prep-11** BL-RPCA — RESOLVED by implementation (`4a5f55d`), owner
formality only.

Architecture/schema: **canonical 490-field re-index** (recommendation: keep
the additive alias — verified IoU 1.0 on all 490); **patch-size schema**
(recommendation: storage variable bbox + mandatory fixed-size derived view;
fix the change's stale chunking lines when un-held; the 48×48 recommendation
anchor now identified at the project root); **farm subset 5–10** (owner
reviews `figures_perfield/`).

Workflow gates: **vi-repair 2.3 visual verdict** (start with
`mini/L02-02.png`, `mini/R15-18.png`); **mini phenology rebuild** authorise;
**mini-lab fail-closed confirm** (keep fail-closed); **benchmark
pre-registration matrix-hash binding** (one-line amendment, recommended);
**WP-2 confirmations** (probe scheduling before E1; N2/N3/Δt constants; ETa
ceiling; L8/L9 default; QA_RADSAT/ST_QA export); **WP-3** E1 sequencing +
suspected-stress proxy labels (recommended: adapt the mini rule as its own
change with phase-exclusion fixes) + onnxruntime acknowledge + partial-store
disposition; **WP-4 D-1..6** (prereg tag, calibration subset, T4 causal
forecaster, Track-2 producer, dual-ladder framing, local-vs-Colab); **WP-5
D-2..5** (ticking formality, pooled-fill caveat, agreement location, Presto
not called for); **WP-6 D-1..3** (patch-store hash representation, browser
install, bundle re-download); **WP-8 D-2** phenology axis question (wire
existing GDD/landmark vs new axis) and **D-3** matrix/bib additions (Liu
2017 DOI needs publisher-page confirmation); **validate-olmoearth T3 L1
data gate**; **dormant revivals**; **cycle-v3 `--sweep` re-gate**;
**cycle-agnostic-anomaly-path** agreement; **madeline artifact contract**;
**extension open questions 1–4**; **continual-hybrid 0.4** (after E5/E1) +
unscoped groups 4.x–8.x.

---

## 4. HELD / DORMANT

- **WP-7 `date-centric-raw-store` (0/28) — HELD by owner decision; no build
  happened and none should until un-held.** Recommendation when un-holding:
  decide the patch-size schema FIRST (variable-bbox storage vs 48×48), then
  phase 0 (full `Data/Processed/` backup + the 5–10 farm subset), then
  `time2agri` 3.2, `validate-olmoearth-temporal-transfer` 4.1 and the
  farm-subset consumers unblock. Consumers stayed deferred all run
  (verified: no build, `scripts/build_raw_satellite_subset.py` retained for
  later use by WP-3's rebuilt harness).
- **Dormant (await owner revive/reject):** `oracle-floor-audit` (14/15) and
  `patch-alarm-statistic-e1` (0/11) — recommendation: reject unless Prep-5
  answers "re-extract the patch store"; they audit/extend the direction
  finding 25 voided.
- **Superseded archives:** the 15 changes archived 2026-11-24 as historical
  records remain non-evidence (INDEX.md §Superseded).

---

## 5. Remaining gaps (stated, not hidden)

1. `code-audit-2026-11-21-deferred` task 3.1 — the 26 P2 + 10 perf items
   (#7/#13/#14/#18/#27 + perf 1,3,4,6,7,8,9,10) remain open agent-side work,
   deliberately not done in this workflow (out of WP-9's scope); tracked in
   the change, not parked on a decision.
2. `continual-hybrid` groups 4.x–8.x (32 boxes) are unscoped by design —
   recorded in DECISION_REQUESTS; do not start without a recorded scope.
3. `data-fix-and-colab-prep` 1.x/2.x owner uploads are still missing
   (weather_daily/stl_features/ground_labels confirmed absent 2026-11-29).
4. Runtime screenshot gate 7.3 cannot pass until a browser is installed —
   two verbatim failures recorded; H-WP6-2 is the fix path.
5. WP-4 tasks 6.2/7.5 (findings 26 EN+FA) intentionally produce no file yet —
   no real number exists (prime directive 2); the renderer is tested and
   runs only after H-WP4-1..5.
6. The stale v2-cycle "NEXT" line in todo.md was superseded in place, not
   deleted (history preserved; HANDOVERS H3 carries the do-not-run).
7. `data_architecture_analysis.md` sits untracked at the project root —
   commit or move it if it is to be citable.

---

## 6. Validation-ladder rungs of every claim in this workflow

- **L0/L1 (plumbing, file/commit-state facts):** WP-0 housekeeping; WP-6
  mirrors/gates; WP-9 re-verification; ledger/verifier facts; all counts in
  this report.
- **L1 (model-adjacent infrastructure correctness):** WP-2 trainer/monitors
  (spec-scenario tests, exact-resume trajectory equality); WP-1 retention
  flags + consumer fail-closed behaviour; WP-8 novelty positioning
  (hypothesis, explicitly pending verification).
- **L2 (controlled-deviation sensitivity evidence ONLY, never stress
  detection):** WP-3 probe harness outputs (claim_rung field enforces it);
  WP-4 synthetic T2 cells + screening runner; WP-5 fixture benchmark
  (SMOKE FIXTURE stamp, rung L0 on manifests); finding-28 screening numbers
  remain 1-seed screening, not evidence.
- **L3+:** nothing claimed. The capstone's own pre-registered ceiling is L3
  same-region, and it stays unclaimed until the owner runs H-WP4-1..5.
- The proxy rule stays magnitude-only; "anomaly" is never "stress" anywhere
  in produced artifacts (enforced by tests in WP-3's event framing).

---

## 7. Verification-gate record (verbatim)

| Gate | Command | Result | Run by |
|---|---|---|---|
| Unit battery (after repair `66c607d`) | `geo python -X utf8 -m pytest tests/unit -q --no-header --tb=line` | **1525 passed, 206 warnings in 414.88s** (was 5 failed / 1520 passed) | workflow repair round |
| Parity | `geo python -X utf8 -m pytest tests/parity -q` | **2 passed in 0.49s** | workflow repair round |
| Rust parity (re-run 2026-11-29) | `geo python -X utf8 -m pytest tests/parity/test_backends_parity.py tests/unit/test_backends.py -q --no-cov` | **6 passed, 2 warnings in 0.32s** (rtol 1e-6) | closing agent (first-hand) |
| Platform gate 1 (re-run 2026-11-29) | `geo python -X utf8 -m pytest tests/unit/test_platform_data_contract.py tests/unit/test_platform_bilingual.py -q --no-cov` | **51 passed in 47.81s** | closing agent (first-hand) |
| tsc | `cd platform && node node_modules/typescript/bin/tsc --noEmit` | **PASS exit=0** (no output) | verifier |
| vite | `mkdir -p platform/.tmpbuild && TMPDIR=platform/.tmpbuild node node_modules/vite/bin/vite.js build` | **PASS exit=0** — `✓ built in 10.50s` (2485 modules; dist/index.html 35,977.62 kB) | verifier |
| Runtime screenshots | serve_tiles on :8765 (HTTP 200 on /scenes) then `node scripts/capture_platform_screenshots.mjs --out reports/screenshots/audit --locale en` | **FAIL exit=2** — verbatim: `[capture] no Chrome/Chromium binary found.` + `pass --executable /path/to/chrome (or set CHROME_PATH).` — no browser installed (AGENTS §3 gate 3); server verified serving, then killed; never faked | verifier (also WP-6: NODE_RC=2, same message) |
| Tile concurrency | 12-thread burst precondition: tile-server code changed today | **n/a** — `git log --since 2026-11-29` over serve_tiles.py/test_tile_concurrency.py/platform components is empty; last touches 2026-11-07/14 | verifier |
| Benchmarking suite | `pytest tests/benchmarking -q` | **178 passed in 137.40s** at `4c7f9cc` | WP-5 re-verification |
| Evaluation suite | `pytest tests/evaluation -q` | **438 passed** at `4361496` | WP-4 |
| WP-2 battery | 13 suite files | **169 passed** | WP-2 |
| WP-9 targeted | indicators+contamination+patch_model / farm_local / platform gate | **88 passed / 42 passed / 51 passed** + 3 pre-fix worktree reproductions (5, 2, 1 failed) | WP-9 |

Package commits (impl): `5a180f2`, `346adb3`, `29b62a3`, `421ef5f`,
`d37846a`, `f1e7894`, `8ccd01b`, `f45e405`, `13c718c`, `91f2b4e`, `b9d5583`,
`9816aaa`, `9a30efe`, `983d74c`, `da84a40`, `50987ef`, `469c5d0`, `cd36003`,
`94d3f22`, `c4fa12f`, `3848692`, `70b3caa`, `206deab`, `83b7a78`, `20e22f0`,
`1534b31`, `dc2f32e`, `c56c394`, `5c57153`, `dffb2ce`, `acd1f53`, `5f43146`,
`b8caa48`, `3c35d16`, `c95878a`, `4361496`, `1193b74`, `4a5f55d`, `730007e`,
`284e13b`, `0e55b5b`, `824e63e`, `4c7f9cc`, `1c68290`, `68607ae`, `b26ab2b`,
`75c73e5`, `66c607d`. Research repo: `e37dcef`, `caba388`.

---

## 8. Where to go next (owner's shortest path)

1. Answer the two blocking-minimum decisions: Prep-3 (weather sidecar) and
   Prep-5/D-WP6-1 (bind the verified patch store).
2. Do H-WP1-1 (visual verdict) — it unblocks the mini chain cheaply.
3. Run H-WP2-1 (2–4 min) so E1/E2 can be sized.
4. Then the Colab benchmark (H1) and the capstone screening (H-WP4-1) —
   everything else waits on those or on the advisor (A1–A3).
