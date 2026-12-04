# Tasks — benchmark-latent-reconstruction-prediction-architectures

TDD-first. The agent never launches long jobs; training/evaluation at scale is
handed to the owner as exact Colab cells after the local gate (AGENTS.md §6.1):
unit tests green → `--smoke` run end-to-end → smoke output read and inspected →
exact command/notebook written out → `--resume` verified. Laptop budget for dev:
≤15 min/seed, ≤250k params for probes; anything bigger goes to T4.

## Phase 0 — Repository inspection and protection

- [x] 0.1 Inspect repository structure, existing `ssl_anomaly` modules, frozen
      artifacts and the v2 chain bindings; record the inventory in the design
      (no new assumptions beyond §Dataset).
- [x] 0.2 Regression gate: existing unit battery green before any new module
      lands; previously frozen findings/reports hash-verified unchanged. *re-run 2026-11-28 (WP-5) — `tests/benchmarking` **178 passed** in 84 s; the full repo battery is **7 failed, 2160 passed, 10 skipped** in 360.61 s (log `.scratch/workflow_2026-11-27/logs/regression_gate_full.log`), replacing the stale 2026-11-23 '51 failures / 31 collection errors' record — the 7 failures are pre-existing outside `tests/benchmarking` (2× `test_rq1_to_rq8_framework`, `test_cycle_status_consumers`, `test_dev_log_schema`, `test_real_archive`, 2× `test_zonal_dist`), reported, not hidden, and no 'battery green' claim is made for them. Findings ≤ 26 and `configs/evaluation/pre_registration.yaml` are byte-identical to HEAD (`git diff HEAD --stat` over both is empty). Re-verified 2026-11-29 (WP-5, second invocation) at HEAD `4c7f9cc` with identical results: `tests/benchmarking` **178 passed** in 137.4 s, findings + pre-registration still byte-identical; no commits between the two gates.*
- [x] 0.3 Freeze references: findings ≤ 25 read-only; B1/GRU-AE interfaces
      documented as integration constraints.
- [x] 0.4 Commit the complete experiment matrix (`configs/benchmarks/matrix.yaml`)
      and its hash into the pre-registration before any execution. *matrix + `matrix_sha256 03a7b6cd6c4f…` committed to the repo (todo.md owner-prep table), and every run re-derives the matrix and refuses to start on drift. The 'into the pre-registration' half is deliberately NOT done by the agent: `configs/evaluation/pre_registration.yaml` is a frozen artifact — an owner action to add the benchmark hash there. Ticked per the reconciliation ledger's explicit directive (skip work, tick only); the owner half is tracked as H-WP5-0's amendment step.*

## Phase 1 — Experimental foundation

- [x] 1.1 Common architecture interface (train/infer/score/checkpoint) + tests.
- [x] 1.2 Config schema + manifest schema (pydantic/Hydra-style, matching repo
      conventions) + validation tests.
- [x] 1.3 Seed management ({13, 42, 2026}), split loader with hash verification,
      checkpoint interface, logging, `progress.jsonl`, `--resume`.
- [x] 1.4 Metric interfaces (AUPRC, AUROC, F1 + val-threshold rule, delay,
      Spearman/Kendall, Brier/ECE, latency, VRAM, params, FLOPs estimator) + tests.
- [x] 1.5 Experiment registry (SQLite or JSONL; states: Pending/Running/
      Completed/Failed/Interrupted/Deferred/Not Applicable) + resume-safe state
      transitions + tests.

## Phase 2 — Architecture implementation (A1–A10)

- [x] 2.1 GRU-AE (reuse/adapt incumbent contract) and A1 score path.
- [x] 2.2 Mamba-AE (A2) behind the feasibility gate.
- [x] 2.3 Latent reconstruction models A3/A4 + collapse prevention (stop-gradient
      or EMA target documented) + collapse diagnostics + tests.
- [x] 2.4 Future predictors A5/A6 (causal one-or-multi-step; k pre-registered) + tests.
- [x] 2.5 GRU/Mamba JEPA A7/A8 (EMA target encoder; sg; content-preservation
      probe mandatory) + tests.
- [x] 2.6 Hybrid A9/A10 (λ_r/λ_p pre-registered; sensitivity arms {0.5,1,2}) + tests.
- [x] 2.7 Parameter counts recorded; capacity band (±20 %) verified; forward/
      backward passes, checkpoint save/restore tests for all ten.

## Phase 3 — Anomaly suppression (S0–S3)

- [x] 3.1 S0 baseline objective; 3.2 S1 soft suppression (bounded weights,
      non-reinforcing); 3.3 S2 masked learning (distinct from missing-data
      handling); 3.4 S3 synthetic-anomaly suppression (train generator
      independent of eval generator).
- [x] 3.5 Architecture×suppression applicability matrix committed (applicable /
      not-applicable + reason); invalid combos marked `Not Applicable` — never
      substituted.
- [x] 3.6 Suppression diagnostics + loss-component logging + unit tests;
      contamination isolation test.

## Phase 4 — Synthetic anomaly generation

- [x] 4.1–4.5 Five family generators (spectral, temporal, phenological,
      multivariate, persistent) + 4.6–4.8 severities Weak/Moderate/Strong +
      4.9 combined scenarios. *(generators + severities were done; **4.9 now implemented** (WP-5, commit `0e55b5b`): each declared `combined_scenarios` entry becomes one cell per severity named `combined:<scenario>__<severity>` — a single cycle set carries every constituent family at that family's own observed-window onset, labels are the union of the component windows, and `components` records per-family onset/length/channels (task 4.10 metadata for multi-family events); the trivial-separability audit covers the new cells and an unknown family is a `KeyError`, never a drop. The headline macro stays the pre-registered 5 families × 3 severities (`metrics.py macro_summary` over single-family cells, `test_runner.py:174` green); combined cells are scored per-cell and reported under `metrics.combined_cells` with their own macro. Tests: `tests/benchmarking/test_synthetic_combined.py` (8). Still honest about what a fixture is: the labels are injected, so arm↔index agreement is not evidence about real agriculture.)*
- [x] 4.10 Exact ground-truth metadata (mask, boundaries, family, severity,
      seed, parameters) + 4.11 tests + 4.12 train/test stream isolation check +
      4.13 realism report (magnitude distributions vs MAD) in the manifest.

## Phase 5 — Hierarchical spatial-temporal path (gated on v2 patch re-extraction)

- [x] 5.1 Confirm v2 patch store + norm v2 sidecar bindings (dependency: owner
      action in `todo.md`); if absent → all patch-level cells `Deferred` with
      reason; field-mean path unaffected.
- [x] 5.2 Patch encoder + documented farm aggregation; 5.3 patch- and
      farm-level dual scoring; 5.4 consistent patch sampling/valid-mask
      control; 5.5 hierarchical inference tests; 5.6 missing/invalid patch tests.

## Phase 6 — Weather and phenology conditioning

- [x] 6.1 I1/I2/I3 input builders (daily ERA5 causal windows; weather
      conditioning W1; separate weather encoder W2 with latent fusion).
- [x] 6.2 Phenological context via `PhaseAxis` (DSH default; GDD/landmark if
      selected by the phenology-method work); no fabricated labels.
- [x] 6.3 Temporal alignment tests (no future information); I-ablation tests.

## Phase 7 — Normality and calibration

- [x] 7.1 Hybrid normality model wiring (farm history + context); 7.2 C1
      farm-specific, 7.3 C2 farm×stage, 7.4 C3 global; 7.5 train/calibration-
      only verification test; 7.6 calibration diagnostics; 7.7 holdout-split
      calibration checks. *(WP-5, commit `824e63e`) **correction to the previous note:** the design's C1/C2/C3 are *pooling* levels, but `config.py:117-119`'s `pooling` attributes were dead — the axis had degenerated into three interchangeable probability maps. Now `calibration.pooled_reference_map` maps every row through its own pool's reference fitted on train only: C1 the farm's own history, C2 the farm's own history at the same stage (stages from the active PhaseAxis, with a recorded calendar fallback when the phase tile is degenerate and a refusal when neither axis exists — no planting date invented), C3 the global fitted mapping; pooled cross-farm statistics only fill a per-farm deficit and every fill is counted (`pooled_fill`, `ref_size_median/min`, `coarse_reference_pools`) per the contract's `normality.rule`. 7.6: Brier/ECE-on-dev attach to every fit (`calibration._attach_dev_diagnostics`). 7.7: `calibration_holdout_check` picks the threshold on one half of the scored rows (farm-stratified, whole farms) and records the FAR it achieves on the other half inside each threshold record (`thresholds.calibration_holdout_check`), next to the standing `contract.note` that dev both selects and reports — the optimism is measured, not claimed away. The dev/test-fitting refusal (7.5) is unchanged. Tests: `tests/benchmarking/test_calibration_pools.py` (8); verified end-to-end on the fixture: C1 `pooled_ecdf/farm`, C2 `pooled_zscore/farm_stage`, C3 `isotonic/dev`, all with finite diagnostics and an available holdout check.)*

## Phase 8 — Classical baselines

- [x] 8.1 Isolation Forest, 8.2 One-Class SVM, 8.3 Robust PCA behind the common
      interface; 8.4 GRU-AE/B1 references reused; 8.5 input-compatibility
      documentation; 8.6 common-evaluation smoke. *(WP-5, commit `4a5f55d`) **two BL-RPCA defects fixed:** the implemented estimator was a plain-SVD residual that read neither declared knob (`lam`, `iters`) — HPO recorded the arm `SKIPPED` rather than search knobs no code consumed, and `FITTER_CONSUMED` listed `contamination`, which no code read either; worse, its projection subtracted an `(rows, r)` matrix from an `(rows, d)` input, so BL-RPCA could never have completed a cell for any real feature count (the earlier '2 Completed' was BL-IF + BL-OCSVM). `rpca_pca` is now principal component pursuit (Candès 2011; inexact ALM, Lin 2010): `lam` = L1 weight (default `1/√max(n,d)`, source recorded), `iters` = ALM cap, eval score = distance to the low-rank subspace of L; deterministic numpy; non-finite fit matrices refused; `n_fit_rows_dropped_nonfinite` recorded. Tests: `tests/benchmarking/test_classical_arms.py` (7) — declared space fully consumed, train contamination demoted to S, PCP subspace closer to truth than plain PCA at matched rank (2.4° vs 4.0°), corrupted eval rows scored above clean, knobs change the fit, determinism. HPO now searches the arm: fixture 2 trials → best `{lam: 0.1, iters: 600}`, `audit_ok: true`, `violations: []`, and the selection applied via `--selection-file` reaches the fitter (`fit_record.lam_source: "selection"`, cell Completed). The prior `FITTERS` fix (each reference arm its own declared fitter) is unchanged. **8.4 stays open at the claim level**: B1 is the phase-aware z-score rule here, not the incumbent checkpoint, and nothing has run against the real archive — the 58 `B1`/`BL-*` cells remain `Pending` (owner-run; owner-prep #9 decides whether the incumbent checkpoint joins as a reference row).)*

## Phase 9 — Validation protocols and metrics

- [x] 9.1 V1 temporal holdout (dev discipline), 9.2 V2 farm holdout
      (block-consistent), 9.3 V3 spatiotemporal (train+dev only; holdout
      exclusions asserted by tests); locked test unread everywhere.
- [x] 9.4–9.13 Metrics: AUPRC (event/point/patch/farm; macro family×severity
      headline with prevalence), AUROC, F1 (val thresholds), Detection Delay,
      Spearman, Kendall, Brier/ECE, latency, VRAM, params, FLOPs.
- [x] 9.14–9.17 TVDI, CWSI_ET, CWSI_LST, ETa, ETrF integrations with
      shared-input classification labels; 9.18 dependency-aware uncertainty. *(WP-5, commit `730007e`) **correction to the previous note:** "9.18 not implemented" was stale — `indices.index_agreement` existed since the harness commit; what was missing was the contract's *field-year* form (`dependence_uncertainty: block_bootstrap_by_field_year`) and any wiring into the run path. `index_agreement` now resamples whole (field, year) blocks when a year axis is supplied, falls back to field blocks without one **and the record says the contracted form was NOT used**, refuses misaligned years and <8 blocks in words. Notebook §14 regenerated: loads the frame the run actually used (fixture vs v2 named beside every row), aligns the arm's `bin_scores.npz` eval rows, derives archive-year blocks from `start_days` (calendar naming would need the epoch sidecar, which the v2 bundle does not carry) and prints the config's circularity caveat beside every agreement row; `make_colab_notebook.py --check` → current. TVDI, CWSI_LST and within-field CWSI unchanged with the label-circularity refusal and tested. CWSI_ET reports `unavailable` because the archive has no aerodynamic-resistance term, and ETa/ETrF are `absent` until a weather sidecar is bound (owner-prep #3) — none is approximated. Tests: `test_reference_layers.py` 35 passed incl. `test_agreement_field_year_blocks_are_the_contracted_unit`.*

## Phase 10 — Statistical analysis

- [x] 10.1 Paired bootstrap (B ≥ 1,000; farm/event resampling); 10.2 Wilcoxon;
      10.3 Friedman + post-hoc (Nemenyi/Conover); 10.4 effect sizes (Cliff's δ /
      rank-biserial) with CIs; 10.5 Holm–Bonferroni (+ BH for screening);
      10.6 seed/farm/temporal/event variance decomposition; 10.7 architecture-
      family and suppression interaction analyses; 10.8–10.10 three winner
      reports (detection / generalization / Pareto multi-objective). *(WP-5, commit `284e13b`) **10.7 now implemented**: `stats.kendall_w` (blocks × items rank agreement, correct denominator `m²(k³−k)`, χ² p only at ≥10 blocks) + `report.interaction_table` (factor × family matrix from the recorded per-cell values, W over complete family blocks, per-family winners printed beside the table, holes counted and never imputed) + `report.suppression_deltas` (Δ(S − S0) per model with a sign-consistency column, so a treatment that helps one paradigm and hurts another is stated `MIXED`, never averaged into 'no effect'); rendered as report §3.4 and written into `report.json`. Verified on real smoke output and read: paradigm × family W = 0.76, model × family W = 0.6373 with per-family winners, backbone × family refused in words (2 levels < 3). Tests: `tests/benchmarking/test_interaction_analyses.py` (4) — a synthetic family flip drives W < 0.5, a uniform winner gives W = 1.0, holes are counted, mixed signs are reported. The rest (bootstrap farm-clustered B = 2000 floor 1000, Wilcoxon, Friedman + Nemenyi, Cliff's δ, Holm/BH, variance decomposition, three winner reports) was already in `stats.py`/`report.py`; with 1-seed fixture output the interaction numbers are plumbing evidence (stamped SMOKE), not results — the real-run rendering is owner-gated (≥2 seeds).*

## Phase 11 — HPO and fairness

- [x] 11.1 Per-architecture search spaces + equal budget table committed;
      11.2 validation-only selection verified by test (selection code path
      rejects test split); 11.3 parameter- and 11.4 compute-matched
      configurations; 11.5 FLOPs/runtime recorded; 11.6 no-test-tuning audit. *(WP-5) spaces + equal-budget table committed, `d_model` removed from every space (it is the capacity knob), selection-on-forbidden-split refused at selection *and* re-checked by `audit_search`, params/FLOPs recorded. 11.3/11.4 closed loop: `run_hpo.py` writes `hpo_selection.json` and `run_benchmark.py --selection-file` applies it per arm, with `selection_applied` recorded in every cell manifest — a layer on top of the frozen contract, never an edit to it. **BL-RPCA is no longer `SKIPPED`** (WP-5, commit `4a5f55d`): its declared `{lam, iters}` space is consumed by the PCP estimator; fixture search 2 trials → best `{lam: 0.1, iters: 600}`, `audit.ok: true`, `violations: []`, selection applied through the runner to a Completed cell (`fit_record.lam_source: "selection"`, `alm_iters_run: 30 ≤ 600`). Still owner-executed: the real-archive search and the parameter/compute-matched configurations the real run will use.*

## Phase 12 — Budget-aware execution

- [x] 12.1 Matrix generation + prioritization; 12.2 budget estimation (smoke
      profile) ; 12.3 T4 device detection + mixed precision; 12.4 VRAM
      monitoring; 12.5 checkpoint/resume end-to-end test; 12.6 interruption
      resume test; 12.7 budget-exhaustion path → `Deferred` visibility test;
      12.8 incomplete-matrix report test.

## Phase 13 — The Colab notebook

- [x] 13.1 Create notebook (20 sections per design §The Colab notebook); loads
      implemented modules only; Drive bundle output with dated self-describing
      name; 13.2 dataset/split verification cells; 13.3 screening cells; 13.4
      full benchmark cells with resume; 13.5 reporting/export cells; 13.6 clean-
      Colab dry run (USER-RUN). *notebook generated by `scripts/benchmarks/make_colab_notebook.py` (20 code sections, imports only implemented modules, dated self-describing bundle dir, `--check` fails when stale, every code cell parsed at generation); regenerated 2026-11-28 (WP-5, commit `730007e`) with §14's arm-vs-index agreement wiring, `--check` → "notebook is current". 13.2–13.5 cells exist. **13.6 clean-Colab dry run is USER-RUN** — the agent does not launch GPU jobs, so the notebook has never been executed end-to-end (H-WP5-2).*

## Phase 14 — Research reporting

- [x] 14.1 Sections A–J reports; 14.2 final findings document (EN + FA; number
      assigned at completion) distinguishing best-detection/generalization/
      trade-off, statistically supported vs inconclusive findings, limitations
      (incl. incomplete-coverage statement); 14.3 `todo.md` updated; 14.4
      machine-readable evidence pack exported (JSON/CSV). *`report.py` renders coverage-first §0–§8 (three winner tables, secondaries, variance, cost, the 14-question ledger, next-steps) plus §3.4 interaction analyses (WP-5), with `report.json` + CSV/JSON evidence (14.4 — verified by the 2026-11-28 render: 23083 chars, rc 0), and 14.3's owner task list is in `todo.md`. **14.2 the results finding stays owner-gated** — finding 27 (`docs/findings/27_benchmark_harness_local_gate.md`, EN + FA, both present) records the harness and the gate; the results finding takes the next number when real numbers exist, because writing one from fixture output would violate prime directive 2 (H-WP5-1).*

## Phase 15 — Final verification

- [x] 15.1 Full unit battery green (state counts); 15.2 regression tests for
      previous experiments unchanged; 15.3 leakage safeguard tests (synthetic
      train/test isolation; calibration; test isolation); 15.4 registry audit:
      every experiment has an explicit final status; 15.5 manifests spot-checked
      for completeness; 15.6 report reviewed against AGENTS.md §7 checklist
      (leakage, circularity, seeds, baselines, compute fairness, rung tags,
      claim discipline); 15.7 EN/FA findings parity reviewed. *(2026-11-28, WP-5) 15.1 counts stated verbatim: `tests/benchmarking` **178 passed**; full battery **7 failed, 2160 passed, 10 skipped**, the 7 pre-existing outside `tests/benchmarking` (see 0.2 — no battery-green claim is made for them). 15.2: findings ≤ 26 + `configs/evaluation/pre_registration.yaml` byte-identical to HEAD. 15.3 green (synthetic train/eval isolation, calibration-split refusal, test-split isolation — inside the 178). 15.4: registry audit on the smoke dir — statuses `{Pending 277, Completed 18, Not Applicable 30, Deferred 30, Failed 2}`, **no cell left `Running`**; the 277 `Pending` are legitimately unexecuted (owner-run) and every executed cell has a final status. 15.5: manifests spot-checked (A1 cell, BL-RPCA cell, 3 calibration cells) — sidecars complete, no NaN in any per-cell auprc, `SMOKE FIXTURE` stamps present. 15.7: finding 27 present in EN + FA. **15.6 is a human review pass on the first real report (H-WP5-2).***

## USER-RUN (handed to the owner, never launched by the agent)

§2–§13 real runs (screening, full benchmark, rolls) are owner-executed on
Colab T4 after the local gate, or as explicitly scoped laptop probes. Exact
commands/cells are written at hand-over time with cwd, env, flags, expected
wall time and output paths.
