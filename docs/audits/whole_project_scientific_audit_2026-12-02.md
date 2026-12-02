# Whole-project scientific-validity audit — 2026-12-02

**HEAD:** `7e4128d7defb4636f8490c73db6d5d1201fd0723`
**Scope:** the whole `thesis_implementation` repository **except `cropstress_agent`** (that agent's findings belong in a separate OpenSpec change and are deliberately excluded here). Sources reviewed: scripts, `src/ssl_anomaly`, `growth_anomaly`, docs/findings, docs/audits, and committed JSON reports.
**Status convention:** every finding below is marked **Verified** because the named source was re-read directly at this HEAD during this audit. No finding is marked `Audit-reported — needs owner verification`. Where the prior audit brief's line number, path, or interpretation was wrong, the correction is stated inline and repeated in §"Corrections to the prior audit brief".
**Severity:** **P1** = invalidates a scientific claim; **P2** = weakens a claim or its reproducibility; **P3** = minor/presentation defect with a scientific edge case.

> **Disclaimer — binding.** This is a provenance and claim-integrity audit, not scientific validation. Passing `pytest`, `tsc`, a build, or a smoke run says nothing about whether a detector detects water/salinity stress. No validation-ladder rung is upgraded by this document: L1/L2 stays L1/L2, and nothing here is L3, L4, or L5 evidence. Correlation with a CWSI proxy is not diagnostic accuracy, and a synthetic injection is not an agronomic stress label. Every minimal fix below is a *claim or provenance* fix; none of them converts a proxy result into ground truth.

## Findings at a glance

| # | Severity | One-line defect | Status |
|---|---|---|---|
| 1 | P1 | RQ5 "early detection"/"Causal Online LOYO" target is a synthetic onset on the latest years, but provenance claims real CWSI stress labels | Verified |
| 2 | P1 | Finding 11 calls a CWSI top-20% proxy "verified" and RQ1 "NOT RUN", while committed reports show RQ1–RQ8 results and a failed validation gate | Verified |
| 3 | P2 | 35.7% non-finite cells zero-filled; single-seed degenerate CIs; NaN correlation; `splits_sha256: "unknown"` | Verified |
| 4 | P2 | `build_splits_490.py` hash-of-field-id blocks are documented as "spatial blocks" | Verified |
| 5 | P2 | `growth_anomaly` test "blocks" are management prefixes; winner ranked on a labelled field (177) | Verified |
| 6 | P2 | Superseded finding-24 metrics JSON carries no machine-readable invalidation banner | Verified |
| 7 | P3 | RQ5 report emits `NaN` and a zero-width CI as if they were measurements | Verified |

---

## Finding 1 — RQ5 early warning: synthetic onset mislabelled as CWSI-derived real stress

**Severity:** P1 (invalidates the early-warning claim and its provenance). **Status:** Verified.

**Evidence (verbatim):**
- `scripts/run_rq5_early_detection.py:42` — `y_stress = archive.get("y_stress", np.zeros(len(X)))`. This value is never read again in `_inject_onset_on_real_cycles`; it is dead code.
- `scripts/run_rq5_early_detection.py:49-60` — `# Mark test cycles (last ~20% of years) as stressed for RQ5 evaluation`, `n_test_years = max(1, len(uniq_years) // 5)`, `test_years = set(uniq_years[-n_test_years:])`, `if int(years_arr[i]) in test_years: is_stress[i] = 1`. Positives are **calendar membership**, not stress.
- `scripts/run_rq5_early_detection.py:65-68` — `X[i], _ = inject_growth(X[i], kind="gradual", start=start_bin, duration=max(3, K // 8), magnitude=float(rng.uniform(0.3, 0.7)), band=0, shift=1,)`. The "onset" is an injected gradual deviation, with its bin drawn uniformly from `rng.integers(K // 4, 3 * K // 4)` (`:62`).
- `reports/rq5_early_detection.json:63` — `"y_stress_proxy": "real_cwsi_et_zonal_top20pct"`, alongside `"eta_deficit_source": "metric_zonal_eta_daily"` and `"cwsi_source": "metric_zonal_cwsi_et"` (`:64-65`). None of these fields participated in label construction.
- `docs/findings/11_rq1_to_rq8_empirical_framework.md:86` — `تحت اعتبارسنجی علّی گامبهگام (`Causal Online LOYO`) و کالیبراسیون آستانهٔ همهٔ روشها روی نرخ هشدار کاذب یکسان ۵٪ (`FAR = 5%`):` ("under stepwise causal validation (Causal Online LOYO) ...").

**Correction to the prior brief:** the instruction "drop LOYO unless a real LOYO loop exists" is **not supported**. A held-out-year loop does exist: `src/ssl_anomaly/eval/early_detection.py:165-190` defines `run_loyo_early_detection`, selects 5 evenly spaced years (`:176-181` `eval_years = [uniq_years[i] for i in sel]`), and for each fold fits training data with `tr = np.where((years != yr) & (is_stress == 0))[0]` and validates with `va = np.where(years == yr)[0]`, refitting the SSL scorer per fold at `:203` (`epochs=16, seed=seed + yi`). The defect is the *target and provenance*, not the loop. Also, "causal" here means online/no-future-information scoring, not counterfactual identification; the doc does not make that distinction.

**Why it matters scientifically:** a detector evaluated against an onset it was told to inject, on cycles selected because they are in the last fifth of the archive, can only measure sensitivity to a synthetic perturbation under a favourable calendar prior. It cannot support "early detection of stress" (L4), nor even a clean L3 claim about new years, because "stressed" and "test-year" are the same variable. The CWSI provenance string is false attribution: a reader would reasonably infer the 160/799 CWSI-labelled cycles defined the positives, when they did not. This is prime-directive violation #3 (honest provenance) and the circularity item of the ML review checklist. Defensible rung: **L2 on synthetic deviations only**.

**Minimal fix:**
1. Rename the target everywhere to `synthetic_injected_onset_on_latest_years`; delete the unused `y_stress` read at `:42` or assert it is `None`.
2. In `reports/rq5_early_detection.json:63-65`, remove `y_stress_proxy` (or set it to `null` with `"reason": "target is injected gradual onset on latest-year cycles"`) and remove the ETa/CWSI source fields that imply real labelling.
3. Change `docs/findings/11...:86` to "synthetic-onset held-out-year probe (5 evenly spaced folds, seeded, one seed), not agronomic early warning"; keep the LOYO loop but state that only the latest-year folds carry injected positives.
4. Replace "Causal" in detector names with "Online" unless a causal identification argument is written down.

---

## Finding 2 — Finding 11: verified-label language and "NOT RUN" contradict committed RQ1–RQ8 reports

**Severity:** P1 (invalidates the headline status of the empirical framework). **Status:** Verified.

**Evidence (verbatim):**
- `docs/findings/11_rq1_to_rq8_empirical_framework.md:19` — `**برچسب تنش Verify شده فعال:** ... y_stress از طریق زونال استات CWSI_ET (top-20% threshold) محاسبه شده است (160 تنش / 799 کل)` ("active verified stress label ... y_stress computed from CWSI_ET zonal stats (top-20% threshold), 160 stress / 799 total").
- `docs/findings/11...:30` — `**NOT RUN** — RQ1 بر روی ویندوز به دلیل PermissionError در ایجاد ThreadPool ... اجرا نمیشود` ("NOT RUN — RQ1 on Windows due to PermissionError in ThreadPool creation"), followed by `y_stress اکنون Validate شده است` ("y_stress is now validated"). The same claim is repeated at `:34`, `:156`, `:170`, and `:165`.
- `docs/findings/11...:120` — `**گذر نشد** — دروازه چندپروکسی غیردایرهای (`multi_proxy_non_circular_gate`) با `gate_passed = False` نتایج را برمیگرداند و اصطلاح مجاز `unvalidated_spectral_thermal_anomaly` است` ("did not pass ... gate_passed = False ... permitted term is unvalidated_spectral_thermal_anomaly"). Confirmed in `reports/rq7_rq8.json:26` `"gate_passed": false` and `:70` `"gate_passed": false`.
- `reports/rq1_benchmark.json:3-18` — `"data_source": "real490"`, top-level `"n_fields": 490`, `"n_cycles": 799`, `"y_stress_proxy": "real_cwsi_et_zonal_top20pct"`.
- `reports/rq1_benchmark.json:24-27` — `"n_fields": 370`, `"n_cycles_evaluated": 799`, `"n_loyo_folds": 13`, with `held_out_years` 2013–2025 (`:28-42`).
- `reports/rq1_benchmark.json:43-139` — eight detectors with full metrics (`SSL_MaskedTransformer`, `B1_PhaseZScore`, `B1_CUSUM_SlowDrift`, `B3_ECOD`, `NDVI_Threshold_Alarm`, `CWSI_Threshold_Alarm`, `RF_Baseline`, `GBT_Baseline`), e.g. `CWSI_Threshold_Alarm` `"auc_pr": 0.5791615228244074`; paired Wilcoxon results at `:141-261`.
- RQ2–RQ8 reports exist as committed artifacts: `reports/rq2_pretexts.{json,csv}`, `rq3_lst_ssl.{json,csv}`, `rq4_cloud_and_stability.{json,csv}`, `rq5_early_detection.{json,csv}`, `rq6_xai.{json,csv}`, `rq7_probing.csv`, `rq7_rq8.{json,csv}`.

**Why it matters scientifically:** a CWSI top-20% threshold is a *derived proxy from a model input*, not validated stress ground truth; calling it "verified" is exactly the "proxy labels named as validated ground truth" checklist item, and it directly contradicts the document's own `gate_passed = False` and its own `Anomaly ≠ Stress` positioning (`:13-15`). The "NOT RUN / Windows PermissionError" text is stale: it describes an environment that no longer applies and hides a completed 13-fold benchmark. A reader cannot determine from finding 11 which RQ results are current, and the coexistence of "verified" and "gate failed" in one document makes the validation gate appear advisory rather than binding.

**Minimal fix:**
1. Rewrite `:19`, `:30`, `:34`, `:156`, `:165`, and the summary table `:152-165` from the committed reports: RQ1 **ran** on the locked 370-field / 799-cycle split with 13 LOYO folds and 8 detectors (not 490 fields for the result itself; 490 is the archive size).
2. Replace every "Verify/Validate شده" label with `CWSI_ET zonal top-20% proxy (unvalidated)`, and state `gate_passed = False` / permitted noun `unvalidated_spectral_thermal_anomaly` in the same paragraph as any performance number.
3. Mark the finding-24-derived severity discussion superseded by finding 25 where applicable (see Finding 6 below), and remove the Windows-PermissionError explanation from the status column.

---

## Finding 3 — Zero-fill of 35.7% non-finite cells, single-seed CIs, NaN correlation, unknown split hash

**Severity:** P2 (weakens RQ1/RQ2 metrics and breaks reproducibility checks). **Status:** Verified.

**Evidence (verbatim):**
- `scripts/run_rq2_pretexts.py:296` — `X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)`.
- `scripts/run_rq1_benchmark.py:101` — `Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)`.
- `docs/findings/11_rq1_to_rq8_empirical_framework.md:41` — `کل ۸۲,۰۷۲ سلول (35.7%) از آرایه ورودی X پیش از آموزش، non-finite (NaN) بود و با np.nan_to_num جبران شد` ("all 82,072 cells (35.7%) of input array X before training were non-finite (NaN) and were compensated with np.nan_to_num").
- `reports/rq2_pretexts.json:11-13` — `"seeds": [42]`; `:34-37` — `"auc_pr_ci_95": [0.6013032983506726, 0.6013032983506726]`; `:51` — `"cwsi_spearman_rho": NaN` (and `:75`, `:99`, `:123` for the other arms).
- `reports/rq1_benchmark.json:14` — `"splits_sha256": "unknown"` (also `reports/rq2_pretexts.json:14`, `reports/rq5_early_detection.json:61`).

**Why it matters scientifically:** zero is a physically meaningful reflectance-like value, so substituting it for a missing/invalid acquisition treats absence as observation; at 35.7% coverage loss this can manufacture deviation scores at cloud/edge bins and bias every detector that reads `X`/`Z`. The CI `[0.6013, 0.6013]` is not a confidence interval — it is one run reported twice — and presenting it as `ci_95` invites a false precision claim. A NaN correlation emitted as a result field is a silent non-result; a report that cannot name its split hash cannot be checked for train/test or temporal leakage, which this project's review checklist requires. Note this defect is *local to these ad-hoc RQ scripts*; it does not implicate the locked split builder (see "Verified clean" §1).

**Minimal fix:** carry a boolean observation mask through scoring/calibration and exclude invalid bins from both training and metric computation; report `n_valid`, `n_total`, and `excluded_fraction` explicitly; use ≥3 seeds with mean ± std or a genuine CI; emit JSON `null` plus a `reason` and `n` for undefined correlations; populate `splits_sha256` from `data/processed/splits_locked.json` (or whichever locked manifest these runs used) instead of `"unknown"`.

---

## Finding 4 — Hash-of-field-ID blocks labelled "spatial blocks"

**Severity:** P2 (wrong CV semantics if used to claim spatial generalization). **Status:** Verified.

**Evidence (verbatim):**
- `scripts/build_splits_490.py:2` — `"""Build data/processed/splits_490.json: LOYO by year + 20 spatial blocks."""`
- `scripts/build_splits_490.py:17-19` — `def assign_block(field_id: int, n_blocks: int = N_BLOCKS) -> int:` / `h = hashlib.sha256(str(field_id).encode()).hexdigest()` / `return int(h, 16) % n_blocks`.
- `scripts/build_splits_490.py:32-33` — `# Assign deterministic spatial blocks by hash of field ID` / `non_censored["spatial_block"] = non_censored["field"].apply(assign_block)`.
- `docs/audits/e0_cycle_completeness_2026-11-27.md:28` — `| splits | data/processed/splits_490.json | 370 fields / 799 cycles / 20 spatial blocks / 13 LOYO years, sha256 0315a240… |`.

**Correction to the prior brief:** the affected quality-report script is `scripts/data_quality_report.py`, not `audits/data_quality_report.py` (no `audits/` directory exists). Its block grouping is `scripts/data_quality_report.py:142` `farms_idx = farms.set_index("field_id")[["block"]]`, i.e. the `block` attribute of `Data/RoI/Farms.geojson`, which takes 20 values `L02…L08`, `R01…R16` (verified by reading that GeoJSON). So it shares the *non-spatial* label problem, but via a different mechanism than the hash builder; it does not consume `splits_490.json`'s `spatial_block` column.

**Why it matters scientifically:** SHA-256 of a field id is spatially random. Neighbouring fields share weather, irrigation district, soil salinity and management, so a "spatial block holdout" built this way leaves exactly the autocorrelation structure in place that a spatial holdout is meant to remove. Any L3 "generalizes to new farms" claim resting on these blocks is unsupported. This must not be confused with the separate locked split builder, which is clean (see "Verified clean" §1); conflating the two would either falsely accuse the headline result or falsely acquit this script.

**Minimal fix:** rename the field to `hash_block` and the docstring to "20 hash-stratified (not spatial) blocks"; change `docs/audits/e0_cycle_completeness_2026-11-27.md:28` to "20 hash blocks"; relabel the `data_quality_report.py` grouping as "management-region block"; or, if spatial blocking is actually required, rebuild blocks from field-centroid k-means / polygon adjacency (`src/ssl_anomaly/monitor/splits.py:135-179` is the existing correct implementation).

---

## Finding 5 — `growth_anomaly` holdout and winner selection leak labelled-field information

**Severity:** P2 (post-hoc tuning on a labelled case weakens the generalization claim). **Status:** Verified.

**Evidence (verbatim):**
- `growth_anomaly/run.py:55-63` — `def spatial_test_fields(all_fields, seed, test_frac=0.30):`, `blocks = sorted(set(fb[f] for f in all_fields if f in fb))`, `# stratify by block prefix (L/R) for management; simple seeded choice of ~30% blocks`, `n_test_blocks = max(1, int(round(test_frac * len(blocks))))`, `chosen = set(rng.choice(blocks, size=n_test_blocks, replace=False).tolist())`, `test_fields = set(f for f in all_fields if fb.get(f) in chosen)`. `fb` comes from `field_block_map()` (`:43-52`), which reads `Data/RoI/Farms.geojson` property `block` — the same `L*`/`R*` management prefixes verified in Finding 4.
- `growth_anomaly/sweep.py:781-787` — `# ---- ranking: winner must keep field 177 correct, no global explosion/collapse;` / `#      rank by label resolution, then visual-defect fixes, then drift` / `eligible = [r for r in rows if r["cases"][177]["resolved"] and not r["global"]["disqualified"]]` / `ranked = sorted(pool, key=lambda r: (-r["n_resolved"], -r["n_defects_fixed"], r["global"]["drift_penalty"]))`.
- `docs/model_improvement_proposals_2026-11-22.md:59-61` — `"Block" = farm_code prefix is a management-region proxy, not a spatial block (§8: hash-based blocks are not spatial blocks). Use real adjacency from Data/RoI/Farms.geojson (consultant concurs).`

**Correction to the prior brief:** "holdout stratified by farm_code prefix L/R" overstates the code. Stratification is only asserted in the comment at `run.py:58`; the implemented selection is a seeded *uniform random draw* over the 20 block labels at `:59-61`. The substantive defect is unchanged: the blocks are management prefixes, not spatial adjacency.

**Why it matters scientifically:** management-region blocks preserve spatial autocorrelation, so the held-out set is not a test of transfer to a new geography. Separately, field 177 is a human-labelled case (`sweep.py:793-807` records `human_labels` and `keep_field`), and it is used as an *eligibility filter* for the winner and the ranking key is the count of resolved labelled cases. Choosing a configuration because it gets a labelled field right is hyperparameter selection on the evaluation set; field 177's correctness is therefore not evidence of generalization. The document at `:59-61` already acknowledges the block problem, but the sweep code has not been changed to match.

**Minimal fix:** replace `spatial_test_fields` with centroid-based k-means or touching-polygon blocks; freeze the winning configuration *before* evaluating fields 177, 60 and 257, and report those three as post-hoc qualitative checks with no accuracy claim; correct the `run.py:58` comment to "seeded uniform draw over 20 management blocks".

---

## Finding 6 — Finding-24 metrics JSON still presents invalidated 100%-detection ladder without a banner

**Severity:** P2 (an automated reader can ingest a retracted result). **Status:** Verified.

**Evidence (verbatim):**
- `reports/dev/patch_full_ep10/metrics_patch_cnn_gru_sev_patch_cnn_gru_s42.json:12` — `"patch_sigma_sha256": "597f06b56a706031de7f8cec071942d4edde77f1a07824b4b992becdba2b7097"`; `:71` — `"tau": 0.05`.
- Same file, `:109-444` — all 24 cells (`S1`–`S6` × `acute|persistent` × `ndvi|savi`) carry `"detection_rate": 1.0`, `"median_delay_days": 30.0`, `"wilson_ci95": [0.9465, 1.0]`, `"n_detected": 68`, `"n": 68`. The file has no top-level `status`, `valid`, or `superseded_by` key (verified by full read; a grep for `superseded|valid` in this file returns zero matches).
- `docs/findings/24_patch_full_archive.md:3-17` — `**⚠ SUPERSEDED — read before quoting any number below (2026-11-21).**` ... `are **not valid as detection measurements**: the alarm threshold was hardcoded (τ = 0.05 on the −log₁₀ p scale, never calibrated), which clean paths exceed by construction, so the flat "MDM80 = S1, detection 1.000, delay 30 d" ladder is an artifact of the threshold, not a measured detection capability` ... `see finding 25 for the corrected protocol`.
- `docs/findings/25_patch_full_v2_fixed_protocol.md:19-25` — `**MDM80 is censored >S6 for both patch arms, all four families, and all three seeds**`; best measured detection `0.456` (not 1.000); `:27-32` explicitly attributes the old headline to the hardcoded τ.

**Why it matters scientifically:** the retraction lives only in prose. The machine-readable artifact still reports perfect detection at the smallest severity, which is the single most quotable number in the thesis and the exact claim finding 25 retracts. A table generator, a reviewer opening the JSON, or a later agent will read 1.000 and no warning. This is a stale-report defect under the review checklist and prime directive #3.

**Minimal fix:** add top-level keys to the JSON — `"status": "superseded"`, `"valid": false`, `"superseded_by": "docs/findings/25_patch_full_v2_fixed_protocol.md"`, `"reason": "hardcoded tau=0.05; see finding 24 banner lines 3-17"` — without deleting the artifact (it is needed for provenance). Apply the same banner to the six sibling `reports/dev/patch_full_ep10/metrics_*.json` files.

---

## Finding 7 — RQ5 report publishes `NaN` and a zero-width CI as results

**Severity:** P3 (presentation defect with a scientific edge case). **Status:** Verified.

**Evidence (verbatim):**
- `reports/rq5_early_detection.json:14-19` — `"mean_delay_days_from_onset": NaN`, `"delay_days_ci_95": [NaN, NaN]`, `"median_delay_days_from_onset": NaN` for `SSL_Causal_OpticalThermal`; identical at `:23-28` for `B1_CUSUM_Causal` and `:41-46` for `NDVI_Index_Threshold`.
- `reports/rq5_early_detection.json:5-8` — `"ssl_lead_time_vs_ndvi_ci_95": [0.0, 0.0]`; `:4` — `"ssl_lead_time_vs_ndvi_mean_days": 0.0`.
- `reports/rq5_early_detection.json:58-60` — `"seeds": [42]`.
- `docs/findings/11...:90-93` reproduces these NaNs in a results table.

**Why it matters scientifically:** `NaN` is not a measurement; a delay from an undetected onset is undefined, not infinite or zero. A 95% CI equal to its point estimate from a single seed conveys certainty that was never estimated. Beyond the scientific issue, a bare `NaN` token makes the file invalid strict JSON, so downstream parsers either fail or silently accept a non-result.

**Minimal fix:** emit `null` (and, if the consumer requires numbers, a separate `undefined: true` flag) plus `n_detected`, `n_total`, and `reason: "no detections at 5% FAR"`; set `ssl_lead_time_vs_ndvi_ci_95` to `null` with a `n_seeds: 1` note rather than `[0.0, 0.0]`; either add ≥3 seeds or state "single seed, no CI computed" next to every CI field.

---

## Corrections to the prior audit brief

1. **Finding 1:** "drop LOYO unless real LOYO loop exists" — retracted. A 5-fold held-out-year loop exists at `src/ssl_anomaly/eval/early_detection.py:165-259`; the fix is to relabel the target/provenance, not remove the loop.
2. **Finding 4:** path `audits/data_quality_report.py` → `scripts/data_quality_report.py`; and its non-spatial `block` column comes from `Data/RoI/Farms.geojson` property `block`, not from `build_splits_490.py`'s hash assignment.
3. **Finding 5:** "stratified by farm_code prefix L/R" → the stratification exists only as a comment (`growth_anomaly/run.py:58`); the code performs a seeded uniform draw over management blocks.
4. **Verified-clean normalization line:** the cited `src/ssl_anomaly/normalization.py:232` is the *call site* of `_check_dates`; the actual fail-closed guard is at `:141-159`, where `s >= train_end` raises `NormalizationLeakageError`. Line 232 is not wrong, but quoting it alone understates where the check lives.
5. **Verified-clean sigma gap:** "sha matches metrics JSON" is true only for the *content hash* defined at `src/ssl_anomaly/monitor/patch_scores.py:235-244` (hash of `sigma`, `fallback`, `count` arrays after dtype normalization). `sha256sum` of the `.npz` file gives `0156c7e410992b19dbf62cc8eca629e5d9c116571b486080ebbdf93b3bc45da7`, which is expected to differ from the recorded `597f06b5…`; do not compare a file hash with a content hash.

All other cited line numbers and report paths were checked and found correct at HEAD `7e4128d`.

---

## Verified clean (re-checked, do not "fix" these)

These items were re-read during this audit and are **not** defects. They are listed so that the findings above are not generalized to code that is already sound.

1. **Locked split builder uses real spatial blocks and a 2024 cutoff.** `src/ssl_anomaly/monitor/splits.py:43` — `TEST_PERIOD_START = pd.Timestamp("2024-01-01")`; `:135-179` — `compute_contiguous_blocks` reads `Farms.geojson`, reprojects to EPSG:32639 (`gdf.to_crs(epsg=32639)`), takes `utm.geometry.centroid`, and runs `KMeans(n_clusters=n_blocks, random_state=seed, n_init=10)`; `:265-280` sends cycles starting on/after the cutoff to `test` and cycles crossing it to `monitoring_only`. This is a different artifact from `scripts/build_splits_490.py` (Finding 4). Verified.
2. **Normalization fails closed on post-`train_end` observations.** `src/ssl_anomaly/normalization.py:141-159` — `_check_dates` raises `NormalizationLeakageError` when `s >= train_end`, with the message `normalization leakage: observation at sample … is dated … (>= train_end …)`; invoked at `:232`. Verified (line-number refinement noted in §Corrections).
3. **OLMoEarth labels are honestly scoped.** `experiments/olmoearth_eval/REPORT.md:5-6` — `every claim below is L1 or L2. Nothing here is an L3+ claim; injected deviations are synthetic; derived phase labels are derived.`; `:206-208` — `phase classes are derived from cycle bounds (percent-of-cycle), never validated ground truth; AD numbers are L2 evidence on synthetic deviations only.` Verified.
4. **Finding 25 retracts the invalidated flat ladder in prose.** `docs/findings/25_patch_full_v2_fixed_protocol.md:7-8` — `it replaces the superseded severity numbers of finding 24`; `:19-25` — `MDM80 is censored >S6`, best detection `0.456`, with the hardcoded-τ artifact explained at `:27-32`. Verified. The remaining defect is only the machine-readable banner (Finding 6).
5. **Finding-24 sigma gap is resolved locally.** The artifact `checkpoints/patch/patch_full_ep10/patch_cnn_gru_seed42/patch_sigma.npz` exists (keys `sigma`, `fallback`, `n`, `min_n`, `sha256`, `model_sha256`, `norm_sha256`, `input_protocol`, `n_dev_cycles`). Recomputing the content hash exactly as `src/ssl_anomaly/monitor/patch_scores.py:235-244` does gives `597f06b56a706031de7f8cec071942d4edde77f1a07824b4b992becdba2b7097`, matching `reports/dev/patch_full_ep10/metrics_patch_cnn_gru_sev_patch_cnn_gru_s42.json:12` and `:446`. Verified; see §Corrections item 5 for the hash-type caveat.

---

## Binding closing note

No code, report, or configuration was modified by this audit. Findings 1–7 are **claim/provenance defects**, not evidence that the underlying models are wrong; conversely, the "Verified clean" items are **not** evidence that any model works. The owner should treat the P1 items as blockers for writing RQ1/RQ5 into the thesis until the text and JSON provenance are corrected, and the P2 items as blockers for any "spatial holdout" or "100% detection" phrasing. Software checks do not substitute for the validation ladder: nothing here is L4 agronomic agreement or L5 baseline superiority.
