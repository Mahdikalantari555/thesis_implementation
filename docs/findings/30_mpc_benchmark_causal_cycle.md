# Finding 30 — Multi-method benchmark on the 32-field MPC archive: the causal cycle path works, but the flags are scene effects and the archive is not yet labelable

**2026-12-05 · owner-executed run (CPU, 6 workers, user systemd service) · rung L1–L2, unsupervised · claim noun: "flagged pixel-date", never "stress" · git `75f4a86` (clean) · run `mpc-benchmark-cycles-134040.service`**

This is the first full-archive run of the multi-method benchmark in which the phenology stage actually ran. It replaces the earlier run in `reports/mpc_benchmark/`, whose `cycle_id` was null on every row because `run_archive` called a function that does not exist and every field silently fell back to a day-of-year proxy (fixed in `62197e5`, parallelized in `75f4a86`). The run is healthy and the fix is confirmed on real data. The scientific result is mostly negative and one more defect was found while reviewing it — both are recorded here rather than smoothed over.

Archive: 996 scenes (L30 315 / S30 317 / S1 364), 32 fields, 9,056 pixels, 2020-01-03 → 2025-12-30. Methods M1 `phenology_robust_z`, M2 `isolation_forest`, M3 `ssl_temporal_ae`; M4 `olmoearth_phase_if` `absent`. Flag rule `ensemble_score >= 0.85`, where the ensemble is the mean of the available per-method **percentile ranks**. Single seed (42), no spread. No ground truth is attached to any row: every number below is a property of an unlabeled score.

## Headline

1. **The cycle path is live.** `cycle_extraction.status == "ok"`, 32/32 fields on the causal path, 0 on the DOY fallback, 5,207,200 of 9,019,776 rows carry a `cycle_id` (was 0).
2. **Flags are 14.73% of pixel-dates (1,328,752 / 9,019,776)**, optical 16.41%, SAR 11.82%.
3. **The acquisition date explains 20.9% of the variance of a field's mean score; the field explains 1.9%.** No field keeps a high or low rank across dates. The per-field ranking is not a stress ranking.
4. **Optical and SAR rank fields almost independently on the same days** (Spearman ρ = 0.126, shuffled control 0.007, 574 date pairs). They do not corroborate each other.
5. **A second defect (found here, now fixed): 57 of 315 Landsat scenes (18.1%) got no phase at all**, because a date-to-one-scene map dropped the L30 scene whenever S30 fell on the same day. Those 516,192 rows flag at 46.4% — the largest flagged group in the archive — and are an artifact. **The numbers in this finding are from the run before that fix and need one rerun.**
6. **One unexplained anomaly: phase bin τ ∈ [0.33, 0.50) flags 0.01% (57 of 821,699)** against 9–21% in every other bin, on both sensors. Not understood; do not interpret until explained.

## 0. What this run changed

| metric | first run (`reports/mpc_benchmark/`) | this run (`reports/mpc_benchmark_cycles/`) |
|---|---|---|
| `cycle_extraction.status` | `fallback` (DOY proxy) | `ok` (causal) |
| fields on the cycle path | 0 / 32 | 32 / 32 |
| rows with a `cycle_id` | 0 | 5,207,200 |
| `phenology_robust_z.status` | `fallback` | `ok` |

Stage times: setup 16.3 s, extract 27.3 s (cache hit), **cycles 865.7 s**, score 176.3 s, export 64.5 s, total 1153 s (19 min 16 s), peak 6.5 GB, swap 0. The cycle stage was expected at ~2 min from a serial probe ÷ 6 workers; it took 14.4 min. 4 h 31 min of CPU time against a 19 min wall shows the six threads ran but contended on the GIL, so the parallelization bought little. Honest cost of the causal cycle path on this archive: ~14 min.

## A. Flag volume and its structure

Per-field flag rates span 9.9% (field 27) to 20.3% (field 23). That spread looks like a field property and is not one.

Decomposition of the optical per-field mean ensemble score over the 575 optical dates × 32 fields table (100% filled):

| component | share of variance | range of the means |
|---|---|---|
| acquisition date | **20.9%** | 0.197 – 0.948 |
| field | **1.9%** | 0.372 – 0.513 |
| remainder (date × field + noise) | 77.2% | |

A field's rank among the 32 fields moves with a standard deviation of 9.1 ranks across dates, against a maximum of ~9.2 for a fully random ordering. So "field 23 is the most flagged field" means that field 23 was observed in more high-scoring scenes, not that anything is persistently different about it.

The same conclusion holds across sensor groups. For each optical date with a SAR date within 8 days (574 of 575), the Spearman correlation between the two sensor groups' 32-field rankings averages **ρ = 0.126** (median 0.147); a shuffled control pairing each optical date with a random SAR date gives 0.007. The agreement is real but tiny — about 1.6% shared variance — and it means the two sensor groups, scored on different features, mostly do **not** point at the same fields.

Two derived numbers in `benchmark_metrics.json` must not be quoted as corroboration:

- `cross_sensor_agreement` (mean 0.883, min 0.808) is `1 − |mean(optical date means) − mean(SAR date means)|`. Both means are means of percentile ranks and sit near 0.5 by construction, so the statistic is close to 1 whatever the data. It carries almost no information about agreement.
- `persistent_score` is the mean of three percentile ranks, so its no-signal expectation is ~0.5. The observed range 0.455–0.539 is that null, not "half-anomalous". No farm reaches `persistence_fraction >= 0.30` (max 0.206), so all 32 are `episodic_or_low` — correctly, and for a structural reason as much as an empirical one.

## B. Sensor offset

| group | rows | flagged | rate | mean M1 | mean M2 | mean M3 |
|---|---|---|---|---|---|---|
| optical (L30 + S30) | 5,723,392 | 938,987 | 16.41% | 0.465 | 0.471 | 0.435 |
| SAR (S1) | 3,296,384 | 389,765 | 11.82% | 0.561 | 0.550 | 0.613 |

The offset is in the **mean scores**, not the tail: SAR's mean method score is higher on all three methods, yet SAR flags less. Splitting the optical group by sensor shows the gap is really Landsat-versus-Sentinel-2 — within every phase bin, L30 flags 4–13 points below S30 (e.g. bin 0: 7.2% vs 20.8%; bin 5: 4.7% vs 13.2%). The three sensors are scored on different feature sets (`L30 {ndvi, ndmi, msi}`, `S30 {+ndre}`, `S1 {vv, vh, vh_vv}`) and at different resolutions, so a flag-rate difference between them is not evidence that one sees more stress. **This is unexplained and must be controlled before any cross-sensor claim.** SAR remains auxiliary (owner decision 2026-12-05).

The pooled monthly series is dominated by this offset: which month flags highly depends on how many L30 versus S30 scenes it happened to contain. Optical monthly rates range from 0.0% (2020-05) to 68.7% (2020-01), and SAR exceeds optical in 25 of 72 months. Pooled by calendar month, optical flags least in March–April (8.2%, 6.8%) and most in June and October (21.8%, 19.2%); SAR's range is much flatter (8.1%–15.7%). This is *consistent with* a late-season signal but proves nothing without labels.

## C. Phase conditioning — and the defect found here

M1 and M2 condition on a six-bin `tau` from the causal cycle extraction (M3 does not use `tau`). Flag rate by bin, optical rows:

| phase bin | τ range | rows | flag rate |
|---|---|---|---|
| **no phase (`tau` null)** | — | 516,192 | **46.42%** |
| 0 | 0.00–0.17 | 707,061 | 14.41% |
| 1 | 0.17–0.33 | 723,107 | 21.20% |
| 2 | 0.33–0.50 | 821,699 | **0.01%** |
| 3 | 0.50–0.67 | 830,276 | 20.87% |
| 4 | 0.67–0.83 | 724,952 | 19.23% |
| 5 | 0.83–1.00 | 1,400,105 | 9.38% |

### C1. The no-phase rows are a defect (fixed, needs rerun)

Every optical scene is either phased on all 9,056 pixels or on none; there is no mixed scene. **57 scenes have `tau` null on every pixel, and all 57 are L30** — 18.1% of Landsat scenes. 57 × 9,056 = 516,192, exactly the no-phase count.

Cause, at `cropstress_agent/backend/app/detection/benchmark.py` in `run_archive`: the timeline was matched back to scenes with `{acq_dates[oi]: oi for oi in optical_idx}`, a dict from acquisition date to **one** scene index. Landsat and Sentinel-2 share an acquisition day on 57 dates, and in the archive L30 comes first (e.g. index 63 `2020-06-29__L30`, index 64 `2020-06-29__S30`), so the later S30 entry overwrote the L30 one. `tau_matrix[t, f_px]` was then written with `t` pointing at S30; the L30 scene was never written and stayed NaN. All 57 overwritten scenes are L30→S30, 57 of 57.

Why it matters: `_tau_bin(NaN)` returns 0, so M1 scored those 57 Landsat scenes against the "cycle start" bin regardless of the real season. They are not winter scenes — 280,736 of the 516,192 rows (54%) fall in June–October and flag at 68%, against 14% for the 172,064 December–April rows. Of the 239,617 flagged no-phase rows, 237,838 (99.3%) have all three methods ≥ 0.8: the three methods agree because they share the input, not because they independently detected something. **18.03% of all flags in this run (239,617 / 1,328,752) come from these 57 scenes.**

I had earlier dismissed these 516,192 nulls as "winter dates where field-mean NDVI is flat". That was wrong twice over: they are summer scenes, and the cause was the dict, not the NDVI.

Fix: `idx_by_date` is replaced by a date → list-of-scenes map, and every optical scene of a shared date receives the stage (the field is in one stage on that day whichever sensor imaged it). Regression test `test_every_same_day_optical_scene_gets_a_phase` puts L30 **before** S30 on every date (the archive's order — the first version of the test had them the other way round and passed on the buggy code) and asserts every L30 row has a `tau` and a `cycle_id`, and that both sensors of a date carry the same `tau`. It fails on the old code at the `tau is not None` assertion and passes on the fix; the runner file is 18 passed.

**This run predates that fix. Its 14.73% includes the artifact. A rerun is needed before any number from this run is quoted as the benchmark's result.**

### C2. Bin 2 is unexplained

Bin 2 (τ 0.33–0.50) holds 821,699 rows and flags 57 of them (13 on L30, 44 on S30). Its three methods have ordinary means (M1 0.388, M2 0.399, M3 0.340) and reach 0.95 at the maximum, so the scores are not clipped or absent — but only **0.02%** of its rows have all three methods ≥ 0.8, against 10–23% in every other bin, and its method spread (> 0.5) is the lowest of any bin. The three methods are tightly collinear there and almost never high together. Because it is dead on both sensors, it is not the L30 defect and not a sensor effect. It could be a property of the NDVI series at that point of the cycle (a plateau the extractor assigns one τ to) or a problem in how the bins are formed. **Not diagnosed. Until it is, the phase profile in the table above should be read as "5 of 6 bins behave similarly; 1 does not, for unknown reasons."**

## D. What the three methods are worth here

Their per-farm means move together and their flags coincide (99%+ triple-vote in the no-phase group). This is **not** independent confirmation: all three rank the same pixels, the ensemble is their mean, and M3 is *trained on M1's output* (`normal_train_mask = m1_raw <= 2.5`, `benchmark.py` before `_ssl_masked_ae_scores`). M3 therefore learns what M1 calls normal, and the two are not independent by construction. Genuine independence can only be shown by evaluating each method against held-out labels separately.

## E. Bottom line

- The pipeline defect that motivated this work (the DOY fallback) is fixed and verified on the full archive.
- Reviewing the result found a second defect in my own fix (57 unphased Landsat scenes, 18% of all flags). It is fixed and covered by a test, but **the run on disk still contains it.**
- Even setting both defects aside, the output is dominated by scene-level effects: the acquisition date matters ten times more than the field, fields do not hold a rank, and the two sensor groups barely agree. Nothing here supports "some farms are stressed".
- **Do not start labeling against `reports/mpc_benchmark_cycles/`.** Rerun first (same command as before, ~20 min, launch with the systemd user service per `long-job-launcher-systemd-service`), then confirm `tau` is non-null on every optical row (no-phase count 0), then check whether bin 2 is still dead. Labeling a run whose largest flagged group is an artifact would spend the labeling budget on the artifact.

## F. Open items

1. Rerun the archive on the fixed code; verify no-phase rows = 0 and re-measure the flag rate.
2. Explain bin 2 (τ 0.33–0.50).
3. Sensor offset (§B): unexplained; control before any cross-sensor claim.
4. `qa_valid` excludes nothing — the mask is `True` on every pixel-date; `qa_mode flags_only` does no filtering on this pre-screened archive.
5. Thermal never enters — the runner looks for `lwir11`, the archive names the band `lst`.
6. `crop: unknown` on every farm — the adapter does not map `properties.croptype` (`نیشکر`).
7. Single seed; M3 trained once. Any detection claim needs the multi-seed / field-block-bootstrap protocol.
8. `cross_sensor_agreement` should be replaced by a statistic that can actually fail (e.g. the date-matched rank correlation in §A), or removed from the report.

## G. The labeling step, once the rerun is clean

Labeling is the right next move and the only way past L2. Two properties of the queue matter before starting:

- `GET /api/annotations/sampling-queue?blind=true` draws a quarter each from four strata: `high_anomaly` (≥ 0.85), `model_disagreement`, `moderate_candidate` (0.45–0.75) and `low_score_control` (< 0.35). It is **not** a sample of the score distribution, so the labeled set cannot estimate an archive-wide false-positive rate; it is designed for AUC-PR, which is what T4 reports.
- The calibration/evaluation split is by field, 40/60 over the *labeled* fields (`split_fields_disjoint`), with both classes required in the calibration split. Labels must be spread over several fields; clustering them on one field leaves the evaluation split empty.

Target: ≥ 40 blind labels across `cal` and `eval` fields (tasks.md 2.3), then T4's disjoint calibration and held-out field-block-bootstrap evaluation. Given §A, the most informative labels are the same field on a high-scoring and a low-scoring date, which tests directly whether the score tracks something real about the field or only about the scene.

## Reproducibility

Run: `reports/mpc_benchmark_cycles/benchmark_metrics.json`, `progress.jsonl`; `pixel_anomalies.jsonl` (4.3 GB) and the extraction cache are on disk and gitignored. `git` in the manifest: `75f4a863…`, `git_dirty: false`. Seed 42, `n_seeds: 1`.

**The aggregates in this document are not saved as artifacts.** They were computed by ad-hoc streaming passes over `pixel_anomalies.jsonl` (per-field / sensor / calendar-month / phase-bin rates, the variance decomposition and the date-matched rank correlation in §A, the per-bin cross-method counts in §C) and the scripts were not kept. The export is the source of truth and is still on disk; any of these numbers that is to be cited elsewhere must first be recomputed from it and the script committed. Note that the export will be overwritten by the rerun required in §E, after which most of these numbers change — recompute, do not carry them over.
