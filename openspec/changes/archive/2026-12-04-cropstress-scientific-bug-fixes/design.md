# Design

## Context

See `proposal.md` for the audit trigger. Verified source facts at HEAD `7e4128d`:

- `cropstress_agent/.env:1-2` selects `DATA_PROVIDER=geodataengine`; live
  `/api/health` reported `synthetic: false`, 5 scenes, 490 fields. The overview
  (`frontend/src/routes/+page.svelte:165`) and workspace
  (`workspace/+page.svelte:339`) still say the data are synthetic.
- `backend/app/api/__init__.py:801-802,875-882,995` writes an empty `label` and
  `label_source` unless an expert annotation exists; `README.md:82-90` documents
  percentile-derived `healthy / low_stress / high_stress / uncertain` classes.
- `backend/app/detection/engine.py:230-270` computes the seasonal curve and
  per-patch median/MAD over all dates; line 258 sets all dates valid when none are.
  `backend/app/detection/methods.py:116-119,145-157` silently substitutes zero or
  alternative covariance scores on failure.
- `backend/app/agent/runner.py:87-139` derives `sufficient_evidence` and confidence
  up to `0.95` from tool-call coverage alone.
- `scripts/validate_real_dataset.py:296-311` checks the generic `(-1.5, 2.5)`
  range from `science/calibration.py:81` *after* `science/indices.py:222-223` clips
  to each definition's own range. The report at lines 578-605 has no seed, argv, or
  git SHA. The prior change's tasks cite a validation report that is not present.

## Goals / Non-Goals

**Goals:**
- Every provenance statement follows the real provider and computation.
- Temporal scores are causal and invalid acquisitions fail explicitly.
- Fallbacks, evidence verdicts, and validation artifacts are auditable.

**Non-Goals:**
- No data reprocessing, retraining, threshold retuning, or claim-rung upgrades.
- No change to `/api/export/pixels` output columns or to annotation semantics.
- No translation/RTL work (covered by `cropstress-bilingual-map-fix`) and no map
  bounds work (same change).
- No software-check pass is presented as scientific validation of crop stress.

## Decisions

1. **One provenance source, driven by `/api/health`.** Replace hardcoded synthetic
   strings in Overview and Workspace with a derived store, as `+layout.svelte:50-54`
   already does. *Alternatives:* a build-time env flag (rejected: drifts from the
   running server) or per-route copies (rejected: already caused this defect).
   Unknown health state renders "unknown", never a default claim.
2. **Causal expanding-window normalization with leave-one-out.** At date D, use only
   dates ≤ D and exclude D from its own baseline. *Alternatives:* full archive
   (current, leaks), centred sliding window (still leaks future inside the window).
   Trade-off: early dates have little or no baseline and must report `absent`.
3. **QA-derived validity, not manifest defaults.** The provider supplies cloud
   fraction and clear/flag state from the decoded QA band; when absent, validity is
   unknown and the scene is excluded from temporal scoring. *Alternative:* trust
   manifest `cloud_fraction: 0.0` (rejected: fabricates a clear observation).
4. **Rename evidence semantics, require independence.** Keep tool coverage as
   `trace_completeness`; reserve `sufficient_evidence`/corroboration for reports
   with an independent evidence source. *Alternative:* keep the current name with a
   disclaimer (rejected: a committee reads the verdict field, not the footnote).
5. **Per-method fallback records.** Detector functions return both scores and a
   fallback marker; provenance lists the estimator actually used. *Alternative:*
   log-only (rejected: not machine-readable in exports).
6. **Validate before clipping; make reports reproducible.** Use each index
   definition's `valid_range` on unclipped output, add `seed`, `argv`, `git_sha`,
   n, dates and root to the report, commit the report under `reports/`, and correct
   stale task counts from `pytest --collect-only`. *Alternative:* keep the generic
   range (rejected: vacuous pass and false warnings).
7. **Rename the trend type with a compatibility alias.** Emit
   `ndvi_trend_deviation` (or equivalent magnitude-only name) and keep
   `temporal_growth_anomaly` as a deprecated alias for old reports. *Alternative:*
   hard rename (rejected: breaks existing report consumers).

## Risks / Trade-offs

- **Causal baseline has few dates (5-scene archive)** → most scores become `absent`;
  report honestly rather than reverting to full-archive leakage.
- **QA band missing for real scenes** → validity is unknown, so temporal evidence
  shrinks; surface the count of excluded scenes.
- **Slope selection disclosure** → some existing anomaly classifications may lose
  their "independent evidence" reading; that is the intended correction.
- **Report schema additions** → additive JSON fields; old readers ignore them.
- **Stale task counts** → recount at the commit that lands the fix and record the
  command in the task text.

## Migration Plan

1. Land provenance copy and README fixes first; verify against both mock and real
   providers in a browser.
2. Change temporal normalization and validity handling with unit tests; check that
   early dates no longer depend on future scenes.
3. Add fallback markers and evidence-verdict rename; update report consumers.
4. Fix validation checks and report fields; commit real reports and recount tests.
5. Rollback each layer independently; no data or schema migration is needed.
   Deprecated anomaly-type alias can be removed in a later change.

## Open Questions

None that affect the specs, design, or task breakdown. Renaming the trend type is
handled by a compatibility alias above, and the scope explicitly excludes map and
localisation work already proposed in `cropstress-bilingual-map-fix`.
