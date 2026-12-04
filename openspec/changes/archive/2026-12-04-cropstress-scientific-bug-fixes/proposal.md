# Proposal

## Why

A read-only scientific audit of `cropstress_agent/` on 2026-12-02 (HEAD `7e4128d`)
found two P1 provenance defects and several P2 weaknesses that would not survive a
committee question. The UI tells an owner using the real GeoDataEngine archive that
all numbers come from synthetic demo data (`frontend/src/routes/+page.svelte:165`,
`workspace/+page.svelte:339`), while `README.md:82-90` still advertises fabricated
NDVI-percentile "stress" labels that the export API no longer produces
(`backend/app/api/__init__.py:801-802,875-882,995`). Detection normalizes every date
with statistics computed from all dates (`detection/engine.py:230-270`), and the
agent's "sufficient_evidence" verdict is only tool-call coverage
(`agent/runner.py:87-139`). These are defects in claims, not cosmetics.

## What Changes

- Make every synthetic/real statement in the UI and README follow the actual provider
  and the actual export contract; remove stale percentile-label documentation.
- Make temporal normalization causal (past-only), record invalid-date handling, and
  derive cloud fraction from QA rather than assuming zero; rename magnitude/trend
  findings so they are never called phase-aware phenology diagnoses.
- Replace "evidence sufficiency" with a trace-completeness measure unless independent
  agronomic evidence is present; record per-method detector fallbacks in provenance.
- Validate index values before clipping against each definition's own valid range;
  add `seed`, command and git SHA to validation reports; commit real validation
  evidence and correct stale task counts.
- Add regression tests and browser/documentation checks for each item.

**BREAKING:** none of the data formats change; `/api/export/pixels` stays as-is. Only
copy, normalization semantics, provenance fields, and validation checks change.

## Capabilities

### New Capabilities
- `cropstress-provenance-honesty`: Every user-visible provenance statement, label
  description, evidence verdict, and detector-fallback record matches the real data
  source and computation actually performed.
- `cropstress-causal-detection`: Temporal detection uses only information available
  at the analysed date, and anomaly type names match the evidence supporting them.
- `cropstress-validation-evidence`: Software validation reports are reproducible,
  range checks are non-vacuous, and acceptance evidence is committed and current.

### Modified Capabilities
- None. Existing `platform-*` capabilities cover the separate research dashboard;
  the `cropstress-*` delta specs from earlier changes are still in flight.

## Impact

- `cropstress_agent/frontend/src/routes/{+page,workspace}/+page.svelte`,
  `cropstress_agent/README.md`, `cropstress_agent/docs/ARCHITECTURE.md`.
- `cropstress_agent/backend/app/detection/{engine,methods}.py`,
  `cropstress_agent/backend/app/agent/runner.py`,
  `cropstress_agent/backend/app/api/__init__.py` (provenance fields only).
- `cropstress_agent/scripts/validate_real_dataset.py`, `backend/tests/`,
  `reports/` evidence, `openspec/changes/scientific-validation-expert-review/tasks.md` counts.
- No change to detection science claims beyond removing unsupported ones; all claims
  remain on their current validation-ladder rung. Software checks are not scientific
  validation of crop stress.
