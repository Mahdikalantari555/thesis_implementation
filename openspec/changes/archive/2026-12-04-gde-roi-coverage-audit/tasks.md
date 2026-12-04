# Tasks — gde-roi-coverage-audit

Read-only audit. TDD for pure functions (date parsing, QA decode, summary,
weather provenance); raster and HTTP paths are covered by `--smoke` modes.
No long job is launched without the AGENTS.md §7 gate.

## 0. Registration

- [x] 0.1 Create this change (proposal / spec / design / tasks) and add the row
      to `openspec/changes/INDEX.md`; register the owner request in `todo.md`.
- [x] 0.2 Verify archive facts and hashes (GDE root, manifest, raw scene count,
      ROI sha); record them in `design.md`.

## 1. Inventory and dry run

- [x] 1.1 Write `scripts/audit_gde_coverage.py` CLI skeleton: arguments,
      archive discovery, date parsing (MTL / dirname / name segment),
      source separation, dry-run plan writer, progress and final summary line.
- [x] 1.2 Unit tests for date parsing (three forms + unparseable), source
      separation, ROI validation (one polygon), and zero-coverage summary.
- [x] 1.3 Run `--dry-run --source gde --start-date 2015-01-01` and read the
      plan; expected five 2013 scenes, from-2015 count zero, no pixel reads.

## 2. Cloud-free accounting

- [x] 2.1 Implement windowed QA read, ROI rasterization, QA bits 0–5 decode
      (water valid), per-scene counts and year aggregation.
- [x] 2.2 Unit tests with a tiny QA GeoTIFF: 21824 clear, 30048 invalid,
      21952 clear water, missing QA → `unmaskable`, outside-ROI scene excluded
      from clear totals.
- [x] 2.3 Implement `per_scene.csv`, `summary.json`, `report.md` and
      provenance fields (ROI sha, manifest sha, git sha, script sha, QA rule,
      wall time, generated_at, absence_reason).
- [x] 2.4 Run `--smoke` end to end, read the output, assert finite and
      non-negative counts and a complete summary line.

## 3. Online weather

- [x] 3.1 Implement optional Open-Meteo archive retrieval for the ROI centroid
      with normalized request cache, units, model and `source_kind: reanalysis`
      provenance.
- [x] 3.2 Unit test success and failure paths with a stubbed HTTP function;
      failure yields `weather: null` + reason and never blocks the audit.

## 4. Audit execution and evidence

- [x] 4.1 Owner-requested dry run first: GDE source, `Extent.geojson`,
      from 2015; report the plan verbatim to the owner.
- [x] 4.2 Full GDE source audit from 2015; read `summary.json` and report the
      honest zero/actual counts.
- [x] 4.3 Raw METRIC source audit from 2015 (same ROI) for contrast; read the
      summary, record inventory vs intersecting vs clear-pixel counts, and
      keep the two sources clearly separated in the owner-facing answer.
- [x] 4.4 Commit evidence under `reports/audits/gde_roi_coverage/` (JSON/CSV/
      MD only; no binaries) and state the validation rung (L0 provenance).

## 5. Hygiene

- [x] 5.1 No writes under `Data/`; scratch only under `thesis_implementation/.tmp/`
      and removed after verification.
- [x] 5.2 Update `docs/` only if a behavior change requires it; otherwise the
      change artifacts and reports are the documentation.
- [x] 5.3 Conventional commit of the script, tests, openspec artifacts,
      INDEX row, todo entry and reports; one logical change.
