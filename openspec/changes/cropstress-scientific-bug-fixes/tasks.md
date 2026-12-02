# Tasks

## 1. Provenance wording and documentation

- [x] 1.1 Drive Overview and Workspace dataset wording from `/api/health` (`provider.synthetic`), including an explicit unknown state, and remove the hardcoded "demo provider"/"synthetic data" strings at `routes/+page.svelte:165` and `routes/workspace/+page.svelte:339`; verify in a browser with `DATA_PROVIDER=geodataengine` that neither view claims synthetic data and with `mock` that both do.
- [x] 1.2 Replace `README.md:82-90` and the matching `docs/ARCHITECTURE.md` text with the real export schema (`x, y, lon, lat, crs`, `label_source`, empty label unless expert-annotated); verify by diffing the documented column list against `api/__init__.py:875-882` and by exporting one unannotated date with all labels empty.

## 2. Evidence and detector provenance

- [x] 2.1 Rename the agent's coverage measure to `trace_completeness` and require an independent evidence source before any sufficient/corroborated verdict in `agent/runner.py:87-139`; verify with a unit test where all required tools succeed but all evidence re-reads the engine, and assert the verdict is `partial_evidence` with the independence gap named.
- [x] 2.2 Return a fallback marker from LOF and Mahalanobis in `detection/methods.py:116-119,145-157` and surface it in `/api/export/pixels` provenance; verify by forcing each failure in a test and asserting the export provenance names the estimator actually used, never the nominal method.

## 3. Causal temporal detection

- [x] 3.1 Replace full-archive median/MAD and seasonal-curve normalization in `detection/engine.py:230-270` with an expanding window that excludes the scored date from its own baseline; verify with a test adding a later extreme scene and asserting the earlier date's score is unchanged.
- [x] 3.2 Remove `valid_dates[:] = True` at `engine.py:257-258`; require QA-derived cloud fraction and clear/flag state from the provider, record validity as unknown when QA is unavailable, and exclude those scenes from temporal scoring; verify with tests for all-invalid, QA-cloudy, and QA-absent scenes that no temporal score is fabricated.
- [x] 3.3 Rename `temporal_growth_anomaly` to a magnitude-only name with a deprecated alias, document that slopes are fitted only on already-flagged regions, and update report copy so no trend finding is called a phase diagnosis; verify with a test asserting the new name, the alias, and the selection-disclosure field in a generated report.

## 4. Validation and acceptance evidence

- [x] 4.1 Validate unclipped index values against each definition's own `valid_range` in `scripts/validate_real_dataset.py:296-311`, replacing the generic post-clip range check; verify with a test using a deliberately wrong scale factor that the clipped gross error is reported and no clean pass is emitted.
- [x] 4.2 Add `seed`, `argv`, `git_sha`, dataset root, product, dates, n, and wall time to the validation report at `validate_real_dataset.py:578-605`, with `null` plus reason when git is unavailable; verify by running the script on `demo_data` and checking the JSON contains those fields with values matching the command.
- [x] 4.3 Commit a real validation report under `reports/` and correct the stale counts in `openspec/changes/scientific-validation-expert-review/tasks.md` (196 → current collection, 21 → current `test_gde_layout.py` count); verify with `pytest --collect-only -q` and by reading the committed report values.
  - Verified 2026-12-02: `pytest backend/tests --collect-only -q` → 238 tests; `pytest backend/tests/test_gde_layout.py --collect-only -q` → 16 tests. Stale document counts already corrected to 238/16. Real report committed at `reports/cropstress-agent/validation/` from the mounted archive (see 5.2).

## 5. Integration gates

- [x] 5.1 Run the backend suite, `npm run check`, `npm run build`, and a browser pass on both providers plus `/map`, and verify zero console/page errors, no synthetic wording on the real provider, and all scientific prose consistent with the validation ladder.
- [x] 5.2 Run `scripts/validate_real_dataset.py` on the real archive with the recorded command and verify the report is reproducible (seed, argv, git SHA, n, dates) and contains the software-validation-only disclaimer.
  - Executed 2026-12-02 on the mounted real archive `/home/mahdi/RS/Thesis/Data/Processed/cropstress_scenes` with `PYTHONPATH=backend python -X utf8 scripts/validate_real_dataset.py --root /home/mahdi/RS/Thesis/Data/Processed/cropstress_scenes --product landsat_c2_level2 --dates 30 --seed 42 --out reports/cropstress-agent/validation`. Report records `seed=42`, full `argv`, `git_sha=357e75f`, `n=5000`, 5 dates, `wall_time_seconds=3.38`, `dataset_kind=real`, and the software-validation-only disclaimer; no `NaN`/`Infinity` literal. **Result: status=fail, 87 checks (51 pass / 35 warn / 1 fail).** Verbatim failure: `2013-04-23: QA convention 'landsat_c2_qa_pixel' masks 100% of pixels — convention/config mismatch suspected`. Independent decode confirms that scene's cloud bit is set on 100% of pixels (genuinely cloud-covered, not a convention mismatch); no validator rule was weakened. Owner decision needed: treat a genuinely 100%-cloud scene as a documented warning/exclusion, or keep it as a hard failure.
