# Tasks — data-fix-and-colab-prep

## 0. Inventory & verification (agent, local)

- [x] 0.1 Inventory canonical `Data/Processed/` and `thesis_implementation/data/processed/`
      (recorded in proposal Why; 538 parquet scenes, zonal_stats 538, cycles/
      splits/holdout/norm v2 only under implementation + bundle).
- [x] 0.2 Confirm `patches.zarr` v3 exists at `thesis_implementation/data/patch_runs/v3/patches.zarr`
      and inside `google_drive/thesis_data_full_v2.zip`.
- [x] 0.3 Confirm absentees: `weather_daily.parquet`, `stl_features.parquet`,
      `patch_sigma.npz`, any `ground_labels*` (verified by find across both roots).
- [x] 0.4 Bundle sha256 manifest recorded 2026-11-29 (WP-6, commit 68607ae) in
      `reports/data_gaps/canonical_mirror_v2_2026-11-29.md` §0.4: local
      `sha256sum google_drive/*.zip` fails verbatim (no zip on this machine —
      Drive artifacts per todo.md:418); owner-recorded hashes transcribed from
      `docs/colab_handover_checklist.md:13-19`. Byte comparison pending owner
      re-download (H-WP6-3).

## 1. Data fix — weather (owner-gated)

- [ ] 1.1 Owner uploads `google_drive/weather_daily_v2.zip` containing
      `weather_daily.parquet` (daily ERA5 covariates + 3/7/14/30 d windows).
- [ ] 1.2 Extract to `thesis_implementation/data/processed/weather_daily.parquet`
      and mirror to `Data/Processed/weather/weather_daily.parquet`.
- [ ] 1.3 Append an `amendments:` entry to `benchmark_config.yaml` binding
      `artifacts.weather_daily_v2` (date + target + reason + approved_by);
      verify `load_benchmark_config` still loads and the matrix generator runs.
- [ ] 1.4 Re-run the `weather_inputs` cells (not the full matrix) in smoke mode
      on 1 seed; record wall time and confirm finite metrics.
- [ ] **Deferred (reason: owner upload missing)** — ground/confirmed-anomaly
      labels (`ground_labels_v2.zip`). No label parquet exists anywhere; until
      uploaded, all L4 claims stay unsupported and the environmental-correlation
      tables print `absent`/`shared-input` only. Owner action: task 4.

## 2. Data fix — STL features (optional)

- [ ] 2.1 Owner uploads `google_drive/stl_features_v2.zip` (optional, B5-class)
      OR explicitly declines.
- [ ] 2.2 If uploaded: extract + mirror to `Data/Processed/decomposition/stl_features.parquet`;
      bind via amendment. If declined: record `Deferred — owner declined optional
      artifact; benchmark treats as absent` and leave `required_for: optional`.
- [ ] **Deferred (reason: optional, unproduced by default)** — `stl_features`
      is not required for any gate; capstone reports it as `absent`.

## 3. Data fix — patch store sidecar

- [x] 3.1 Producer script EXISTS: `scripts/calibrate_patch_sigma.py`
      ("The missing producer of `patch_sigma.npz`", docstring) + norm producer
      `scripts/build_patch_norm.py`. No follow-up change opened (WP-6).
- [x] 3.2 Sidecar already produced (Colab cuda full run; run_manifest:
      `data_source=data/patch_runs/v3/patches.zarr`, smoke=false,
      n_field_cycles=2105, git bdcf3eba) — six
      `checkpoints/patch/patch_full_v2_ep10/*_seed{13,42,2026}/patch_sigma.npz`
      verified 2026-11-29 (norm content 493f0395… == store-side norm, protocol
      patch_inputs_v2, n_dev_cycles 340, model_sha256 == sha256(last.pt) each).
      Seed-42-CNN mirror written to
      `Data/Processed/patch_runs/v3/patch_sigma.npz` +
      `patch_sigma.provenance.json` (sha 92f57eab…; commit 68607ae). The
      task's "smoke on 3 fields" step is superseded by the existing full run.
- [x] 3.3 N/A — script present (3.1); `hierarchical_patch` stays BLOCKED via
      the unbound config record (see 3.4), not via a missing script.
- [ ] 3.4 Owner amendment: set `benchmark_config.yaml`
      `artifacts.patch_store_v2.sha256_prefix` (candidates: `00a58a3b…`
      .manifest.jsonl sha, or `b3b20224…` tree-aggregate over 12900 files —
      see WP-6-decisions D-WP6-1) + `amendments:` entry with approved_by.
      Flips 30 patch cells Deferred→Pending in the committed matrix.

## 4. Canonical mirror of v2 artifacts (WP-6 executed 2026-11-29; commit 68607ae)

- [x] 4.1 Mirrored additively (`cp -p`) `cycles_490_v2.parquet`,
      `cycles_490_v2.provenance.json`, `splits_locked_v2.json`,
      `holdout_manifest_v2.json`, `norm_stats_full_v2.json` from
      `thesis_implementation/data/processed/` to `Data/Processed/`.
- [x] 4.2 `Data/Processed/patch_runs/v3/patches.zarr` verified byte-identical
      to `thesis_implementation/data/patch_runs/v3/patches.zarr`
      (12900/12900 per-file sha256, zero mismatch/orphan).
- [x] 4.3 All mirrored files sha256-verified source==dest; recorded in
      `reports/data_gaps/canonical_mirror_v2_2026-11-29.md`. Frozen content
      hashes match the proposal (splits manifest 30ecbe10…, holdout d501bf81…,
      cycles_parquet 99a5253f…). No frozen file altered.
      (Section originally "owner executes; agent verifies" — the workflow
      orchestrator authorized agent execution of the additive copy;
      discrepancy recorded here per contract.)

## 5. Colab prep

- [ ] 5.1 Bundle-content validation impossible locally (no v2 zip on this
      machine; WP-6 verified by find 2026-11-29). Extraction order documented
      and verified present in the generated notebook cell
      (`make_colab_notebook.py:107-116`) and `docs/colab_handover_checklist.md`
      §0/§2. Owner re-download + sha256 + namelist check closes this (H-WP6-3).
- [x] 5.2 Colab notebook variant confirmed at
      `notebooks/benchmarks/architecture_comparison_benchmark.ipynb`
      (generated by `make_colab_notebook.py`, regenerated 2026-11-28 by WP-5);
      reads the bundle-extracted tree (`/content/.../data/...`) which now
      matches the canonical `Data/Processed/` layout hash-for-hash. No `colab/`
      dir exists locally (absent, by design). No matrix-generator change made.
- [x] 5.3 `hierarchical_patch` kept BLOCKED: `patch_store_v2.sha256_prefix`
      null → `ArtifactBinding.bound == False` (`benchmarking/config.py:166`) →
      30 cells Deferred `patch-v2-unbound` (`benchmarking/matrix.py:282`).

## 6. WSL skill & tolerance alignment — reinterpreted for native Fedora (this machine; no WSL exists; AGENTS §13)

- [x] 6.1 N/A on Fedora — no WSL clone exists; the working clone is this repo,
      current at HEAD (1c68290 → 2026-11-29 commits). No ff-only pull needed.
- [x] 6.2 Reinterpreted native: `cargo build --release --manifest-path
      rust/Cargo.toml` → `Finished release profile [optimized] in 17.34s`
      (maturin 1.16.0 installed into geo; build+install via `maturin develop
      --release` needs `CONDA_PREFIX=/home/mahdi/micromamba/envs/geo` — first
      attempt without it failed verbatim, recorded in WP-6 report).
- [x] 6.3 Reinterpreted native parity: `pytest
      tests/parity/test_backends_parity.py tests/unit/test_backends.py -v` →
      **6 passed, 2 warnings in 11.24s** (rtol=1e-6);
      `get_backend("rust")` → `RustBackend` (no silent fallback).
- [x] 6.4 `rust/README.md` rewritten for native Fedora (geo env + maturin;
      WSL/Windows recipes marked superseded; parity command updated to the
      2-file geo-env form). Commit b26ab2b.
- [x] 6.5 Tolerance already aligned: commit a1d09ed (2026-11-24) changed the
      spec from 1e-9 to 1e-6 (`openspec/specs/optional-rust-acceleration/spec.md:70`);
      test asserts rtol=1e-6 (`tests/parity/test_backends_parity.py:54-82`).
      Test file untouched; decision D6 holds.
- [x] 6.6 Confirmed current, no edit: top-level `AGENTS.md` §13 (lines 310-313)
      records native Fedora Rust; impl `AGENTS.md:116` carries the matching
      no-WSL note.

## 7. Verification gates (run, not assumed — WP-6, 2026-11-29)

- [x] 7.1 `geo` pytest `tests/unit/test_platform_data_contract.py
      tests/unit/test_platform_bilingual.py -q` → **51 passed in 99.78s**.
- [x] 7.2 `bun install` (node_modules was absent, exit 0) →
      `node node_modules/typescript/bin/tsc --noEmit` RC=0 →
      `TMPDIR=platform/.tmpbuild node node_modules/vite/bin/vite.js build` →
      ✓ built in 14.27s (dist/index.html 35,977.62 kB), RC=0.
- [ ] 7.3 FAILED VERBATIM 2026-11-29 (no browser installed): server started OK
      (`serve_tiles.py --port 8765`, 607 scenes), then `node
      scripts/capture_platform_screenshots.mjs --out reports/screenshots/audit
      --locale en` → `[capture] no Chrome/Chromium binary found.` /
      `pass --executable /path/to/chrome (or set CHROME_PATH).` (NODE_RC=2).
      Cannot pass until a browser is installed (H-WP6-2). Not faked, not skipped.
- [x] 7.4 Not triggered — no tile-server code touched (server only launched
      for the 7.3 gate attempt).
- [x] 7.5 Native Rust parity (see 6.3): **6 passed** (2 parity + 4 unit),
      11.24s, rtol=1e-6.

## Deferred register (unmet, with reason)

- **D-1 ground_labels_v2.zip** — reason: owner upload missing (task 4 of todo);
  no ground/confirmed-anomaly labels exist anywhere. Impact: L4 claims
  unsupported; environmental tables print `absent` only.
- **D-2 weather_daily.parquet** — reason: owner upload missing
  (`weather_daily_v2.zip`); blocks `weather_inputs` cells until 1.1–1.3 done.
- **D-3 stl_features.parquet** — reason: optional, unproduced by default;
  blocks nothing; reported as `absent`.
- **D-4 patch_sigma.npz** — UPDATED 2026-11-29: sidecars exist (six,
  checkpoint-bound, verified) and a canonical mirror is written; the block on
  `hierarchical_patch` is now solely the owner amendment to
  `patch_store_v2.sha256_prefix` (task 3.4). Registers updated (commit 68607ae).
- **D-5 canonical mirror of v2 artifacts** — RESOLVED 2026-11-29 (WP-6,
  commit 68607ae): 5 files mirrored + sha-verified; patches.zarr parity
  12900/12900; register status Resolved.
- **D-6 inspector hardening** — reason: out of scope; recorded as risk (D7).
