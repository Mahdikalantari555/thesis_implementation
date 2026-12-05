## Code & Specification Tasks

- [x] 1.1 Pre-register the change (proposal, spec, design, tasks) with `file:line` evidence
- [x] 1.2 `run_archive(..., workers=1, progress=None)`: per-scene extraction on a bounded thread pool, each task returning its own `qa_valid[t]` / `X[t]` slice
- [x] 1.3 Parity unit test: `workers=1` vs `workers=3` produce equal records, farms and methods
- [x] 1.4 `scripts/run_mpc_benchmark.py`: `--workers`, `--resume`, per-scene bar with ETA, progress records at least every 15 s, per-stage timings
- [x] 1.5 Report manifest: `git_sha`, `git_dirty` + dirty runner paths, `date_range`, `device`, `seeds`, `n_seeds`, `workers`, SSL requested/used, archive counts, `timings`, `cache`
- [x] 1.6 Extraction cache (`.npz`) keyed by inputs + source fingerprint; `lookup`/`status` recorded on mismatch
- [x] 1.7 `.gitignore` bulk outputs under `reports/mpc_benchmark/`; `todo.md` T2 (`--workers 6`) and T4 (`--train-ssl --ssl-epochs 25 --workers 6 --resume`) commands
- [x] 1.8 SSL stage memory: windows by gather, one normalized copy, training rows gathered per chunk, chunked inference (measured: old +3014 MB at 1.77 M windows → new +1860 MB at 8.84 M)
- [x] 1.9 `PixelRecordSet` (columnar table, lazy rows, `len`/iteration/indexing/slicing, `positions`, `spread`)
- [x] 1.10 Consumers read the columns: `json_lines()` export, indexed annotation join, columnar labeling queue (`stratified_sampling_candidates`; API endpoint calls it)
- [x] 1.11 Tests (18 in `tests/test_mpc_benchmark_runner.py`): SSL full mode bit-identical to the former code, chunked mode equivalent and repeatable, ridge fallback, record rows, `json_lines` byte-identical, join and queue equal on both representations, tie-breaking, cache hit/miss/reject, progress events, manifest helpers
- [x] 1.12 Verify on real data: smoke JSONL byte-identical to the 08:16 reference (sha256 `87f37f1bd6b80cd0…`), also after `--resume`; bounded probe 200 dates × 32 fields (stage timings, peak RSS 1640 MB, export 106,372 rows/s); full backend suite 280 tests: 279 passed, 1 failed (`test_settings_redact_secrets`, pre-existing and unrelated: it fails on `5103fac` without this change)

## Owner-Gated Real-Archive Tasks (Must Remain Active)

- [ ] 2.1 Full-archive run with the bounded-memory runner on the 32-field MPC archive (first attempt on 2026-12-05 died in swap without output); confirm `benchmark_metrics.json` carries the manifest and timings, M3 reports `batch: chunked(262144)`, and record the measured peak RSS and wall time here
- [ ] 2.2 T4 HITL calibration with `--resume` after ≥ 40 blind labels exist
- [ ] 2.3 T3 blind labeling queue on the full archive: confirm `/api/annotations/sampling-queue` answers without building one dict per record

## Open Questions (Awaiting Owner Confirmation)

1. **Default worker ceiling.** Proposal is 6 (keeps 14 of 20 logical cores free). The measured gain is small (≈ 60 ms → 30 ms a scene); accept, or set another ceiling?
2. **M3 reproducibility across machines.** M3's chunked gradient depends on the BLAS thread count. Same machine and settings reproduce exactly (tested); another machine may differ at about 1e-06 relative. Pin `torch.set_num_threads(1)` for cross-machine reproducibility (slower, changes numbers), or report the thread count in the manifest and leave it?
3. **`list_scenes()` costs 15–20 s on every run, resume included.** Leave as is, or cache the parsed scene list?
