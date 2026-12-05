# Proposal: MPC benchmark runner — long-job contract (bounded memory, progress, manifest, resume)

## Why

`scripts/run_mpc_benchmark.py` is the entry point for tasks 2.1–2.4 of
`multi-method-anomaly-benchmark-and-desk` (owner queue T1–T4 in `todo.md`).
The first full-archive run (2026-12-05 08:42–09:30, 32 fields, 996 scenes, code
at `5103fac`) shows the runner does not meet `AGENTS.md` §7 and cannot finish on
this machine:

1. **The run died without output.** It never wrote `benchmark_metrics.json`.
   At 09:27 the process held 7.5 GiB in swap with 35 M major page faults and 98 %
   of its CPU time in the kernel; it exited at 09:30:26 with the 8 GB zram full.
   Whether `systemd-oomd` or the owner's kill ended it could not be determined
   (the system journal is not readable).
2. **Cause: memory, not speed.** `_ssl_masked_ae_scores` built one small array
   per window in Python lists and trained full-batch with float64 and float32
   copies. Measured at 1/5 scale (1.77 M windows, old code): +3014 MB, which
   scales to ≈ 15 GB on the archive's 8.8 M windows. The former per-row dict
   table adds another 848 B per record (tracemalloc), ≈ 7 GiB at 9.0 M rows,
   and two more consumers rebuilt that table in full: the annotation join
   (`_match_annotations_to_pixels`, a dict of lists of every record) and the
   labeling queue (`GET /api/annotations/sampling-queue`). Both sit on the T3
   and T4 path.
3. **Extraction was never the bottleneck.** Stage timing on real data: 12
   scenes took 0.7 s (≈ 60 ms a scene), so all 996 are about a minute. The
   per-scene loop still runs on one core, and without `--resume` every
   interrupted run starts over.
4. **No progress inside a stage.** `progress.jsonl` got one line per stage and
   nothing in between; no ETA.
5. **Incomplete report.** No `git_sha`, date range, device, worker count, or
   the SSL configuration actually used.
6. **Config drift between T2 and T4.** Without `--train-ssl` the script uses
   `min(12, ssl_epochs)`. The T4 command in `todo.md` omitted `--train-ssl
   --ssl-epochs 25`, so T4 would have recomputed M3 with 12 epochs and
   overwritten T2's outputs in the same `--out`.
7. **Untracked bulk output.** `pixel_anomalies.jsonl` is unfiltered at 494 B a
   row, ≈ 4.5 GB for the archive, in a directory that was not git-ignored.

## What Changes

- **Bounded memory, same results.**
  - SSL stage: windows built by gather into two arrays, one normalized cube
    copy, training rows gathered per chunk, inference chunked.
  - `PixelRecordSet`: the per-pixel per-date table is kept as columns; a dict
    is built only when a row is read (`len`, iteration, integer and slice
    indexing work as before).
  - Annotation join and labeling queue read the columns; the list paths are
    kept and tested equal.
  - `json_lines()` exports the table column by column.
- **Progress and timing.** Per-scene bar with ETA on stderr, a progress record
  at least every 15 s during extraction, per-stage wall time in the report and
  on the final line.
- **Report manifest.** `git_sha`, `git_dirty` and the dirty runner paths,
  `date_range`, `device`, `seeds`/`n_seeds`, `workers`, SSL configuration
  requested and used, archive counts, `timings`, `cache`.
- **Extraction cache + `--resume`.** The cube is saved as `.npz` under a key
  made of every input that determines it plus a fingerprint of the source files
  on the extraction path. Reused only on an exact match; the report records
  `cache.lookup` and `cache.status`.
- **Parallel extraction.** Scenes load on a bounded thread pool (`--workers`).
  Result-identical; a small gain (≈ 60 ms → 30 ms a scene at 6 workers).
- **Hygiene.** `.gitignore` rules for `*pixel_anomalies.jsonl` and `cache/`
  under `reports/mpc_benchmark/`.
- **`todo.md`.** T2 gets `--workers 6`; T4 gets `--train-ssl --ssl-epochs 25
  --workers 6 --resume`.

## Measured (2026-12-05)

| Check | Result |
|---|---|
| Smoke JSONL vs the 08:16 reference (code `5103fac`) | byte-identical, sha256 `87f37f1bd6b80cd0…`, 10,320 rows, `--workers 6`; also after `--resume` |
| `persistent_farms`, M1, M2, M4 blocks | identical; `ssl_temporal_ae` identical plus the new `batch` key |
| SSL stage, full scale, synthetic 996 × 9056 × 8 (8.84 M windows) | old ≈ 15 GB (extrapolated from +3014 MB at 1.77 M windows); new +1860 MB, 103 s |
| SSL, old vs new on 1,767,962 windows | same windows; max relative difference 2.4e-06 (median 7.2e-08); Spearman 1.00000000; at most 4 rank places moved |
| Real data, 200 dates × 32 fields (1.81 M rows), final code | setup 14.5 s, extract 6.1 s, cycles 0.4 s, score 33.5 s, export 17.0 s; peak RSS 1640 MB |
| Export throughput | 17,813 rows/s (dict per row) → 106,372 rows/s (`json_lines`) |

## Not in scope

- M4 OlmoEarth embedding extractor (existing backlog item 1).
- `list_scenes()` costs 15–20 s on every run, including a resume. Fixed cost,
  untouched.
- M3 results depend on the BLAS thread count; `device.torch_version` is
  reported, the thread count is not pinned. Recorded as an open question.

## Impact

- Code: `cropstress_agent/backend/app/detection/benchmark.py`,
  `cropstress_agent/backend/app/api/__init__.py` (sampling queue calls the
  helper), `scripts/run_mpc_benchmark.py`, `.gitignore`, `todo.md`,
  `tests/test_mpc_benchmark_runner.py`.
- Scientific outputs: identical on the smoke. On the full archive M3 runs in
  chunked mode and differs from the former implementation by float32 gradient
  accumulation order only (numbers above).
