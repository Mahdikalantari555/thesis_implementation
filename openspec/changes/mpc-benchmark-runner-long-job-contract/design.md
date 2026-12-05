# Design: MPC benchmark runner — long-job contract

## Context

`run_archive` (`benchmark.py`) has five stages: setup (scene list, anchor grid,
field mask, pixel coordinates), per-scene extraction, cycle/`tau` extraction,
scoring (M1/M2/M3/M4, ensemble), and the per-pixel per-date table. Stage timing
on real data (2026-12-05, 200 dates × 32 fields): setup 14.5 s, extract 6.1 s,
cycles 0.4 s, score 33.5 s, export 17.0 s. The first full-archive run died in
swap: its memory, not its speed, was the defect.

## Decisions

### 1. Memory is bounded where the arrays are made, not by shrinking the experiment
No model, feature, threshold, seed, or epoch count changes. The same numbers
are produced from fewer and smaller buffers.

### 2. SSL stage (`_ssl_masked_ae_scores`)
- **Windows by gather.** `has_center = isfinite(X_filled).any(axis=2)`;
  `np.nonzero` gives the same windows in the same date-major, pixel-minor order
  as the former per-pixel loop. Context and target are fancy-indexed into one
  `float32` (N × 16) and one `float64` (N × 8) array. The former implementation
  held about nine NumPy objects per window.
- **One normalized copy.** `(X_seq - col_med) / col_std` in a single array with
  non-finite entries zeroed in place.
- **Chunked full-batch training.** Every epoch is still one AdamW step over all
  training rows. Up to one chunk (`n_train <= 2^18`) the code is the former
  full-batch line and is bit-identical to it. Above one chunk the mean gradient
  is accumulated over chunks of training rows gathered on the fly, so no second
  copy of the training set exists. The difference to the former path is the
  float32 accumulation order only: on 1,767,962 windows the maximum relative
  difference is 2.4e-06 (median 7.2e-08), Spearman 1.00000000, at most 4 rank
  places moved. `batch` in the provenance names the mode.
- **Chunk size 2^18.** Measured on a synthetic 996 × 9056 × 8 cube: 2^20 added
  3.1 GB in 137 s, 2^18 adds 1.9 GB in 103 s.
- **Inference chunked.** Each row is scored independently.

### 3. `PixelRecordSet` instead of one dict per row
The table is kept as columns (about 84 B a row). A dict is built only when a
row is read; `len`, iteration, and integer or slice indexing return the same
dicts in the same order, so the API endpoints written against the list keep
working. Three consumers rebuilt the full table and were changed to read the
columns:

| Consumer | Before | Now |
|---|---|---|
| JSONL export | dict + recursive `_jsonable` + `json.dumps` per row: 17,813 rows/s | `json_lines()`, columns formatted per chunk: 106,372 rows/s; byte-identical text |
| Annotation join (`_match_annotations_to_pixels`) | dict of lists of every record | `positions()` mask over the columns; the list path is kept for plain lists |
| Labeling queue (`/api/annotations/sampling-queue`) | one dict per record | `stratified_sampling_candidates()`; strata from `ensemble` and `spread()` |

The queue logic moved from the API module into `benchmark.py` unchanged, so both
representations run the same selection loop.

### 4. Thread pool over scenes, not processes
The provider is already safe for threads: every shared cache is guarded by an
`RLock` (`geodataengine.py:304`, `:693`, `:984`, `:1041`, `:1253`) and
`read_band` opens and closes the raster per call. Each extraction task returns
its own `qa_valid[t]` and `X[t]`; the main thread stores them by scene index.
The gain is small (≈ 60 ms → 30 ms a scene at 6 workers); the value is that
extraction is no longer strictly serial and reports progress.

### 5. Worker default is a minority of cores
`min(6, max(1, os.cpu_count() // 3))` → 6 on this 20-thread machine.

### 6. Progress goes to stderr; records to `progress.jsonl`
`tqdm` bar on stderr (it disables itself when stderr is not a TTY). The progress
file gets a record at least every 15 s with `scenes_done`, `scenes_total`,
`rate_per_s`, `elapsed_s`, `eta_s`. Every stage appends a `done` record with its
`elapsed_s`; the same numbers go into the report as `timings` and into the final
console line.

### 7. Extraction cache keyed by inputs and source fingerprint
The cube is a pure function of: data root, field ids, QA mode, scene date list,
anchor grid, pixel count, the fields file, and the code that reads and
calibrates. The key is a SHA-256 over those values and over the bytes of
`benchmark.py`, `geodataengine.py`, `calibration.py`, `indices.py`, `qa.py`,
`resampler.py`. Seed and epoch count are not in the key: they only affect
scoring, which always re-runs. `cache.lookup` says what the check found (`hit`,
`miss`, `rejected`), `cache.status` how the run got its cube.

### 8. T4 reuses T2 only through identical flags
`--resume` does not bypass the SSL configuration. T4's command carries the same
`--train-ssl --ssl-epochs 25` as T2; the report records requested and used
epochs.

## Risks

| Risk | Mitigation |
|---|---|
| A refactor changes a score | Smoke JSONL is byte-identical to the 08:16 reference (sha256 `87f37f1bd6b80cd0…`); 18 tests compare against verbatim copies of the former code |
| Chunked M3 differs from the former M3 | Measured and reported (2.4e-06 relative, 4 rank places of 1.77 M); T2 and T4 run the same mode |
| A consumer still expects a list | `len`, iteration and indexing preserved; API suite run against the columnar table |
| Cache hides a code change | Source files are fingerprinted into the key |
| Still too large on the owner's machine | Peak measured 1640 MB at 1/5 scale and +1860 MB for the SSL stage at full scale; expected ≈ 3 GB. Not yet measured on a full real run (owner-gated) |

## Not changed

Scoring math for M1, M2, M4, the ensemble, seeds, thresholds, the QA semantics
fixed in `5103fac`, and every output schema field. Reports gain fields only.
