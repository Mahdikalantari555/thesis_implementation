# mpc-benchmark-runner Specification

## Requirements

### Requirement: The runner fits the owner's machine
The runner SHALL NOT hold one Python object per window or per pixel-date row.
The SSL stage SHALL build its windows into arrays, and the per-pixel per-date
table SHALL be stored as columns with rows built only when read. Every consumer
of the table (export, annotation join, labeling queue) SHALL read the columns
rather than rebuild it.

#### Scenario: full 32-field archive
- **WHEN** the runner scores all 32 fields over 996 scenes (about 9.0 M rows)
- **THEN** the SSL stage adds about 1.9 GB to the process and no stage materializes one dict per row

### Requirement: Scores are unchanged by the refactor
For an archive whose training set fits one chunk, the runner SHALL return
`pixel_records`, `persistent_farms` and `methods` equal to the code at `5103fac`.
The JSONL export SHALL be byte-identical to dumping each row.

#### Scenario: smoke archive, 6 workers, resume
- **WHEN** the smoke runs with `--workers 6`, and again with `--resume`
- **THEN** both JSONL exports equal the 08:16 reference byte for byte

### Requirement: Chunked SSL mode is equivalent to the reference
Above one chunk the SSL stage SHALL score the same windows and SHALL stay within
float32 accumulation error of the former implementation. The provenance SHALL
name the mode in `batch`.

#### Scenario: training set larger than one chunk
- **WHEN** the training set exceeds one chunk
- **THEN** `batch` is `chunked(<rows>)`, the scored positions equal the reference, and the maximum relative difference is below 1e-4 (measured 2.4e-06 at 1.77 M windows)

### Requirement: Columnar and list paths agree
The annotation join and the labeling queue SHALL return the same result whether
they are given a `PixelRecordSet` or the same rows as a list of dicts, including
tie-breaking by first row in row order.

#### Scenario: join on both representations
- **WHEN** the same annotations are matched against the columnar table and against the list of its rows
- **THEN** the matched records are equal

### Requirement: Parallel extraction is result-identical to serial
The runner SHALL extract scenes concurrently on a bounded thread pool when
`workers > 1` and SHALL produce the same cube, validity matrix and scores as
`workers = 1`.

#### Scenario: same input, different worker count
- **WHEN** `run_archive` runs with `workers=1` and with `workers=3`
- **THEN** `pixel_records`, `persistent_farms` and `methods` are equal

### Requirement: Visible progress with ETA in every long stage
While extracting, the runner SHALL report scenes completed and total, rate and
ETA, and SHALL write a progress record at least every 15 seconds during the
stage. It SHALL record the wall time of every stage.

### Requirement: Report manifest is complete
The report SHALL include `data_source`, `git_sha`, `git_dirty`, `date_range`,
`device`, `seeds`, `n_seeds`, `workers`, and the SSL configuration actually
used. A value that cannot be obtained SHALL be explicit `null` with a reason.

### Requirement: Resume never serves stale extraction
`--resume` SHALL reuse an extraction cache only when both the input key and the
source fingerprint match. Otherwise it SHALL recompute and record why.

#### Scenario: code edited after the cache was written
- **WHEN** a file on the extraction path changed since the cache was written
- **THEN** `cache.lookup` is `miss`, extraction is recomputed, and the report says so
