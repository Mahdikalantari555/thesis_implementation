# Canonical mirror of v2 artifacts + bundle sha256 manifests — WP-6, 2026-11-29

Executed under openspec change `data-fix-and-colab-prep` (tasks 0.4, 3.1–3.2,
4.1–4.3, 5.1–5.2). All hashes computed on this machine 2026-11-29 unless marked
as owner-recorded. Frozen artifacts were copied (`cp -p`), never altered.

## 0.4 — bundle sha256 manifests

Command run verbatim (cwd `thesis_implementation`):

```
$ sha256sum google_drive/*.zip
sha256sum: 'google_drive/*.zip': No such file or directory
RC=1
```

`google_drive/` is empty and a tree-wide search found neither bundle anywhere on
this machine (`find /home/mahdi -maxdepth 6 -name "thesis_data_full_v2.zip" -o
-name "patch_full_v2_eval_bundle*"`) — both are Google Drive artifacts
(`todo.md:418`: `MyDrive/thesis_colab/thesis_data_full_v2.zip` 293,475,431 B,
present). Owner-recorded values to compare against, from
`docs/colab_handover_checklist.md:13-19` (verified on the Windows side
2026-11-24):

| Bundle | Size | Owner-recorded SHA256 |
|---|---|---|
| `thesis_data_full_v2.zip` | 280 MB | `bed90d70ade04af94c8808c70befc85854a319613b18c2730b1fad5f5c7bdec3` |
| `patch_full_v2_eval_bundle.zip` | 4.3 MB | `bed5d2cbe369dac06b23989617e2709de1f44c2b6f48dac0c233988e048e32ad` |
| `patch_full_v2_eval_bundle_v2.zip` | 4.3 MB | `77377d2450641bdf974626394a0b90371b270e7966fa321776fb6629b022042d` |

Local byte-level comparison is **impossible until the owner re-downloads a
bundle**; the only local archive is the superseded v1
`/home/mahdi/RS/Thesis/_archive/2026-11-22_root-sweep/colab-zips-consumed/thesis_data_full.zip`
(not v2, not compared).

## 4.1 / 4.3 — mirror of v2 artifacts to canonical `Data/Processed/` (additive)

Copied with `cp -p` from `thesis_implementation/data/processed/` to
`/home/mahdi/RS/Thesis/Data/Processed/` (flat, no pre-existing file overwritten
— canonical root had none of these before). Verification
(`sha256sum` source vs destination, all identical):

| File | SHA256 |
|---|---|
| `cycles_490_v2.parquet` | `99a5253f6412f8db99e0e6bcaf02650af8f3c4c42ad2d2e16f57c212f8c0301d` |
| `cycles_490_v2.provenance.json` | `c7af95c11301fb10372e65463d4386dfde6e17b471c2cd401e3ca9e6f871f321` |
| `splits_locked_v2.json` | `15fd801b0ee05a5499fc488545016a0f2a60badd64e63f4857561c24741a6a10` |
| `holdout_manifest_v2.json` | `e4a2a6c7f20021276047ef277774a7fb82d54fde4937719aca2e9b0853747ab2` |
| `norm_stats_full_v2.json` | `f76ab975b80b2575f50149864850a30746c43cf6fd600f2dfa5bd6540d31736c` |

Frozen-artifact integrity cross-check (content hashes recorded in the change
proposal match the mirrors):

- `splits_locked_v2.json` → `manifest_sha256 = 30ecbe103d0d8da04208ab6c2d1145baf6e0ae298de213361d0a37293886fe50` (proposal: `30ecbe10…` ✓); embedded `cycles_parquet_sha256 = 99a5253f…` equals the mirrored parquet's actual file sha ✓
- `holdout_manifest_v2.json` → `manifest_sha256 = d501bf81283ff71642d455c00513d5eb5fa368add28fcaff3de50000e36dff4b` (proposal: `d501bf81…` ✓)
- `norm_stats_full_v2.json` file sha `f76ab975…`; note the `493f0395…` prefix quoted in the proposal/checkpoints is the **content hash** returned by `ssl_anomaly.io.patches.load_patch_norm` (canonicalized JSON), a different hash domain than the file sha — both verified present.

## 4.2 — patches.zarr (v3) canonical parity

`/home/mahdi/RS/Thesis/Data/Processed/patch_runs/v3/patches.zarr` already
existed (mirrored by a previous session, 2026-11-24). Per-file SHA256 parity
against the implementation source `thesis_implementation/data/patch_runs/v3/patches.zarr`:

```
impl files: 12900, canonical files: 12900, identical: 12900
only in impl: [] / only in canonical: [] / content mismatch: []
```

Byte-identical; frozen files untouched.

## 3.1 / 3.2 — patch_sigma.npz sidecar

- **3.1 (producer exists):** `scripts/calibrate_patch_sigma.py` — its docstring
  names it "The missing producer of `patch_sigma.npz`"; also
  `scripts/build_patch_norm.py` for the norm sidecar. No follow-up change needed.
- **3.2 (sidecar produced + mirrored):** the sidecars already exist from the
  Colab v2 patch run (run manifest `checkpoints/patch/patch_full_v2_ep10/patch_cnn_gru_seed42/run_manifest.json`:
  `data_source = data/patch_runs/v3/patches.zarr`, `device = cuda`, `smoke = False`,
  `n_field_cycles = 2105`, `git_sha = bdcf3eba…`). All six
  `checkpoints/patch/patch_full_v2_ep10/{patch_cnn_gru,patch_pixelwise}_seed{13,42,2026}/patch_sigma.npz`
  verified: `norm_sha256 = 493f0395…` (same content hash as the store-side
  `data/patch_runs/v3/norm_stats.json`), `input_protocol = patch_inputs_v2`,
  `n_dev_cycles = 340`, and each `model_sha256` matches the SHA256 of its own
  `last.pt` (recomputed here — all OK).
- **Canonical mirror:** `patch_cnn_gru_seed42/patch_sigma.npz` (sha
  `92f57eabb28e4a0886f4604776d30526616c93d18dea08b80898305498f2aad6`) copied to
  `Data/Processed/patch_runs/v3/patch_sigma.npz` with full binding provenance in
  `Data/Processed/patch_runs/v3/patch_sigma.provenance.json` (checkpoint-bound,
  not store-generic; the five sibling sidecars and their bindings are listed
  there).
- **Still owner-gated (unchanged):** `configs/benchmarks/benchmark_config.yaml`
  `artifacts.patch_store_v2.sha256_prefix` is `null` ⇒
  `ArtifactBinding.bound == False` ⇒ the 30 `hierarchical_patch` cells stay
  `Deferred` / `patch-v2-unbound` (`src/ssl_anomaly/benchmarking/matrix.py:282`,
  `config.py:166-168`). Binding it is a matrix-contract amendment
  (`benchmark_config.yaml:9-11` requires `approved_by`) → owner decision, not
  recorded here.

## 5.1 / 5.2 — Colab prep

- **5.1:** bundle-content validation cannot run locally (0.4 above: no zip on
  this machine). Extraction order is documented and verified present in the
  generated Colab notebook cell (`scripts/benchmarks/make_colab_notebook.py:107-116`:
  mount Drive → assert zip → copy to `/content/data_v2.zip` → `extractall` into
  the repo → print entry count) and in `docs/colab_handover_checklist.md` §0/§2.
  Owner-side re-validation on a fresh download remains an owner action.
- **5.2:** the Colab notebook variant exists at
  `notebooks/benchmarks/architecture_comparison_benchmark.ipynb` (generated by
  `make_colab_notebook.py`; "do not edit by hand" header; regenerated
  2026-11-28 per WP-5). There is no `colab/` directory in the repo (confirmed
  absent 2026-11-29); the notebook reads the bundle-extracted tree
  (`/content/thesis_implementation/data/...`), which after this change matches
  the canonical `Data/Processed/` layout file-for-file (hash-verified above).
  No code change to the matrix generator was needed.
- **5.3:** `hierarchical_patch` stays `BLOCKED`/`Deferred` (`patch-v2-unbound`)
  — see 3.2 above.

## Deferred register updates

- `openspec/changes/data-fix-and-colab-prep/deferred/canonical_mirror_v2.deferred.json`
  → status Resolved (evidence: this file).
- `openspec/changes/data-fix-and-colab-prep/deferred/patch_store_binding.deferred.json`
  → facts updated (sidecars exist + verified; only the config amendment remains),
  status stays Deferred (owner amendment).
