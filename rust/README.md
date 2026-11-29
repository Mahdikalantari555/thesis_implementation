# ssl_anomaly_rs (Gate G3 Rust Acceleration)

PyO3 + `numpy` + `ndarray` Rust extension implementing the `PhenologyBackend`
interface (`ssl_anomaly.backends.get_backend("rust")`):

- `RustBackend.robust_baseline(X, min_n=5)`: per-`(bin, band)` median and scaled
  MAD (`MAD * 1.4826`) over 3-D `(cycles, bins, bands)` arrays with NaN filtering
  and `min_n` masking.
- `RustBackend.whittaker_batch(y, w, lam)`: exact $O(T)$ symmetric pentadiagonal
  $\text{LDL}^\top$ solver for second-order Whittaker-Eilers smoothing ($d = 2$)
  over batched `(B, T)` irregular time series.
- Standalone functions `ssl_anomaly_rs.robust_baseline` and
  `ssl_anomaly_rs.whittaker_batch` are also exported at the module root.

## Prerequisites

- Python `>=3.11,<3.13` in the `geo` micromamba env
  (`/home/mahdi/micromamba/envs/geo/bin/python`, 3.11.18)
- Rust toolchain (`rustc` + `cargo`, edition 2021) at `~/.cargo/bin`
- `maturin >= 1.5` (not preinstalled — `python -m pip install maturin` once)

## Build & Install (native Fedora Linux — this machine)

There is no Windows and no WSL; the port builds natively on Fedora
(AGENTS.md §13). Never use system Python — always the `geo` env:

```bash
source ~/.cargo/env
export PYO3_PYTHON=/home/mahdi/micromamba/envs/geo/bin/python
/home/mahdi/micromamba/envs/geo/bin/python -m pip install maturin   # first time only

# 1. Verify standalone Rust release build
cargo build --release --manifest-path rust/Cargo.toml

# 2. Build wheel and install into the geo env
/home/mahdi/micromamba/envs/geo/bin/python -m maturin develop --release \
    --manifest-path rust/Cargo.toml
```

Expected: `Finished release profile` (~10-30s) then `Installed ssl_anomaly_rs`.
If the built module is unavailable in a given env, `get_backend("rust")`
raises `NotImplementedError` (fail-open; NumPy backend is used, spec L0).

Historical WSL / Windows build recipes (the `geospatial` conda env, the old
`/home/asus` Windows machine) are superseded; the last version carrying them is
commit `a1d09ed` (2026-11-24), and AGENTS.md §13 (2026-11-26) replaced the
WSL-era wording with native Fedora builds.

## Parity Verification

`tests/parity/test_backends_parity.py` enforces numerical agreement against
`NumpyBackend` within `rtol=1e-6` (the same tolerance the
`optional-rust-acceleration` spec requires since commit `a1d09ed`) across 20
randomized seeds for both `robust_baseline` and `whittaker_batch`:

```bash
/home/mahdi/micromamba/envs/geo/bin/python -X utf8 -m pytest \
    tests/parity/test_backends_parity.py tests/unit/test_backends.py
# expect 6 passed (2 parity + 4 unit)
```
