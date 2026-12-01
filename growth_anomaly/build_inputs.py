"""Build per-field index series for the cycle-extraction sweep (v3).

Sources (all read-only):
- stats.zarr via the official loader `ssl_anomaly.io.stats_zarr.load_stats_zarr`
  (median cube, valid_frac, n_pixels, time).
- Index formulas exactly the official loader: stats_zarr.py:106-121
  (NDVI/NDMI/SAVI with eps=1e-8 and documented clips); LST_C = lst_median - 273.15
  (same conversion as audit_cycles.py:115).

Validity rules for this task (from the ask):
 1. valid_frac >= 0.5 for the whole (field,time) cell, else ALL bands NaN.
 2. NaNs are masked (rows dropped), never filled.
 3. date 2016-10-01 (time value 1281 -> array position 112) excluded globally.
 4. n_pixels >= 1 checked (cells with n_pixels==0 invalidated).

Output: working/series_cache.npz with
  t_days (490, 537) int64 day offsets since 2013-03-30 (col 112 removed)
  ndvi/savi/ndmi/lst_c/swir1 (490, 537) float64, NaN where invalid
  quality (490, 537) float64 = valid_frac (0 where invalid)
  fields (490,), time_values (537,)
plus a JSON stats sidecar working/inputs_stats.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/home/mahdi/RS/Thesis/thesis_implementation")
sys.path.insert(0, str(REPO / "src"))

from ssl_anomaly.io.stats_zarr import load_stats_zarr, BASE_DATE  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "working"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ZARR = "/home/mahdi/RS/Thesis/Data/Processed/satellite/stats.zarr"
V2_PARQUET = "/home/mahdi/RS/Thesis/Data/Processed/cycles_490_v2.parquet"


def main() -> None:
    t0 = time.time()
    reader = load_stats_zarr(ZARR)
    fields = reader.fields
    dates = reader.dates
    time_values = np.asarray(reader._group["time"][:], dtype=np.int64)
    assert len(dates) == 538 and dates[0] == BASE_DATE and dates[-1] == pd.Timestamp("2026-09-10")

    cube = reader.get_stat("median")           # (490, 538, 7) float32
    valid_frac = reader.valid_frac             # (490, 538)
    n_pixels = np.asarray(reader._group["n_pixels"][:], dtype=np.float64)
    b_idx = reader.band_index
    assert b_idx == {"blue": 0, "green": 1, "red": 2, "nir": 3,
                     "swir1": 4, "swir2": 5, "lst": 6}, b_idx

    indices = reader.compute_indices("median")  # official formulas
    ndvi = indices["ndvi"].astype(np.float64)
    savi = indices["savi"].astype(np.float64)
    ndmi = indices["ndmi"].astype(np.float64)
    lst_c = indices["lst"].astype(np.float64) - 273.15
    swir1 = cube[:, :, b_idx["swir1"]].astype(np.float64)

    # --- validity rules -----------------------------------------------------
    excl_pos = np.where(time_values == 1281)[0]
    assert excl_pos.size == 1 and str(BASE_DATE + pd.Timedelta(days=1281).to_timedelta64())[:10] == "2016-10-01"
    excl_pos = int(excl_pos[0])

    invalid = (valid_frac < 0.5) | (n_pixels < 1)   # rule 1 + rule 4
    n_invalid_vf = int((valid_frac < 0.5).sum())
    n_invalid_px = int((n_pixels < 1).sum())

    keep_cols = [c for c in range(538) if c != excl_pos]
    stats = {
        "excluded_position": excl_pos,
        "excluded_time_value": 1281,
        "excluded_date": "2016-10-01",
        "n_cells_total": int(valid_frac.size),
        "n_cells_invalid_vf_lt_0.5": n_invalid_vf,
        "n_cells_invalid_n_pixels_0": n_invalid_px,
        "n_cells_invalid_either": int(invalid.sum()),
        "at_excluded_date_vf_lt_0.5_of_490": int((valid_frac[:, excl_pos] < 0.5).sum()),
        "n_pixels_zero_at_excluded_date": int((n_pixels[:, excl_pos] == 0).sum()),
    }

    for arr in (ndvi, savi, ndmi, lst_c, swir1):
        arr[invalid] = np.nan
    quality = np.where(invalid, 0.0, valid_frac.astype(np.float64))

    ndvi = ndvi[:, keep_cols]
    savi = savi[:, keep_cols]
    ndmi = ndmi[:, keep_cols]
    lst_c = lst_c[:, keep_cols]
    swir1 = swir1[:, keep_cols]
    quality = quality[:, keep_cols]
    time_values = time_values[keep_cols]
    # day offsets from BASE_DATE (= dates[0]); matches v2's t_start/t_end epoch
    t_days = time_values.astype(np.int64)

    # --- regional ERA5 soil moisture (single point, honest scope note) ---------
    # point_01_features.parquet is ONE ROI corner (lat 31.032, lon 48.282), hourly.
    # It is the only real soil-moisture data on disk; it is NOT per-field, so it
    # is exported as a regional corroboration channel only (sm_reg, identical
    # for every field) and must never be presented as field-level soil state.
    sm_src = pd.read_parquet("/home/mahdi/RS/Thesis/Data/Weather/features/point_01_features.parquet")
    sm_src["date"] = pd.to_datetime(sm_src["timestamp_utc"]).dt.tz_convert(None).dt.normalize()
    sm_daily = sm_src.groupby("date")["sm_7_28cm"].mean()  # m^3/m^3, root zone
    obs_dates = pd.DatetimeIndex(BASE_DATE + pd.to_timedelta(time_values, unit="D"))
    sm_reg = sm_daily.reindex(obs_dates).to_numpy(dtype=np.float64)  # (537,)
    sm_reg = np.broadcast_to(sm_reg, (len(fields), len(time_values))).copy()
    stats["sm_reg_finite_share"] = float(np.isfinite(sm_reg[0]).mean())
    stats["sm_reg_scope"] = ("regional ERA5 point_01 (single ROI corner), daily mean of "
                             "sm_7_28cm; NOT per-field — corroboration demo only")

    # sanity: finite share per series
    for name, arr in (("ndvi", ndvi), ("savi", savi), ("ndmi", ndmi),
                      ("lst_c", lst_c), ("swir1", swir1)):
        stats[f"finite_share_{name}"] = float(np.isfinite(arr).mean())
    stats["v2_reference"] = {
        "path": V2_PARQUET,
        "n_cycles": 4458,
        "detector": "fused veg_drop=0.2 ctx_days=120 (FusionParams default)",
    }

    np.savez_compressed(
        OUT_DIR / "series_cache.npz",
        t_days=np.broadcast_to(t_days, ndvi.shape).copy(),
        ndvi=ndvi, savi=savi, ndmi=ndmi, lst_c=lst_c, swir1=swir1, sm_reg=sm_reg,
        quality=quality, fields=fields, time_values=time_values,
    )
    (OUT_DIR / "inputs_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"wall {time.time() - t0:.1f}s -> {OUT_DIR / 'series_cache.npz'}")


if __name__ == "__main__":
    main()
