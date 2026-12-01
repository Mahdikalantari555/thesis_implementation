"""Data loading from official stats.zarr reader (reuse, read-only)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # /home/mahdi/RS/Thesis
IMPL = ROOT / "thesis_implementation"
PKG = Path(__file__).resolve().parent
if str(IMPL / "src") not in sys.path:
    sys.path.insert(0, str(IMPL / "src"))

from ssl_anomaly.io.stats_zarr import StatsZarrReader, BASE_DATE  # noqa: E402

REMOVED_DATES = [pd.Timestamp("2016-10-01")]


def load_stats(stat="median", min_valid_frac=0.5):
    zarr_path = ROOT / "Data/Processed/satellite/stats.zarr"
    reader = StatsZarrReader(zarr_path)
    fields = np.asarray(reader.fields, dtype=np.int64)
    dates = pd.DatetimeIndex(reader.dates)
    bands = reader.bands

    # filter valid_frac
    cube = reader.get_filtered_stat(stat, min_valid_frac=min_valid_frac)  # (F,T,7) with NaN
    # remove removed dates by index
    keep_mask = ~dates.isin(REMOVED_DATES)
    cube = cube[:, keep_mask, :]
    dates = dates[keep_mask]

    b = reader.band_index  # same order
    # compute indices on filtered cube (NaN-safe)
    red = cube[:, :, b["red"]]
    nir = cube[:, :, b["nir"]]
    swir1 = cube[:, :, b["swir1"]]
    swir2 = cube[:, :, b["swir2"]]
    lst = cube[:, :, b["lst"]]
    eps = 1e-8
    ndvi = np.clip((nir - red) / (nir + red + eps), -1.0, 1.0)
    ndmi = np.clip((nir - swir1) / (nir + swir1 + eps), -1.0, 1.0)
    savi = np.clip(1.5 * (nir - red) / (nir + red + 0.5 + eps), -1.5, 1.5)
    lst_c = lst - 273.15
    # moisture proxies (computed from existing bands; no new data source)
    msi = np.clip(swir1 / (nir + eps), 0.0, 5.0)
    nmdi = np.clip((nir - (swir1 - swir2)) / (nir + swir1 - swir2 + eps), -1.0, 1.0)

    valid_frac = reader.valid_frac[:, keep_mask]

    # n_pixels optional check (fill_value=0) -> mask where 0
    npix = reader._group["n_pixels"][:] if "n_pixels" in reader._group else None
    if npix is not None:
        npix = npix[:, keep_mask]
        # mask cells with 0 pixels
        zmask = npix <= 0  # (F,T)
        ndvi = np.where(zmask, np.nan, ndvi)
        ndmi = np.where(zmask, np.nan, ndmi)
        savi = np.where(zmask, np.nan, savi)
        lst_c = np.where(zmask, np.nan, lst_c)
        msi = np.where(zmask, np.nan, msi)
        nmdi = np.where(zmask, np.nan, nmdi)

    return {
        "fields": fields,
        "dates": dates,
        "ndvi": ndvi.astype(np.float32),
        "ndmi": ndmi.astype(np.float32),
        "savi": savi.astype(np.float32),
        "lst_c": lst_c.astype(np.float32),
        "msi": msi.astype(np.float32),
        "nmdi": nmdi.astype(np.float32),
        "valid_frac": valid_frac.astype(np.float32),
        "n_pixels": (npix if npix is not None else None),
    }


def load_cycles(path):
    return pd.read_parquet(path)


if __name__ == "__main__":
    d = load_stats()
    print("fields", d["fields"].shape, "dates", len(d["dates"]), "ndvi", d["ndvi"].shape)
    print("date range", d["dates"][0], d["dates"][-1])
    print("removed 2016-10-01 present?", (d["dates"] == pd.Timestamp("2016-10-01")).any())
    print("has 2022-08-07?", (d["dates"] == pd.Timestamp("2022-08-07")).any())