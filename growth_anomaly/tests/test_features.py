import sys
from pathlib import Path
PKG = Path("/home/mahdi/RS/Thesis/thesis_implementation/growth_anomaly")
sys.path.insert(0, str(PKG))
import numpy as np
import pandas as pd
import data, features

def test_load_stats_shape():
    d = data.load_stats()
    assert d["ndvi"].shape[1] == 537  # removed one date
    assert d["ndvi"].shape[0] == 490
    assert not (d["dates"] == pd.Timestamp("2016-10-01")).any()
    assert not (d["dates"] == pd.Timestamp("2022-08-07")).any()

def test_no_nan_imputation():
    d = data.load_stats()
    # valid_frac filter creates NaNs; ensure not all finite
    assert np.isnan(d["ndvi"]).any()

def test_deviation_shape():
    d = data.load_stats()
    cycles = data.load_cycles(PKG / "working/cycles_490_v3.parquet")
    # subset small
    X, meta, names = features.compute_deviations(d, cycles.head(50))
    assert X.shape[1] == 6
    assert len(X) == len(meta)
    assert names == ["ndvi","ndmi","savi","lst_c","msi","nmdi"]