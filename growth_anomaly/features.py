"""Phase-aware robust normalization -> deviation features."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_phase_table(data, cycles):
    """Return DataFrame with one row per (field, date_index) valid cell, with phase bin and cycle id."""
    fields = data["fields"]
    dates = data["dates"]
    F, T = data["ndvi"].shape
    # map field value -> index
    field_to_i = {int(f): i for i, f in enumerate(fields)}

    rows = []
    for ci, c in cycles.iterrows():
        f = int(c["field"])
        if f not in field_to_i:
            continue
        fi = field_to_i[f]
        ts = int(c["t_start"])
        te = int(c["t_end"])
        # dates indices within [ts, te)
        for di in range(max(0, ts), min(T, te)):
            d0 = dates[ts]
            day_in_cycle = (dates[di] - d0).days
            bin_id = int(day_in_cycle // 30)
            rows.append((fi, f, di, int(c["cycle_id"]), day_in_cycle, bin_id))
    return pd.DataFrame(rows, columns=["field_idx", "field", "date_idx", "cycle_id", "day_in_cycle", "phase_bin"])


def compute_deviations(data, cycles, phase_bin_days=30):
    """Compute robust phase-aware deviations for each (field,date).

    Returns:
        X: (N, 4) deviation array
        meta: DataFrame with field_idx, field, date_idx, phase_bin, cycle_id
        feature_names: list
    """
    ndvi = data["ndvi"]; ndmi = data["ndmi"]; savi = data["savi"]; lst = data["lst_c"]
    msi = data["msi"]; nmdi = data["nmdi"]
    F, T = ndvi.shape
    pt = build_phase_table(data, cycles)
    # attach values
    def get(arr, fi, di):
        return arr[fi, di]

    pt["ndvi"] = [get(ndvi, r.field_idx, r.date_idx) for r in pt.itertuples(index=False)]
    pt["ndmi"] = [get(ndmi, r.field_idx, r.date_idx) for r in pt.itertuples(index=False)]
    pt["savi"] = [get(savi, r.field_idx, r.date_idx) for r in pt.itertuples(index=False)]
    pt["lst_c"] = [get(lst, r.field_idx, r.date_idx) for r in pt.itertuples(index=False)]
    pt["msi"] = [get(msi, r.field_idx, r.date_idx) for r in pt.itertuples(index=False)]
    pt["nmdi"] = [get(nmdi, r.field_idx, r.date_idx) for r in pt.itertuples(index=False)]

    # drop NaN cells
    pt = pt.dropna(subset=["ndvi", "ndmi", "savi", "lst_c", "msi", "nmdi"]).reset_index(drop=True)

    feature_cols = ["ndvi", "ndmi", "savi", "lst_c", "msi", "nmdi"]
    # causal expanding-window: median & MAD computed only over PRIOR observations
    # (same field, same phase_bin) to avoid temporal leakage. First obs -> 0.
    dev = np.zeros((len(pt), len(feature_cols)), dtype=np.float64)
    pt_sorted = pt.sort_values(["field", "phase_bin", "date_idx"]).reset_index(drop=True)
    # map back to original index order
    order = pt_sorted.index.to_numpy()
    # We'll compute per group in sorted order, then write back by position.
    # Build position map: original pt index -> row in dev
    orig_index_to_pos = {int(i): p for p, i in enumerate(pt.index)}

    for (fi_field, bin_id), g in pt_sorted.groupby(["field", "phase_bin"], sort=False):
        g = g.sort_values("date_idx")
        vals_hist = {col: [] for col in feature_cols}
        for _, row in g.iterrows():
            pos = orig_index_to_pos[int(row.name)] if False else None
        # iterate with positional tracking
        positions = g.index.to_numpy()  # these are positions in pt_sorted? no, reset_index
    # simpler: iterate original pt rows in date order per group
    for fi_field in pt["field"].unique():
        for bin_id in pt["phase_bin"].unique():
            mask = (pt["field"] == fi_field) & (pt["phase_bin"] == bin_id)
            idx = pt.index[mask].to_numpy()
            if len(idx) == 0:
                continue
            # sort by date_idx
            sub = pt.loc[idx].sort_values("date_idx")
            sidx = sub.index.to_numpy()
            history = {col: [] for col in feature_cols}
            for i_pos, ridx in enumerate(sidx):
                for k, col in enumerate(feature_cols):
                    v = float(pt.loc[ridx, col])
                    hist = np.asarray(history[col], dtype=float)
                    if len(hist) < 2:
                        dev[pt.index.get_loc(ridx), k] = 0.0
                    else:
                        med = np.nanmedian(hist)
                        mad = np.nanmedian(np.abs(hist - med))
                        scale = 1.4826 * mad if mad > 0 else 0.0
                        if scale < 1e-6:
                            dev[pt.index.get_loc(ridx), k] = 0.0
                        else:
                            dev[pt.index.get_loc(ridx), k] = (v - med) / scale
                    history[col].append(v)
    dev = np.clip(dev, -10.0, 10.0)

    meta = pt[["field_idx", "field", "date_idx", "cycle_id", "phase_bin", "day_in_cycle"]].reset_index(drop=True)
    return dev, meta, feature_cols


def zscore_magnitude_features(data):
    """B0: raw features (no phase), for magnitude z-score baseline."""
    ndvi = data["ndvi"]; ndmi = data["ndmi"]; savi = data["savi"]; lst = data["lst_c"]
    msi = data["msi"]; nmdi = data["nmdi"]
    F, T = ndvi.shape
    # flatten all valid cells
    vals = np.stack([ndvi.ravel(), ndmi.ravel(), savi.ravel(), lst.ravel(),
                     msi.ravel(), nmdi.ravel()], axis=1)
    mask = ~np.isnan(vals).any(axis=1)
    X = vals[mask]
    # field/date indices
    fi = np.repeat(np.arange(F), T)[mask]
    di = np.tile(np.arange(T), F)[mask]
    meta = pd.DataFrame({"field_idx": fi, "date_idx": di})
    return X, meta, ["ndvi", "ndmi", "savi", "lst_c", "msi", "nmdi"]