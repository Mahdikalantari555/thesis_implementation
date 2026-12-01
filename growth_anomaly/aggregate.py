"""Field-level aggregation of point scores (hybrid unit)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_to_field(point_scores, meta, method="max"):
    """Aggregate per-point anomaly scores to per-field scores.

    meta must contain 'field' column aligned with point_scores.
    method: 'max', 'mean', 'topk_mean' (top 10%).
    """
    df = pd.DataFrame({"field": meta["field"].to_numpy(), "score": point_scores})
    out = {}
    for f, g in df.groupby("field"):
        s = g["score"].to_numpy()
        if method == "max":
            out[f] = float(np.max(s)) if len(s) else 0.0
        elif method == "mean":
            out[f] = float(np.mean(s)) if len(s) else 0.0
        elif method == "topk_mean":
            k = max(1, int(0.1 * len(s)))
            out[f] = float(np.mean(np.sort(s)[-k:])) if len(s) else 0.0
        else:
            raise ValueError(method)
    return out