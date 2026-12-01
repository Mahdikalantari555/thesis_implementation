"""Diagnose why the fused detector misses the labeled spans (fields 60/257/32/399).

For each labeled field:
 1. v1 base harvests (official `_prepare_and_detect` defaults, lam tuned per field).
 2. lost spans per `lost_spans_from_harvests` (min 180 / max 540).
 3. official `detect_harvest_candidates` with the shipped FusionParams defaults.
 4. per-observation fire margins inside the target span: veg drop (NDVI/SAVI) vs
    the 120-day preceding-context median, LST rise, SWIR1 rise — to see how far
    the real harvest dips are from the firing thresholds.

Run with the geo env; read-only on Data/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/mahdi/RS/Thesis/thesis_implementation")
sys.path.insert(0, str(REPO / "src"))

from ssl_anomaly.phenology.cycles import (  # noqa: E402
    FusionParams, _prepare_and_detect, detect_harvest_candidates,
    lost_spans_from_harvests,
)

CACHE = Path(__file__).resolve().parent / "working" / "series_cache.npz"
LABEL_TARGET_SPANS = {
    60: (4179, 4913),    # merged c8 [2024-09..2026-02] + trailing c9
    257: (2497, 4913),   # skipped gap (2020-01..2024-09) + censored c5
    32: (4279, 4913),    # censored c8 [2024-12..2026-09]
    399: (3888, 4913),   # censored c7 [2023-11..2026-09]
    177: (2145, 2897),   # weed-peak gap that must NOT gain a cycle
}

d = np.load(CACHE)
fields = d["fields"]
fi_of = {int(f): i for i, f in enumerate(fields)}

print("Timing one field's _prepare_and_detect (lam tuning included)...")
t0 = time.time()
_fi = fi_of[60]
grid, ys, hidx = _prepare_and_detect(
    60, d["t_days"][_fi], d["ndvi"][_fi], d["quality"][_fi],
    lam=None, hampel_window=5, hampel_sigma=3.0,
    min_prominence=0.15, min_cycle_days=180, plateau_frac=0.7, rise_frac=0.15)
print(f"  one field wall {time.time()-t0:.2f}s -> 490 fields ~{(time.time()-t0)*490/60:.1f} min")

report = {}
for fid in (60, 257, 32, 399, 177):
    fi = fi_of[fid]
    t = d["t_days"][fi]
    ndvi = d["ndvi"][fi]; savi = d["savi"][fi]
    lst = d["lst_c"][fi]; swir1 = d["swir1"][fi]
    q = d["quality"][fi]

    grid, ys, hidx = _prepare_and_detect(
        fid, t, ndvi, q, lam=None, hampel_window=5, hampel_sigma=3.0,
        min_prominence=0.15, min_cycle_days=180, plateau_frac=0.7, rise_frac=0.15)
    base_days = [int(grid[i]) for i in hidx]
    spans = lost_spans_from_harvests(base_days, int(grid[0]), int(grid[-1]),
                                     min_cycle_days=180, max_cycle_days=540)
    params = FusionParams()
    cands = detect_harvest_candidates(
        fid, t, ndvi, savi, lst, swir1, q, base_days, params,
        series_start=int(grid[0]), series_end=int(grid[-1]),
        min_cycle_days=180, max_cycle_days=540)
    print(f"\n== field {fid}: {len(base_days)} v1 harvests ==")
    print("  base:", base_days)
    print("  lost spans:", spans)
    print("  candidates (default FusionParams):", cands)

    # margins inside the target span
    lo, hi = LABEL_TARGET_SPANS[fid]
    rows = []
    ctx_days, min_gap = params.ctx_days, params.min_gap
    for k in range(t.size):
        if not np.isfinite(ndvi[k]) or q[k] < params.vf_min or t[k] < ctx_days:
            continue
        if not (lo + params.edge_guard <= t[k] <= hi - params.edge_guard):
            continue
        ctx = (t >= t[k] - ctx_days) & (t < t[k] - min_gap)
        pre_n = ndvi[ctx & np.isfinite(ndvi)]
        pre_l = lst[ctx & np.isfinite(lst)]
        pre_s = savi[ctx & np.isfinite(savi)]
        pre_w = swir1[ctx & np.isfinite(swir1)]
        if pre_n.size < 2 or pre_l.size < 2:
            continue
        dn = float(np.median(pre_n) - ndvi[k])
        ds = float(np.median(pre_s) - savi[k]) if pre_s.size >= 2 else np.nan
        lr = float(lst[k] - np.median(pre_l))
        wr = (float(swir1[k] - np.median(pre_w)) if pre_w.size >= 2 else np.nan)
        veg = max(np.nan_to_num(dn, nan=-9.0), np.nan_to_num(ds, nan=-9.0))
        fires = (veg >= params.veg_drop) and (
            lr >= params.lst_rise or np.nan_to_num(wr, nan=-9.0) >= params.swir_rise)
        rows.append((int(t[k]), round(dn, 3), round(ds, 3), round(lr, 2),
                     round(wr, 3), bool(fires)))
    if rows:
        arr = np.array([[r[1], r[2], r[3], r[4]] for r in rows])
        best_veg = int(np.argmax(np.maximum(np.nan_to_num(arr[:, 0]), np.nan_to_num(arr[:, 1]))))
        print(f"  margin rows in span [{lo},{hi}] (day, dropNDVI, dropSAVI, lstRise, swirRise, fires):"
              f" n={len(rows)}")
        print("  max-veg row:", rows[best_veg])
        n_fire = sum(1 for r in rows if r[5])
        print(f"  rows firing default rule: {n_fire}")
        # strongest 6 by veg margin
        order = np.argsort(-np.maximum(np.nan_to_num(arr[:, 0]), np.nan_to_num(arr[:, 1])))[:6]
        for oi in order:
            print("   ", rows[oi])
    report[fid] = {"base": base_days, "spans": spans, "candidates": cands,
                   "n_margin_rows": len(rows), "n_fire_default": int(sum(1 for r in rows if r[5]))}

Path(__file__).resolve().parent / "outputs" / "audit" / "diagnose_labels.json".write_text(
    json.dumps(report, indent=2), encoding="utf-8")
print("\nwrote diagnose_labels.json")
