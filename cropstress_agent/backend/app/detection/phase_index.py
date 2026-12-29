"""Heuristic temporal growth-phase index (شاخص زمانی فاز رشد).

Registered 2026-12-29 from biospectra Exp39. Plain idea (owner's insight):
low and staying low = rest, rising = early growth, high and staying high =
peak cover, direct fall from high = decline/harvest. NDVI alone is not
enough; combined cover mixes greenness, canopy water and NDWI.

Exact formula
-------------
Per field, each of NDVI/CWC/NDWI is median-smoothed (window 3) and
normalized to the field's own p10..p90 range, clipped to [0, 1]:

    cover = 0.5*L_ndvi + 0.3*L_cwc + 0.2*L_ndwi

slope = cover change over the trailing <=60-day window, per 30 days.
cover_prev_max = rolling max of cover over the last 6 observations.
lst_anom = LST minus same-date population median (degC).

States (applied in order, later rules override):
    rest    : cover < 0.30 and |slope| <= 0.06
    rising  : slope > 0.07 and cover < 0.80
    peak    : cover >= 0.62 and slope >= -0.06
    decline : slope < -0.07 and cover_prev_max > 0.55
    rest    : cover < 0.22 and slope <= 0.02
    guards  : smoothed NDVI < 0.25 -> rest (absolute floor; relative
              normalization alone invents cycles on bare soil)
              smoothed NDVI < 0.45 and state == peak -> rising
              cover < 0.35 and lst_anom > 2.0 and slope > -0.12 -> rest
              (hot low cover = bare soil)
              slope < -0.05 and cover > 0.35 and cover_prev_max > 0.65
              -> decline

Continuous index: gpi = clip(cover + 0.15*tanh(slope/0.10), 0, 1).
0 = rest, ~0.5 = rising/declining mid, 1 = peak.

Validation (biospectra Exp39, Landsat 490 fields 2013-2026): agreement
with Exp38 NDVI phases 69.5% (v3; NDVI-only v1 74.2% but reference is
NDVI-based, partly circular), decline onset captures 82.9% of complete
cycles within 90 d (median -41 d, senescence seen ~6 weeks pre-harvest),
winter/spring alert rate gated 3.1% vs 23.3% ungated. Same rule read
candidate winter-cereal/rice-like/double-crop phenology sensibly.
Limits: phase reading for seasonal cycles, not crop identification or
exact cycle census; some cycles are missed. Claim boundary: anomaly /
field-visit priority only, no stress-type distinction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATES = ("rest", "rising", "peak", "decline")


def _norm01(x: pd.Series) -> pd.Series:
    lo, hi = x.quantile(0.10), x.quantile(0.90)
    return ((x - lo) / max(hi - lo, 1e-6)).clip(0, 1)


def add_phase_features(df: pd.DataFrame) -> pd.DataFrame:
    """df needs farm, dt, ndvi, cwc, ndwi, lst_c. Returns features added."""
    df = df.sort_values(["farm", "dt"]).copy()
    df["lst_anom"] = df["lst_c"] - df.groupby("dt")["lst_c"].transform("median")
    parts = []
    for _, g in df.groupby("farm", sort=False):
        g = g.copy()
        for col in ["ndvi", "cwc", "ndwi"]:
            sm = g[col].rolling(3, center=True, min_periods=1).median()
            g[col + "_s"] = sm
            g["L_" + col] = _norm01(sm)
        g["cover"] = 0.5 * g["L_ndvi"] + 0.3 * g["L_cwc"] + 0.2 * g["L_ndwi"]
        days = (g["dt"] - g["dt"].iloc[0]).dt.days.to_numpy(float)
        v = g["cover"].to_numpy(float)
        s = np.zeros(len(g)); j = 0
        for i in range(len(g)):
            while days[i] - days[j] > 60 and j < i:
                j += 1
            s[i] = (v[i] - v[j]) / max(days[i] - days[j], 1.0) * 30.0
        g["slope_cover"] = s
        g["cover_prev_max"] = g["cover"].rolling(6, min_periods=1).max()
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def classify_phase(df: pd.DataFrame) -> np.ndarray:
    L, s = df["cover"], df["slope_cover"]
    state = np.full(len(df), "peak", dtype=object)
    state[(L < 0.30) & (s.abs() <= 0.06)] = "rest"
    state[(s > 0.07) & (L < 0.80)] = "rising"
    state[(L >= 0.62) & (s >= -0.06)] = "peak"
    state[(s < -0.07) & (df["cover_prev_max"] > 0.55)] = "decline"
    state[(L < 0.22) & (s <= 0.02)] = "rest"
    ndvi_s = df["ndvi_s"].to_numpy()
    state[ndvi_s < 0.25] = "rest"
    state[(ndvi_s < 0.45) & (state == "peak")] = "rising"
    state[(L < 0.35) & (df["lst_anom"] > 2.0) & (s > -0.12)] = "rest"
    state[(s < -0.05) & (L > 0.35) & (df["cover_prev_max"] > 0.65)] = "decline"
    return state


def phase_index(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Continuous 0..1 index and momentum tanh(slope/0.10)."""
    m = np.tanh(df["slope_cover"] / 0.10)
    return np.clip(df["cover"] + 0.15 * m, 0, 1).to_numpy(), m.to_numpy()


def compute_phase(df: pd.DataFrame) -> pd.DataFrame:
    out = add_phase_features(df)
    out["phase_state"] = classify_phase(out)
    out["gpi"], out["momentum"] = phase_index(out)
    return out
