"""Configuration sweep for cycle extraction v3 (labeled-fields evaluation).

Two detector families, evaluated on all 490 fields:

Family A — fused multi-index candidates on the RAW observation series.
  Generalization of the shipped detector
  (`thesis_implementation/src/ssl_anomaly/phenology/cycles.py:403-498`):
  a candidate is an observation whose vegetation level drops by >= veg_drop
  versus the median of the preceding ctx_days window (min_gap=5 before t),
  optionally corroborated by an LST rise and/or SWIR1 rise. Axes added here:
    * veg_set: which index series contribute the drop (ndvi / +savi / +ndmi)
    * corroboration: 'lst_swir' (shipped rule) | 'swir' | 'none' — 'none' is
      required because the diagnosis (outputs/audit/diagnose_labels.json) shows
      LST RISES ARE NEGATIVE at true winter harvest dips
    * span_rule: 'lost' (shipped: lead / gap>max / trail) | 'long' (additionally
      treat between-base windows > w_long as candidate spans)
    * window_max: cycle-building cap (shipped 540; some merged seasons need 730)
  The wrapper is PARITY-CHECKED against the shipped function for the shipped
  parameterization (config A01) on all 490 fields — accepted candidate day
  lists must be identical.

Family B — peak/gap detection on the Whittaker-smoothed daily grid (the v1
  detector, `cycles.py:60-103`), with tuned relative-drop (min_prominence),
  plateau/rise gates, min season length (min_cycle_days, which also sets the
  find_peaks distance = min_cycle_days//2) and max window.

Validity inputs (build_inputs.py): valid_frac >= 0.5 else cell NaN; date
2016-10-01 (time value 1281) excluded; n_pixels >= 1 checked; NaNs never filled.

Human labels (this session's ask) are scored per config; global drift vs v2
(cycles_490_v2.parquet, 4458 cycles) is computed for the no-explosion /
no-collapse criterion.

Run:  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 sweep.py
Outputs (inside .scratch/lightweight-growth-ad only):
  working/prep_cache.pkl         per-field v1 preprocessing cache
  working/rolling_cache.npz      rolling-context medians
  working/sweep_rows.json        per-config metrics (also printed)
  outputs/audit/sweep_results.json  full ranking (final artifact)
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path("/home/mahdi/RS/Thesis/thesis_implementation")
sys.path.insert(0, str(REPO / "src"))

from ssl_anomaly.phenology.cycles import (  # noqa: E402
    FusionParams, _prepare_and_detect, _detect_replant, detect_harvests,
    detect_harvest_candidates, lost_spans_from_harvests,
    _build_cycles_from_boundaries,
)

WORK = Path(__file__).resolve().parent / "working"
AUDIT = Path(__file__).resolve().parent / "outputs" / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)
V2_PARQUET = "/home/mahdi/RS/Thesis/Data/Processed/cycles_490_v2.parquet"

MIN_CYCLE_DAYS = 180
SPAN_MAX = 540          # lost-span detection cap (shipped default)
SERIES = ("ndvi", "savi", "ndmi", "lst_c", "swir1", "sm_reg")


def load_arrays(d) -> dict[str, np.ndarray]:
    """Materialize every series ONCE (NpzFile re-decompresses on each [] access)."""
    keys = ("t_days", "quality", "fields", "time_values") + SERIES
    return {k: d[k] for k in keys}
CTX_VALUES = (90, 120, 150)
MIN_GAP = 5             # shipped FusionParams.min_gap

# --- human labels (verbatim from the ask; day ranges from v2 day epoch 2013-03-30)
HUMAN_TARGET = {   # fid -> (region_lo, region_hi, min_cycles); counted by OVERLAP
    60: (4179, 4913, 3),     # merged c8+c9 region must yield >=3 cycles
    257: (2497, 4913, 3),    # 2020..2025 merged region must yield >=3 cycles
    32: (4279, 4913, 2),     # censored c8 must yield >=2 cycles
    399: (3888, 4913, 2),    # censored c7 must yield >=2 cycles
}
KEEP_FIELD = 177          # must NOT be over-split
KEEP_V2_BOUNDARIES = [304, 708, 1041, 1377, 1765, 2145, 2897, 3193, 3625, 3899, 4360]
# measured: the 2020 weed peak sits at day 2705 (2020-08-25), NDVI 0.741,
# half-height support 2648..2760. No boundary may fall between the 2019 season
# end and just past the peak support -> the peak can never be isolated.
WEED_ZONE = (2145 + 45, 2760 + 30)   # (2190, 2790)
KEEP_TOL_STRICT = 45      # naive re-timing tolerance
KEEP_TOL = 90             # grounded: corroboration-off re-times the same dip
                          # cluster by up to 80d (2897->2817, 3625->3545 measured)
F60_PRESERVE = [1808, 2199, 2520, 2856]  # v2 boundaries of the 2018-2020 region
F60_PRESERVE_RANGE = (1718, 2946)        # 1808-90 .. 2856+90 (round-2: the
                                         # human prohibition covers 2018-2020 only;
                                         # round-1's 3257/3302 extension was my own
                                         # over-extension and is tightened here)
F60_FALLOW = (987, 1808)

# --- round-2 visual defects (from outputs/panels_v3 verdicts, this ask) ------
DEFECT_CHECKS = {
    "D2_f203_second_season": (203, 1672, 1762),   # boundary near 2017-12-11 trough
    "D4_f257_gap_2020":     (257, 2500, 3160),    # boundary inside the 2020-02..2021-11 gap
    "D5_f334_2025_floor":   (334, 4427, 4517),    # boundary near 2025-06-27 bare floor
    "D6_f412_floor_start":  (412, 4651, 4741),    # boundary near 2026-02-06 floor
}
DEFECT_D3 = (255, 4833, 0.15)                     # window covering 2026-06-01 must not
                                                  # be a flat bare-soil cycle (amp<0.15)


# ---------------------------------------------------------------------------
# per-field prep cache (shared by both families; lam tuning is config-independent)
# ---------------------------------------------------------------------------

def build_prep_cache(arr) -> dict:
    pkl = WORK / "prep_cache.pkl"
    if pkl.exists():
        return pickle.loads(pkl.read_bytes())
    fields = arr["fields"]
    cache = {}
    t0 = time.time()
    for i, fid in enumerate(fields):
        fid = int(fid)
        grid, ys, hidx = _prepare_and_detect(
            fid, arr["t_days"][i], arr["ndvi"][i], arr["quality"][i],
            lam=None, hampel_window=5, hampel_sigma=3.0,
            min_prominence=0.15, min_cycle_days=MIN_CYCLE_DAYS,
            plateau_frac=0.7, rise_frac=0.15)
        if grid is None:
            cache[fid] = None
            continue
        replant_idx = _detect_replant(grid, ys, hidx, gap_days=120, low_ndvi=0.3)
        cache[fid] = {
            "grid": grid, "ys": ys,
            "base_days": [int(grid[k]) for k in hidx],
            "replant_days": {int(grid[hidx[k]]) for k in replant_idx},
        }
        if (i + 1) % 100 == 0:
            print(f"  prep {i+1}/490 ({time.time()-t0:.0f}s)", flush=True)
    pkl.write_bytes(pickle.dumps(cache))
    print(f"prep cache built in {time.time()-t0:.0f}s")
    return cache


def build_savi_cache(arr) -> dict:
    """Smoothed SAVI daily grids via the SAME repo pipeline (_prepare_and_detect
    called with the SAVI series — same Hampel/Whittaker-CV machinery)."""
    pkl = WORK / "savi_cache.pkl"
    if pkl.exists():
        return pickle.loads(pkl.read_bytes())
    fields = arr["fields"]
    cache = {}
    t0 = time.time()
    for i, fid in enumerate(fields):
        fid = int(fid)
        grid, ys, _hidx = _prepare_and_detect(
            fid, arr["t_days"][i], arr["savi"][i], arr["quality"][i],
            lam=None, hampel_window=5, hampel_sigma=3.0,
            min_prominence=0.15, min_cycle_days=MIN_CYCLE_DAYS,
            plateau_frac=0.7, rise_frac=0.15)
        cache[fid] = None if grid is None else {"grid": grid, "ys": ys}
        if (i + 1) % 100 == 0:
            print(f"  savi {i+1}/490 ({time.time()-t0:.0f}s)", flush=True)
    pkl.write_bytes(pickle.dumps(cache))
    print(f"savi cache built in {time.time()-t0:.0f}s")
    return cache


def build_trough_cache(arr, prep, savi, roll) -> dict:
    """All smoothed local minima per field per trough series, with the gate
    features measured once: level, prominence, post-240d rise, and the raw
    vegetation drop (max ctx120-median minus NDVI within +/-15d of the trough)."""
    from scipy.signal import find_peaks
    pkl = WORK / "trough_cache.pkl"
    if pkl.exists():
        return pickle.loads(pkl.read_bytes())
    fields = arr["fields"]
    cache = {}
    t0 = time.time()
    for i, fid in enumerate(fields):
        fid = int(fid)
        entry = prep.get(fid)
        if entry is None:
            cache[fid] = None
            continue
        grid = entry["grid"]
        series = {"ndvi": entry["ys"]}
        if savi.get(fid):
            sg, sy = savi[fid]["grid"], savi[fid]["ys"]
            # grids differ (Hampel drops different outliers per series) — map the
            # smoothed SAVI onto the NDVI daily grid for the composite series
            sy_on_g = np.interp(grid.astype(np.float64), sg.astype(np.float64), sy)
            series["savi"] = sy_on_g
            series["mean"] = 0.5 * (entry["ys"] + sy_on_g)
        t = arr["t_days"][i].astype(np.int64)
        nd = arr["ndvi"][i]
        medn = roll[f"ndvi_ctx120__{fid}"]
        fcache = {}
        for name, ys in series.items():
            pk, props = find_peaks(-ys, prominence=0.03)
            days, lvls, proms, rises, rds = [], [], [], [], []
            for k, p in zip(pk, props["prominences"]):
                day = int(grid[k])
                lvl = float(ys[k])
                post = ys[k: k + 241]
                post240 = float(np.nanmax(post)) if post.size else lvl
                m = (t >= day - 15) & (t <= day + 15) & np.isfinite(nd) & np.isfinite(medn)
                rd = float(np.max(medn[m] - nd[m])) if m.any() else 0.0
                days.append(day); lvls.append(lvl); proms.append(float(p))
                rises.append(post240 - lvl); rds.append(rd)
            fcache[name] = {
                "days": np.array(days, dtype=np.int64),
                "lvl": np.array(lvls), "prom": np.array(proms),
                "rise": np.array(rises), "rd": np.array(rds),
                "ymax": float(np.nanmax(ys)),
            }
        cache[fid] = fcache
        if (i + 1) % 100 == 0:
            print(f"  troughs {i+1}/490 ({time.time()-t0:.0f}s)", flush=True)
    pkl.write_bytes(pickle.dumps(cache))
    print(f"trough cache built in {time.time()-t0:.0f}s")
    return cache


# ---------------------------------------------------------------------------
# rolling context medians (vectorized searchsorted + tight loop)
# ---------------------------------------------------------------------------

def build_rolling_cache(arr) -> dict[str, np.ndarray]:
    """med[(series, ctx)] aligned to the per-field observation axis, NaN when
    the context holds < 2 finite values (repo rule cycles.py:466)."""
    npz = WORK / "rolling_cache.npz"
    if npz.exists():
        z = np.load(npz)
        return {k: z[k] for k in z.files}
    fields = arr["fields"]
    out = {}
    t0 = time.time()
    for i, fid in enumerate(fields):
        t = arr["t_days"][i].astype(np.int64)
        for ctx in CTX_VALUES:
            lo = np.searchsorted(t, t - ctx, side="left")
            hi = np.searchsorted(t, t - MIN_GAP, side="left")
            for s in SERIES:
                row = arr[s][i]
                med = np.full(t.size, np.nan)
                for k in range(t.size):
                    seg = row[lo[k]:hi[k]]
                    seg = seg[np.isfinite(seg)]
                    if seg.size >= 2:
                        med[k] = np.median(seg)
                out[f"{s}_ctx{ctx}__{fid}"] = med  # per-field key (ragged n_obs)
        if (i + 1) % 100 == 0:
            print(f"  rolling {i+1}/490 ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(npz, **out)
    print(f"rolling cache built in {time.time()-t0:.0f}s")
    return out


# ---------------------------------------------------------------------------
# family A evaluation (generalized fused candidates)
# ---------------------------------------------------------------------------

def eval_family_a(fid, arr, i, prep, roll, cfg, return_accepted=False):
    """Returns cycle dicts (same schema as repo Cycle.to_dict()); with
    return_accepted=True returns (cycles, accepted_candidate_days, boundaries)."""
    entry = prep.get(fid)
    if entry is None:
        return ([], [], []) if return_accepted else []
    grid, ys = entry["grid"], entry["ys"]
    base_days = entry["base_days"]
    t = arr["t_days"][i].astype(np.int64)
    vf = arr["quality"][i]
    row = {s: arr[s][i] for s in SERIES}

    ctx = cfg["ctx_days"]
    med = {s: roll[f"{s}_ctx{ctx}__{fid}"] for s in SERIES}

    # fire rows (mirrors cycles.py:448-488, generalized to veg_set/corroboration)
    t0, t1 = int(grid[0]), int(grid[-1])
    use_lst = cfg["corrob"] in ("lst_swir", "lst")
    use_swir = cfg["corrob"] in ("lst_swir", "swir")
    use_sm = bool(cfg.get("corrob_sm_or"))
    fire_days = []
    for k in range(t.size):
        if not np.isfinite(row["ndvi"][k]) or vf[k] < cfg["vf_min"] or t[k] < ctx:
            continue
        if cfg["corrob"] == "lst_swir":
            # shipped rule requires >=2 finite NDVI AND >=2 finite LST context values
            if not (np.isfinite(med["ndvi"][k]) and np.isfinite(med["lst_c"][k])):
                continue
        else:
            if not np.isfinite(med["ndvi"][k]):
                continue
        veg = -9.0
        for s in cfg["veg_set"]:
            drop = med[s][k] - row[s][k]
            if np.isfinite(drop):
                veg = max(veg, float(drop))
        lst_r = (row["lst_c"][k] - med["lst_c"][k]
                 if np.isfinite(med["lst_c"][k]) and np.isfinite(row["lst_c"][k]) else np.nan)
        swir_r = (row["swir1"][k] - med["swir1"][k]
                  if np.isfinite(med["swir1"][k]) and np.isfinite(row["swir1"][k]) else np.nan)
        sm_r = (med["sm_reg"][k] - row["sm_reg"][k]   # moisture DROP: median - value
                if np.isfinite(med["sm_reg"][k]) and np.isfinite(row["sm_reg"][k]) else np.nan)
        corrob_parts = []
        if use_lst:
            corrob_parts.append(lst_r >= cfg["lst_rise"])
        if use_swir:
            corrob_parts.append(swir_r >= cfg["swir_rise"])
        if use_sm:
            corrob_parts.append(sm_r >= cfg["corrob_sm_drop"])
        ok = (veg >= cfg["veg_drop"]) and (any(corrob_parts) if corrob_parts else True)
        if ok:
            fire_days.append(int(t[k]))
    fires = sorted((day, 0.0) for day in fire_days)

    # spans
    if not base_days:
        # repo fallback (cycles.py:441-446): no v1 harvests -> the whole series
        # is one open span, so fields v1 returned empty for can gain cycles
        spans = [{"kind": "lead", "t0": t0, "t1": t1}]
    elif cfg["span_rule"] == "long":
        spans = lost_spans_from_harvests(sorted(base_days), t0, t1,
                                         min_cycle_days=MIN_CYCLE_DAYS, max_cycle_days=SPAN_MAX)
        hb = sorted(base_days)
        for b0, b1 in zip(hb[:-1], hb[1:]):
            if SPAN_MAX >= b1 - b0 > cfg["w_long"]:
                spans.append({"kind": "long_window", "t0": int(b0), "t1": int(b1)})
        spans.sort(key=lambda s: s["t0"])
    else:
        spans = lost_spans_from_harvests(sorted(base_days), t0, t1,
                                         min_cycle_days=MIN_CYCLE_DAYS, max_cycle_days=SPAN_MAX)

    # greedy per-span acceptance (mirrors cycles.py:489-497)
    accepted: list[int] = []
    for sp in spans:
        for day, _v in fires:
            if day <= sp["t0"] + cfg["edge_guard"] or day >= sp["t1"] - cfg["edge_guard"]:
                continue
            if any(abs(day - a) < cfg["dedup_days"] for a in accepted):
                continue
            if any(abs(day - h) < cfg["dedup_days"] for h in base_days):
                continue
            accepted.append(day)
    boundaries = sorted(set(base_days) | set(accepted))
    if not boundaries:
        return ([], [], []) if return_accepted else []
    cycles = _build_cycles_from_boundaries(
        fid, boundaries, entry["replant_days"], grid, ys,
        min_cycle_days=MIN_CYCLE_DAYS, max_cycle_days=cfg["window_max"])
    cyc_dicts = [c.to_dict() for c in cycles]
    if return_accepted:
        return cyc_dicts, accepted, boundaries
    return cyc_dicts


# ---------------------------------------------------------------------------
# family B evaluation (peak/gap on smoothed grid, repo v1 semantics)
# ---------------------------------------------------------------------------

def eval_family_b(fid, prep, cfg, return_boundaries=False):
    entry = prep.get(fid)
    if entry is None:
        return ([], []) if return_boundaries else []
    grid, ys = entry["grid"], entry["ys"]
    hidx = detect_harvests(grid, ys,
                           min_prominence=cfg["min_prominence"],
                           min_cycle_days=cfg["min_cycle_days"],
                           plateau_frac=cfg["plateau_frac"],
                           rise_frac=cfg["rise_frac"])
    if hidx.size == 0:
        return ([], []) if return_boundaries else []
    replant = _detect_replant(grid, ys, hidx, gap_days=120, low_ndvi=0.3)
    replant_days = {int(grid[hidx[k]]) for k in replant}
    boundary_days = [int(grid[k]) for k in hidx]
    cycles = _build_cycles_from_boundaries(
        fid, boundary_days, replant_days, grid, ys,
        min_cycle_days=cfg["min_cycle_days"], max_cycle_days=cfg["window_max"])
    cyc_dicts = [c.to_dict() for c in cycles]
    return (cyc_dicts, sorted(boundary_days)) if return_boundaries else cyc_dicts


# ---------------------------------------------------------------------------
# family C evaluation (trough-based on the smoothed daily grid — round 2)
# ---------------------------------------------------------------------------

def eval_family_c(fid, prep, troughs, cfg, return_boundaries=False):
    """Trough-based segmentation on the Whittaker-smoothed daily grid.

    A trough is accepted iff
        (prom >= prom_min AND rise240 >= rise_min)          # prominent + regrows
     OR (lvl  <= lvl_deep  AND rd    >= rd_min)             # deep bare-soil trough
                                                            # with a raw vegetation drop
    then greedy min-separation filtering, cycle building with the repo builder,
    and an optional flat-window (amplitude) gate that drops cycles without a
    growth season inside (round-2 defect D3). Boundaries sit AT the smoothed
    minimum, which is what the round-2 panels demanded (D1/D6)."""
    entry = prep.get(fid)
    tc = troughs.get(fid)
    if entry is None or tc is None:
        return ([], []) if return_boundaries else []
    grid, ys = entry["grid"], entry["ys"]
    f = tc[cfg["trough_series"]]
    b1 = (f["prom"] >= cfg["prom_min"]) & (f["rise"] >= cfg["rise_min"])
    b2 = (f["lvl"] <= cfg["lvl_deep"]) & (f["rd"] >= cfg["rd_min"])
    sel = np.where(b1 | b2)[0]
    if cfg["end_guard"] > 0:
        # a boundary within end_guard of the archive edge can only create a
        # trailing stub shorter than a season (round-2 defect D3)
        sel = sel[(int(grid[-1]) - f["days"][sel]) >= cfg["end_guard"]]
    days = sorted(int(f["days"][k]) for k in sel)
    kept: list[int] = []
    for d in days:
        if kept and d - kept[-1] < cfg["min_sep"]:
            continue
        kept.append(d)
    if not kept:
        return ([], []) if return_boundaries else []
    idx = np.searchsorted(grid, kept)
    replant = _detect_replant(grid, ys, idx, gap_days=120, low_ndvi=0.3)
    replant_days = {int(grid[idx[k]]) for k in replant}
    cycles = _build_cycles_from_boundaries(
        fid, kept, replant_days, grid, ys,
        min_cycle_days=MIN_CYCLE_DAYS, max_cycle_days=cfg["window_max"])
    if cfg["amp_min"] > 0:
        import dataclasses
        kept_cycles = []
        for c in cycles:
            a, b = np.searchsorted(grid, c.t_start), np.searchsorted(grid, c.t_end, "right")
            seg = ys[a:b]
            amp = (float(np.nanmax(seg)) - float(np.nanmin(seg))) if seg.size else 0.0
            if amp >= cfg["amp_min"]:
                kept_cycles.append(c)
        cycles = [dataclasses.replace(c, cycle_id=j) for j, c in enumerate(kept_cycles)]
    out = [c.to_dict() for c in cycles]
    return (out, kept) if return_boundaries else out


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def cycles_in_region(cyc, lo, hi):
    """Windows overlapping [lo, hi) by at least 90 days: tolerates re-timed
    boundaries across the region edge (field 399: 3864 vs v2's 3888) while not
    crediting windows that merely poke into the region."""
    out = []
    for c in cyc:
        ov = min(c["t_end"], hi) - max(c["t_start"], lo)
        if ov >= 90:
            out.append(c)
    return out


def boundary_days_of(cyc):
    return sorted({int(c["end_harvest"]) for c in cyc if int(c["end_harvest"]) >= 0}
                  | {int(c["start_harvest"]) for c in cyc if int(c["start_harvest"]) >= 0})


def match_sets(a, b, tol):
    """one-to-one greedy match of sorted boundary lists within tol; returns
    (matched_pairs, extras_a, misses_b)."""
    a, b = sorted(a), sorted(b)
    pairs, used = [], set()
    for x in a:
        cand = [y for y in b if y not in used and abs(x - y) <= tol]
        if cand:
            y = min(cand, key=lambda y: abs(x - y))
            used.add(y)
            pairs.append((x, y))
    extras = [x for x in a if all(abs(x - y) > tol for y in b)]
    misses = [y for y in b if y not in used]
    return pairs, extras, misses


def score_config(cycles_by_field, bounds_by_field, prep, v2_stats):
    cases = {}
    for fid, (lo, hi, need) in HUMAN_TARGET.items():
        cyc = cycles_by_field.get(fid, [])
        reg = cycles_in_region(cyc, lo, hi)
        cases[fid] = {"extractedCycles": len(reg), "minCycles": need,
                      "resolved": len(reg) >= need}
    # field 60 preservation constraints (2018-2020 rest region + fallow;
    # round-2: prohibition range tightened to the human's own wording)
    b60 = bounds_by_field.get(60, boundary_days_of(cycles_by_field.get(60, [])))
    lo_r, hi_r = F60_PRESERVE_RANGE
    _, extras, misses = match_sets([x for x in b60 if lo_r <= x <= hi_r], F60_PRESERVE, KEEP_TOL)
    fallow_hits = [x for x in b60 if F60_FALLOW[0] + KEEP_TOL < x < F60_FALLOW[1] - KEEP_TOL]
    cases[60]["preserved_ok"] = not extras and not misses and not fallow_hits
    cases[60]["note"] = {"extras": extras, "misses": misses, "fallow_hits": fallow_hits}
    cases[60]["resolved"] = cases[60]["resolved"] and cases[60]["preserved_ok"]

    # field 177 keep-correct. Hard: 2013-2025 structure intact (all 11 v2
    # boundaries matched within KEEP_TOL=90d — grounded: corroboration-off
    # re-times the same dip cluster by up to 80d, measured 2897->2817 and
    # 3625->3545; the strict 45d verdict is stored alongside), no boundary in
    # the measured weed-peak zone (2190, 2790) — the peak (day 2705, support
    # 2648-2760) must never be isolated. The trailing window [4360, archive
    # end] is the one the human asked to REVIEW (censored flag): at most ONE
    # extra boundary is allowed there and it is reported as the review
    # outcome, not silently counted as over-splitting.
    cyc177 = cycles_by_field.get(177, [])
    b177 = bounds_by_field.get(177, boundary_days_of(cyc177))
    struct_b = [x for x in b177 if x <= KEEP_V2_BOUNDARIES[-1] + KEEP_TOL]
    pairs177, extras177, misses177 = match_sets(struct_b, KEEP_V2_BOUNDARIES, KEEP_TOL)
    matched177 = {p[0] for p in pairs177}
    _, extras_strict, misses_strict = match_sets(struct_b, KEEP_V2_BOUNDARIES, KEEP_TOL_STRICT)
    # the weed zone forbids NEW (unmatched) boundaries near the measured peak;
    # boundaries that match a v2 boundary within +/-90d are the re-timed real ones
    weed_hits = [x for x in b177
                 if WEED_ZONE[0] < x < WEED_ZONE[1] and x not in matched177]
    trail_extra = [x for x in b177 if x > KEEP_V2_BOUNDARIES[-1] + KEEP_TOL]
    # no built window may fully isolate the weed peak (both ends inside the zone)
    isolating = [c for c in cyc177
                 if c["t_start"] >= WEED_ZONE[0] and c["t_end"] <= WEED_ZONE[1]]
    last = max(cyc177, key=lambda c: c["t_end"]) if cyc177 else None
    cases[177] = {
        "extractedCycles": len(cyc177),
        "minCycles": 11,
        "resolved": (not extras177 and not misses177 and not weed_hits
                     and not isolating and len(trail_extra) <= 1),
        "resolved_strict_tol45": (len(cyc177) in (11, 12) and not extras_strict
                                  and not misses_strict and not weed_hits
                                  and len(trail_extra) <= 1),
        "note": {"extras": extras177, "misses": misses177, "weed_zone_hits": weed_hits,
                 "isolating_windows": [c["t_start"] for c in isolating],
                 "extras_strict_tol45": extras_strict, "misses_strict_tol45": misses_strict,
                 "trail_extra_boundaries": trail_extra,
                 "long_windows_over_540": [c["length_days"] for c in cyc177
                                           if c["length_days"] > 540 and not c["censored"]],
                 "last_cycle": {"t_start": last["t_start"], "t_end": last["t_end"],
                                "length_days": last["length_days"],
                                "censored": last["censored"]} if last else None},
    }
    n_resolved = sum(1 for c in cases.values() if c["resolved"])

    # ---- round-2 visual defect checks (outputs/panels_v3 verdicts) ----------
    defects = {}
    for name, (fid, lo_d, hi_d) in DEFECT_CHECKS.items():
        b = bounds_by_field.get(fid, boundary_days_of(cycles_by_field.get(fid, [])))
        defects[name] = any(lo_d <= x <= hi_d for x in b)
    fid_d3, day_d3, amp_d3 = DEFECT_D3
    cyc_d3 = cycles_by_field.get(fid_d3, [])
    covering = [c for c in cyc_d3 if c["t_start"] <= day_d3 < c["t_end"]]
    if not covering:
        defects["D3_f255_no_bare_stub"] = True
    else:
        entry = prep.get(fid_d3)
        ok = True
        if entry is not None:
            grid, ys = entry["grid"], entry["ys"]
            for c in covering:
                a, b = np.searchsorted(grid, c["t_start"]), np.searchsorted(grid, c["t_end"], "right")
                seg = ys[a:b]
                amp = (float(np.nanmax(seg)) - float(np.nanmin(seg))) if seg.size else 0.0
                if amp < amp_d3:
                    ok = False
        defects["D3_f255_no_bare_stub"] = ok
    # D1: boundary-to-NDVI-trough alignment share (all fields)
    n_ok = n_tot = 0
    for fid, bs in bounds_by_field.items():
        entry = prep.get(fid)
        if entry is None or not bs:
            continue
        grid, ys = entry["grid"], entry["ys"]
        for bnd in bs:
            a, b2 = np.searchsorted(grid, bnd - 90), np.searchsorted(grid, bnd + 90, "right")
            seg = ys[a:b2]
            if seg.size == 0:
                continue
            n_tot += 1
            trough_day = int(grid[a + int(np.argmin(seg))])
            if abs(bnd - trough_day) <= 30:
                n_ok += 1
    defects["D1_alignment_share"] = round(n_ok / n_tot, 4) if n_tot else None
    n_defects_fixed = sum(1 for k, v in defects.items() if k.startswith("D") and v is True
                          and isinstance(v, bool))

    lengths = np.array([c["length_days"] for cs in cycles_by_field.values() for c in cs], dtype=int)
    clean_len = np.array([c["length_days"] for cs in cycles_by_field.values()
                          for c in cs if not c["censored"]], dtype=int)
    g = {
        "n_total": int(lengths.size),
        "n_clean": int(clean_len.size),
        "n_censored": int(lengths.size - clean_len.size),
        "n_fields_with_cycles": sum(1 for cs in cycles_by_field.values() if cs),
        "len_clean_median": float(np.median(clean_len)) if clean_len.size else None,
        "len_clean_p90": float(np.percentile(clean_len, 90)) if clean_len.size else None,
        "ratio_total": float(lengths.size / v2_stats["n_total"]),
        "ratio_clean_median": (float(np.median(clean_len) / v2_stats["len_clean_median"])
                               if clean_len.size and v2_stats["len_clean_median"] else None),
    }
    g["drift_penalty"] = abs(np.log(g["ratio_total"])) + \
        0.5 * abs(np.log(g["ratio_clean_median"])) if g["ratio_clean_median"] else 9.9
    g["disqualified"] = g["ratio_total"] > 2.0 or g["ratio_total"] < 0.7
    g["flag"] = ("explosion" if g["ratio_total"] > 2.0 else
                 "collapse" if g["ratio_total"] < 0.7 else "ok")
    return {"cases": cases, "global": g, "n_resolved": n_resolved,
            "defects": defects, "n_defects_fixed": n_defects_fixed}


# ---------------------------------------------------------------------------
# configs
# ---------------------------------------------------------------------------

def A(name, **kw):
    cfg = {"family": "A", "veg_set": ["ndvi", "savi"], "corrob": "lst_swir",
           "veg_drop": 0.20, "lst_rise": 3.0, "swir_rise": 0.05, "ctx_days": 120,
           "min_gap": MIN_GAP, "vf_min": 0.5, "dedup_days": 180, "edge_guard": 30,
           "span_rule": "lost", "w_long": 450, "window_max": 540}
    cfg.update(kw)
    cfg["name"] = name
    return cfg


def B(name, **kw):
    cfg = {"family": "B", "min_prominence": 0.15, "min_cycle_days": 180,
           "max_cycle_days": 540, "plateau_frac": 0.7, "rise_frac": 0.15,
           "window_max": 540}
    cfg.update(kw)
    cfg["name"] = name
    return cfg


def C(name, **kw):
    """Family C defaults: data-grounded dual-branch trough acceptance.
    lvl_deep=0.20 ~ v2 harvest-trough p75; rd_min aligned with the family-A
    veg_drop semantics; rise/prom from the measured accept/reject table."""
    cfg = {"family": "C", "trough_series": "ndvi", "prom_min": 0.15,
           "rise_min": 0.30, "lvl_deep": 0.20, "rd_min": 0.15,
           "min_sep": 150, "window_max": 540, "amp_min": 0.0, "end_guard": 0}
    cfg.update(kw)
    cfg["name"] = name
    return cfg


CONFIGS = [
    # --- round-2 references: the round-1 winner and its minimal-deviation twin,
    #     scored under the extended (labels + defects) metrics
    A("REF_A14_round1_winner", corrob="none", veg_set=["ndvi", "savi", "ndmi"], dedup_days=120),
    A("REF_A05_round1_runner", corrob="none", veg_set=["ndvi", "savi", "ndmi"]),
    # --- family C: trough-based on the smoothed grid (different model family)
    # dual-branch acceptance: (prom&rise) OR (deep level & raw drop)
    C("C01_defaults_rd15"),
    C("C02_rd10", rd_min=0.10),
    C("C03_rd10_wmax730", rd_min=0.10, window_max=730),
    C("C04_rd10_wmax730_sep210", rd_min=0.10, window_max=730, min_sep=210),
    C("C05_rd10_wmax730_amp15", rd_min=0.10, window_max=730, amp_min=0.15),
    C("C06_rd10_wmax730_prom25", rd_min=0.10, window_max=730, prom_min=0.25),
    C("C07_rd10_wmax730_rise25", rd_min=0.10, window_max=730, rise_min=0.25),
    C("C08_rd15_wmax730", window_max=730),
    C("C09_rd10_wmax730_rise25_sep210", rd_min=0.10, window_max=730, rise_min=0.25, min_sep=210),
    C("C10_rd10_wmax540", rd_min=0.10),
    C("C11_rd12_wmax730", rd_min=0.12, window_max=730),
    C("C12_rd10_wmax730_lvl22", rd_min=0.10, window_max=730, lvl_deep=0.22),
    C("C13_rd10_wmax730_lvl18", rd_min=0.10, window_max=730, lvl_deep=0.18),
    C("C14_rd10_wmax730_amp15_sep210", rd_min=0.10, window_max=730, amp_min=0.15, min_sep=210),
    C("C15_mean_wmax730", trough_series="mean", rd_min=0.10, window_max=730),
    C("C16_savi_wmax730", trough_series="savi", rd_min=0.10, window_max=730),
    C("C17_rd10_wmax730_prom25_sep210", rd_min=0.10, window_max=730, prom_min=0.25, min_sep=210),
    C("C18_rd08_wmax730", rd_min=0.08, window_max=730),
    C("C19_rd10_wmax730_rise25_amp15", rd_min=0.10, window_max=730, rise_min=0.25, amp_min=0.15),
    C("C20_rd10_wmax540_amp15", rd_min=0.10, amp_min=0.15),
    C("C21_rd10_wmax730_lvl22_rise25", rd_min=0.10, window_max=730, lvl_deep=0.22, rise_min=0.25),
    C("C22_rd10_wmax730_mean_sep210", trough_series="mean", rd_min=0.10, window_max=730, min_sep=210),
    # --- the joint-fix region found in the C13/C18 comparison: lvl_deep 0.18
    #     rejects the weed-gap dip (0.217) and the bare-stub troughs by level,
    #     rd_min 0.08 accepts the deep 2025 floor (0.083) and the real winter
    #     harvests while still rejecting the f60 fallow dip (0.062)
    C("C23_lvl18_rd08_wmax730", lvl_deep=0.18, rd_min=0.08, window_max=730),
    C("C24_lvl18_rd08_wmax730_sep210", lvl_deep=0.18, rd_min=0.08, window_max=730, min_sep=210),
    C("C25_lvl18_rd08_wmax730_prom25", lvl_deep=0.18, rd_min=0.08, window_max=730, prom_min=0.25),
    C("C26_lvl16_rd08_wmax730", lvl_deep=0.16, rd_min=0.08, window_max=730),
    C("C27_lvl18_rd07_wmax730", lvl_deep=0.18, rd_min=0.07, window_max=730),
    C("C28_lvl18_rd08_wmax540", lvl_deep=0.18, rd_min=0.08),
    # --- archive-edge guard: troughs <150d from the end only create bare stubs
    C("C29_lvl18_rd08_eg150", lvl_deep=0.18, rd_min=0.08, window_max=730, end_guard=150),
    C("C30_lvl18_rd08_eg150_sep210", lvl_deep=0.18, rd_min=0.08, window_max=730,
      end_guard=150, min_sep=210),
    C("C31_lvl16_rd08_eg150", lvl_deep=0.16, rd_min=0.08, window_max=730, end_guard=150),
    C("C32_lvl20_rd08_eg150", lvl_deep=0.20, rd_min=0.08, window_max=730, end_guard=150),
    C("C33_lvl18_rd08_eg150_amp15", lvl_deep=0.18, rd_min=0.08, window_max=730,
      end_guard=150, amp_min=0.15),
    C("C34_lvl18_rd10_eg150", lvl_deep=0.18, rd_min=0.10, window_max=730, end_guard=150),
]


def cfg_hash(cfg):
    payload = {k: v for k, v in cfg.items() if k != "name"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    d = np.load(WORK / "series_cache.npz")
    arr = load_arrays(d)
    fields = [int(f) for f in arr["fields"]]
    fi_of = {f: i for i, f in enumerate(fields)}

    print("building prep cache (lam tuning per field)...")
    prep = build_prep_cache(arr)
    print("building rolling context medians...")
    roll = build_rolling_cache(arr)
    print("building smoothed SAVI cache (family C index axis)...")
    savi = build_savi_cache(arr)
    print("building trough cache...")
    troughs = build_trough_cache(arr, prep, savi, roll)

    v2 = pd.read_parquet(V2_PARQUET)
    v2_clean = v2[~v2["censored"].astype(bool)]
    v2_stats = {
        "n_total": int(len(v2)), "n_clean": int(len(v2_clean)),
        "n_censored": int(v2["censored"].astype(bool).sum()),
        "len_clean_median": float((v2_clean["t_end"] - v2_clean["t_start"]).median()),
    }

    # ---- family-C construction sanity: every emitted boundary must be a cached
    #      trough day (the repo builder/detect_replant are reused unchanged;
    #      round-1's 490/490 parity vs the shipped fused function remains
    #      recorded in the round-1 artifacts)
    checked = bad = 0
    c_probe = next(c for c in CONFIGS if c["family"] == "C")
    for fid in fields:
        entry = prep.get(fid)
        tc = troughs.get(fid)
        if entry is None or tc is None:
            continue
        checked += 1
        _, bnds = eval_family_c(fid, prep, troughs, c_probe, return_boundaries=True)
        cache_days = set(tc[c_probe["trough_series"]]["days"].tolist())
        if not set(bnds).issubset(cache_days):
            bad += 1
    print(f"family-C construction check: {checked - bad}/{checked} fields emit only cached trough days")

    # ---- sweep
    rows = []
    per_cfg_boundaries = {}
    for cfg in CONFIGS:
        t0 = time.time()
        cycles_by_field = {}
        bounds_by_field = {}
        for fid in fields:
            i = fi_of[fid]
            if cfg["family"] == "A":
                cyc, _acc, bnds = eval_family_a(fid, arr, i, prep, roll, cfg,
                                                return_accepted=True)
                bounds_by_field[fid] = bnds
            elif cfg["family"] == "C":
                cyc, bnds = eval_family_c(fid, prep, troughs, cfg, return_boundaries=True)
                bounds_by_field[fid] = bnds
            else:
                cyc, bnds = eval_family_b(fid, prep, cfg, return_boundaries=True)
                bounds_by_field[fid] = bnds
            cycles_by_field[fid] = cyc
        sc = score_config(cycles_by_field, bounds_by_field, prep, v2_stats)
        sc["config"] = cfg
        sc["param_hash"] = cfg_hash(cfg)
        sc["wall_s"] = round(time.time() - t0, 1)
        rows.append(sc)
        per_cfg_boundaries[cfg["name"]] = {
            f: bounds_by_field[f] for f in (60, 257, 177, 32, 399, 203, 255, 334, 412)
        }
        cs = sc["cases"]
        d5 = sum(1 for k, v in sc["defects"].items() if isinstance(v, bool) and v)
        print(f"{cfg['name']:38s} resolved={sc['n_resolved']}/5 def={d5}/5 "
              f"align={sc['defects']['D1_alignment_share']} "
              f"f60={cs[60]['extractedCycles']}{'(P)' if cs[60]['preserved_ok'] else '(X)'} "
              f"f257={cs[257]['extractedCycles']} f177={cs[177]['extractedCycles']}"
              f"{'(OK)' if cs[177]['resolved'] else '(X)'} "
              f"f32={cs[32]['extractedCycles']} f399={cs[399]['extractedCycles']} "
              f"tot={sc['global']['n_total']} ratio={sc['global']['ratio_total']:.2f} "
              f"{sc['global']['flag']} [{sc['wall_s']}s]", flush=True)

    # ---- ranking: winner must keep field 177 correct, no global explosion/collapse;
    #      rank by label resolution, then visual-defect fixes, then drift
    eligible = [r for r in rows
                if r["cases"][177]["resolved"] and not r["global"]["disqualified"]]
    pool = eligible if eligible else [r for r in rows if r["cases"][177]["resolved"]]
    ranked = sorted(pool, key=lambda r: (-r["n_resolved"], -r["n_defects_fixed"],
                                         r["global"]["drift_penalty"]))
    full_rank = sorted(rows, key=lambda r: (-r["n_resolved"], -r["n_defects_fixed"],
                                            r["global"]["drift_penalty"]))

    result = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "human_labels": {
            "cycle_count_targets": {str(k): v[2] for k, v in HUMAN_TARGET.items()},
            "keep_field": KEEP_FIELD,
            "interpretation": ("minSeparations scored as minimum number of cycles overlapping "
                               "the labeled target region by >=90d; field 177 keep-correct is "
                               "boundary-set-based (round 2): all 11 v2 boundaries matched "
                               "within +/-90d and none extra, no UNMATCHED boundary in the "
                               "measured weed-peak zone (2190, 2790) — peak at day 2705, "
                               "support 2648-2760, matched re-timed boundaries (e.g. 2145->2198) "
                               "are exempt —, no built window fully inside the zone, at most one "
                               "trailing-review boundary; the round-1 count-proxy verdict "
                               "(11-12 windows) is recorded separately as "
                               "resolved_strict_tol45; field 60 additionally preserves the "
                               "2018-2020 structure (F60_PRESERVE over 1718..2946, none in the "
                               "fallow gap)"),
        },
        "parity_check": ("round-1 family-A: 490/490 identical to shipped detect_harvest_candidates "
                         "(recorded in round-1 artifacts); round-2 family-C: all emitted "
                         "boundaries are cached find_peaks trough days by construction"),
        "v2_reference": v2_stats,
        "ranking_rule": ("eligible = field177 resolved AND ratio_total in [0.7, 2.0]; "
                         "rank by resolved desc, then drift_penalty asc"),
        "rows": [{k: r[k] for k in ("config", "param_hash", "n_resolved",
                                    "n_defects_fixed", "defects", "cases", "global", "wall_s")}
                 for r in full_rank],
        "labeled_field_boundaries": per_cfg_boundaries,
        "round": 2,
        "round2_context": {
            "audit": "v3 round-1 audit: pass; panels 30 ok / 4 suspect / 2 bad",
            "visual_defects": [
                "field38_cycle4 suspect: boundary 1.5 months before the NDVI edge",
                "field203_cycle4 bad: two seasons merged in a 505d window (trough 0.16 unbounded)",
                "field255_cycle7 suspect: bare-soil stub cycle, left boundary cuts a weed flush",
                "field257_cycle4 suspect: 2020-02..2021-11 gap without boundary/cycle",
                "field334_cycle9 bad: 615d window merges the 2025 and 2026 seasons",
                "field412_cycle8 suspect: left boundary mid-decline instead of at the floor",
            ],
            "tradeoff": ("measured indistinguishable pairs: f60@1250 (human: reject, fallow) vs "
                         "f257@2646 (judge D4: accept) — lvl 0.111/0.117, prom 0.632/0.536, rise "
                         "0.256/0.261, raw-drop 0.062/0.033; and f60@1250 vs f399@3958 (lvl "
                         "0.111/0.119, prom 0.632/0.590). No local rule separates them; the "
                         "rise_min/rd_min axes map the trade-off and the winner's verdicts are "
                         "reported per case."),
        },
    }
    (AUDIT / "sweep_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (WORK / "sweep_rows.json").write_text(json.dumps(result["rows"], indent=2), encoding="utf-8")

    print("\n=== FULL RANKING ===")
    for r in full_rank:
        print(f"{r['config']['name']:38s} resolved={r['n_resolved']}/5 def={r['n_defects_fixed']}/5 "
              f"drift={r['global']['drift_penalty']:.3f} ratio={r['global']['ratio_total']:.2f} "
              f"{'ELIGIBLE' if r in pool else 'excluded'}")
    if ranked:
        print(f"\nWINNER: {ranked[0]['config']['name']} (resolved {ranked[0]['n_resolved']}/5, "
              f"defects {ranked[0]['n_defects_fixed']}/5)")
    else:
        print("\nNO CONFIG satisfies field-177 keep-correct — escalation needed")


if __name__ == "__main__":
    main()
