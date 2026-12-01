#!/usr/bin/env python
"""Render 36 stratified QC panels for visual inspection of cycle extraction.

Part of the ``lightweight-growth-ad`` scratch workflow. This script writes
ONLY inside /home/mahdi/RS/Thesis/.scratch/lightweight-growth-ad/ — nothing
outside that directory is touched.

What each panel shows
---------------------
Full-archive series of the target field (all 538 acquisitions on real dates,
so the irregular revisit spacing is preserved visually):
  top    NDVI  = (nir - red) / (nir + red + 1e-8), clip [-1, 1]  (median stat)
  bottom LST_C = lst_median - 273.15                             (median stat)
with the target cycle window shaded (hatched when censored) and the harvest
boundaries of ALL cycles of the same field drawn as dashed vertical lines,
so the boundaries between cycles stay visible.

Data sources (official artifacts, no re-derivation)
---------------------------------------------------
- stats.zarr opened through the official loader
  (thesis_implementation/src/ssl_anomaly/io/stats_zarr.py):
  BASE_DATE=2013-03-30 (:22), dates = BASE_DATE + time days (:69-71),
  schema guard 490/538/7 + 2013-03-30..2026-09-10 (:49-62),
  band order blue..lst (:21, coord ``band`` re-checked at open time),
  NDVI formula eps=1e-8 + clip (:106-121),
  valid_frac>=0.5 NaN masking (:123-132; FusionParams.vf_min cycles.py:364).
- cycles: thesis_implementation/data/processed/cycles_490_v2.parquet
  (fused detector; its provenance sidecar ``supersedes`` the frozen v1,
  cycles_490_v2.provenance.json:24). ``cycle_id`` is the per-field 0-based
  ordinal in t_start order (verified over all 490 fields), ``t_start``/``t_end``
  are day offsets from BASE_DATE, and ``end_harvest == t_end`` for clean cycles.

Validity rules applied (NaN never filled; no silent fallbacks)
--------------------------------------------------------------
1. valid_frac >= 0.5 for the whole (field, time) cell -> all 7 bands NaN
   (loader ``get_filtered_stat`` convention, stats_zarr.py:123-132).
2. n_pixels >= 1 — stats.zarr fill_value is 0, so an unmasked 0 would be
   fabricated data, not an observation.
3. LST outside [250, 360] K -> NaN (documented physical range,
   .scratch/stress-feature-screen/config.yaml:53).
4. Date 2016-10-01 excluded globally — owner decision "near-empty scene"
   (.scratch/stress-feature-screen/config.yaml:73-74). Its day-offset from
   BASE_DATE is 1281; the array POSITION is resolved by membership in the
   time array (verified: position 112) and never assumed. 2022-08-07 does
   not exist in stats.zarr (it belongs to the old 32-field
   stats_current.zarr); date->offset mapping here uses ONLY the time array
   of stats.zarr, never an enumeration of the METRIC product folders.

Sampling (stratified; seed via --seed, default 42, recorded in the manifest)
-----------------------------------------------------------------
Strata = (kind, censored, year_third) where year_third bins the cycle start
date into early/mid/late thirds of the archive span. Base quota 3 per
populated stratum; remaining slots distributed deterministically (largest
pool first) -> with the 9 populated strata of cycles_490_v2 this yields 4
each = 36. Within a stratum, candidates are drawn round-robin over
ratoon_no buckets (ratoon_no variety) with distinct-field preference, and a
global distinct-field preference across strata. A candidate is renderable
only if its window [t_start, t_end) contains >= 3 valid NDVI and >= 3 valid
LST scenes (the same >=3-observation rule as the cycle exporter,
segment_and_export_cycles_490.py:244). Unrenderable candidates are replaced
from the same stratum and every drop is recorded in the manifest.

Full-field panels (cycleId=-1)
------------------------------
With ``--full-fields 60,257,177,32,399`` the script additionally renders one
panel per listed field covering the WHOLE archive: every cycle window of the
field shaded (clean = plain, censored = hatched) and every harvest boundary
drawn. In the manifest these rows carry cycleId=-1, kind="full_field" and
censored=null — the panel is not a single cycle, so the per-cycle kind /
censored do not apply.

Usage
-----
  # formal v2 render (36 panels, seed 42, outputs/panels + manifest.json) —
  # unchanged default behavior:
  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 render_panels.py
  # formal v3 render (5 full-field panels + 30 sampled, seed 43):
  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 render_panels.py \
      --seed 43 --n-panels 30 \
      --out-dir /home/mahdi/RS/Thesis/.scratch/lightweight-growth-ad/outputs/panels_v3 \
      --full-fields 60,257,177,32,399 --manifest-name manifest_v3.json
  # debug: ONE panel into outputs/panels_debug/, no manifest (first
  # full-field panel when --full-fields is given, else first sampled panel):
  /home/mahdi/micromamba/envs/geo/bin/python -X utf8 render_panels.py --debug
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

THESIS_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_HOME = Path(__file__).resolve().parent
DEFAULT_ZARR = THESIS_ROOT / "Data" / "Processed" / "satellite" / "stats.zarr"
DEFAULT_CYCLES = (
    THESIS_ROOT / "thesis_implementation" / "data" / "processed" / "cycles_490_v2.parquet"
)
DEFAULT_OUT_DIR = WORKFLOW_HOME / "outputs" / "panels"
DEBUG_OUT_DIR = WORKFLOW_HOME / "outputs" / "panels_debug"

# Loader import — identical date mapping / schema guard / formula as production.
sys.path.insert(0, str(THESIS_ROOT / "thesis_implementation" / "src"))
from ssl_anomaly.io.stats_zarr import BASE_DATE as LOADER_BASE_DATE  # noqa: E402
from ssl_anomaly.io.stats_zarr import EXPECTED_BANDS, load_stats_zarr  # noqa: E402

SEED = 42
N_PANELS = 36
VF_MIN = 0.5  # stats_zarr.py:126 default; FusionParams.vf_min cycles.py:364
EPS = 1e-8  # stats_zarr.py:111
LST_K_RANGE = (250.0, 360.0)  # .scratch/stress-feature-screen/config.yaml:53
MIN_IN_WINDOW_VALID = 3  # segment_and_export_cycles_490.py:244
YEAR_THIRDS = ("early", "mid", "late")
BASE_DATE = LOADER_BASE_DATE  # pd.Timestamp("2013-03-30"), stats_zarr.py:22

# Date-level exclusion (owner decision, config.yaml:73-74): offset from
# BASE_DATE is fixed here, the array position is resolved against the time
# array at runtime (must exist exactly once — verified position 112).
EXCLUDED_DATE_OFFSETS = {
    1281: "2016-10-01 near-empty scene (finite share < 0.1% of extent)",
}

COLOR_NDVI = "#1b7837"
COLOR_LST = "#b2182b"
SHADE_CLEAN = "#fdae61"
SHADE_CENSORED = "#fb9a99"
COLOR_HARVEST = "0.40"
COLOR_TARGET_HARVEST = "#d95f02"


@dataclass
class Ctx:
    """Everything loaded from the two canonical artifacts."""

    zarr_path: Path
    cycles_path: Path
    dates: pd.DatetimeIndex
    time_days: np.ndarray  # int64 (538,) — day offsets since BASE_DATE
    fields: np.ndarray  # int64 (490,)
    ndvi: np.ndarray  # float32 (490, 538), NaN-masked
    lst_c: np.ndarray  # float32 (490, 538), NaN-masked
    cycles: pd.DataFrame
    fidx: dict[int, int] = dc_field(default_factory=dict)

    def day_to_ts(self, day: int) -> pd.Timestamp:
        return BASE_DATE + pd.Timedelta(days=int(day))


def load_context(zarr_path: Path, cycles_path: Path) -> Ctx:
    """Open stats.zarr via the official loader and read the cycles table."""
    reader = load_stats_zarr(zarr_path)  # runs the 490/538/7 + date-range guard
    bands = tuple(reader.bands)
    if bands != EXPECTED_BANDS:
        raise ValueError(f"band coord order mismatch: {bands} != {EXPECTED_BANDS}")

    time_days = np.asarray((reader.dates - BASE_DATE).days, dtype=np.int64)
    fields = np.asarray(reader.fields, dtype=np.int64)

    # Excluded dates: offset -> array position, resolved against the time array.
    excluded_pos: list[int] = []
    for off, reason in sorted(EXCLUDED_DATE_OFFSETS.items()):
        pos = np.flatnonzero(time_days == np.int64(off))
        if len(pos) != 1:
            raise ValueError(
                f"excluded offset {off} ({reason}) maps to {len(pos)} time-array "
                f"positions {pos.tolist()}; expected exactly 1 — refusing to guess"
            )
        excluded_pos.append(int(pos[0]))
        print(f"[ctx] excluded date offset {off} -> zarr position {pos[0]} ({reason})")

    # valid_frac >= VF_MIN masks all 7 bands (loader convention, :123-132).
    cube = reader.get_filtered_stat("median", min_valid_frac=VF_MIN)
    if cube.shape != (490, 538, 7):
        raise ValueError(f"filtered median shape {cube.shape} != (490, 538, 7)")

    bi = reader.band_index
    red = cube[:, :, bi["red"]]
    nir = cube[:, :, bi["nir"]]
    lst_k = cube[:, :, bi["lst"]]

    # Exact loader formulas (stats_zarr.py:106-121) applied to the FILTERED cube.
    ndvi = np.clip((nir - red) / (nir + red + EPS), -1.0, 1.0)
    lst_c = lst_k - 273.15

    npx = np.asarray(reader._group["n_pixels"][:])  # (490, 538) int64, fill 0
    ok = (npx >= 1) & (lst_k >= LST_K_RANGE[0]) & (lst_k <= LST_K_RANGE[1])
    for pos in excluded_pos:
        ok[:, pos] = False
    ndvi = np.where(ok, ndvi, np.nan).astype(np.float32)
    lst_c = np.where(ok, lst_c, np.nan).astype(np.float32)

    cycles = pd.read_parquet(cycles_path)
    need = {"field", "cycle_id", "t_start", "t_end", "start_harvest", "end_harvest",
            "censored", "kind", "ratoon_no"}
    missing = need - set(cycles.columns)
    if missing:
        raise ValueError(f"cycles table missing columns: {sorted(missing)}")
    cycles["censored"] = cycles["censored"].astype(bool)
    if cycles.duplicated(["field", "cycle_id"]).any():
        raise ValueError("cycles table has duplicate (field, cycle_id) pairs")

    fidx = {int(f): i for i, f in enumerate(fields)}
    return Ctx(zarr_path=zarr_path, cycles_path=cycles_path, dates=reader.dates,
               time_days=time_days, fields=fields, ndvi=ndvi, lst_c=lst_c,
               cycles=cycles, fidx=fidx)


def year_third_of(ctx: Ctx, t_start_day: int) -> str:
    """early/mid/late thirds of the archive span by cycle start date."""
    start = ctx.dates[0]
    end = ctx.dates[-1]
    span = (end - start).days
    ts = ctx.day_to_ts(t_start_day)
    b1 = start + pd.Timedelta(days=span // 3)
    b2 = start + pd.Timedelta(days=(2 * span) // 3)
    if ts <= b1:
        return "early"
    if ts <= b2:
        return "mid"
    return "late"


def window_counts(ctx: Ctx, cand: dict[str, Any]) -> dict[str, int]:
    """Observation counts inside [t_start, t_end) — exporter convention
    (times >= start & times < end, segment_and_export_cycles_490.py:243)."""
    fi = ctx.fidx[int(cand["field"])]
    win = (ctx.time_days >= int(cand["t_start"])) & (ctx.time_days < int(cand["t_end"]))
    return {
        "n_obs_in_window": int(win.sum()),
        "n_valid_ndvi_in_window": int((win & np.isfinite(ctx.ndvi[fi])).sum()),
        "n_valid_lst_in_window": int((win & np.isfinite(ctx.lst_c[fi])).sum()),
    }


def is_renderable(ctx: Ctx, cand: dict[str, Any]) -> bool:
    c = window_counts(ctx, cand)
    return (c["n_valid_ndvi_in_window"] >= MIN_IN_WINDOW_VALID
            and c["n_valid_lst_in_window"] >= MIN_IN_WINDOW_VALID)


def build_strata(ctx: Ctx) -> dict[tuple[str, bool, str], list[dict[str, Any]]]:
    """Populated (kind, censored, year_third) strata of renderable candidates."""
    strata: dict[tuple[str, bool, str], list[dict[str, Any]]] = {}
    for row in ctx.cycles.itertuples(index=False):
        cand = {
            "field": int(row.field),
            "cycleId": int(row.cycle_id),
            "t_start": int(row.t_start),
            "t_end": int(row.t_end),
            "start_harvest": int(row.start_harvest),
            "end_harvest": int(row.end_harvest),
            "censored": bool(row.censored),
            "kind": str(row.kind),
            "ratoon_no": int(row.ratoon_no),
        }
        third = year_third_of(ctx, cand["t_start"])
        if not is_renderable(ctx, cand):
            continue
        strata.setdefault((cand["kind"], cand["censored"], third), []).append(cand)
    return strata


def pick_from_stratum(
    cands: list[dict[str, Any]],
    k: int,
    rng: np.random.Generator,
    taken_keys: set[tuple[int, int]],
    taken_fields: set[int],
) -> list[dict[str, Any]]:
    """Pick k candidates: round-robin over ratoon_no buckets (variety),
    preferring fields not yet used anywhere and not already picked."""
    buckets: dict[int, list[dict[str, Any]]] = {}
    for c in cands:
        buckets.setdefault(c["ratoon_no"], []).append(c)
    for b in buckets.values():
        rng.shuffle(b)
    order: list[dict[str, Any]] = []
    i = 0
    while any(i < len(v) for v in buckets.values()):
        for rno in sorted(buckets):
            if i < len(buckets[rno]):
                order.append(buckets[rno][i])
        i += 1

    picked: list[dict[str, Any]] = []

    def try_add(c: dict[str, Any], fresh_field: bool) -> bool:
        key = (c["field"], c["cycleId"])
        if key in taken_keys or c["field"] in taken_fields:
            return False
        if fresh_field and c["field"] in {p["field"] for p in picked}:
            return False
        picked.append(c)
        taken_keys.add(key)
        taken_fields.add(c["field"])
        return True

    for c in order:
        if len(picked) >= k:
            break
        try_add(c, fresh_field=True)
    for c in order:  # allow cross-stratum field repeats only if needed
        if len(picked) >= k:
            break
        try_add(c, fresh_field=False)
    return picked


def stratified_sample(ctx: Ctx, n_target: int,
                      seed: int = SEED) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic stratified sample (seed recorded). Returns (sample, meta)."""
    rng = np.random.default_rng(seed)
    strata = build_strata(ctx)
    populated = sorted(strata)  # deterministic order

    quota = {s: min(3, len(strata[s])) for s in populated}
    left = n_target - sum(quota.values())
    order_by_pool = sorted(populated, key=lambda s: (-len(strata[s]), s))
    i = 0
    while left > 0:
        quota[order_by_pool[i % len(order_by_pool)]] += 1
        left -= 1
        i += 1

    taken_keys: set[tuple[int, int]] = set()
    taken_fields: set[int] = set()
    sample: list[dict[str, Any]] = []
    for s in populated:
        sample.extend(pick_from_stratum(strata[s], quota[s], rng, taken_keys, taken_fields))

    # Redistribute any shortfall to strata that still have unused candidates.
    while len(sample) < n_target:
        remaining = {
            s: [c for c in strata[s] if (c["field"], c["cycleId"]) not in
                {(p["field"], p["cycleId"]) for p in sample}]
            for s in populated
        }
        cand_strata = sorted((s for s in populated if remaining[s]),
                             key=lambda s: (-len(remaining[s]), s))
        if not cand_strata:
            break
        progressed = False
        for s in cand_strata:
            if len(sample) >= n_target:
                break
            got = pick_from_stratum(strata[s], quota[s] + 1, rng, taken_keys, taken_fields)
            have = {(p["field"], p["cycleId"]) for p in sample}
            extra = [c for c in got if (c["field"], c["cycleId"]) not in have]
            if extra:
                sample.append(extra[-1])
                quota[s] += 1
                progressed = True
        if not progressed:
            break

    sample.sort(key=lambda c: (c["field"], c["cycleId"]))
    meta = {
        "seed": int(seed),
        "target": n_target,
        "renderable_pool_total": int(sum(len(v) for v in strata.values())),
        "strata": {
            f"kind={s[0]}|censored={s[1]}|third={s[2]}": {
                "pool": len(strata[s]),
                "quota": quota[s],
                "picked": sum(1 for p in sample
                              if (p["kind"], p["censored"],
                                  year_third_of(ctx, p["t_start"])) == s),
            }
            for s in populated
        },
        # Pools kept for same-stratum replacement when a panel fails at render.
        "strata_pools": {
            f"kind={s[0]}|censored={s[1]}|third={s[2]}": strata[s]
            for s in populated
        },
        "replacements": [],
        "empty_strata_note": (
            "(ratoon, censored) only exists in the late third and (plant, censored, mid) "
            "is empty in the loaded cycles table: leading censored windows start at the "
            "archive beginning and trailing censored windows end at the archive end."
        ),
    }
    return sample, meta


def full_field_candidates(ctx: Ctx, field_ids: list[int]) -> list[dict[str, Any]]:
    """One whole-archive panel per listed field (cycleId=-1, kind='full_field')."""
    cands: list[dict[str, Any]] = []
    for fid in field_ids:
        if fid not in ctx.fidx:
            raise ValueError(f"full-field panel: field {fid} not in stats.zarr field coord")
        sub = ctx.cycles[ctx.cycles["field"] == fid]
        if len(sub) == 0:
            raise ValueError(f"full-field panel: field {fid} has no cycles in the cycles table")
        cands.append({
            "field": int(fid),
            "cycleId": -1,
            "t_start": 0,
            "t_end": int(ctx.time_days.max()) + 1,
            "start_harvest": -1,
            "end_harvest": -1,
            "censored": None,  # not a single cycle — manifest carries null
            "kind": "full_field",
            "ratoon_no": None,
            "n_cycles_field": int(len(sub)),
        })
    return cands


def harvest_days_of_field(ctx: Ctx, field_id: int) -> list[int]:
    """All harvest boundary days of a field (union of start_harvest >= 0 and
    end_harvest within the scene range). end_harvest == t_end for clean cycles."""
    sub = ctx.cycles[ctx.cycles["field"] == field_id]
    days: set[int] = set()
    for row in sub.itertuples(index=False):
        if int(row.start_harvest) >= 0:
            days.add(int(row.start_harvest))
        if 0 <= int(row.end_harvest) <= int(ctx.time_days.max()):
            days.add(int(row.end_harvest))
    return sorted(days)


def render_panel(ctx: Ctx, cand: dict[str, Any], out_path: Path,
                 seed: int | None = None) -> dict[str, Any]:
    """Render one panel (full-archive NDVI + LST, shaded cycle(s), harvest lines)."""
    fid = cand["field"]
    fi = ctx.fidx[fid]
    is_full = int(cand["cycleId"]) == -1
    counts = window_counts(ctx, cand)
    sub = ctx.cycles[ctx.cycles["field"] == fid]
    n_cycles_field = int(len(sub))

    t0, t1 = ctx.day_to_ts(cand["t_start"]), ctx.day_to_ts(cand["t_end"])

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 8), sharex=True, constrained_layout=True)

    # --- cycle window shading (both axes) ----------------------------------
    for ax in (ax1, ax2):
        if is_full:
            # whole-archive panel: shade EVERY cycle window of this field
            for row in sub.itertuples(index=False):
                cens = bool(row.censored)
                ax.axvspan(ctx.day_to_ts(int(row.t_start)),
                           ctx.day_to_ts(int(row.t_end)),
                           color=SHADE_CENSORED if cens else SHADE_CLEAN,
                           alpha=0.30, hatch="//" if cens else None, lw=0)
        else:
            shade_color = SHADE_CENSORED if cand["censored"] else SHADE_CLEAN
            hatch = "//" if cand["censored"] else None
            ax.axvspan(t0, t1, color=shade_color, alpha=0.30, hatch=hatch, lw=0)
        ax.grid(alpha=0.3)

    # --- harvest boundaries of ALL cycles of this field -------------------
    target_bounds = (set() if is_full
                     else {d for d in (cand["start_harvest"], cand["end_harvest"])
                           if d >= 0})
    for day in harvest_days_of_field(ctx, fid):
        ts = ctx.day_to_ts(day)
        color = COLOR_TARGET_HARVEST if day in target_bounds else COLOR_HARVEST
        style = "-" if day in target_bounds else (0, (4, 2))
        lw = 1.6 if day in target_bounds else 1.0
        for ax in (ax1, ax2):
            ax.axvline(ts, color=color, ls=style, lw=lw, alpha=0.9)

    # --- series ------------------------------------------------------------
    ndvi_f = ctx.ndvi[fi]
    lst_f = ctx.lst_c[fi]
    ax1.plot(ctx.dates.to_numpy(), ndvi_f, color=COLOR_NDVI, lw=1.2,
             marker=".", ms=3.5)
    ax2.plot(ctx.dates.to_numpy(), lst_f, color=COLOR_LST, lw=1.2,
             marker=".", ms=3.5)

    finite_ndvi = ndvi_f[np.isfinite(ndvi_f)]
    finite_lst = lst_f[np.isfinite(lst_f)]
    ax1.set_ylim(min(-0.1, float(finite_ndvi.min()) - 0.05),
                 max(0.90, float(finite_ndvi.max()) + 0.05))
    ax2.set_ylim(float(finite_lst.min()) - 3.0, float(finite_lst.max()) + 3.0)

    ax1.set_ylabel("NDVI")
    ax2.set_ylabel("LST (°C)")
    ax2.set_xlabel("date")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for ax in (ax1, ax2):
        ax.set_xlim(ctx.dates[0] - pd.Timedelta(days=20),
                    ctx.dates[-1] + pd.Timedelta(days=20))

    if is_full:
        fig.suptitle(
            f"Field {fid} — full archive — {n_cycles_field} cycles — "
            f"length {cand['t_end'] - cand['t_start']} d",
            fontsize=13, fontweight="bold")
        ax1.set_title(
            f"whole archive {ctx.dates[0].strftime('%Y-%m-%d')} → "
            f"{ctx.dates[-1].strftime('%Y-%m-%d')}   |   valid obs — NDVI "
            f"{counts['n_valid_ndvi_in_window']}/{counts['n_obs_in_window']}, "
            f"LST {counts['n_valid_lst_in_window']}/{counts['n_obs_in_window']}",
            fontsize=9.5)
    else:
        fig.suptitle(
            f"Field {fid} — cycle {cand['cycleId']} — {cand['kind']} "
            f"(ratoon_no {cand['ratoon_no']}) — censored={cand['censored']} — "
            f"length {cand['t_end'] - cand['t_start']} d",
            fontsize=13, fontweight="bold")
        ax1.set_title(
            f"window {t0.strftime('%Y-%m-%d')} → {t1.strftime('%Y-%m-%d')}   |   "
            f"valid obs in window — NDVI {counts['n_valid_ndvi_in_window']}"
            f"/{counts['n_obs_in_window']}, LST {counts['n_valid_lst_in_window']}"
            f"/{counts['n_obs_in_window']}   |   {n_cycles_field} cycles for this field",
            fontsize=9.5)

    if is_full:
        handles = [
            Patch(facecolor=SHADE_CLEAN, alpha=0.30, label="cycle windows (clean)"),
            Patch(facecolor=SHADE_CENSORED, alpha=0.30, hatch="//",
                  label="cycle windows (censored)"),
            Line2D([], [], color=COLOR_HARVEST, ls=(0, (4, 2)), lw=1.0,
                   label="harvest boundaries (all cycles of field)"),
        ]
    else:
        handles = [
            Patch(facecolor=SHADE_CLEAN, alpha=0.30, label="target cycle window (clean)"),
            Patch(facecolor=SHADE_CENSORED, alpha=0.30, hatch="//",
                  label="target cycle window (censored)"),
            Line2D([], [], color=COLOR_HARVEST, ls=(0, (4, 2)), lw=1.0,
                   label="harvest boundaries (all cycles of field)"),
            Line2D([], [], color=COLOR_TARGET_HARVEST, ls="-", lw=1.6,
                   label="target cycle harvest bounds"),
        ]
    fig.legend(handles=handles, loc="outside upper right", fontsize=8,
               framealpha=0.95)

    fig.text(0.005, 0.002,
             "source: stats.zarr median (loader conventions: NDVI=(nir-red)/(nir+red+1e-8) "
             "clip[-1,1]; LST_C=lst-273.15) | mask: valid_frac≥0.5 & n_pixels≥1 & "
             "LST∈[250,360]K | 2016-10-01 excluded (owner decision) | "
             f"cycles: {ctx.cycles_path.name}"
             + (f" | seed {seed}" if seed is not None else ""),
             fontsize=7, color="0.35")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    row = dict(cand)
    row.update(counts)
    row.update({
        "year_third": None if is_full else year_third_of(ctx, cand["t_start"]),
        "len_days": int(cand["t_end"]) - int(cand["t_start"]),
        "start": t0.strftime("%Y-%m-%d"),
        "end": t1.strftime("%Y-%m-%d"),
        "harvest_days": harvest_days_of_field(ctx, fid),
        "n_cycles_field": n_cycles_field,
    })
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zarr", type=Path, default=DEFAULT_ZARR)
    ap.add_argument("--cycles", type=Path, default=DEFAULT_CYCLES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--n-panels", type=int, default=N_PANELS)
    ap.add_argument("--seed", type=int, default=SEED,
                    help="sampling seed (default 42 = original v2 behavior)")
    ap.add_argument("--full-fields", type=str, default="",
                    help="comma-separated field ids for whole-archive panels "
                         "(cycleId=-1), e.g. 60,257,177,32,399")
    ap.add_argument("--manifest-name", type=str, default="manifest.json",
                    help="manifest file name inside --out-dir")
    ap.add_argument("--debug", action="store_true",
                    help="render ONE panel into outputs/panels_debug/, no manifest "
                         "(first full-field panel when --full-fields is given, "
                         "else first sampled panel)")
    args = ap.parse_args()
    # provenance sidecar of the ACTUAL cycles table used (not the default's)
    cycles_prov = args.cycles.with_name(args.cycles.stem + ".provenance.json")

    t_wall0 = time.time()
    print(f"[run] seed={args.seed} zarr={args.zarr} cycles={args.cycles}")
    ctx = load_context(args.zarr, args.cycles)
    print(f"[run] loaded {len(ctx.cycles)} cycles, "
          f"{ctx.dates[0].date()}..{ctx.dates[-1].date()} ({len(ctx.dates)} dates)")

    full_ids = [int(x) for x in args.full_fields.split(",") if x.strip()]
    full_cands = full_field_candidates(ctx, full_ids)
    if full_cands:
        print(f"[run] full-field panels: "
              f"{[(c['field'], c['n_cycles_field']) for c in full_cands]}")

    sample, sample_meta = stratified_sample(ctx, args.n_panels, seed=args.seed)
    print(f"[sample] renderable pool {sample_meta['renderable_pool_total']}, "
          f"picked {len(sample)} of target {args.n_panels}")
    for key, s in sample_meta["strata"].items():
        print(f"[sample]   {key}: pool={s['pool']} quota={s['quota']} picked={s['picked']}")

    dropped: list[dict[str, Any]] = []
    rendered: list[dict[str, Any]] = []

    if args.debug:
        out_dir = DEBUG_OUT_DIR
        cand = full_cands[0] if full_cands else (sample[0] if sample else None)
        if cand is None:
            print("[debug] no renderable candidate — nothing to debug", file=sys.stderr)
            return 1
        fname = (f"panel_field{cand['field']}_cycle-1.png" if cand["cycleId"] == -1
                 else f"panel_field{cand['field']}_cycle{cand['cycleId']}.png")
        out_path = out_dir / fname
        row = render_panel(ctx, cand, out_path, seed=args.seed)
        rendered.append(row)
        print(f"[debug] rendered 1 panel -> {out_path}")
    else:
        out_dir = args.out_dir
        for cand in full_cands:
            out_path = out_dir / f"panel_field{cand['field']}_cycle-1.png"
            try:
                rendered.append(render_panel(ctx, cand, out_path, seed=args.seed))
            except Exception as exc:
                dropped.append({**cand, "reason": f"render failed: {exc!r}"})
                print(f"[warn] dropped full-field panel field={cand['field']}: "
                      f"{exc!r}", file=sys.stderr)
        queue = list(sample)
        while queue and len(rendered) < len(full_cands) + args.n_panels:
            cand = queue.pop(0)
            out_path = (out_dir /
                        f"panel_field{cand['field']}_cycle{cand['cycleId']}.png")
            try:
                row = render_panel(ctx, cand, out_path, seed=args.seed)
                rendered.append(row)
            except Exception as exc:  # record, replace from same stratum, keep going
                dropped.append({**cand, "reason": f"render failed: {exc!r}"})
                print(f"[warn] dropped field={cand['field']} cycle={cand['cycleId']}: "
                      f"{exc!r}", file=sys.stderr)
                if len(rendered) + len(queue) < len(full_cands) + args.n_panels:
                    pool_key = (f"kind={cand['kind']}|censored={cand['censored']}|"
                                f"third={year_third_of(ctx, cand['t_start'])}")
                    pool = sample_meta["strata_pools"].get(pool_key, [])
                    taken = ({(p["field"], p["cycleId"]) for p in rendered}
                             | {(d["field"], d["cycleId"]) for d in dropped}
                             | {(q["field"], q["cycleId"]) for q in queue})
                    repl = next((c for c in pool
                                 if (c["field"], c["cycleId"]) not in taken), None)
                    if repl is not None:
                        queue.append(repl)
                        sample_meta["replacements"].append({
                            "for_stratum": pool_key,
                            "replaced": {"field": cand["field"],
                                         "cycleId": cand["cycleId"]},
                            "replacement": {"field": repl["field"],
                                            "cycleId": repl["cycleId"]},
                        })
                        print(f"[info] replacement drawn from {pool_key}: "
                              f"field={repl['field']} cycle={repl['cycleId']}")

    if not args.debug:
        manifest = {
            "script": str(Path(__file__).resolve()),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_seconds": round(time.time() - t_wall0, 1),
            "seed": args.seed,
            "n_target": len(full_cands) + args.n_panels,
            "n_target_sampled": args.n_panels,
            "n_full_field": len(full_cands),
            "full_fields": full_ids,
            "n_rendered": len(rendered),
            "stats_zarr": str(args.zarr),
            "cycles": str(args.cycles),
            "cycles_provenance": (str(cycles_prov) if cycles_prov.exists() else None),
            "mask_rules": [
                f"valid_frac >= {VF_MIN} (whole (field,time) cell, stats_zarr.py:123-132)",
                "n_pixels >= 1 (stats.zarr fill_value=0 means no pixels)",
                f"LST within {list(LST_K_RANGE)} K (stress-feature-screen config.yaml:53)",
                "date 2016-10-01 excluded globally (owner decision, config.yaml:73-74)",
            ],
            "sampling": {k: v for k, v in sample_meta.items() if k != "strata_pools"},
            "dropped": dropped,
            "panels": [
                {
                    "file": str((out_dir / (
                        f"panel_field{r['field']}_cycle-1.png"
                        if r["cycleId"] == -1 else
                        f"panel_field{r['field']}_cycle{r['cycleId']}.png")).resolve()),
                    "field": r["field"],
                    "cycleId": r["cycleId"],
                    "kind": r["kind"],
                    "censored": None if r["cycleId"] == -1 else r["censored"],
                    "ratoon_no": r["ratoon_no"],
                    "t_start": r["t_start"],
                    "t_end": r["t_end"],
                    "len_days": r["len_days"],
                    "start": r["start"],
                    "end": r["end"],
                    "year_third": r["year_third"],
                    "harvest_days": r["harvest_days"],
                    "n_cycles_field": r["n_cycles_field"],
                    "n_obs_in_window": r["n_obs_in_window"],
                    "n_valid_ndvi_in_window": r["n_valid_ndvi_in_window"],
                    "n_valid_lst_in_window": r["n_valid_lst_in_window"],
                }
                for r in rendered
            ],
        }
        manifest_path = out_dir / args.manifest_name
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[done] {len(rendered)} panels + manifest -> {manifest_path} "
              f"({manifest['wall_seconds']} s)")
    else:
        print(json.dumps({"debug": True, "n_rendered": len(rendered),
                          "full_fields": full_ids,
                          "sample_meta": {k: v for k, v in sample_meta.items()
                                          if k != "strata_pools"}},
                         indent=2, default=str))

    n_target_total = len(full_cands) + args.n_panels
    if len(rendered) < n_target_total and not args.debug:
        print(f"[warn] rendered {len(rendered)} < target {n_target_total} — "
              f"see manifest 'dropped'/'sampling' for reasons", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
