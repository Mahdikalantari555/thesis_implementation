#!/usr/bin/env python3
"""audit_cycles.py — numeric audit of cycles_490_v2/v3.parquet (lightweight-growth-ad).

Audits a cycle artifact against the 11-item checklist, implemented as real
checks over the full parquet, and writes a machine-readable JSON report.
Two provenance schemas are supported (auto-detected from the sidecar):
  * v2 schema (DEFAULT: Data/Processed/cycles_490_v2.parquet): exporter sidecar
    with a v1/v2 `comparison` block and `fusion_params_hash` — provenance
    checks run against v1 as predecessor (hard D1 subset rule), as before.
  * v3 schema (working/cycles_490_v3.parquet): winner sidecar with `config`,
    `param_hash_sha256_16`, `git_sha_*` and a `comparison_with_v2` block —
    provenance checks run against the artifact's OWN sidecar, the predecessor
    is resolved from `supersedes` (v2), the D1 subset rule becomes a
    quantified key-transition check (the v3 detector with corrob=none /
    dedup=120 legitimately re-segments v2 windows), and a v2<->v3
    distribution comparison is added (ask mandate).

Run (MANDATORY env, AGENTS.md §5):
    /home/mahdi/micromamba/envs/geo/bin/python -X utf8 audit_cycles.py
        [--cycles PATH] [--out PATH] [--ndvi-sample-fields 1,2,3]
    defaults: --cycles Data/Processed/cycles_490_v2.parquet (v2 behavior
    unchanged), --out outputs/audit/audit_numeric.json

Outputs:
    --out PATH   (default outputs/audit/audit_numeric.json; inside the scratch
    dir only; the workflow writes audit_numeric_v3.json for the v3 artifact)
Exit codes:
    0  all severity=="hard" checks passed
    1  at least one severity=="hard" check failed (or a fatal precondition)
Severity policy:
    hard  — data corruption / exporter regression / provenance numeric mismatch.
    warn  — the checklist threshold is violated, but the cited detector code
            shows the observed behavior is BY DESIGN; recorded, not gated.
            Documented cases (see notes on each):
              * check_02b tiling gaps: v1/fused semantics skip boundary windows
                outside [180,540] days (cycles.py:298-301); the exporter's own
                invariant is the clean-SUBSET property, not tiling
                (segment_and_export_cycles_490.py:134-146).
              * check_06b edge_guard on the first cycle: the leading censored
                window starts at the field's first surviving observation
                (cycles.py:285 grid[0]; smoothing.py:98-100), and edge_guard in
                code constrains fusion candidates inside lost spans
                (cycles.py:365, cycles.py:491), not the leading window start.
              * check_10b git_sha: provenance records creation-time HEAD
                (segment_and_export_cycles_490.py:190-193); repo HEAD advancing
                is expected drift, reported with both values.
    info  — reported for the record; never gates the exit code.
Epoch warning (ask, known-trap list):
    All t_* day numbers are days since 2013-03-30 (stats.zarr time units
    "days since 2013-03-30 00:00:00"; loader src/ssl_anomaly/io/stats_zarr.py:22
    and :69-71; exporter segment_and_export_cycles_490.py:70-73). The legacy
    audit_cycles.py:129 epoch (1970-01-01) is deliberately NOT copied here.

Data is read-only; the only file written is the JSON report (plus its parent
directories) inside /home/mahdi/RS/Thesis/.scratch/lightweight-growth-ad/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

# ---------------------------------------------------------------------------
# Paths (derived from this script's location; no data file is ever written)
# ---------------------------------------------------------------------------
SCRATCH_DIR = Path(__file__).resolve().parent          # .scratch/lightweight-growth-ad
THESIS_ROOT = SCRATCH_DIR.parent.parent                # /home/mahdi/RS/Thesis
IMPL_ROOT = THESIS_ROOT / "thesis_implementation"

CYCLES_V2_PATH = THESIS_ROOT / "Data/Processed/cycles_490_v2.parquet"
CYCLES_V1_PATH = IMPL_ROOT / "data/processed/cycles_490.parquet"
PROVENANCE_PATH = THESIS_ROOT / "Data/Processed/cycles_490_v2.provenance.json"
PROVENANCE_TWIN = IMPL_ROOT / "data/processed/cycles_490_v2.provenance.json"
STATS_ZARR_PATH = THESIS_ROOT / "Data/Processed/satellite/stats.zarr"
OUT_DEFAULT = SCRATCH_DIR / "outputs/audit/audit_numeric.json"

EXPECTED_COLUMNS = [
    "field", "cycle_id", "t_start", "t_end", "start_harvest", "end_harvest",
    "harvest_day", "length_days", "censored", "kind", "ratoon_no",
    "ndvi_at_harvest",
]

# ---------------------------------------------------------------------------
# Constants — every value cites its source
# ---------------------------------------------------------------------------
BASE_DATE = pd.Timestamp("2013-03-30")     # stats.zarr time units; stats_zarr.py:22
EXPECTED_LAST_DAY = 4912                   # 2026-09-10; stats_zarr.py:56-62
EXPECTED_N_FIELDS, EXPECTED_N_DATES, EXPECTED_N_BANDS = 490, 538, 7  # stats_zarr.py:49-54

EXCLUDED_DAY = 1281                        # 2016-10-01, near-empty scene; owner decision
# (excluded_dates_global, .scratch/stress-feature-screen/config.yaml:73-74,
#  README.md:53-55, cited in ask). Applied as a day VALUE in stats.zarr's own
# time array (never a positional guess) together with the valid_frac filter.

VF_MIN = 0.5                               # provenance fusion_params.vf_min; cycles.py:364
LEN_MIN_CYC, LEN_MAX_CYC = 180, 540        # segment_and_export_cycles_490.py:101-105 (v1) / :128-129 (fused)
LEN_SANITY_MIN, LEN_SANITY_MAX = 240, 480  # audit_cycles.py:66 (individual suspicion flags)
CLEAN_LEN_MEDIAN_EXPECTED = 366.0          # provenance comparison.v2_clean_len_median
DROP_MIN = 0.10                            # audit_cycles.py:67
N_OBS_MIN = 6                              # audit_cycles.py:68
PEAK_MIN = 0.40                            # audit_cycles.py:69
VEG_DROP = 0.2                             # provenance fusion_params.veg_drop; cycles.py:359
CTX_DAYS = 120                             # provenance fusion_params.ctx_days; cycles.py:362
MIN_GAP = 5                                # provenance fusion_params.min_gap; cycles.py:363
EDGE_GUARD = 30                            # provenance fusion_params.edge_guard; cycles.py:365
HARVESTSPAN_TOL_DAYS = 2                   # ask item 4 (inferred from docstring cycles.py:28-31)
NDVI_EPS = 1e-8                            # stats_zarr.py:111-112
DAY_MAX_STRICT = 4912                      # ask item 6 (last stats.zarr day index)
EVENT_TARGET_HALF_WINDOW = 10              # raw-obs search +-10 d around end_harvest
# (audit approximation: detector boundaries live on the smoothed daily grid,
#  the raw trough observation sits within a few days; documented, reported).

FUSION_DEFAULTS_FALLBACK = {               # verbatim cycles.py:359-366 (used only if live import fails)
    "veg_drop": 0.20, "lst_rise": 3.0, "swir_rise": 0.05, "ctx_days": 120,
    "min_gap": 5, "vf_min": 0.5, "edge_guard": 30, "dedup_days": 180,
}
FUSION_HASH_KEYS = ("veg_drop", "lst_rise", "swir_rise", "ctx_days",
                    "min_gap", "vf_min", "edge_guard", "dedup_days")  # cycles.py:373-375

CYCLES_EXPECTED = {"v2_total": 4458}       # ask item 5 headline numbers
CENSORED_EXPECTED = {"censored_true": 980, "censored_false": 3478}

MAX_EXAMPLES = 10


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def day_to_date(day: int) -> str:
    """date(i) = 2013-03-30 + i days, proleptic Gregorian, UTC (ask mapping note)."""
    return (BASE_DATE + pd.Timedelta(days=int(day))).date().isoformat()


def jnum(x):
    """JSON-safe number: NaN/inf -> None, numpy scalars -> python scalars."""
    if x is None:
        return None
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if (np.isnan(x) or np.isinf(x)) else x
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def deciles(vals: np.ndarray) -> dict:
    """k-quantiles (k=10) plus median/IQR/std(ddof=1) — extract_stats.py:135,140 convention."""
    vals = np.asarray(vals, dtype=np.float64)
    probs = [round(p / 10, 1) for p in range(11)]
    qs = np.quantile(vals, probs)
    out = {f"q{int(p*100)}": jnum(q) for p, q in zip(probs, qs)}
    out["median"] = jnum(float(np.median(vals)))
    out["std_ddof1"] = jnum(float(np.std(vals, ddof=1))) if vals.size > 1 else None
    out["iqr_p75_minus_p25"] = jnum(float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)))
    out["min"] = jnum(float(vals.min()))
    out["max"] = jnum(float(vals.max()))
    return out


def fuse_examples(*lists, limit: int = MAX_EXAMPLES):
    """Take up to `limit` examples across prioritized lists."""
    out = []
    for lst in lists:
        for ex in lst:
            if len(out) >= limit:
                return out
            out.append(ex)
    return out


# ---------------------------------------------------------------------------
# Check record factory
# ---------------------------------------------------------------------------
def record(name: str, ask_item: str, threshold: str, severity: str,
           n_evaluated: int, pass_count: int, fail_examples: list,
           pass_: bool | None = None, notes: list | None = None, **extra) -> dict:
    fail_count = int(n_evaluated - pass_count)
    if pass_ is None:
        pass_ = fail_count == 0
    return {
        "name": name,
        "ask_item": ask_item,
        "threshold": threshold,
        "severity": severity,
        "pass": bool(pass_),
        "n_evaluated": int(n_evaluated),
        "pass_count": int(pass_count),
        "fail_count": fail_count,
        "fail_examples": fail_examples[:MAX_EXAMPLES],
        "notes": notes or [],
        **{k: jnum(v) for k, v in extra.items()},
    }


# ---------------------------------------------------------------------------
# Fusion params hash (live import preferred; verbatim copy as documented fallback)
# ---------------------------------------------------------------------------
def get_fusion_tools():
    """Return (hash_fn, hashable_params_obj, defaults_dict, source).

    hash_fn is the live cycles.py:369-376 function when importable (it expects
    a FusionParams instance); otherwise a verbatim local copy that accepts a
    dict. The defaults_dict is for reporting/comparison either way.
    """
    try:
        sys.path.insert(0, str(IMPL_ROOT / "src"))
        from ssl_anomaly.phenology.cycles import FusionParams, fusion_params_hash  # noqa: E402
        obj = FusionParams()
        defaults = {k: getattr(obj, k) for k in FUSION_HASH_KEYS}
        return fusion_params_hash, obj, defaults, \
            "live import ssl_anomaly.phenology.cycles (cycles.py:350-376)"
    except Exception as exc:  # pragma: no cover — documented fallback
        def fusion_params_hash_local(params) -> str:
            # Verbatim cycles.py:369-376
            import hashlib as _hl
            import json as _jl
            payload = {k: getattr(params, k) if not isinstance(params, dict)
                       else params[k] for k in FUSION_HASH_KEYS}
            return _hl.sha256(_jl.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        return fusion_params_hash_local, dict(FUSION_DEFAULTS_FALLBACK), \
            dict(FUSION_DEFAULTS_FALLBACK), \
            f"verbatim copy of cycles.py:369-376 (live import failed: {type(exc).__name__}: {exc})"


# ---------------------------------------------------------------------------
# Check implementations
# ---------------------------------------------------------------------------
def check_01_field_coverage(df: pd.DataFrame, prov: dict, mode: str) -> dict:
    """490 unique fields, ids 1..490 without gaps, matches provenance."""
    fids = np.sort(df["field"].unique())
    expected = np.arange(1, EXPECTED_N_FIELDS + 1)
    missing = sorted(set(expected.tolist()) - set(fids.tolist()))
    extra = sorted(set(fids.tolist()) - set(expected.tolist()))
    n_unique = int(df["field"].nunique())
    n_missing = len(missing)
    n_extra = len(extra)
    if mode == "v2":
        prov_v2f = prov["comparison"]["v2_fields_with_cycles"]
        prov_key = "comparison.v2_fields_with_cycles"
        extra_key = "provenance_v2_fields_with_cycles"
    else:
        prov_v2f = prov["comparison_with_v2"]["v3_fields_with_cycles"]
        prov_key = "comparison_with_v2.v3_fields_with_cycles"
        extra_key = "provenance_v3_fields_with_cycles"
    prov_ok = (n_unique == prov_v2f == EXPECTED_N_FIELDS)
    examples = (
        [{"problem": "missing_field_id", "field_id": int(f)} for f in missing[:MAX_EXAMPLES]]
        + [{"problem": "unexpected_field_id", "field_id": int(f)} for f in extra[:MAX_EXAMPLES]]
    )
    return record(
        "check_01_field_coverage", "1",
        "unique fields == 490 exactly; field_id covers 1..490 with no gaps; "
        "== the artifact's provenance-declared fields_with_cycles (490)",
        "hard", n_evaluated=EXPECTED_N_FIELDS,
        pass_count=int(EXPECTED_N_FIELDS - n_missing - n_extra),
        fail_examples=examples, pass_=prov_ok and n_missing == 0 and n_extra == 0,
        notes=[f"provenance {prov_key} read from the artifact's sidecar"],
        n_unique_fields=n_unique, n_missing_ids=n_missing, n_unexpected_ids=n_extra,
        **{extra_key: prov_v2f},
    )


def check_02_tiling(df: pd.DataFrame, len_max: int) -> tuple[dict, dict]:
    """Continuity inside each farm: overlaps (hard) and gaps (warn, by-design skip)."""
    overlap_ex, gap_ex, unexplained_gap_ex = [], [], []
    n_overlap = n_gap_pairs = 0
    gap_sizes = []
    n_farms_with_overlap = n_farms_with_gap = 0
    for fid, g in df.groupby("field"):
        g = g.sort_values("t_start")
        ts = g["t_start"].to_numpy(dtype=np.int64)
        te = g["t_end"].to_numpy(dtype=np.int64)
        cids = g["cycle_id"].to_numpy(dtype=np.int64)
        d = ts[1:] - te[:-1]                     # next.t_start - prev.t_end
        farm_has_overlap = farm_has_gap = False
        for k in range(d.size):
            row = g.iloc[k]
            row_next = g.iloc[k + 1]
            if d[k] < 0:
                n_overlap += 1
                farm_has_overlap = True
                overlap_ex.append({
                    "field": int(fid), "cycle_id": int(row["cycle_id"]),
                    "t_start": int(row["t_start"]), "t_end": int(row["t_end"]),
                    "next_cycle_id": int(row_next["cycle_id"]),
                    "next_t_start": int(row_next["t_start"]),
                    "overlap_days": int(-d[k]),
                })
            elif d[k] > 0:
                n_gap_pairs += 1
                gap_sizes.append(int(d[k]))
                farm_has_gap = True
                ex = {
                    "field": int(fid), "prev_cycle_id": int(row["cycle_id"]),
                    "prev_t_end": int(row["t_end"]),
                    "next_cycle_id": int(row_next["cycle_id"]),
                    "next_t_start": int(row_next["t_start"]),
                    "gap_days": int(d[k]),
                    "classification": (
                        "skipped_short_window(length<180)"
                        if d[k] < LEN_MIN_CYC else
                        f"skipped_long_span(length>{len_max})"
                        if d[k] > len_max else
                        "ambiguous_in_180_540_needs_manual_review"),
                }
                if d[k] < LEN_MIN_CYC or d[k] > LEN_MAX_CYC:
                    gap_ex.append(ex)
                else:
                    unexplained_gap_ex.append(ex)
        n_farms_with_overlap += int(farm_has_overlap)
        n_farms_with_gap += int(farm_has_gap)
    gap_sizes_arr = np.array(gap_sizes, dtype=np.float64)

    n_pairs_total = int(sum(len(g) - 1 for _, g in df.groupby("field")))
    rec_overlap = record(
        "check_02a_tiling_overlap", "2",
        "next.t_start - prev.t_end == 0 exactly; overlap > 0 days is a "
        "segmentation regression (flag overlap_with_neighbour, audit_cycles.py:206-211)",
        "hard",
        n_evaluated=n_pairs_total,
        pass_count=n_pairs_total - n_overlap,
        fail_examples=overlap_ex,
        notes=["consecutive pairs sorted by t_start within each farm",
               "same logic as audit_cycles.py:206-211 overlap_with_neighbour"],
        n_farms_with_overlap=n_farms_with_overlap,
    )

    notes_gap = [
        "ask threshold is 0 gap days and calls any violation a segmentation "
        "regression; HOWEVER cycles.py:298-301 skips boundary windows with "
        f"length outside [180,{len_max}] (v1 semantics kept in the fused "
        "detector; v3 family-A rebuilds with the same skip semantics, "
        "sweep.py:260 min_cycle_days=180 / max_cycle_days=window_max), and "
        "the v2 exporter's enforced invariant is the clean-subset property "
        "(segment_and_export_cycles_490.py:134-146), so a visible gap means "
        "'lost span without an accepted fusion candidate' "
        "(cycles.py:379-400), not a tile regression",
        "classification per visible gap is approximate: a gap can be a chain "
        "of several skipped windows",
        "overlaps are checked separately in check_02a (hard)",
    ]
    rec_gap = record(
        "check_02b_tiling_gap", "2",
        "ask threshold: next.t_start == prev.t_end exactly (0 gap days)",
        "warn",
        n_evaluated=n_pairs_total,
        pass_count=n_pairs_total - n_gap_pairs,
        fail_examples=fuse_examples(unexplained_gap_ex, gap_ex),
        notes=notes_gap,
        n_farms_with_gap=n_farms_with_gap,
        n_gap_pairs=n_gap_pairs,
        gap_days_min=jnum(float(gap_sizes_arr.min())) if gap_sizes_arr.size else None,
        gap_days_median=jnum(float(np.median(gap_sizes_arr))) if gap_sizes_arr.size else None,
        gap_days_max=jnum(float(gap_sizes_arr.max())) if gap_sizes_arr.size else None,
        n_gaps_lt_180=int((gap_sizes_arr < LEN_MIN_CYC).sum()) if gap_sizes_arr.size else 0,
        n_gaps_gt_len_max=int((gap_sizes_arr > len_max).sum()) if gap_sizes_arr.size else 0,
        n_gaps_ambiguous_180_lenmax=int(
            ((gap_sizes_arr >= LEN_MIN_CYC) & (gap_sizes_arr <= len_max)).sum())
        if gap_sizes_arr.size else 0,
    )
    return rec_overlap, rec_gap


def check_03_lengths(df: pd.DataFrame, expected_median: float, len_max: int,
                     bounds_note: str) -> tuple[dict, dict, dict]:
    """Clean lengths in [180,len_max]; median == provenance-declared; flags; deciles."""
    clean = df[~df["censored"].astype(bool)]
    lens = (clean["t_end"] - clean["t_start"]).to_numpy(dtype=np.int64)
    lens_col = clean["length_days"].to_numpy(dtype=np.int64)

    oob = lens[(lens < LEN_MIN_CYC) | (lens > len_max)]
    oob_ex = []
    if oob.size:
        bad = clean[((lens < LEN_MIN_CYC) | (lens > len_max))]
        for _, row in bad.head(MAX_EXAMPLES).iterrows():
            oob_ex.append({
                "field": int(row["field"]), "cycle_id": int(row["cycle_id"]),
                "length_days": int(row["length_days"]),
                "t_start": int(row["t_start"]), "t_end": int(row["t_end"]),
            })
    rec_bounds = record(
        "check_03a_clean_length_bounds", "3",
        f"all clean length_days in [{LEN_MIN_CYC},{len_max}] "
        "(detector min/max_cycle_days)",
        "hard", n_evaluated=int(lens.size), pass_count=int(lens.size - oob.size),
        fail_examples=oob_ex,
        notes=["cycles.py:298-301 emits only windows with min<=length<=max",
               bounds_note],
        len_min=jnum(int(lens.min())), len_max=jnum(int(lens.max())),
    )

    med = float(np.median(lens))
    rec_median = record(
        "check_03b_clean_length_median", "3",
        f"median(clean length_days) == {expected_median} exactly (+-0) "
        "(the artifact's own provenance-declared clean-length median)",
        "hard", n_evaluated=int(lens.size),
        pass_count=int(lens.size) if med == expected_median else 0,
        fail_examples=[] if med == expected_median
        else [{"observed_median": jnum(med), "expected": expected_median}],
        pass_=med == expected_median,
        notes=["k=10 quantiles of the clean length distribution reported in extras"],
        observed_median=jnum(med),
        quantiles_deciles_k10=deciles(lens),
    )

    sanity = (lens < LEN_SANITY_MIN) | (lens > LEN_SANITY_MAX)
    sanity_ex = []
    if sanity.any():
        bad = clean.loc[sanity]
        for _, row in bad.head(MAX_EXAMPLES).iterrows():
            sanity_ex.append({
                "field": int(row["field"]), "cycle_id": int(row["cycle_id"]),
                "length_days": int(row["length_days"]),
                "flag": "length_out_of_sanity_range(<240 or >480)",
            })
    rec_sanity = record(
        "check_03c_length_sanity_flags", "3",
        f"individual suspicion flags: length < {LEN_SANITY_MIN} or > {LEN_SANITY_MAX} days "
        "(audit_cycles.py:66 LEN_MIN/LEN_MAX)",
        "warn", n_evaluated=int(lens.size),
        pass_count=int(lens.size - sanity.sum()), fail_examples=sanity_ex,
        notes=["suspicion flags, not gate failures (audit_cycles.py:194 flags only)"],
        n_flagged=int(sanity.sum()),
    )
    return rec_bounds, rec_median, rec_sanity


def check_04_consistency(df: pd.DataFrame) -> list[dict]:
    """kind/ratoon_no/harvest_day/start_harvest consistency (ask item 4)."""
    out = []
    cen = df["censored"].astype(bool).to_numpy()
    kind = df["kind"].to_numpy()
    rno = df["ratoon_no"].to_numpy(dtype=np.int64)

    # (a) domain: kind in {plant,ratoon}; plant<->ratoon_no==0; ratoon<->>=1
    dom_bad = []
    kind_ok = np.isin(kind, ["plant", "ratoon"])
    plant_rule = (kind == "plant") & (rno == 0)
    ratoon_rule = (kind == "ratoon") & (rno >= 1)
    bad_mask = ~(kind_ok & (plant_rule | ratoon_rule))
    for idx in np.where(bad_mask)[0][:MAX_EXAMPLES]:
        row = df.iloc[idx]
        dom_bad.append({
            "field": int(row["field"]), "cycle_id": int(row["cycle_id"]),
            "kind": str(row["kind"]), "ratoon_no": int(row["ratoon_no"]),
            "censored": bool(row["censored"]),
        })
    out.append(record(
        "check_04a_kind_ratoon_domain", "4",
        "kind in {plant,ratoon}; plant <=> ratoon_no==0; ratoon <=> ratoon_no>=1 (all rows)",
        "hard", n_evaluated=int(len(df)), pass_count=int((~bad_mask).sum()),
        fail_examples=dom_bad,
    ))

    # (b) ratoon chain over clean cycles: first ratoon==1, consecutive +1
    #     (mirrors cycles.py:303-308: counter starts 0, plant resets, ratoon +1)
    chain_bad = []
    n_chain_eval = 0
    for fid, g in df[~df["censored"].astype(bool)].groupby("field"):
        g = g.sort_values("cycle_id")
        expected_ratoon = 0
        for _, row in g.iterrows():
            n_chain_eval += 1
            if row["kind"] == "plant":
                expected_ratoon = 0
                if int(row["ratoon_no"]) != 0:
                    chain_bad.append({
                        "field": int(fid), "cycle_id": int(row["cycle_id"]),
                        "kind": str(row["kind"]), "ratoon_no": int(row["ratoon_no"]),
                        "expected": 0,
                    })
            else:
                expected_ratoon += 1
                if int(row["ratoon_no"]) != expected_ratoon:
                    chain_bad.append({
                        "field": int(fid), "cycle_id": int(row["cycle_id"]),
                        "kind": str(row["kind"]), "ratoon_no": int(row["ratoon_no"]),
                        "expected": expected_ratoon,
                    })
    out.append(record(
        "check_04b_ratoon_chain", "4",
        "first ratoon of each farm == 1 and consecutive ratoons +1 exactly "
        "(cycles.py:303-308 semantics over clean cycles)",
        "hard", n_evaluated=n_chain_eval,
        pass_count=n_chain_eval - len(chain_bad), fail_examples=chain_bad,
        notes=["applied to clean (censored=False) cycles — the cited code "
               "cycles.py:303-308 is the clean-cycle loop; censored rows are "
               "covered by check_04a domain rules",
               "ratoon_no restarts at 1 after a plant (replant) cycle"],
    ))

    # (c) harvest_day == end_harvest exactly (legacy alias, cycles.py:49-51)
    alias_bad = df[df["harvest_day"] != df["end_harvest"]]
    alias_ex = [{
        "field": int(r["field"]), "cycle_id": int(r["cycle_id"]),
        "harvest_day": int(r["harvest_day"]), "end_harvest": int(r["end_harvest"]),
    } for _, r in alias_bad.head(MAX_EXAMPLES).iterrows()]
    out.append(record(
        "check_04c_harvest_day_alias", "4",
        "harvest_day == end_harvest exactly on every row (alias, cycles.py:49-51)",
        "hard", n_evaluated=int(len(df)),
        pass_count=int(len(df) - len(alias_bad)), fail_examples=alias_ex,
        notes=["DSH/phase must be derived from start_harvest, not harvest_day "
               "(ask known-trap list; cycle_inputs.py:61 docstring is local to "
               "that dataclass)"],
    ))

    # (d) clean-cycle harvest window relations
    clean = df[~df["censored"].astype(bool)]
    span = (clean["end_harvest"] - clean["start_harvest"]).to_numpy(dtype=np.int64)
    lend = (clean["t_end"] - clean["t_start"]).to_numpy(dtype=np.int64)
    len_col = clean["length_days"].to_numpy(dtype=np.int64)
    dev = np.abs(span - lend)
    sh = clean["start_harvest"].to_numpy(dtype=np.int64)
    ts_ = clean["t_start"].to_numpy(dtype=np.int64)
    te_ = clean["t_end"].to_numpy(dtype=np.int64)
    eh = clean["end_harvest"].to_numpy(dtype=np.int64)
    bad = (sh < 0) | (ts_ < sh) | (te_ > eh) | (dev > HARVESTSPAN_TOL_DAYS) | (lend != len_col)
    ex = []
    for idx in np.where(bad)[0][:MAX_EXAMPLES]:
        row = clean.iloc[idx]
        ex.append({
            "field": int(row["field"]), "cycle_id": int(row["cycle_id"]),
            "start_harvest": int(row["start_harvest"]),
            "end_harvest": int(row["end_harvest"]),
            "t_start": int(row["t_start"]), "t_end": int(row["t_end"]),
            "length_days": int(row["length_days"]),
            "harvest_span_minus_length": int(span[idx] - lend[idx]),
        })
    out.append(record(
        "check_04d_clean_harvest_window", "4",
        f"clean rows: start_harvest >= 0; t_start >= start_harvest; "
        f"t_end <= end_harvest; |(end_harvest-start_harvest) - length_days| <= "
        f"{HARVESTSPAN_TOL_DAYS} days; length_days == t_end - t_start",
        "hard", n_evaluated=int(len(clean)),
        pass_count=int(len(clean) - int(bad.sum())), fail_examples=ex,
        notes=[f"the {HARVESTSPAN_TOL_DAYS}-day tolerance is the ask's inference "
               "from the docstring 'just after start_harvest / just before "
               "end_harvest' (cycles.py:28-31); exact boundary confirmed by "
               "the run (observed max deviation reported)",
               "trailing censored rows have t_end = grid[-1]+1 = end_harvest+1 "
               "(cycles.py:324-338) and are out of scope here by the ask"],
        max_abs_dev_days=jnum(int(dev.max())) if dev.size else None,
    ))

    # (e) start_harvest == -1 only on the series-start censored cycle
    minus1 = df[df["start_harvest"] == -1]
    bad_me = []
    for _, row in minus1.iterrows():
        first_cid = int(df.loc[df["field"] == row["field"], "cycle_id"].min())
        if (not bool(row["censored"])) or (int(row["cycle_id"]) != first_cid):
            bad_me.append({
                "field": int(row["field"]), "cycle_id": int(row["cycle_id"]),
                "censored": bool(row["censored"]),
                "is_first_cycle": int(row["cycle_id"]) == first_cid,
            })
    leading = df.sort_values(["field", "cycle_id"]).groupby("field").head(1)
    n_leading_censored = int(leading["censored"].astype(bool).sum())
    n_leading_with_minus1 = int((leading["start_harvest"] == -1).sum())
    out.append(record(
        "check_04e_start_harvest_minus1", "4",
        "start_harvest == -1 allowed ONLY on the farm's series-start censored cycle "
        "(cycles.py:287)",
        "hard", n_evaluated=int(len(minus1)),
        pass_count=int(len(minus1) - len(bad_me)), fail_examples=bad_me,
        notes=["informational (not gated): leading censored cycles with "
               "start_harvest != -1 are reported in extras"],
        n_leading_censored=n_leading_censored,
        n_leading_with_minus1=n_leading_with_minus1,
    ))
    return out


def check_05_censored(df: pd.DataFrame, expected: dict, mode: str) -> dict:
    """Censored/clean/total counts == provenance-declared; farms with clean cycles."""
    cen = df["censored"].astype(bool)
    n_true = int(cen.sum())
    n_false = int((~cen).sum())
    n_total = int(len(df))
    farms_clean = int(df.loc[~cen, "field"].nunique())
    farms_any = int(df["field"].nunique())
    ok = (n_true == expected["censored"] and n_false == expected["clean"]
          and n_total == expected["total"] and n_true + n_false == n_total)
    pfx = "v2" if mode == "v2" else "v3"
    return record(
        "check_05_censored_counts", "5",
        f"count(censored=True)=={expected['censored']}, "
        f"count(censored=False)=={expected['clean']}, sum=={expected['total']} "
        "(the artifact's own provenance-declared counts)",
        "hard", n_evaluated=n_total,
        pass_count=n_total if ok else 0, fail_examples=[] if ok else [{
            "observed": {"censored_true": n_true, "censored_false": n_false,
                         "total": n_total},
            "expected": {k: expected[k] for k in ("censored", "clean", "total")},
        }], pass_=ok,
        notes=["farms with at least one clean cycle reported in extras"],
        n_censored=n_true, n_clean=n_false, n_total=n_total,
        farms_with_at_least_one_clean_cycle=farms_clean,
        farms_with_any_cycle=farms_any,
        censored_share=jnum(round(n_true / n_total, 4)),
        **{f"provenance_{pfx}_total": expected["total"],
           f"provenance_{pfx}_clean": expected["clean"]},
    )


def check_06_day_bounds(df: pd.DataFrame) -> tuple[dict, dict]:
    """Valid day range + edge_guard placement of first/last cycles."""
    ts = df["t_start"].to_numpy(dtype=np.int64)
    te = df["t_end"].to_numpy(dtype=np.int64)
    cen = df["censored"].astype(bool).to_numpy()
    eh = df["end_harvest"].to_numpy(dtype=np.int64)

    neg_start = ts < 0
    # Exclusive-end rule: t_end is exclusive (cycles.py:330 trailing t_end =
    # grid[-1]+1), so t_end == 4913 is valid IFF the row is a trailing censored
    # cycle whose last covered day (t_end-1) is exactly 4912 (end_harvest).
    beyond_strict = te > DAY_MAX_STRICT
    beyond_unexplained = beyond_strict & ~(cen & (te - 1 == eh) & (te - 1 <= EXPECTED_LAST_DAY))
    bad = neg_start | beyond_unexplained

    ex = []
    for idx in np.where(bad)[0][:MAX_EXAMPLES]:
        row = df.iloc[idx]
        ex.append({
            "field": int(row["field"]), "cycle_id": int(row["cycle_id"]),
            "t_start": int(row["t_start"]), "t_end": int(row["t_end"]),
            "censored": bool(row["censored"]), "end_harvest": int(row["end_harvest"]),
        })
    clean = df[~df["censored"].astype(bool)]
    clean_out_of_strict = int(
        ((clean["t_start"] < 0) | (clean["t_end"] > DAY_MAX_STRICT)).sum())
    rec_bounds = record(
        "check_06a_day_bounds", "6",
        f"0 <= t_start; t_end <= {EXPECTED_LAST_DAY + 1} with exclusive-end rule "
        f"(t_end == {EXPECTED_LAST_DAY + 1} only for trailing-censored rows with "
        f"end_harvest == {EXPECTED_LAST_DAY}); clean rows held to the ask's strict "
        f"t_end <= {DAY_MAX_STRICT}",
        "hard", n_evaluated=int(len(df)),
        pass_count=int(len(df) - int(bad.sum())), fail_examples=ex,
        notes=["ask states t_end <= 4912; observed rows at t_end == 4913 are "
               "trailing-censored with end_harvest == 4912 — exclusive-end "
               "semantics (cycles.py:324-338: t_end = grid[-1]+1), counted "
               "separately so both readings are visible",
               "day -> date mapping: date(i) = 2013-03-30 + i days (UTC)"],
        n_t_end_gt_4912_strict=int(beyond_strict.sum()),
        n_t_end_4913_exclusive_trailing_censored=int(
            (beyond_strict & ~beyond_unexplained).sum()),
        n_clean_out_of_strict_range=clean_out_of_strict,
        observed_t_end_max=jnum(int(te.max())),
        observed_t_start_min=jnum(int(ts.min())),
    )

    # edge_guard placement of first/last cycle per farm
    ordered = df.sort_values(["field", "cycle_id"])
    firsts = ordered.groupby("field").head(1)
    lasts = ordered.groupby("field").tail(1)
    bad_first = firsts[firsts["t_start"] > EDGE_GUARD]
    bad_last = lasts[(lasts["t_end"] - 1) < EXPECTED_LAST_DAY - EDGE_GUARD]
    ex2 = [{"problem": "first_cycle_t_start_gt_edge_guard", "field": int(r["field"]),
            "t_start": int(r["t_start"]), "edge_guard": EDGE_GUARD}
           for _, r in bad_first.head(MAX_EXAMPLES).iterrows()]
    ex2 += [{"problem": "last_cycle_last_covered_day_lt_4912_minus_30",
             "field": int(r["field"]), "t_end": int(r["t_end"]),
             "last_covered_day": int(r["t_end"]) - 1}
            for _, r in bad_last.head(MAX_EXAMPLES).iterrows()]
    n_eval = int(len(firsts) + len(lasts))
    n_bad = int(len(bad_first) + len(bad_last))
    rec_edge = record(
        "check_06b_edge_guard_first_last_cycle", "6",
        f"first cycle within {EDGE_GUARD} days of series start (t_start <= {EDGE_GUARD}) "
        f"and last cycle within {EDGE_GUARD} days of series end "
        f"(last covered day t_end-1 >= {EXPECTED_LAST_DAY - EDGE_GUARD})",
        "warn", n_evaluated=n_eval, pass_count=n_eval - n_bad, fail_examples=ex2,
        notes=["ask premise maps provenance edge_guard=30 onto the first/last "
               "cycle placement; in code edge_guard constrains fusion "
               "candidates inside lost spans (cycles.py:365, cycles.py:491), "
               "while the leading censored window simply starts at the field's "
               "first surviving observation (cycles.py:285 grid[0]; "
               "smoothing.py:98-100) — later starts are data-driven, not "
               "guard violations; reported so the owner can reclassify",
               "last side: distance measured on last covered day (t_end-1) "
               "because t_end is exclusive"],
        n_first_cycle_violations=int(len(bad_first)),
        n_last_cycle_violations=int(len(bad_last)),
        first_cycle_t_start_max=jnum(int(firsts["t_start"].max())),
        last_cycle_t_end_min=jnum(int(lasts["t_end"].min())),
    )
    return rec_bounds, rec_edge


def check_07_ndvi(df: pd.DataFrame, ctx: dict, sample_fields: list[int] | None,
                  rule: dict, corrob_desc: str) -> tuple[dict, dict]:
    """NDVI post-harvest drop on stats.zarr for clean cycles + harvest event rule."""
    t_arr = ctx["time"]                      # (538,) day values
    vf = ctx["valid_frac"]                   # (490,538)
    ndvi = ctx["ndvi"]                       # (490,538)
    fi_of = ctx["field_index"]
    excl_pos = ctx["excluded_positions"]     # positions of EXCLUDED_DAY
    # Rule values come from the artifact's provenance when its schema provides
    # them (v2 fusion_params, v3 family-A config). Round-2 family-C configs
    # carry none of these keys, so the audit's reference plausibility rule is
    # used and the substitution is recorded in the check notes.
    vf_min_rule = float(rule.get("vf_min", VF_MIN))
    ctx_days = int(rule.get("ctx_days", CTX_DAYS))
    min_gap = int(rule.get("min_gap", MIN_GAP))
    veg_drop = float(rule.get("veg_drop", VEG_DROP))
    rule_source = ("artifact provenance config" if "veg_drop" in rule else
                   "audit reference constants (artifact config has no veg_drop/"
                   "ctx_days/min_gap/vf_min keys)")

    clean = df[~df["censored"].astype(bool)]
    if sample_fields is not None:
        clean = clean[clean["field"].isin(sample_fields)]
        scope = f"sample fields {sorted(sample_fields)}"
    else:
        scope = "full (all fields)"

    base_ok = np.isfinite(ndvi) & (vf >= vf_min_rule)
    base_ok[:, excl_pos] = False             # explicit exclusion of day 1281

    n_eval = n_pass = 0
    f_drop = f_peak = f_nobs = 0
    drops, peaks, nobss = [], [], []
    ex = []
    event_n_eval = event_n_pass = 0
    event_ex = []
    event_deltas = []

    for fid, g in clean.groupby("field"):
        fi = fi_of[int(fid)]
        ok = base_ok[fi]
        tt = t_arr
        nv = ndvi[fi]
        for _, row in g.sort_values("cycle_id").iterrows():
            ts_, te_ = int(row["t_start"]), int(row["t_end"])
            m = ok & (tt >= ts_) & (tt < te_)
            vals = nv[m]
            vals = vals[np.isfinite(vals)]
            n_obs = int(vals.size)
            drop = float(vals.max() - vals.min()) if n_obs else float("nan")
            peak = float(vals.max()) if n_obs else float("nan")
            n_eval += 1
            p_drop = bool(n_obs and drop >= DROP_MIN)
            p_peak = bool(n_obs and peak >= PEAK_MIN)
            p_nobs = n_obs >= N_OBS_MIN
            f_drop += int(n_obs and not p_drop)
            f_peak += int(n_obs and not p_peak)
            f_nobs += int(not p_nobs)
            if n_obs:
                drops.append(drop)
                peaks.append(peak)
            nobss.append(n_obs)
            passed = p_drop and p_peak and p_nobs
            n_pass += int(passed)
            if not passed and len(ex) < MAX_EXAMPLES:
                ex.append({
                    "field": int(fid), "cycle_id": int(row["cycle_id"]),
                    "t_start": ts_, "t_end": te_, "n_obs": n_obs,
                    "ndvi_drop": jnum(drop), "ndvi_peak": jnum(peak),
                    "failed": [f for f, okk in
                               (("drop<0.10", p_drop), ("peak<0.40", p_peak),
                                ("n_obs<6", p_nobs)) if not okk],
                })

            # complementary event-level rule at end_harvest (the artifact's own
            # detector rule, NDVI-only simplification)
            h = int(row["end_harvest"])
            pre = ok & (tt >= h - ctx_days) & (tt < h - min_gap)
            pre_vals = nv[pre]
            pre_vals = pre_vals[np.isfinite(pre_vals)]
            tgt = ok & (tt >= h - EVENT_TARGET_HALF_WINDOW) & (tt <= h + 30)
            tgt_idx = np.where(tgt)[0]
            if pre_vals.size >= 2 and tgt_idx.size:
                # nearest raw observation to end_harvest (ties -> earlier)
                k = tgt_idx[int(np.argmin(np.abs(tt[tgt_idx] - h)))]
                delta = float(np.median(pre_vals) - nv[k])
                event_n_eval += 1
                event_deltas.append(delta)
                if delta >= veg_drop:
                    event_n_pass += 1
                elif len(event_ex) < MAX_EXAMPLES:
                    event_ex.append({
                        "field": int(fid), "cycle_id": int(row["cycle_id"]),
                        "end_harvest": h, "pre_median_ndvi": jnum(float(np.median(pre_vals))),
                        "ndvi_at_target_day": jnum(float(nv[k])),
                        "target_day": int(tt[k]), "ndvi_drop_event": jnum(delta),
                    })

    rate = n_pass / n_eval if n_eval else 0.0
    rec_cycle = record(
        "check_07a_ndvi_cycle_profile", "7",
        f"clean cycles: NDVI from median red/nir (stats_zarr.py:106-117, eps={NDVI_EPS}, "
        f"clip [-1,1]) over dates in [t_start, t_end) with valid_frac >= {vf_min_rule} and "
        f"day {EXCLUDED_DAY} (2016-10-01) excluded: n_obs >= {N_OBS_MIN} AND "
        f"max-min >= {DROP_MIN} AND max >= {PEAK_MIN}",
        "warn", n_evaluated=n_eval, pass_count=n_pass, fail_examples=ex,
        pass_=rate >= 0.70,
        notes=["expected reference ~70-80% pass rate (ask item 7): the exact "
               "rate is reported, not claimed; warn severity only",
               "no L8/L9 harmonization offset applied — identical to the "
               "unharmonized NDVI the detector itself consumed "
               "(segment_and_export_cycles_490.py:75-76); between-sensor era "
               "mixing (L9 from 2021-12-10) is a recorded caveat",
               "dates indexed ONLY from stats.zarr's own time array",
               "2016-10-01 exclusion is an owner decision recorded in "
               ".scratch/stress-feature-screen (config.yaml:73-74), applied "
               "here together with the valid_frac filter"],
        scope=scope,
        pass_rate=jnum(round(rate, 4)),
        n_fail_drop=f_drop, n_fail_peak=f_peak, n_fail_n_obs=f_nobs,
        drop_distribution=deciles(np.array(drops)) if drops else {},
        peak_distribution=deciles(np.array(peaks)) if peaks else {},
        n_obs_distribution=deciles(np.array(nobss)) if nobss else {},
    )

    ev_rate = event_n_pass / event_n_eval if event_n_eval else 0.0
    rec_event = record(
        "check_07b_ndvi_harvest_event", "7",
        f"complementary event rule at end_harvest h: median NDVI over raw-obs days "
        f"[h-{ctx_days}, h-{min_gap}) (valid_frac >= {vf_min_rule}) minus NDVI at the raw "
        f"obs day nearest h (within +-{EVENT_TARGET_HALF_WINDOW} d) >= veg_drop="
        f"{veg_drop} (rule values from the artifact's own provenance)",
        "warn", n_evaluated=event_n_eval, pass_count=event_n_pass,
        fail_examples=event_ex, pass_=ev_rate >= 0.5,
        notes=["ask expects a majority of harvests to pass; exact rate reported",
               "not-evaluated cycles (pre window < 2 finite obs or no target "
               "obs within +-{0} d) are excluded from the denominator "
               "mirroring the detector's ctx/pre-count guards".format(
                   EVENT_TARGET_HALF_WINDOW),
               "boundary days live on the smoothed daily grid; nearest-raw-obs "
               "approximation documented and its distance reported",
               f"rule values source: {rule_source}",
               f"detector corroboration channel: {corrob_desc}"],
        scope=scope,
        pass_rate=jnum(round(ev_rate, 4)),
        event_delta_quantiles=deciles(np.array(event_deltas)) if event_deltas else {},
    )
    return rec_cycle, rec_event


def check_08_ndvi_at_harvest(df: pd.DataFrame) -> dict:
    """ndvi_at_harvest in [-1,1]; NaN counted and reported as absent."""
    v = df["ndvi_at_harvest"].to_numpy(dtype=np.float64)
    n_nan = int(np.isnan(v).sum())
    n_inf = int(np.isinf(v).sum())
    finite = v[np.isfinite(v)]
    oob_mask = np.isfinite(v) & (np.abs(v) > 1.0)
    oob_n = int(oob_mask.sum())
    ex = [{
        "field": int(r["field"]), "cycle_id": int(r["cycle_id"]),
        "ndvi_at_harvest": jnum(r["ndvi_at_harvest"]),
    } for _, r in df.loc[oob_mask].head(MAX_EXAMPLES).iterrows()]
    return record(
        "check_08_ndvi_at_harvest_range", "8",
        "all finite ndvi_at_harvest in [-1,1]; inf counts as out-of-range; NaN "
        "allowed but counted and reported as absent (never zero-filled — "
        "AGENTS §2 provenance)",
        "hard", n_evaluated=int(len(df)),
        pass_count=int(len(df) - n_nan - oob_n - n_inf),
        fail_examples=ex,
        notes=["NaN count is reported as 'absent', never substituted"],
        n_nan_absent=n_nan,
        n_inf_out_of_range=n_inf,
        n_out_of_range=oob_n,
        finite_min=jnum(float(finite.min())) if finite.size else None,
        finite_max=jnum(float(finite.max())) if finite.size else None,
    )


def check_09_keys(df: pd.DataFrame) -> dict:
    """(field, cycle_id) unique; cycle_id ordinal per farm from 0/1, step +1."""
    n_dup = int(df.duplicated(["field", "cycle_id"]).sum())
    dup_ex = (df[df.duplicated(["field", "cycle_id"], keep=False)]
              .sort_values(["field", "cycle_id"]).head(MAX_EXAMPLES)
              [["field", "cycle_id", "t_start", "t_end"]]
              .to_dict("records"))
    ordinal_bad = []
    for fid, g in df.groupby("field"):
        g = g.sort_values("cycle_id")
        cids = g["cycle_id"].to_numpy(dtype=np.int64)
        ts_ = g["t_start"].to_numpy(dtype=np.int64)
        ok = (cids[0] in (0, 1)) and np.all(np.diff(cids) == 1) \
            and np.all(np.diff(ts_) > 0)
        if not ok:
            ordinal_bad.append({
                "field": int(fid), "first_cycle_id": int(cids[0]),
                "last_cycle_id": int(cids[-1]),
                "cycle_id_strictly_increasing": bool(np.all(np.diff(cids) == 1)),
                "t_start_increasing_with_cycle_id": bool(np.all(np.diff(ts_) > 0)),
            })
    n_farms = int(df["field"].nunique())
    return record(
        "check_09_key_uniqueness_ordinal", "9",
        "(field, cycle_id) unique; cycle_id per farm ascending ordinal starting "
        "at 0 or 1 with step +1 (cycle_ordinal = enumerate position, "
        "cycle_inputs.py:285), agreeing with t_start order",
        "hard", n_evaluated=int(len(df)),
        pass_count=int(len(df)) if (n_dup == 0 and not ordinal_bad)
        else int(len(df) - n_dup),
        fail_examples=(dup_ex + ordinal_bad)[:MAX_EXAMPLES],
        n_farms_with_ordinal_violation=len(ordinal_bad),
        n_duplicate_keys=n_dup,
    )


def check_10_provenance(df: pd.DataFrame, v1: pd.DataFrame, prov: dict) -> list[dict]:
    """Recompute provenance comparison numbers on-disk; git_sha; fusion hash."""
    out = []
    comp = prov["comparison"]

    v2_clean = df[~df["censored"].astype(bool)]
    v1_clean = v1[~v1["censored"].astype(bool)]
    v2_len = (v2_clean["t_end"] - v2_clean["t_start"])
    v1_len = (v1_clean["t_end"] - v1_clean["t_start"])

    # exporter logic, segment_and_export_cycles_490.py:147-150: per-field set
    # difference of v1 censored keys vs v2 censored keys
    v1_cen = set(zip(v1["field"], v1["t_start"], v1["t_end"]))
    v2_cen = set(zip(df["field"], df["t_start"], df["t_end"]))
    v1_cen_by_field = {}
    for f, s, e in v1_cen:
        v1_cen_by_field.setdefault(int(f), set()).add((int(s), int(e)))
    v2_cen_by_field = {}
    for f, s, e in v2_cen:
        v2_cen_by_field.setdefault(int(f), set()).add((int(s), int(e)))
    n_replaced = sum(len(vs - v2_cen_by_field.get(f, set()))
                     for f, vs in v1_cen_by_field.items())

    recomputed = {
        "v1_total": int(len(v1)),
        "v1_clean": int(len(v1_clean)),
        "v1_clean_len_median": float(v1_len.median()),
        "v2_total": int(len(df)),
        "v2_clean": int(len(v2_clean)),
        "v2_clean_len_median": float(v2_len.median()),
        "v2_fields_with_cycles": int(df["field"].nunique()),
        "v1_fields_with_cycles": int(v1["field"].nunique()),
        "v1_censored_windows_replaced_by_candidates": int(n_replaced),
    }
    mism = [{"key": k, "recomputed": jnum(v), "provenance": jnum(comp.get(k))}
            for k, v in recomputed.items() if comp.get(k) != v]
    all_keys_present = set(comp.keys()) == set(recomputed.keys())
    rec_num = record(
        "check_10a_provenance_recompute", "10",
        "recompute all 9 comparison numbers from the on-disk parquets and match "
        "provenance comparison block exactly (v1_total, v1_clean, "
        "v1_clean_len_median, v2_total, v2_clean, v2_clean_len_median, "
        "v2_fields_with_cycles, v1_fields_with_cycles, "
        "v1_censored_windows_replaced_by_candidates)",
        "hard", n_evaluated=len(recomputed),
        pass_count=len(recomputed) - len(mism)
        if all_keys_present else len(recomputed) - len(mism) - 1,
        fail_examples=mism[:MAX_EXAMPLES],
        pass_=(not mism) and all_keys_present,
        notes=["censored-replacement recomputed per-field exactly as "
               "segment_and_export_cycles_490.py:147-150",
               "v1 artifact: " + str(CYCLES_V1_PATH)],
        recomputed={k: jnum(v) for k, v in recomputed.items()},
        provenance_block={k: jnum(v) for k, v in comp.items()},
        comparison_keys_match=all_keys_present,
    )

    # git sha
    try:
        head = subprocess.run(
            ["git", "-C", str(IMPL_ROOT), "rev-parse", "HEAD"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
    except Exception as exc:
        head = f"unavailable ({type(exc).__name__}: {exc})"
    recorded = prov.get("git_sha", "missing")
    rec_git = record(
        "check_10b_git_sha_vs_head", "10",
        "provenance git_sha equals thesis_implementation repo HEAD",
        "warn", n_evaluated=1,
        pass_count=1 if head == recorded else 0,
        fail_examples=[] if head == recorded else
        [{"recorded": recorded, "repo_head": head}],
        pass_=head == recorded,
        notes=["provenance records creation-time HEAD "
               "(segment_and_export_cycles_490.py:190-193); the repo advancing "
               "after 2026-11-20 is expected drift — both values reported for "
               "the owner, warn severity",
               f"provenance created: {prov.get('created', 'missing')}"],
        provenance_git_sha=recorded, repo_head=head,
    )

    # fusion params hash
    hash_fn, hash_obj, defaults, source = get_fusion_tools()
    recomputed_hash = hash_fn(hash_obj)
    rec_hash = record(
        "check_10c_fusion_params_hash", "10",
        "fusion_params_hash(FusionParams()) == provenance fusion_params_hash",
        "hard", n_evaluated=1,
        pass_count=1 if recomputed_hash == prov.get("fusion_params_hash") else 0,
        fail_examples=[] if recomputed_hash == prov.get("fusion_params_hash") else
        [{"recomputed": recomputed_hash,
          "provenance": prov.get("fusion_params_hash")}],
        pass_=recomputed_hash == prov.get("fusion_params_hash"),
        notes=[f"fusion hash source: {source}"],
        recomputed_hash=recomputed_hash,
        provenance_hash=prov.get("fusion_params_hash"),
        fusion_defaults=defaults,
    )

    # recorded fusion_params block vs defaults (self-consistency)
    fp = prov.get("fusion_params", {})
    fp_mism = [{"key": k, "provenance": jnum(fp.get(k)), "expected_default": jnum(v)}
               for k, v in defaults.items() if k in fp and fp.get(k) != v]
    # recorded v1_params vs detector bounds (self-consistency)
    vp = prov.get("v1_params", {})
    vp_mism = []
    if vp.get("min_cycle_days") != LEN_MIN_CYC:
        vp_mism.append({"key": "min_cycle_days", "provenance": jnum(vp.get("min_cycle_days")),
                        "expected": LEN_MIN_CYC})
    if vp.get("max_cycle_days") != LEN_MAX_CYC:
        vp_mism.append({"key": "max_cycle_days", "provenance": jnum(vp.get("max_cycle_days")),
                        "expected": LEN_MAX_CYC})
    out.append(rec_num)
    out.append(rec_git)
    out.append(rec_hash)
    if fp_mism or vp_mism:
        out.append(record(
            "check_10d_provenance_param_blocks", "10",
            "provenance fusion_params == FusionParams() defaults and "
            "v1_params == detector bounds (180/540)",
            "hard", n_evaluated=len(fp) + 2,
            pass_count=len(fp) + 2 - len(fp_mism) - len(vp_mism),
            fail_examples=(fp_mism + vp_mism)[:MAX_EXAMPLES],
            notes=["self-consistency of the recorded parameter blocks"],
        ))
    else:
        out.append(record(
            "check_10d_provenance_param_blocks", "10",
            "provenance fusion_params == FusionParams() defaults and "
            "v1_params == detector bounds (180/540)",
            "hard", n_evaluated=len(fp) + 2, pass_count=len(fp) + 2,
            fail_examples=[],
            notes=["self-consistency of the recorded parameter blocks"],
        ))
    return out


def check_11_v1_subset(df: pd.DataFrame, v1: pd.DataFrame) -> dict:
    """v1 clean (t_start,t_end) keys are a subset of v2 clean keys (D1 rule)."""
    v1c = v1[~v1["censored"].astype(bool)]
    v2c = df[~df["censored"].astype(bool)]
    v1_keys = set(zip(v1c["field"].astype(int), v1c["t_start"].astype(int),
                      v1c["t_end"].astype(int)))
    v2_keys = set(zip(v2c["field"].astype(int), v2c["t_start"].astype(int),
                      v2c["t_end"].astype(int)))
    missing = sorted(v1_keys - v2_keys)
    ex = [{"field": int(f), "t_start": int(s), "t_end": int(e)}
          for f, s, e in missing[:MAX_EXAMPLES]]
    return record(
        "check_11_v1_clean_subset", "11",
        "every v1 clean (field, t_start, t_end) key present among v2 clean keys "
        "(D1 rule enforced at build time in segment_and_export_cycles_490.py:139-146; "
        "re-checked here on the on-disk artifacts independently)",
        "hard", n_evaluated=len(v1_keys),
        pass_count=len(v1_keys) - len(missing), fail_examples=ex,
        notes=["run on the artifacts as stored on disk, independent of the "
               "exporter script"],
        n_v1_clean_keys=len(v1_keys),
        n_v2_clean_keys=len(v2_keys),
        n_missing=len(missing),
    )


# ---------------------------------------------------------------------------
# v3-schema checks (winner sidecar: config / comparison_with_v2 / git_sha_*)
# ---------------------------------------------------------------------------
def _check_10_v3(df: pd.DataFrame, baseline: pd.DataFrame, prov: dict,
                 baseline_path: Path) -> list[dict]:
    """Provenance self-consistency for the v3-schema sidecar (write_winner.py)."""
    out = []
    comp = prov["comparison_with_v2"]

    v3_clean = df[~df["censored"].astype(bool)]
    v2_clean = baseline[~baseline["censored"].astype(bool)]
    v3_len = (v3_clean["t_end"] - v3_clean["t_start"]).to_numpy(dtype=np.float64)
    v2_len = (v2_clean["t_end"] - v2_clean["t_start"]).to_numpy(dtype=np.float64)

    ks = sps.ks_2samp(v2_len, v3_len)
    mw = sps.mannwhitneyu(v2_len, v3_len)

    recomputed = {
        "v2_total": int(len(baseline)),
        "v2_clean": int(len(v2_clean)),
        "v2_censored": int(baseline["censored"].astype(bool).sum()),
        "v2_fields_with_cycles": int(baseline["field"].nunique()),
        "v2_clean_len_median": float(np.median(v2_len)),
        "v2_clean_len_p90": float(np.percentile(v2_len, 90)),
        "v3_total": int(len(df)),
        "v3_clean": int(len(v3_clean)),
        "v3_censored": int(df["censored"].astype(bool).sum()),
        "v3_fields_with_cycles": int(df["field"].nunique()),
        "v3_clean_len_median": float(np.median(v3_len)),
        "v3_clean_len_p90": float(np.percentile(v3_len, 90)),
    }
    mism = [{"key": k, "recomputed": jnum(v), "provenance": jnum(comp.get(k))}
            for k, v in recomputed.items() if comp.get(k) != v]
    ks_ok = bool(np.isclose(float(ks.statistic), comp["ks_2samp_clean_length"]["statistic"],
                            rtol=1e-9, atol=1e-12)
                 and np.isclose(float(ks.pvalue), comp["ks_2samp_clean_length"]["pvalue"],
                                rtol=1e-9, atol=1e-12))
    mw_ok = bool(np.isclose(float(mw.statistic), comp["mannwhitneyu_clean_length"]["statistic"],
                            rtol=1e-9, atol=1e-12)
                 and np.isclose(float(mw.pvalue), comp["mannwhitneyu_clean_length"]["pvalue"],
                                rtol=1e-9, atol=1e-12))
    test_ex = []
    if not ks_ok:
        test_ex.append({"key": "ks_2samp_clean_length",
                        "recomputed": {"statistic": jnum(float(ks.statistic)),
                                       "pvalue": jnum(float(ks.pvalue))},
                        "provenance": comp["ks_2samp_clean_length"]})
    if not mw_ok:
        test_ex.append({"key": "mannwhitneyu_clean_length",
                        "recomputed": {"statistic": jnum(float(mw.statistic)),
                                       "pvalue": jnum(float(mw.pvalue))},
                        "provenance": comp["mannwhitneyu_clean_length"]})
    out.append(record(
        "check_10a_provenance_recompute", "10",
        "recompute the 12 scalars and both distribution tests of the sidecar's "
        "comparison_with_v2 block from the on-disk v3 + predecessor parquets "
        "(scalars exact; tests within rel 1e-9)",
        "hard", n_evaluated=len(recomputed) + 2,
        pass_count=len(recomputed) - len(mism) + int(ks_ok) + int(mw_ok),
        fail_examples=(mism + test_ex)[:MAX_EXAMPLES],
        pass_=(not mism) and ks_ok and mw_ok,
        notes=["tests recomputed with scipy.stats.ks_2samp / mannwhitneyu, the "
               "same calls as write_winner.py:79-85 (defaults)",
               f"predecessor (baseline) parquet: {baseline_path}"],
        recomputed={k: jnum(v) for k, v in recomputed.items()},
        recomputed_tests={"ks_statistic": jnum(float(ks.statistic)),
                          "ks_pvalue": jnum(float(ks.pvalue)),
                          "mw_statistic": jnum(float(mw.statistic)),
                          "mw_pvalue": jnum(float(mw.pvalue))},
    ))

    try:
        head = subprocess.run(
            ["git", "-C", str(IMPL_ROOT), "rev-parse", "HEAD"],
            text=True, capture_output=True, check=True).stdout.strip()
    except Exception as exc:
        head = f"unavailable ({type(exc).__name__}: {exc})"
    recorded = prov.get("git_sha_thesis_implementation", "missing")
    out.append(record(
        "check_10b_git_sha_vs_head", "10",
        "provenance git_sha_thesis_implementation equals thesis_implementation repo HEAD",
        "warn", n_evaluated=1,
        pass_count=1 if head == recorded else 0,
        fail_examples=[] if head == recorded else
        [{"recorded": recorded, "repo_head": head}],
        pass_=head == recorded,
        notes=["provenance records generation-time HEAD (write_winner.py:34-35); "
               "the repo advancing afterwards is expected drift — both values "
               "reported for the owner, warn severity",
               f"provenance created: {prov.get('created', 'missing')}"],
        provenance_git_sha=recorded, repo_head=head,
    ))

    v2_prov_path = baseline_path.with_name(baseline_path.stem + ".provenance.json")
    v2_git = "absent"
    if v2_prov_path.exists():
        v2_git = json.loads(v2_prov_path.read_text(encoding="utf-8")).get("git_sha", "missing")
    xref = prov.get("git_sha_v2_provenance", "missing")
    out.append(record(
        "check_10b2_git_sha_v2_xref", "10",
        "provenance git_sha_v2_provenance equals the predecessor (v2) sidecar's git_sha",
        "hard", n_evaluated=1,
        pass_count=1 if xref == v2_git else 0,
        fail_examples=[] if xref == v2_git else
        [{"recorded_xref": xref, "v2_sidecar_git_sha": v2_git}],
        pass_=xref == v2_git,
        notes=[f"predecessor sidecar: {v2_prov_path}"],
    ))

    try:  # live import preferred; verbatim fallback documented
        sys.path.insert(0, str(SCRATCH_DIR))
        from sweep import cfg_hash as cfg_hash_fn  # noqa: E402
        hash_source = "live import sweep.cfg_hash"
    except Exception as exc:
        def cfg_hash_fn(cfg_dict):
            payload = {k: v for k, v in cfg_dict.items() if k != "name"}
            return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        hash_source = ("verbatim copy of sweep.cfg_hash (live import failed: "
                       f"{type(exc).__name__}: {exc})")
    recomputed_hash = cfg_hash_fn(prov["config"])
    out.append(record(
        "check_10c_param_hash", "10",
        "param_hash_sha256_16 == cfg_hash(config) recomputed (sha256 of json.dumps "
        "of the config minus 'name', sort_keys, first 16 hex)",
        "hard", n_evaluated=1,
        pass_count=1 if recomputed_hash == prov.get("param_hash_sha256_16") else 0,
        fail_examples=[] if recomputed_hash == prov.get("param_hash_sha256_16") else
        [{"recomputed": recomputed_hash, "provenance": prov.get("param_hash_sha256_16")}],
        pass_=recomputed_hash == prov.get("param_hash_sha256_16"),
        notes=[f"param hash source: {hash_source}"],
        recomputed_hash=recomputed_hash,
        provenance_hash=prov.get("param_hash_sha256_16"),
    ))

    cfg = prov["config"]
    par = prov.get("parity_check", {})
    ex10d = []
    if isinstance(par, dict):
        par_ok = (par.get("fields_checked") == EXPECTED_N_FIELDS
                  and par.get("mismatches") == 0)
        if not par_ok:
            ex10d.append({"key": "parity_check", "provenance": par})
        par_note = "dict form verified: fields_checked==490 and mismatches==0"
        par_extras = dict(parity_fields_checked=jnum(par.get("fields_checked")),
                          parity_mismatches=jnum(par.get("mismatches")))
        severity10d, n_eval10d, pass10d = "hard", 1, (1 if par_ok else 0)
    else:
        par_ok = True
        par_note = ("string form (self-declared provenance): recorded verbatim, "
                    "no gateable structure — not verified by this audit")
        par_extras = dict(parity_check_verbatim=str(par))
        severity10d, n_eval10d, pass10d = "info", 0, 0
    out.append(record(
        "check_10d_config_params_parity", "10",
        "provenance parity block clean (dict form) and the audit-consumed "
        "config parameters recorded (config.window_max drives the check-3/2 "
        "bounds; detector-internal params are listed for the owner)",
        severity10d, n_evaluated=n_eval10d, pass_count=pass10d,
        fail_examples=ex10d[:MAX_EXAMPLES], pass_=par_ok,
        notes=["round-1 family-A configs carry veg_drop/ctx_days/min_gap/vf_min "
               "which check_07 consumes directly; round-2 family-C configs do "
               "not, so check_07 falls back to the audit reference constants "
               "(substitution recorded in its notes)",
               f"config recorded: {json.dumps(cfg, sort_keys=True)}",
               par_note],
        **par_extras,
        config_window_max=jnum(cfg.get("window_max")),
        config_dedup_days=jnum(cfg.get("dedup_days")),
    ))
    return out


def check_11_baseline_transitions(df: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    """Predecessor -> successor clean-key transitions (v3 mode).

    The hard D1 subset rule was a BUILD invariant of the v2 exporter
    (segment_and_export_cycles_490.py:139-146; dedup 180 kept v1 harvests
    untouched). The v3 detector (corrob=none, dedup_days=120) legitimately
    re-segments predecessor windows, so predecessor clean keys MAY be lost:
    this check quantifies kept/lost/added instead of gating, and the loss is
    surfaced as warn with examples for the owner.
    """
    bc = baseline[~baseline["censored"].astype(bool)]
    sc = df[~df["censored"].astype(bool)]
    bk = set(zip(bc["field"].astype(int), bc["t_start"].astype(int), bc["t_end"].astype(int)))
    sk = set(zip(sc["field"].astype(int), sc["t_start"].astype(int), sc["t_end"].astype(int)))
    kept = bk & sk
    lost = sorted(bk - sk)
    added = len(sk - bk)
    bcen = set(zip(baseline["field"].astype(int), baseline["t_start"].astype(int),
                   baseline["t_end"].astype(int)))
    scen = set(zip(df["field"].astype(int), df["t_start"].astype(int), df["t_end"].astype(int)))
    ex = [{"field": int(f), "t_start": int(s), "t_end": int(e)}
          for f, s, e in lost[:MAX_EXAMPLES]]
    return record(
        "check_11_predecessor_key_transitions", "11",
        "quantify predecessor clean-key survival in the successor artifact "
        "(kept/lost/added); predecessor loss is expected when the successor "
        "re-segments windows — reported as warn with examples, not gated",
        "warn", n_evaluated=len(bk), pass_count=len(kept), fail_examples=ex,
        notes=["the ask's item-11 hard subset rule (v1 clean keys subset of v2 "
               "clean keys) was a v2-exporter build invariant; across detector "
               "families a split legitimately removes the parent key, so this "
               "run reports transitions instead",
               "censored-key survival recorded in extras"],
        n_kept=len(kept), n_lost=len(lost), n_added=added,
        n_predecessor_censored_keys=len(bcen),
        n_predecessor_censored_keys_kept=len(bcen & scen),
    )


def check_12_distribution_v2_v3(df: pd.DataFrame, baseline: pd.DataFrame) -> dict:
    """Distribution comparison v2 vs v3 (ask mandate: 'مقایسهٔ توزیعی با v2')."""
    bc = baseline[~baseline["censored"].astype(bool)]
    sc = df[~df["censored"].astype(bool)]
    blen = (bc["t_end"] - bc["t_start"]).to_numpy(dtype=np.float64)
    slen = (sc["t_end"] - sc["t_start"]).to_numpy(dtype=np.float64)
    ks = sps.ks_2samp(blen, slen)
    b_counts = baseline.groupby("field").size()
    s_counts = df.groupby("field").size()
    shifted = ks.pvalue < 0.05
    return record(
        "check_12_distribution_v2_v3", "12",
        "clean-length distribution shift v2->v3 flagged when KS two-sample "
        "p < 0.05 (descriptive shift flag, not a correctness gate); full "
        "distributions recorded in extras",
        "warn", n_evaluated=int(slen.size),
        pass_count=int(slen.size) if not shifted else 0,
        fail_examples=[] if not shifted else
        [{"ks_pvalue": jnum(float(ks.pvalue)),
          "ks_statistic": jnum(float(ks.statistic))}],
        pass_=not shifted,
        notes=["descriptive comparison mandated by the ask; scipy defaults "
               "identical to write_winner.py:84-85",
               "lengths are t_end - t_start on the 2013-03-30 epoch in both "
               "artifacts (same time base)"],
        ks_statistic=jnum(float(ks.statistic)), ks_pvalue=jnum(float(ks.pvalue)),
        v2_clean_len=deciles(blen), v3_clean_len=deciles(slen),
        v2_kind_counts={str(k): int(v) for k, v in baseline["kind"].value_counts().items()},
        v3_kind_counts={str(k): int(v) for k, v in df["kind"].value_counts().items()},
        v2_cycles_per_field={"median": jnum(float(b_counts.median())),
                             "min": int(b_counts.min()), "max": int(b_counts.max())},
        v3_cycles_per_field={"median": jnum(float(s_counts.median())),
                             "min": int(s_counts.min()), "max": int(s_counts.max())},
        v2_t_range={"t_start_min": int(baseline["t_start"].min()),
                    "t_end_max": int(baseline["t_end"].max())},
        v3_t_range={"t_start_min": int(df["t_start"].min()),
                    "t_end_max": int(df["t_end"].max())},
    )


# ---------------------------------------------------------------------------
# Context builder (read-only; schema guards mirroring stats_zarr.py:49-62)
# ---------------------------------------------------------------------------
def build_context(cycles_path: Path) -> dict:
    """Load the audited artifact, its provenance sidecar, and the predecessor.

    mode "v2": sidecar has the exporter's v1/v2 `comparison` block.
    mode "v3": sidecar has `comparison_with_v2` + `config` (winner schema);
    the predecessor is resolved from `supersedes` (falls back to the
    canonical v2 parquet).
    """
    ctx = {}
    prov_path = cycles_path.with_name(cycles_path.stem + ".provenance.json")
    df = pd.read_parquet(cycles_path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise RuntimeError(
            f"unexpected columns in {cycles_path}: {list(df.columns)} "
            f"(expected {EXPECTED_COLUMNS})")
    ctx["df"] = df
    ctx["cycles_path"] = cycles_path
    ctx["prov_path"] = prov_path

    prov_text = prov_path.read_text(encoding="utf-8")
    prov = json.loads(prov_text)
    ctx["provenance"] = prov
    twin = IMPL_ROOT / "data" / "processed" / prov_path.name
    ctx["prov_twin_path"] = twin
    ctx["prov_twin_identical"] = (
        twin.exists()
        and hashlib.md5(prov_text.encode()).hexdigest()
        == hashlib.md5(twin.read_bytes()).hexdigest()
    )

    comp_v2 = prov.get("comparison") or {}
    comp_v3 = prov.get("comparison_with_v2") or {}
    if "v1_total" in comp_v2:
        mode = "v2"
        baseline_path = CYCLES_V1_PATH
        expected = {
            "total": comp_v2["v2_total"],
            "clean": comp_v2["v2_clean"],
            "censored": comp_v2["v2_total"] - comp_v2["v2_clean"],
            "clean_len_median": comp_v2["v2_clean_len_median"],
            "fields_with_cycles": comp_v2["v2_fields_with_cycles"],
        }
        rule = prov["fusion_params"]
        len_max = int(prov.get("v1_params", {}).get("max_cycle_days", LEN_MAX_CYC))
        bounds_note = ("bounds from provenance v1_params.min/max_cycle_days "
                       "(= segment_and_export_cycles_490.py:101-105)")
        corrob_desc = ("v2 fused detector: veg_drop>=0.2 corroborated by "
                       "lst_rise>=3.0K or swir_rise>=0.05 (cycles.py:486-487); "
                       "this check evaluates the NDVI-only simplification")
    elif comp_v3:
        mode = "v3"
        sup = str(prov.get("supersedes", ""))
        m = re.search(r"[\w./\\-]+\.parquet", sup)
        if m:
            tok = m.group(0)
            baseline_path = Path(tok) if Path(tok).is_absolute() else (THESIS_ROOT / tok)
        else:
            baseline_path = CYCLES_V2_PATH
        expected = {
            "total": comp_v3["v3_total"],
            "clean": comp_v3["v3_clean"],
            "censored": comp_v3["v3_censored"],
            "clean_len_median": comp_v3["v3_clean_len_median"],
            "fields_with_cycles": comp_v3["v3_fields_with_cycles"],
        }
        rule = prov["config"]
        len_max = int(rule.get("window_max", LEN_MAX_CYC))
        bounds_note = ("bounds from sweep.py:68 (MIN_CYCLE_DAYS=180) and the "
                       "sidecar config.window_max")
        if "corrob" in rule:
            corrob_desc = (f"v3 family-A config.corrob={rule.get('corrob')!r} "
                           f"(veg_set={rule.get('veg_set')}) — with corrob=none "
                           "the NDVI-only drop IS the detector's primary "
                           "condition (SAVI/NDMI channels not evaluated here)")
        else:
            corrob_desc = (f"v3 family-{rule.get('family')} detector has no "
                           "veg_drop/ctx_days/min_gap/vf_min keys in its config "
                           f"(keys: {sorted(k for k in rule if k != 'name')}) — "
                           "the event rule below is the audit's reference "
                           "plausibility rule, not a mirror of this detector")
    else:
        raise RuntimeError(
            f"unrecognized provenance schema in {prov_path}: has neither "
            "comparison (v2 exporter) nor comparison_with_v2 (v3 winner)")
    if not baseline_path.exists():
        raise RuntimeError(f"predecessor parquet not found: {baseline_path}")
    ctx["mode"] = mode
    ctx["expected"] = expected
    ctx["rule"] = rule
    ctx["len_max"] = len_max
    ctx["bounds_note"] = bounds_note
    ctx["corrob_desc"] = corrob_desc
    ctx["baseline_path"] = Path(baseline_path)
    ctx["baseline"] = pd.read_parquet(baseline_path)

    import zarr  # geo env (stats_zarr.py uses the same store API)
    g = zarr.open_group(str(STATS_ZARR_PATH), mode="r")

    time_arr = np.asarray(g["time"][:], dtype=np.int64)
    fields = np.asarray(g["field"][:], dtype=np.int64)
    band_names = [b.decode("utf-8") if isinstance(b, bytes) else str(b)
                  for b in g["band"][:]]
    # schema guards (stats_zarr.py:49-62)
    if not (len(fields) == EXPECTED_N_FIELDS and len(time_arr) == EXPECTED_N_DATES
            and len(band_names) == EXPECTED_N_BANDS):
        raise RuntimeError(
            f"stats.zarr schema mismatch: fields={len(fields)} "
            f"(want {EXPECTED_N_FIELDS}), dates={len(time_arr)} "
            f"(want {EXPECTED_N_DATES}), bands={len(band_names)} "
            f"(want {EXPECTED_N_BANDS})")
    if not (np.all(np.diff(time_arr) > 0) and time_arr[0] == 0
            and time_arr[-1] == EXPECTED_LAST_DAY):
        raise RuntimeError(
            f"time array not monotonic-unique 0..{EXPECTED_LAST_DAY}: "
            f"first={time_arr[0]} last={time_arr[-1]}")
    if day_to_date(int(time_arr[-1])) != "2026-09-10":
        raise RuntimeError(
            f"last date maps to {day_to_date(int(time_arr[-1]))}, expected 2026-09-10")

    excl_pos = np.where(time_arr == EXCLUDED_DAY)[0]
    if excl_pos.size != 1:
        raise RuntimeError(
            f"expected exactly one stats.zarr date at day {EXCLUDED_DAY} "
            f"(2016-10-01), found {excl_pos.size} — refusing to run check 7 "
            "without the recorded exclusion")
    if day_to_date(int(time_arr[excl_pos[0]])) != "2016-10-01":
        raise RuntimeError("day 1281 does not map to 2016-10-01 — refusing to exclude")

    median = np.asarray(g["median"][:, :, :], dtype=np.float32)
    red = median[:, :, band_names.index("red")]
    nir = median[:, :, band_names.index("nir")]
    ndvi = np.clip((nir - red) / (nir + red + NDVI_EPS), -1.0, 1.0)  # stats_zarr.py:112,117
    valid_frac = np.asarray(g["valid_frac"][:], dtype=np.float32)

    ctx["time"] = time_arr
    ctx["field_index"] = {int(f): i for i, f in enumerate(fields)}
    ctx["valid_frac"] = valid_frac
    ctx["ndvi"] = ndvi
    ctx["excluded_positions"] = excl_pos
    ctx["time_meta"] = {
        "n": int(time_arr.size), "first_day": int(time_arr[0]),
        "last_day": int(time_arr[-1]),
        "first_date": day_to_date(int(time_arr[0])),
        "last_date": day_to_date(int(time_arr[-1])),
        "monotonic_unique": True,
        "min_adjacent_gap_days": int(np.diff(time_arr).min()),
        "max_adjacent_gap_days": int(np.diff(time_arr).max()),
        "excluded_day": int(EXCLUDED_DAY),
        "excluded_date": "2016-10-01",
        "excluded_position": int(excl_pos[0]),
    }
    return ctx


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cycles", type=Path, default=CYCLES_V2_PATH,
                    help=f"cycle parquet to audit (default {CYCLES_V2_PATH}; "
                         "its <stem>.provenance.json sidecar selects the v2 or "
                         "v3 check schema)")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT,
                    help=f"output JSON path (default {OUT_DEFAULT})")
    ap.add_argument("--ndvi-sample-fields", type=str, default=None,
                    help="comma-separated field ids: restrict check 7 NDVI "
                         "computation to these fields (debug aid; full run "
                         "covers all fields)")
    args = ap.parse_args()
    out_path = args.out.resolve()
    t0 = time.time()

    sample_fields = None
    if args.ndvi_sample_fields:
        sample_fields = [int(x) for x in args.ndvi_sample_fields.split(",") if x.strip()]

    checks: list[dict] = []
    fatal = None
    header_extra = {}
    try:
        ctx = build_context(args.cycles.resolve())
        df = ctx["df"]
        baseline = ctx["baseline"]
        prov = ctx["provenance"]
        mode = ctx["mode"]
    except Exception as exc:
        fatal = f"{type(exc).__name__}: {exc}"
        print(f"[FATAL] context build failed: {fatal}", file=sys.stderr)
        df = baseline = prov = None
        mode = None

    if df is not None:
        cen = df["censored"].astype(bool)
        ts_min = int(df["t_start"].min())
        te_max = int(df["t_end"].max())
        cycles_path = ctx["cycles_path"]
        prov_path = ctx["prov_path"]
        baseline_path = ctx["baseline_path"]
        expected = ctx["expected"]
        if mode == "v2":
            inputs_block = {
                "cycles_v2": {"path": str(cycles_path),
                              "sha256": sha256_of(cycles_path),
                              "size_bytes": cycles_path.stat().st_size},
                "cycles_v1": {"path": str(baseline_path),
                              "sha256": sha256_of(baseline_path),
                              "size_bytes": baseline_path.stat().st_size},
                "provenance": {"path": str(prov_path),
                               "sha256": sha256_of(prov_path)},
                "provenance_twin_identical_md5": bool(ctx["prov_twin_identical"]),
                "stats_zarr": str(STATS_ZARR_PATH),
            }
            ladder_rung = (
                "L1-L2: this audits unsupervised segmentation artifacts "
                "(structure learned from NDVI series). No stress ground truth "
                "exists; cycles are 'cycles/candidates', not 'stress' anomalies "
                "(AGENTS §3; README stress-feature-screen:99-104). NDVI checks "
                "are plausibility, not validation against independent agronomic "
                "evidence (that is L4).")
        else:
            inputs_block = {
                "cycles_v3": {"path": str(cycles_path),
                              "sha256": sha256_of(cycles_path),
                              "size_bytes": cycles_path.stat().st_size},
                "baseline_v2": {"path": str(baseline_path),
                                "sha256": sha256_of(baseline_path),
                                "size_bytes": baseline_path.stat().st_size},
                "provenance": {"path": str(prov_path),
                               "sha256": sha256_of(prov_path)},
                "provenance_twin_path": str(ctx["prov_twin_path"]),
                "provenance_twin_identical_md5": bool(ctx["prov_twin_identical"]),
                "stats_zarr": str(STATS_ZARR_PATH),
            }
            ladder_rung = (
                f"{prov.get('validation_ladder_rung', 'L2 (declared by artifact)')} "
                "— as declared by the artifact's own provenance; this audit adds "
                "no rung: NDVI checks remain plausibility (L1-L2), and no stress "
                "ground truth exists (AGENTS §3)")
        header = {
            "script": str(Path(__file__).resolve()),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "epoch": {
                "base_date": BASE_DATE.date().isoformat(),
                "units": "days since 2013-03-30 (stats.zarr time array; "
                         "loader src/ssl_anomaly/io/stats_zarr.py:22,:69-71; "
                         "exporter segment_and_export_cycles_490.py:70-73)",
                "note": "legacy audit_cycles.py:129 epoch (1970-01-01) "
                        "deliberately NOT copied",
            },
            "mapping": {
                "rule": "date(i) = 2013-03-30 + time[i] days, proleptic_gregorian, UTC; "
                        "date -> index only via membership in stats.zarr's own time "
                        "array (series is irregular; consecutive index != "
                        "consecutive day); indices are NEVER built from METRIC "
                        "product directory enumeration (2022-08-07 trap)",
                "time_array": ctx["time_meta"],
                "zonal_stats_538_filenames_match_time_md5":
                    "5411c9e9642f1a92a55439a03dbfe5e5 (verified read-only in a "
                    "prior session, reported by the ask)",
            },
            "mode": mode,
            "artifact": {
                "path": str(cycles_path),
                "provenance_created": prov.get("created", "missing"),
                "detector": (prov.get("detector", "missing") if mode == "v2" else
                             f"{prov.get('detector_family', 'missing')} / "
                             f"{prov.get('config', {}).get('name', 'missing')}"),
            },
            "inputs": inputs_block,
            "n_cycles": int(len(df)),
            "n_fields": int(df["field"].nunique()),
            "n_clean": int((~cen).sum()),
            "n_censored": int(cen.sum()),
            "t_range": {
                "days": {"t_start_min": ts_min, "t_end_max": te_max,
                         "last_covered_day": te_max - 1},
                "dates": {"first_cycle_date": day_to_date(ts_min),
                          "last_covered_date": day_to_date(te_max - 1),
                          "t_end_max_exclusive_date": day_to_date(te_max),
                          "note": "t_end is exclusive; last_covered = t_end-1"},
            },
            "validation_ladder_rung": ladder_rung,
            "exit_code_semantics": "1 if any severity=='hard' check failed; "
                "'warn' items violate the ask's stated threshold but match "
                "by-design detector behavior documented in their notes",
        }
        header_extra = {}

        print(f"[audit] {len(df)} cycles, {header['n_fields']} fields, "
              f"t range {ts_min}..{te_max} days "
              f"({header['t_range']['dates']['first_cycle_date']}.."
              f"{header['t_range']['dates']['last_covered_date']} covered)")

        checks.append(check_01_field_coverage(df, prov, mode))
        r2a, r2b = check_02_tiling(df, ctx["len_max"])
        checks.extend([r2a, r2b])
        checks.extend(check_03_lengths(df, expected["clean_len_median"],
                                       ctx["len_max"], ctx["bounds_note"]))
        checks.extend(check_04_consistency(df))
        checks.append(check_05_censored(df, expected, mode))
        r6a, r6b = check_06_day_bounds(df)
        checks.extend([r6a, r6b])
        r7a, r7b = check_07_ndvi(df, ctx, sample_fields, ctx["rule"],
                                 ctx["corrob_desc"])
        checks.extend([r7a, r7b])
        checks.append(check_08_ndvi_at_harvest(df))
        checks.append(check_09_keys(df))
        if mode == "v2":
            checks.extend(check_10_provenance(df, baseline, prov))
            checks.append(check_11_v1_subset(df, baseline))
        else:
            checks.extend(_check_10_v3(df, baseline, prov, baseline_path))
            checks.append(check_11_baseline_transitions(df, baseline))
            checks.append(check_12_distribution_v2_v3(df, baseline))
    else:
        header = {
            "script": str(Path(__file__).resolve()),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "fatal": fatal,
            "n_cycles": None, "n_fields": None,
            "t_range": None,
            "validation_ladder_rung": "n/a — run aborted at precondition",
            "exit_code_semantics": "fatal precondition -> exit 1",
        }

    hard_failed = [c["name"] for c in checks
                   if c.get("severity") == "hard" and not c.get("pass", True)]
    warn_failed = [c["name"] for c in checks
                   if c.get("severity") == "warn" and not c.get("pass", True)]
    exit_code = 1 if (fatal or hard_failed) else 0

    report = {
        "header": header,
        "checks": checks,
        "summary": {
            "n_checks": len(checks),
            "n_hard_failed": len(hard_failed),
            "hard_failed": hard_failed,
            "n_warn_failed": len(warn_failed),
            "warn_failed": warn_failed,
            "wall_time_seconds": jnum(round(time.time() - t0, 2)),
            "exit_code": exit_code,
            "ndvi_scope": ("sample fields "
                           + str(sorted(sample_fields))) if sample_fields else "full",
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, allow_nan=False,
                  default=str)

    for c in checks:
        flag = {True: "PASS", False: "FAIL"}[c.get("pass", False)]
        print(f"  [{flag}/{c['severity']}] {c['name']}: "
              f"{c['pass_count']}/{c['n_evaluated']} pass")
    if fatal:
        print(f"[FATAL] {fatal}")
    if hard_failed:
        print(f"[RESULT] exit 1 — hard failures: {', '.join(hard_failed)}")
    elif warn_failed:
        print(f"[RESULT] exit 0 — hard checks passed; warn items (by-design, "
              f"documented): {', '.join(warn_failed)}")
    else:
        print("[RESULT] exit 0 — all checks passed")
    print(f"[audit] report written to {out_path} "
          f"({report['summary']['wall_time_seconds']} s)")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
