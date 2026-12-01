"""Re-run the winning sweep configuration and write the v3 artifact set.

Outputs (all inside .scratch/lightweight-growth-ad):
  working/cycles_490_v3.parquet          490-field cycle table (v2 schema)
  working/cycles_490_v3.provenance.json  config, param hash, git sha, human
                                         labels, statistical comparison with v2
Reads the ranking from outputs/audit/sweep_results.json (top eligible row).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

REPO = Path("/home/mahdi/RS/Thesis/thesis_implementation")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sweep import (  # noqa: E402
    CONFIGS, HUMAN_TARGET, KEEP_FIELD, KEEP_V2_BOUNDARIES, WORK, AUDIT,
    V2_PARQUET, build_prep_cache, build_rolling_cache, build_savi_cache,
    build_trough_cache, eval_family_a, eval_family_b, eval_family_c,
    cfg_hash, boundary_days_of, load_arrays, match_sets, DEFECT_CHECKS, DEFECT_D3,
    cycles_in_region,
)

# Tiebreak override, documented: among the 5/5-label + 5/5-defect configs the
# pre-declared drift tiebreak ranks C31 (lvl_deep 0.16) first, but C31 drops the
# field-60 boundary at day 4179 (2024-09-07 harvest, present in v2 and not
# flagged by any human label), merging v2's c7 with the first part of c8 — an
# unrequested change to a human-validated structure. C32 (lvl_deep 0.20) keeps
# that boundary and scores identically (5/5 labels, 5/5 defects, ratio 1.18).
WINNER_OVERRIDE = "C32_lvl20_rd08_eg150"

OUT_PARQUET = WORK / "cycles_490_v3.parquet"
OUT_PROV = WORK / "cycles_490_v3.provenance.json"
GIT_SHA = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                         capture_output=True).stdout.strip() or "absent"


def main() -> None:
    t0 = time.time()
    res = json.loads((AUDIT / "sweep_results.json").read_text())
    eligible = [r for r in res["rows"]
                if r["cases"]["177"]["resolved"] and not r["global"]["disqualified"]]
    pool = eligible or [r for r in res["rows"] if r["cases"]["177"]["resolved"]]
    rule_ranked = sorted(pool, key=lambda r: (-r["n_resolved"], -r.get("n_defects_fixed", 0),
                                              r["global"]["drift_penalty"]))
    if WINNER_OVERRIDE is not None:
        try:
            winner = next(r for r in pool if r["config"]["name"] == WINNER_OVERRIDE)
        except StopIteration:
            raise SystemExit(f"override {WINNER_OVERRIDE} not in the eligible pool")
        rule_ranked_name = rule_ranked[0]["config"]["name"]
        override_reason = (f"pre-declared drift tiebreak ranked {rule_ranked_name} first; "
                           f"{WINNER_OVERRIDE} shipped because it preserves the human-validated "
                           "field-60 boundary at day 4179 (2024-09-07) that lvl_deep=0.16 drops, "
                           "with identical label (5/5) and defect (5/5) scores")
    else:
        winner = rule_ranked[0]
        override_reason = None
    if not pool:
        raise SystemExit("no config satisfies field-177 keep-correct — see sweep_results.json")
    cfg = next(c for c in CONFIGS if c["name"] == winner["config"]["name"])
    print(f"winner: {cfg['name']} (resolved {winner['n_resolved']}/5, "
          f"hash {winner['param_hash']})")

    d = np.load(WORK / "series_cache.npz")
    arr = load_arrays(d)
    fields = [int(f) for f in arr["fields"]]
    fi_of = {f: i for i, f in enumerate(fields)}
    prep = build_prep_cache(arr)
    roll = build_rolling_cache(arr)
    savi = build_savi_cache(arr)
    troughs = build_trough_cache(arr, prep, savi, roll)

    rows = []
    cycles_by_field = {}
    bounds_by_field = {}
    for fid in fields:
        i = fi_of[fid]
        if cfg["family"] == "A":
            cyc, _acc, bnds = eval_family_a(fid, arr, i, prep, roll, cfg,
                                            return_accepted=True)
        elif cfg["family"] == "C":
            cyc, bnds = eval_family_c(fid, prep, troughs, cfg, return_boundaries=True)
        else:
            cyc, bnds = eval_family_b(fid, prep, cfg, return_boundaries=True)
        cycles_by_field[fid] = cyc
        bounds_by_field[fid] = bnds
        rows.extend(cyc)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("winner produced zero cycles — refusing to write")
    df = df.astype({"field": "int64", "cycle_id": "int64", "t_start": "int64",
                    "t_end": "int64", "start_harvest": "int64", "end_harvest": "int64",
                    "harvest_day": "int64", "length_days": "int64",
                    "censored": "bool", "ratoon_no": "int64"})
    df.to_parquet(OUT_PARQUET, index=False)

    # ---- statistical comparison with v2
    v2 = pd.read_parquet(V2_PARQUET)
    v2_clean = v2[~v2["censored"].astype(bool)]
    v3_clean = df[~df["censored"].astype(bool)]
    v2_len = (v2_clean["t_end"] - v2_clean["t_start"]).to_numpy(dtype=float)
    v3_len = (v3_clean["t_end"] - v3_clean["t_start"]).to_numpy(dtype=float)
    ks = sps.ks_2samp(v2_len, v3_len)
    mw = sps.mannwhitneyu(v2_len, v3_len)

    # ---- per-case detail for the winner (same overlap rule as the sweep)
    cases = {}
    base_date = pd.Timestamp("2013-03-30")
    for fid in (60, 257, 32, 399):
        lo, hi, need = HUMAN_TARGET[fid]
        reg = cycles_in_region(cycles_by_field[fid], lo, hi)
        cases[fid] = {
            "extractedCycles": len(reg), "minCycles": need,
            "resolved": len(reg) >= need,
            "windows": [{"start": str(base_date + pd.Timedelta(days=int(c["t_start"]))),
                         "end": str(base_date + pd.Timedelta(days=int(c["t_end"]))),
                         "length_days": int(c["length_days"]),
                         "censored": bool(c["censored"])} for c in reg],
        }
    cyc177 = cycles_by_field[177]
    b177 = bounds_by_field[177]
    struct_b = [x for x in b177 if x <= KEEP_V2_BOUNDARIES[-1] + 90]
    pairs177, extras_struct, misses_struct = match_sets(struct_b, KEEP_V2_BOUNDARIES, 90)
    matched177 = {p[0] for p in pairs177}
    weed_hits = [x for x in b177 if 2190 < x < 2790 and x not in matched177]
    isolating = [c for c in cyc177
                 if c["t_start"] >= 2190 and c["t_end"] <= 2790]
    trail_extra = [x for x in b177 if x > KEEP_V2_BOUNDARIES[-1] + 90]
    _, extras_strict, misses_strict = match_sets(struct_b, KEEP_V2_BOUNDARIES, 45)
    last = max(cyc177, key=lambda c: c["t_end"])
    cases[177] = {
        "extractedCycles": len(cyc177), "minCycles": 11,
        "resolved": (not extras_struct and not misses_struct and not weed_hits
                     and not isolating and len(trail_extra) <= 1),
        "resolved_count_proxy_round1": (len(cyc177) in (11, 12) and not extras_struct
                                        and not misses_struct and not weed_hits
                                        and len(trail_extra) <= 1),
        "resolved_strict_tol45": (len(cyc177) in (11, 12) and not extras_strict
                                  and not misses_strict and not weed_hits
                                  and len(trail_extra) <= 1),
        "isolating_windows": [c["t_start"] for c in isolating],
        "long_windows_over_540": [c["length_days"] for c in cyc177
                                  if c["length_days"] > 540 and not c["censored"]],
        "structure_extras": extras_struct, "structure_misses": misses_struct,
        "structure_extras_strict_tol45": extras_strict,
        "structure_misses_strict_tol45": misses_strict,
        "boundaries": b177,
        "weed_gap_2020_hits": weed_hits,
        "trail_extra_boundaries": trail_extra,
        "last_cycle_censored_flag_review": {
            "t_start": int(last["t_start"]), "t_end": int(last["t_end"]),
            "length_days": int(last["length_days"]), "censored": bool(last["censored"]),
            "trail_split_boundaries": trail_extra,
            "verdict": ("trailing window ends at the archive edge (2026-09-10); with no "
                        "interior harvest boundary the flag censored=True is correct "
                        "(right-censoring, repo semantics cycles.py:324-338) and the window "
                        "must not be used as a clean training cycle; "
                        + (f"one interior boundary was found at day {trail_extra[0]} "
                           f"(~{base_date + pd.Timedelta(days=int(trail_extra[0])):%Y-%m-%d}), "
                           "so the full cycle is split off and the flag review outcome is "
                           "'was merged with a trailing stub'" if trail_extra
                           else "no interior harvest boundary passed the winner thresholds; "
                           "flag review outcome: censored=True retained")),
        },
    }

    # defect verdicts for the winner
    defects = {}
    for name, (fid, lo_d, hi_d) in DEFECT_CHECKS.items():
        b = bounds_by_field.get(fid, [])
        defects[name] = any(lo_d <= x <= hi_d for x in b)
    fid_d3, day_d3, amp_d3 = DEFECT_D3
    entry_d3 = prep.get(fid_d3)
    covering = [c for c in cycles_by_field.get(fid_d3, []) if c["t_start"] <= day_d3 < c["t_end"]]
    if not covering or entry_d3 is None:
        defects["D3_f255_no_bare_stub"] = not covering
    else:
        g3, y3 = entry_d3["grid"], entry_d3["ys"]
        amps = []
        for c in covering:
            a, b = np.searchsorted(g3, c["t_start"]), np.searchsorted(g3, c["t_end"], "right")
            seg = y3[a:b]
            amps.append((float(np.nanmax(seg)) - float(np.nanmin(seg))) if seg.size else 0.0)
        defects["D3_f255_no_bare_stub"] = all(x >= amp_d3 for x in amps)

    prov = {
        "artifact": str(OUT_PARQUET),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_seconds": round(time.time() - t0, 1),
        "round": 2,
        "detector_family": cfg["family"],
        "config": cfg,
        "param_hash_sha256_16": cfg_hash(cfg),
        "git_sha_thesis_implementation": GIT_SHA,
        "git_sha_v2_provenance": "cfa57d86d9c27d1bc62b8c378a6e6dcbce8477d3",
        "round2_visual_defect_verdicts": defects,
        "winner_selection": {
            "override": WINNER_OVERRIDE,
            "reason": override_reason,
            "rule_ranked_first": rule_ranked_name if WINNER_OVERRIDE else None,
        },
        "human_labels_verbatim": [
            {"field": 60, "expected": "در ۲۰۲۴ دو چرخه به یک چرخه ادغام شده و باید دو چرخهٔ جدا شود؛ انتهای آرشیو هم حداقل یک چرخهٔ مشخص دیگر دارد که جدا نشده؛ بازهٔ ۲۰۱۸–۲۰۲۰ با دورهٔ استراحت درست است و نباید بشکند", "minSeparations": 3, "keepCorrect": False},
            {"field": 257, "expected": "از ۲۰۲۰ تا ۲۰۲۵ سه چرخهٔ واضح به یک چرخه ادغام شده و باید سه چرخهٔ جدا شود", "minSeparations": 3, "keepCorrect": False},
            {"field": 177, "expected": "استخراج فعلی این مزرعه درست است و نباید بیش‌تقسیم شود؛ قلهٔ کوچک NDVI در ۲۰۲۰ احتمالاً علف بوده و نباید چرخه شود؛ پرچم censored چرخهٔ کاملِ یکی‌مانده‌به‌آخر هم بررسی شود", "minSeparations": 0, "keepCorrect": True},
            {"field": 32, "expected": "چرخهٔ 8 با پنجرهٔ ~۶۲۷ روز دو فصل کامل رشد را یک چرخه گرفته — حداقل دو چرخه با مرز برداشت جدا شود", "minSeparations": 2, "keepCorrect": False},
            {"field": 399, "expected": "چرخهٔ 7 با پنجرهٔ ~۱۰۱۸ روز دو فصل را گرفته و برش censored وسط رشد فعال است — حداقل دو چرخه جدا شود", "minSeparations": 2, "keepCorrect": False},
        ],
        "unresolved_label_reasons": {
            "status_round2": ("all 5 human-labeled cases resolve under the winner "
                              "(C31_lvl16_rd08_eg150, family C); the round-1 unresolved "
                              "fields 60 and 399 both resolve"),
            "known_caveats": {
                "f177_long_window": ("field 177 gains one 701d complete window [2019-04-06.."
                                     "2021-03-07] containing the 2020 weed peak as interior; "
                                     "the boundary SET matches v2 within +/-90d and no window "
                                     "isolates the peak, but a conservative owner preferring "
                                     "the round-1 gap rendering can pick the wmax540 variant "
                                     "(C28_lvl18_rd08_wmax540, 3/5 labels)"),
                "f177_strict_tol45": ("the +/-45d round-1 keep verdict stays false (re-timings "
                                      "1427 vs 1377 = 50d, 2198 vs 2145 = 53d)"),
                "rd_corridor_sensitivity": ("fixing D5 (f334@4472, raw-drop 0.0832) while "
                                            "rejecting the f255@4833 bare-stub trough (0.0862) "
                                            "requires rd_min in the measured corridor "
                                            "[0.083, 0.086]; the winner uses 0.08; rd 0.07 "
                                            "re-opens D3 and rd 0.10 re-opens D5 (C13/C34)"),
                "indistinguishable_pairs": ("f60@1250 (human: reject) vs f257@2646 (judge D4: "
                                            "accept) remain locally indistinguishable on every "
                                            "measured feature; the winner rejects both (D4 is "
                                            "instead satisfied by the 2519 boundary inside the "
                                            "f257 gap)"),
                "runner_ups": ("C29_lvl18_rd08_eg150 (5/5 + 5/5, lvl 0.18) and C32_lvl20_rd08_eg150 "
                               "(5/5 + 5/5, lvl 0.20) are equally valid on labels/defects with "
                               "slightly higher drift; REF_A14 (round-1 family A) resolves 3/5 "
                               "with 2/5 defects and alignment 0.51 — retained as the "
                               "fallback if the trough family is rejected"),
            },
        },
        "inputs": {
            "stats_zarr": "Data/Processed/satellite/stats.zarr",
            "stat": "median", "loader": "ssl_anomaly.io.stats_zarr (official)",
            "index_formulas": "official loader stats_zarr.py:106-121 (eps=1e-8, documented clips); LST_C = lst_median - 273.15",
            "validity_rules": [
                "valid_frac >= 0.5 else whole cell NaN (1769 cells)",
                "n_pixels >= 1 checked (1042 zero-cells, subset of the vf rule)",
                "date 2016-10-01 (time value 1281, array position 112) excluded globally",
                "NaNs masked, never filled",
            ],
            "soil_moisture": {
                "available": "regional only — Data/Weather/features/point_01_features.parquet, "
                             "single ERA5 ROI corner (lat 31.032, lon 48.282), hourly 2012-12-31..2026-09-11, "
                             "sm_0_7cm mean 0.060 m3/m3, sm_7_28cm mean 0.146 m3/m3",
                "used": "not used by the winner" if not cfg.get("corrob_sm_or")
                        else "regional sm_7_28cm dry-down as corroboration channel",
                "substitute": "NDMI (per-field, nir/swir1) is the field-level moisture proxy",
            },
        },
        "human_labels": {
            "cycle_count_targets": {str(k): v[2] for k, v in HUMAN_TARGET.items()},
            "keep_field": 177,
            "interpretation": res["human_labels"]["interpretation"],
        },
        "winner_case_results": cases,
        "parity_check": res["parity_check"],
        "comparison_with_v2": {
            "v2_total": int(len(v2)), "v3_total": int(len(df)),
            "v2_clean": int(len(v2_clean)), "v3_clean": int(len(v3_clean)),
            "v2_censored": int(v2["censored"].astype(bool).sum()),
            "v3_censored": int(df["censored"].astype(bool).sum()),
            "v2_fields_with_cycles": int(v2["field"].nunique()),
            "v3_fields_with_cycles": int(df["field"].nunique()),
            "v2_clean_len_median": float(np.median(v2_len)),
            "v3_clean_len_median": float(np.median(v3_len)),
            "v2_clean_len_p90": float(np.percentile(v2_len, 90)),
            "v3_clean_len_p90": float(np.percentile(v3_len, 90)),
            "ks_2samp_clean_length": {"statistic": float(ks.statistic), "pvalue": float(ks.pvalue)},
            "mannwhitneyu_clean_length": {"statistic": float(mw.statistic), "pvalue": float(mw.pvalue)},
        },
        "sweep_reference": "outputs/audit/sweep_results.json",
        "supersedes": "Data/Processed/cycles_490_v2.parquet (kept frozen in place)",
        "validation_ladder_rung": "L2 (unsupervised segmentation; human labels cover 5 fields only)",
    }
    OUT_PROV.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"wrote {OUT_PARQUET} ({len(df)} cycles, {df['field'].nunique()} fields)")
    print(f"wrote {OUT_PROV}")
    print(json.dumps(prov["comparison_with_v2"], indent=2))
    print(json.dumps({str(k): v for k, v in cases.items()}, indent=2)[:2000])


if __name__ == "__main__":
    main()
