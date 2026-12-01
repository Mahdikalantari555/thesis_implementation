"""Main runner: feature build, detectors, controlled evaluation, report."""
from __future__ import annotations

import argparse, json, time, hashlib, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]  # /home/mahdi/RS/Thesis
PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))

import data, features, detectors, aggregate, viz  # noqa

SEEDS_DEFAULT = [42, 43, 44]


def git_sha():
    try:
        import subprocess
        out = subprocess.check_output(["git", "-C", str(ROOT / "thesis_implementation"), "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
        return out
    except Exception as e:
        raise RuntimeError(f"git_sha resolution failed: {e}")


def make_progress(path):
    f = open(path, "a", encoding="utf-8")
    return f


def load_blocks():
    import json as _j
    gj = ROOT / "Data/RoI/Farms.geojson"
    d = _j.load(open(gj))
    field_to_block = {int(f["properties"]["Farm"].split("-")[-1] if False else f["properties"]["Farm"]): f["properties"]["block"] for f in d["features"]}
    # map by Farm numeric id? Farms.geojson Farm like L08-01; cycles field is int. Need mapping.
    return field_to_block, d


def field_block_map():
    # cycles field ids are ints 1..490 matching Farms.geojson order (OGC_FID+1?) Check.
    import json as _j
    d = _j.load(open(ROOT / "Data/RoI/Farms.geojson"))
    # Build mapping from index (1-based) to block, using OGC_FID
    m = {}
    for f in d["features"]:
        fid = int(f["properties"]["OGC_FID"]) + 1  # 1-based field id
        m[fid] = f["properties"]["block"]
    return m, d


def spatial_test_fields(all_fields, seed, test_frac=0.30):
    fb, _ = field_block_map()
    blocks = sorted(set(fb[f] for f in all_fields if f in fb))
    # stratify by block prefix (L/R) for management; simple seeded choice of ~30% blocks
    rng = np.random.default_rng(seed)
    n_test_blocks = max(1, int(round(test_frac * len(blocks))))
    chosen = set(rng.choice(blocks, size=n_test_blocks, replace=False).tolist())
    test_fields = set(f for f in all_fields if fb.get(f) in chosen)
    return test_fields, chosen


def inject_anomalies(X, meta, rate, seed, ndvi_drop=0.15, lst_jump=4.0, phase_shift_bins=2):
    """Return labels (0/1) and modified X. Injection on deviation features:
    feature order [ndvi, ndmi, savi, lst_c]. meta must align with X rows."""
    rng = np.random.default_rng(seed)
    n = len(X)
    n_pos = max(1, int(rate * n))
    idx = rng.choice(n, size=n_pos, replace=False)
    X2 = X.copy()
    labels = np.zeros(n, dtype=int)
    labels[idx] = 1
    thirds = np.array_split(idx, 3)
    # NDVI drop
    X2[thirds[0], 0] -= ndvi_drop * 3
    X2[thirds[0], 2] -= ndvi_drop * 2
    # LST jump
    X2[thirds[1], 3] += lst_jump
    # phenological shift: replace features with those from phase_bin + phase_shift_bins (same field)
    phase_bins = meta["phase_bin"].to_numpy() if "phase_bin" in meta.columns else None
    fields = meta["field"].to_numpy() if "field" in meta.columns else None
    # build lookup from (field, phase_bin) -> row indices
    lookup = {}
    if phase_bins is not None and fields is not None:
        for i in range(n):
            lookup.setdefault((int(fields[i]), int(phase_bins[i])), []).append(i)
    for i in thirds[2]:
        if phase_bins is not None and fields is not None:
            key = (int(fields[i]), int(phase_bins[i]) + phase_shift_bins)
            cands = lookup.get(key, [])
            if cands:
                donor = int(rng.choice(cands))
                X2[i] = X[donor].copy()
                continue
        # fallback (should be rare): noise
        X2[i] += rng.normal(0, 2.0, size=X.shape[1])
    return X2, labels, idx


def eval_metrics(y_true, scores, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
    ap = float(average_precision_score(y_true, scores))
    try:
        roc = float(roc_auc_score(y_true, scores))
    except Exception:
        roc = float("nan")
    pred = (scores > threshold).astype(int)
    prec = float(precision_score(y_true, pred, zero_division=0))
    rec = float(recall_score(y_true, pred, zero_division=0))
    f1 = float(f1_score(y_true, pred, zero_division=0))
    return {"auc_pr": ap, "auc_roc": roc, "precision": prec, "recall": rec, "f1": f1}


def run_once(seed, smoke, full, out_dir):
    t0 = time.time()
    mode = "smoke" if smoke else "full"
    # load data
    d = data.load_stats()
    cycles = data.load_cycles(PKG / "working/cycles_490_v3.parquet")
    if smoke:
        keep_fields = d["fields"][:30]
        fmask = np.isin(d["fields"], keep_fields)
        for k in ("ndvi", "ndmi", "savi", "lst_c", "valid_frac"):
            d[k] = d[k][fmask]
        d["fields"] = d["fields"][fmask]
        cycles = cycles[cycles["field"].isin(keep_fields)].reset_index(drop=True)

    X, meta, fnames = features.compute_deviations(d, cycles)
    # spatial split
    all_fields = sorted(set(int(x) for x in meta["field"].unique()))
    test_fields, chosen_blocks = spatial_test_fields(all_fields, seed, test_frac=0.30)
    train_mask = ~meta["field"].isin(test_fields).to_numpy()
    test_mask = meta["field"].isin(test_fields).to_numpy()
    X_train = X[train_mask]
    X_test = X[test_mask]
    meta_test = meta[test_mask].reset_index(drop=True)

    det_list = detectors.make_detectors(seed=seed)
    results = {}
    for det in det_list:
        det.fit(X_train)
        scores_clean = det.score(X_test)
        # threshold from train
        train_scores = det.score(X_train)
        thr = float(np.percentile(train_scores, 95))
        X_inj, labels, inj_idx = inject_anomalies(X_test.copy(), meta_test, rate=0.10, seed=seed,
                                                  ndvi_drop=0.15, lst_jump=4.0, phase_shift_bins=2)
        scores_inj = det.score(X_inj)
        m = eval_metrics(labels, scores_inj, thr)
        m["threshold"] = thr
        m["n_test"] = int(len(X_test))
        m["n_train"] = int(len(X_train))
        m["n_injected"] = int(labels.sum())
        m["clean_score_mean"] = float(np.mean(scores_clean))
        m["clean_score_std"] = float(np.std(scores_clean))
        results[det.name] = m

    # field-level aggregation for isolation_forest
    iso = [x for x in det_list if x.name == "isolation_forest"][0]
    iso.fit(X_train)
    test_scores = iso.score(X_test)
    field_scores = aggregate.aggregate_to_field(test_scores, meta_test, method="max")
    fs_vals = np.array(list(field_scores.values()))
    viz.save_score_histogram(fs_vals, str(out_dir / f"field_scores_{mode}_seed{seed}.png"))

    # pixel arm (full only, fail-loud)
    pixel_arm_status = "deferred"
    pixel_note = ""
    if full:
        import rasterio
        from rasterio.mask import mask as rio_mask
        import geopandas as gpd
        scene = "NDVI_L8_L2SP_165039_2013-05-18_AOI.tif"
        tif = ROOT / "Data/Metric/products/NDVI" / scene
        farms = gpd.read_file(ROOT / "Data/RoI/Farms.geojson")
        with rasterio.open(tif) as src:
            farms_p = farms.to_crs(src.crs)
            from shapely.geometry import box
            rb = box(*src.bounds)
            overlap = [i for i, g in enumerate(farms_p.geometry) if g.intersects(rb)]
            pick = overlap[:3]
            geom = [farms_p.geometry.iloc[i] for i in pick]
            out_img, out_transform = rio_mask(src, geom, crop=True, all_touched=True)
        np.save(out_dir / "pixel_sample.npy", out_img)
        pixel_arm_status = "implemented"
        pixel_note = f"Processed {len(pick)} fields on scene {scene}; saved pixel_sample.npy (shape {list(out_img.shape)})"

    wall = time.time() - t0
    return {
        "seed": seed,
        "mode": mode,
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "date_range": [str(d["dates"][0].date()), str(d["dates"][-1].date())],
        "n_dates": int(len(d["dates"])),
        "n_fields": int(len(d["fields"])),
        "test_blocks": sorted(chosen_blocks),
        "wall_seconds": round(wall, 2),
        "metrics": results,
    }, pixel_arm_status, pixel_note


def run(smoke=False, full=False, resume=False, seeds=None, out=None):
    if seeds is None:
        seeds = [42]
    t0 = time.time()
    mode = "smoke" if smoke else "full"
    out_dir = Path(out) if out else (PKG / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"report_{mode}.json"
    progress_path = out_dir / f"progress_{mode}.jsonl"
    if progress_path.exists() and not (resume if False else False):
        progress_path.unlink()
    pf = make_progress(progress_path)

    per_seed = []
    pixel_status = "deferred"
    pixel_note = ""
    for s in seeds:
        print(f"=== seed {s} ===")
        r, ps, pn = run_once(s, smoke, full, out_dir)
        per_seed.append(r)
        pixel_status = ps
        pixel_note = pn
        pf.write(json.dumps({"seed": s, "stage": "done"}) + "\n"); pf.flush()

    # aggregate across seeds
    agg = {}
    det_names = list(per_seed[0]["metrics"].keys())
    for dn in det_names:
        aps = [r["metrics"][dn]["auc_pr"] for r in per_seed]
        aggs = {
            "auc_pr_mean": float(np.mean(aps)),
            "auc_pr_std": float(np.std(aps, ddof=1)) if len(aps) > 1 else 0.0,
            "auc_pr_values": [float(x) for x in aps],
        }
        # threshold mean
        thr = [r["metrics"][dn]["threshold"] for r in per_seed]
        aggs["threshold_mean"] = float(np.mean(thr))
        agg[dn] = aggs

    wall = time.time() - t0
    report = {
        "mode": mode,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "date_range": per_seed[0]["date_range"],
        "n_dates": per_seed[0]["n_dates"],
        "device": "cpu",
        "wall_seconds": round(wall, 2),
        "git_sha": git_sha(),
        "data_source": "Data/Processed/satellite/stats.zarr (median) + working/cycles_490_v3.parquet",
        "removed_dates": ["2016-10-01"],
        "per_seed": per_seed,
        "aggregate": agg,
        "threshold_rule": "score > 95th percentile of training scores => anomaly (train-only)",
        "pixel_arm": pixel_status,
        "pixel_note": pixel_note,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    pf.write(json.dumps({"stage": "done", "wall": wall, "report": str(report_path)}) + "\n")
    pf.close()
    print(f"DONE wall={wall:.1f}s report={report_path}")
    return report_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    if not (args.smoke or args.full):
        args.smoke = True
    if args.seeds:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [42] if (args.smoke) else SEEDS_DEFAULT
    run(smoke=args.smoke, full=args.full, resume=args.resume, seeds=seeds, out=args.out)


if __name__ == "__main__":
    main()
