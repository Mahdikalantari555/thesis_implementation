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

SEED = 42
np.random.seed(SEED)


def git_sha():
    try:
        import subprocess
        out = subprocess.check_output(["git", "-C", str(ROOT / "thesis_implementation"), "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
        return out
    except Exception:
        return "absent"


def make_progress(path):
    f = open(path, "a", encoding="utf-8")
    return f


def inject_anomalies(X, rate, seed, ndvi_drop=0.15, lst_jump=4.0):
    """Return labels (0/1) and modified X for a subset. Injection on deviation features:
    feature order [ndvi, ndmi, savi, lst_c]."""
    rng = np.random.default_rng(seed)
    n = len(X)
    n_pos = max(1, int(rate * n))
    idx = rng.choice(n, size=n_pos, replace=False)
    X2 = X.copy()
    labels = np.zeros(n, dtype=int)
    labels[idx] = 1
    # split positions into three anomaly types
    thirds = np.array_split(idx, 3)
    # NDVI drop
    X2[thirds[0], 0] -= ndvi_drop * 3  # deviation units
    X2[thirds[0], 2] -= ndvi_drop * 2
    # LST jump
    X2[thirds[1], 3] += lst_jump  # deviation units (std)
    # phenological shift: swap with a random other phase -> approximate by adding noise to all
    X2[thirds[2]] += rng.normal(0, 2.0, size=(len(thirds[2]), X.shape[1]))
    return X2, labels, idx


def eval_auc(y_true, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score
    ap = average_precision_score(y_true, scores)
    try:
        roc = roc_auc_score(y_true, scores)
    except Exception:
        roc = float("nan")
    return float(ap), float(roc)


def run(smoke=False, full=False, resume=False, seed=SEED, out=None):
    t0 = time.time()
    mode = "smoke" if smoke else "full"
    out_dir = PKG / "outputs"
    out_dir.mkdir(exist_ok=True)
    report_path = out_dir / f"report_{mode}.json"
    progress_path = out_dir / f"progress_{mode}.jsonl"
    # resume: if exists, load and skip? We'll just overwrite progress append.
    if resume and report_path.exists():
        print("Resume: existing report found, will recompute (no checkpoint granularity).")

    # clear progress
    if progress_path.exists() and not resume:
        progress_path.unlink()
    pf = make_progress(progress_path)

    # load data
    print("Loading stats.zarr ...")
    d = data.load_stats()
    cycles = data.load_cycles(PKG / "working/cycles_490_v3.parquet")
    print("dates", len(d["dates"]), "fields", len(d["fields"]))

    if smoke:
        # subset fields first 30
        keep_fields = d["fields"][:30]
        fmask = np.isin(d["fields"], keep_fields)
        for k in ("ndvi", "ndmi", "savi", "lst_c", "valid_frac"):
            d[k] = d[k][fmask]
        d["fields"] = d["fields"][fmask]
        cycles = cycles[cycles["field"].isin(keep_fields)].reset_index(drop=True)

    pf.write(json.dumps({"stage": "data_loaded", "t": time.time()-t0}) + "\n"); pf.flush()

    # features
    print("Computing phase-aware deviations ...")
    X, meta, fnames = features.compute_deviations(d, cycles)
    print("X shape", X.shape)
    pf.write(json.dumps({"stage": "features", "n": len(X)}) + "\n"); pf.flush()

    # B0 raw features
    Xb0, meta0, _ = features.zscore_magnitude_features(d)

    # split fields into train/test for eval
    fields = np.unique(meta["field"].to_numpy())
    rng = np.random.default_rng(seed)
    n_test = max(1, int(0.3 * len(fields)))
    test_fields = set(rng.choice(fields, size=n_test, replace=False).tolist())
    train_mask = ~meta["field"].isin(test_fields).to_numpy()
    test_mask = meta["field"].isin(test_fields).to_numpy()

    X_train = X[train_mask]
    X_test = X[test_mask]
    meta_test = meta[test_mask].reset_index(drop=True)

    # fit detectors on train
    det_list = detectors.make_detectors(seed=seed)
    results = {}
    tqdm_bar = tqdm(det_list, desc="detectors")
    for det in tqdm_bar:
        det.fit(X_train)
        # score test
        scores_clean = det.score(X_test)
        # inject
        X_inj, labels, inj_idx = inject_anomalies(X_test.copy(), rate=0.10, seed=seed)
        scores_inj = det.score(X_inj)
        # For AUC, use scores_inj vs labels
        ap, roc = eval_auc(labels, scores_inj)
        results[det.name] = {"auc_pr": ap, "auc_roc": roc, "n_test": int(len(X_test)),
                             "n_injected": int(labels.sum())}
        pf.write(json.dumps({"detector": det.name, "auc_pr": ap, "auc_roc": roc}) + "\n"); pf.flush()
        tqdm_bar.set_postfix({det.name: f"AP={ap:.3f}"})

    # field-level aggregation for main detector (isolation_forest): refit on all? use test scores
    iso = [x for x in det_list if x.name == "isolation_forest"][0]
    iso.fit(X_train)
    test_scores = iso.score(X_test)
    field_scores = aggregate.aggregate_to_field(test_scores, meta_test, method="max")
    fs_vals = np.array(list(field_scores.values()))
    viz.save_score_histogram(fs_vals, str(out_dir / f"field_scores_{mode}.png"))

    # pixel arm (full only, best-effort, time-budgeted)
    pixel_arm_status = "deferred"
    pixel_note = ""
    if full:
        try:
            import time as _t
            ps = _t.time()
            # attempt small sample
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
            elapsed = _t.time() - ps
            pixel_arm_status = "implemented"
            pixel_note = f"Processed {len(pick)} fields on scene {scene} in {elapsed:.1f}s; saved pixel_sample.npy (shape {list(out_img.shape)})"
        except Exception as e:
            pixel_arm_status = "deferred"
            pixel_note = f"Pixel arm not run: {repr(e)}"

    # report
    wall = time.time() - t0
    report = {
        "mode": mode,
        "n_samples": int(len(X)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "date_range": [str(d["dates"][0].date()), str(d["dates"][-1].date())],
        "n_dates": int(len(d["dates"])),
        "n_fields": int(len(d["fields"])),
        "seed": seed,
        "device": "cpu",
        "wall_seconds": round(wall, 2),
        "git_sha": git_sha(),
        "data_source": "Data/Processed/satellite/stats.zarr (median) + working/cycles_490_v3.parquet",
        "removed_dates": ["2016-10-01"],
        "metrics": results,
        "threshold_rule": "score > 95th percentile of training scores => anomaly",
        "pixel_arm": pixel_arm_status,
        "pixel_note": pixel_note,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    pf.write(json.dumps({"stage": "done", "wall": wall, "report": str(report_path)}) + "\n")
    pf.close()
    print(f"DONE wall={wall:.1f}s report={report_path}")
    return report_path, pixel_arm_status, pixel_note


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    if not (args.smoke or args.full):
        args.smoke = True
    run(smoke=args.smoke, full=args.full, resume=args.resume, seed=args.seed, out=args.out)


if __name__ == "__main__":
    main()