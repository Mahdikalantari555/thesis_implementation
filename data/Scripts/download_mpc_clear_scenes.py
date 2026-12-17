"""Download cloud-free HLS (L30 + S30) and Sentinel-1 RTC scenes over an ROI.

Uses GeoDataEngine's own Planetary Computer fetchers: windowed Fmask reads for
the cloud screen, then windowed band clipping.  No whole scene is ever
downloaded.

Cloud rule (HLS only): a scene is downloaded IFF its ROI-clipped Fmask has
zero cloudy pixels (cloud | cloud-adjacent | cloud-shadow | fill/nodata all
absent) *and* the Fmask nodata fraction is 0 (full ROI coverage).  STAC
``eo:cloud_cover`` is deliberately not trusted (it is a whole-tile value and
disagrees with the ROI Fmask).

Sentinel-1 RTC is SAR: it has no cloud mask and is unaffected by clouds, so
every scene whose footprint covers the ROI is downloaded.  The HLS clear-date
list is written to ``clear_dates.json`` so you can subset S1 to those dates if
you want a strictly co-temporal clear-sky stack.

Output layout (under --out-dir):
  <product>/<date>_<item_id>/
      fmask.tif          (HLS only)
      <band>.tif         (blue green red nir08 swir16 swir22 [lwir11] | vv vh)
      MTL.json
  manifest.csv           one row per downloaded scene
  clear_dates.json       {L30: [..], S30: [..]}
  run_meta.json          provenance: ROI, sha256, dates, rule, counts, git sha
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, "/home/mahdi/RS/Projects/GeoDataEngine/src")

import geopandas as gpd
import numpy as np
from shapely.geometry import shape
from shapely.ops import unary_union
from tqdm import tqdm

from data_engine.io.compression import CompressionSettings, create_geotiff
from data_engine.io.planetary_computer_fetcher import (
    HLSL30Fetcher,
    HLSS30Fetcher,
    HLS_FMASK_NODATA,
    HLS_S30_RED_EDGE_BANDS,
    Sentinel1RtcPlanetaryComputerFetcher,
)
from data_engine.preprocess.cloud_mask import HlsFmaskMasker

THESIS = Path("/home/mahdi/RS/Thesis")
REPO = Path("/home/mahdi/RS/Thesis/thesis_implementation")  # git repo
DEFAULT_ROI = THESIS / "Data" / "RoI" / "Farms_subset.geojson"
DEFAULT_OUT = (
    THESIS / "Data" / "Processed" / "satellite" / "mpc_clear_farms_subset_2020_2023"
)
START, END = "2020-01-01", "2023-12-31"
WORKERS = 24
DOWNLOAD_WORKERS = 8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except subprocess.CalledProcessError:
        return "absent"


def screen_fmask(item, fetcher, bbox, epsg, masker):
    """Screen one scene using a shared fetcher. Returns (item, cf, nodata, arr, crs, transform) or raises."""
    signed = fetcher._sign_item(item)
    data, transform, crs, _nodata = fetcher._windowed_read(
        signed, "Fmask", bbox, epsg, is_fmask=True
    )
    arr = np.asarray(data)
    nodata_frac = float(np.count_nonzero(arr == 255) / arr.size)
    cf = float(masker.roi_cloud_fraction(arr))
    return item, cf, nodata_frac, arr, crs, transform


def load_roi(roi_path):
    roi = gpd.read_file(roi_path)
    geom = unary_union(roi.geometry)
    if geom.is_empty:
        raise SystemExit(f"ROI geometry is empty: {roi_path}")
    bbox = [float(v) for v in geom.bounds]
    return geom, bbox, roi_path


def fetch_clear_hls(product, fetcher_cls, geom, bbox, start, end, masker, limit=None,
                    cloud_limit=0.0, bands=None):
    fetcher = fetcher_cls(max_cloud_cover=100.0, max_roi_cloud_cover=0.0, bands=bands)
    items = fetcher._search_scenes_by_bbox(
        bbox, datetime.fromisoformat(start), datetime.fromisoformat(end), 0.0
    )
    covered = [it for it in items if shape(it.geometry).covers(geom)]
    if limit is not None:
        covered = covered[:limit]
    epsg = fetcher._get_utm_epsg(bbox)

    clear = []
    stats = {"searched": len(items), "covers_roi": len(covered),
             "nodata_issues": 0, "errors": 0}
    if covered:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {
                pool.submit(screen_fmask, it, fetcher, bbox, epsg, masker): it
                for it in covered
            }
            for future in tqdm(
                as_completed(futures), total=len(futures),
                desc=f"{product} Fmask screen", unit="scene", leave=False,
            ):
                try:
                    _it, cf, nd, arr, crs, transform = future.result()
                except Exception as exc:  # noqa: BLE001
                    stats["errors"] += 1
                    tqdm.write(f"  {product} screen error {futures[future].id}: {exc}")
                    continue
                if nd > 0:
                    stats["nodata_issues"] += 1
                    continue
                if cf <= cloud_limit:
                    signed = fetcher._sign_item(_it)
                    clear.append(
                        {
                            "item": _it,
                            "signed": signed,
                            "cf": cf,
                            "nodata": nd,
                            "cloud_limit": cloud_limit,
                            "fmask_data": arr,
                            "crs": crs,
                            "transform": transform,
                            "epsg": epsg,
                            "fetcher": fetcher,
                        }
                    )
    return fetcher, clear, stats


def expected_hls_bands(product, red_edge=False):
    base = (
        ["blue", "green", "red", "nir08", "swir16", "swir22", "lwir11"]
        if product == "L30"
        else ["blue", "green", "red", "nir08", "swir16", "swir22"]
    )
    if red_edge and product == "S30":
        base = base + list(HLS_S30_RED_EDGE_BANDS)
    return base


def retry_download(fn, *args, retries=3, delay=5, **kwargs):
    """Retry a download call on transient MPC 'Service is unavailable' errors."""
    import time as _time
    last_exc = None
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc)
            if "Service is unavailable" in msg or "503" in msg or "APIError" in type(exc).__name__:
                if attempt < retries - 1:
                    _time.sleep(delay * (attempt + 1))
                    continue
            raise
    raise last_exc


def scene_complete(scene_dir, product, red_edge=False):
    """True if the scene folder already has fmask.tif, all bands, and MTL.json."""
    if not scene_dir.is_dir():
        return False
    required = ["fmask.tif", "MTL.json"] + [f"{b}.tif" for b in expected_hls_bands(product, red_edge)]
    return all((scene_dir / name).is_file() and (scene_dir / name).stat().st_size > 0
               for name in required)


def download_hls_scene(entry, product, out_dir, settings, red_edge=False):
    """Screen-passed HLS scene -> write fmask + bands + MTL + sidecar. Returns manifest row or None."""
    item = entry["item"]
    scene_date = item.properties["datetime"][:10]
    tile = entry["fetcher"]._tile_from_item(item)
    scene_dir = out_dir / product / f"{scene_date}__{tile}__{item.id[:12]}"

    # Skip already-complete scenes: never redownload what's on disk.
    if scene_complete(scene_dir, product, red_edge):
        bands = [p.stem for p in scene_dir.glob("*.tif") if p.stem != "fmask"]
        return {
            "product": product,
            "date": scene_date,
            "item_id": item.id,
            "tile": tile,
            "cloud_fraction": entry["cf"],
            "cloud_limit": entry.get("cloud_limit"),
            "scene_dir": str(scene_dir),
            "bands": ",".join(sorted(bands)),
            "n_bands": len(bands),
            "skipped": True,
        }

    scene_dir.mkdir(parents=True, exist_ok=True)
    fetcher = entry["fetcher"]
    signed = entry["signed"]

    try:
        # Write the Fmask that gated the scene (avoid a second windowed read).
        create_geotiff(
            scene_dir / "fmask.tif",
            entry["fmask_data"],
            crs=entry["crs"],
            transform=entry["transform"],
            nodata=HLS_FMASK_NODATA,
            settings=settings,
        )

        downloaded = retry_download(
            fetcher.download_and_clip_bands,
            item,
            entry["bbox"],
            scene_dir,
            resolution=30.0,
            min_coverage_ratio=0.5,
            signed_item=signed,
            fmask_data=entry["fmask_data"],
            fmask_grid={
                "crs": entry["crs"],
                "transform": entry["transform"],
                "nodata": HLS_FMASK_NODATA,
            },
            mask_clouds=False,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001
        tqdm.write(f"  {product} download failed {item.id}: {exc}")
        # Clean up any partial/empty folder so re-runs don't see a stale scene.
        try:
            if scene_dir.is_dir() and not any(scene_dir.iterdir()):
                scene_dir.rmdir()
        except OSError:
            pass
        return None

    try:
        fetcher._create_mtl_metadata(item, scene_dir)
        fetcher._write_roi_sidecar(scene_dir, entry["geom"])
    except Exception as exc:  # noqa: BLE001
        tqdm.write(f"  {product} metadata failed {item.id}: {exc}")

    bands = [p.stem for p in scene_dir.glob("*.tif") if p.stem != "fmask"]
    return {
        "product": product,
        "date": scene_date,
        "item_id": item.id,
        "tile": tile,
        "cloud_fraction": entry["cf"],
        "cloud_limit": entry.get("cloud_limit"),
        "scene_dir": str(scene_dir),
        "bands": ",".join(sorted(bands)),
        "n_bands": len(bands),
        "skipped": False,
    }


def download_s1_scene(item, fetcher, out_dir, settings, geom, bbox):
    scene_date = item.properties["datetime"][:10]
    scene_dir = out_dir / "S1" / f"{scene_date}__{item.id[:12]}"

    # Skip already-complete scenes: never redownload what's on disk.
    if scene_dir.is_dir() and (scene_dir / "vv.tif").is_file() and \
       (scene_dir / "vh.tif").is_file() and (scene_dir / "MTL.json").is_file():
        bands = [p.stem for p in scene_dir.glob("*.tif")]
        return {
            "product": "S1",
            "date": scene_date,
            "item_id": item.id,
            "tile": None,
            "cloud_fraction": None,
            "cloud_limit": None,
            "scene_dir": str(scene_dir),
            "bands": ",".join(sorted(bands)),
            "n_bands": len(bands),
            "skipped": True,
        }

    scene_dir.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = retry_download(
            fetcher.download_and_clip_bands,
            item, bbox, scene_dir, resolution=10.0,
            min_coverage_ratio=0.5, settings=settings,
        )
    except Exception as exc:  # noqa: BLE001
        tqdm.write(f"  S1 download failed {item.id}: {exc}")
        try:
            if scene_dir.is_dir() and not any(scene_dir.iterdir()):
                scene_dir.rmdir()
        except OSError:
            pass
        return None
    try:
        fetcher._create_mtl_metadata(item, scene_dir)
        fetcher._write_roi_sidecar(scene_dir, geom)
    except Exception as exc:  # noqa: BLE001
        tqdm.write(f"  S1 metadata failed {item.id}: {exc}")
    bands = [p.stem for p in scene_dir.glob("*.tif")]
    return {
        "product": "S1",
        "date": scene_date,
        "item_id": item.id,
        "tile": None,
        "cloud_fraction": None,
        "cloud_limit": None,
        "scene_dir": str(scene_dir),
        "bands": ",".join(sorted(bands)),
        "n_bands": len(bands),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", type=Path, default=DEFAULT_ROI)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--products", default="l30,s30,s1",
                        help="comma list: l30,s30,s1")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap candidate scenes per product (smoke)")
    parser.add_argument("--smoke", action="store_true",
                        help="smoke mode: --limit 3 per product, quick validation")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--download-workers", type=int, default=DOWNLOAD_WORKERS)
    parser.add_argument(
        "--max-cloud-pixels", type=float, default=0.0,
        help="Max fraction (0-1) of ROI pixels allowed cloudy. 0 = strictly clear "
             "(default). Example: 0.10 accepts scenes with up to 10 %% cloudy pixels.",
    )
    parser.add_argument(
        "--s30-red-edge", action="store_true",
        help="Include Sentinel-2 red-edge bands (B05, B06, B07) and narrow-NIR (B8A) "
             "for S30 downloads. Increases per-scene size.",
    )
    args = parser.parse_args(argv)

    if not 0.0 <= args.max_cloud_pixels <= 1.0:
        raise SystemExit("--max-cloud-pixels must be in [0, 1]")

    if args.smoke:
        args.limit = 3
        print("SMOKE MODE: limiting to 3 candidate scenes per product")

    started = time.monotonic()
    geom, bbox, roi_path = load_roi(args.roi)
    roi_sha = sha256_file(roi_path)
    masker = HlsFmaskMasker()
    settings = CompressionSettings()  # geotiff, lossless

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for p in ("L30", "S30", "S1"):
        (args.out_dir / p).mkdir(parents=True, exist_ok=True)

    # Remove stale empty scene folders left by a previous interrupted run so
    # they are not mistaken for complete scenes on resume.
    for p in ("L30", "S30", "S1"):
        prod_dir = args.out_dir / p
        if prod_dir.is_dir():
            for scene_dir in prod_dir.iterdir():
                if scene_dir.is_dir() and not any(scene_dir.iterdir()):
                    try:
                        scene_dir.rmdir()
                    except OSError:
                        pass

    products = [p.strip().lower() for p in args.products.split(",") if p.strip()]
    manifest_rows = []
    clear_dates = {"L30": [], "S30": []}
    manifest_path = args.out_dir / "manifest.csv"

    # ---- HLS: search, screen, download ----
    for product, cls in (("L30", HLSL30Fetcher), ("S30", HLSS30Fetcher)):
        if product.lower() not in products:
            continue
        red_edge = args.s30_red_edge and product == "S30"
        bands = None
        if red_edge:
            bands = list(expected_hls_bands("S30", red_edge=True))
        fetcher, clear, stats = fetch_clear_hls(
            product, cls, geom, bbox, args.start, args.end, masker,
            limit=args.limit, cloud_limit=args.max_cloud_pixels, bands=bands,
        )
        print(
            f"[{product}] searched={stats['searched']} covers_roi={stats['covers_roi']} "
            f"clear(<= {args.max_cloud_pixels:.0%} cloudy)={len(clear)} "
            f"nodata_issues={stats['nodata_issues']} errors={stats['errors']}"
        )
        for entry in clear:
            entry["bbox"] = bbox
            entry["geom"] = geom
        # Download clear scenes (bounded concurrency).
        with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
            futures = {
                pool.submit(
                    download_hls_scene, e, product, args.out_dir, settings, red_edge
                ): e
                for e in clear
            }
            for future in tqdm(
                as_completed(futures), total=len(futures),
                desc=f"{product} download", unit="scene", leave=False,
            ):
                row = future.result()
                if row:
                    manifest_rows.append(row)
                    clear_dates[product].append(row["date"])

    # ---- S1 RTC: all scenes covering the ROI (SAR, no cloud mask) ----
    if "s1" in products:
        s1 = Sentinel1RtcPlanetaryComputerFetcher(
            collection="sentinel-1-rtc", bands=["vv", "vh"], resolution=10.0
        )
        s1_items = s1._search_scenes_by_bbox(
            bbox, datetime.fromisoformat(args.start), datetime.fromisoformat(args.end), 0.0
        )
        s1_covered = [it for it in s1_items if shape(it.geometry).covers(geom)]
        if args.limit is not None:
            s1_covered = s1_covered[: args.limit]
        print(f"[S1] searched={len(s1_items)} covers_roi={len(s1_covered)}")
        with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
            futures = {
                pool.submit(
                    download_s1_scene, it, s1, args.out_dir, settings, geom, bbox
                ): it
                for it in s1_covered
            }
            for future in tqdm(
                as_completed(futures), total=len(futures),
                desc="S1 download", unit="scene", leave=False,
            ):
                row = future.result()
                if row:
                    manifest_rows.append(row)

    # ---- Write manifests ----
    manifest_rows.sort(key=lambda r: (r["product"], r["date"], r["item_id"]))

    # Combine with any existing manifest for true resume support (dedupe by item_id).
    existing = {}
    if manifest_path.is_file():
        try:
            for old in csv.DictReader(manifest_path.open(newline="", encoding="utf-8")):
                existing[old["item_id"]] = old
        except Exception:
            pass
    for row in manifest_rows:
        existing[row["item_id"]] = row
    all_rows = sorted(existing.values(), key=lambda r: (r["product"], r["date"], r["item_id"]))

    fieldnames = ["product", "date", "item_id", "tile", "cloud_fraction",
                  "cloud_limit", "skipped", "scene_dir", "bands", "n_bands"]
    # Normalize every row to have all fieldnames (existing rows may lack
    # cloud_limit / skipped from an earlier run).
    norm_rows = []
    for r in all_rows:
        norm = {fn: r.get(fn, "") for fn in fieldnames}
        norm_rows.append(norm)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(norm_rows)

    # Rebuild clear_dates from what's actually on disk (covers skipped scenes too).
    clear_dates = {"L30": [], "S30": []}
    for product in ("L30", "S30"):
        red_edge = args.s30_red_edge and product == "S30"
        prod_dir = args.out_dir / product
        if prod_dir.is_dir():
            for scene_dir in prod_dir.iterdir():
                if scene_dir.is_dir() and scene_complete(scene_dir, product, red_edge):
                    # date is the first token of the folder name: YYYY-MM-DD__...
                    clear_dates[product].append(scene_dir.name.split("__")[0])
        clear_dates[product] = sorted(set(clear_dates[product]))
    (args.out_dir / "clear_dates.json").write_text(
        json.dumps(clear_dates, indent=2), encoding="utf-8"
    )

    run_meta = {
        "roi": {"path": str(roi_path), "sha256": roi_sha, "bbox_wgs84": bbox},
        "date_range": {"start": args.start, "end": args.end},
        "cloud_rule": (
            "HLS: HlsFmaskMasker roi_cloud_fraction on ROI-clipped Fmask <= "
            f"{args.max_cloud_pixels:.0%} AND Fmask nodata == 0 (footprint covers "
            "ROI). STAC eo:cloud_cover not used. S1: SAR, no cloud mask; all scenes "
            "covering ROI downloaded."
        ),
        "products": products,
        "s30_red_edge": bool(args.s30_red_edge and "s30" in products),
        "scenes_downloaded": len(manifest_rows),
        "by_product": {p: sum(1 for r in manifest_rows if r["product"] == p) for p in ("L30", "S30", "S1")},
        "clear_dates": {k: len(v) for k, v in clear_dates.items()},
        "clear_dates_by_product": clear_dates,
        "git_sha": git_sha(),
        "wall_time_s": round(time.monotonic() - started, 3),
        "outputs": {
            "manifest": str(manifest_path),
            "clear_dates": str(args.out_dir / "clear_dates.json"),
        },
    }
    (args.out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2), encoding="utf-8"
    )

    print(
        f"DONE downloaded={len(manifest_rows)} scenes "
        f"(L30={run_meta['by_product']['L30']} S30={run_meta['by_product']['S30']} "
        f"S1={run_meta['by_product']['S1']}) "
        f"clear_dates L30={len(clear_dates['L30'])} S30={len(clear_dates['S30'])} "
        f"out={args.out_dir} wall={run_meta['wall_time_s']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
