"""Build a clipped HLS L30/S30 zarr over the 32-farm subset extent.

The clip is a single **rectangular extent**, not a polygon mask: the bounding
box of all 32 ``Farms_subset.geojson`` polygons (which covers the gaps between
farm boundaries) is expanded by ``--buffer-pixels`` (default 7) HLS pixels on
every side, then snapped outwards to the canonical 30 m grid.

Source values are stored verbatim: surface reflectance / brightness-temperature
arrays are already scaled in the source GeoTIFFs (``MTL.json: sr_scale``) and
Fmask is stored as the raw bit-packed uint8.  NaN is never filled.  Scenes whose
source grid is the alternate 29.9055 m spacing are nearest-neighbour resampled
onto the canonical 30 m grid, so every stored reflectance value is copied from
a real source pixel (no interpolation, no synthesized values).

Output layout (zarr v2)::

    hls_farms_subset_2020_2025.zarr/
      attrs: roi path + sha256, buffered bbox, grid, provenance
      L30/  data(time, band, y, x) float32, fmask(time, y, x) uint8,
            x/y/time/bands coords, dates, item_id, cloud_fraction,
            source_dir, scene_res, resampled_to_grid, status
      S30/  same, with the S30 band set

Usage (geo env)::

    python -X utf8 scripts/build_hls_farms_zarr.py --smoke 3 \
        --out .tmp/hls_zarr_smoke.zarr
    python -X utf8 scripts/build_hls_farms_zarr.py --resume
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import zarr
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window
from tqdm import tqdm

DATA = Path("/home/mahdi/RS/Thesis/Data")
SRC_DEFAULT = DATA / "mpc_clear_farms_subset_2020_2025"
ROI_DEFAULT = DATA / "RoI" / "Farms_subset.geojson"
OUT_DEFAULT = DATA / "Processed" / "satellite" / "hls_farms_subset_2020_2025.zarr"
MANIFEST = "manifest.csv"

BANDS: dict[str, tuple[str, ...]] = {
    "L30": ("blue", "green", "red", "nir08", "swir16", "swir22", "lwir11"),
    "S30": ("blue", "green", "red", "nir08", "nir08a", "rededge05",
            "rededge06", "rededge07", "swir16", "swir22"),
}
CANON_RES = 30.0
FMASK_NODATA = 255
ZARR_FORMAT = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[1], text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "absent"


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    return value


def load_manifest(src: Path) -> dict[tuple[str, str], dict[str, str]]:
    path = src / MANIFEST
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        rows = csv.DictReader(handle)
        return {(r["product"], r["date"]): r for r in rows}


def find_scenes(src: Path, product: str, limit: int | None) -> list[dict[str, Any]]:
    """Sorted scene descriptors for one product (no silent band fallback)."""
    scenes = []
    for d in sorted((src / product).iterdir()):
        if not d.is_dir() or len(d.name) < 10 or d.name[4] != "-":
            continue
        date = d.name[:10]
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            continue
        mtl_path = d / "MTL.json"
        if not mtl_path.exists():
            raise RuntimeError(f"{product}/{d.name}: MTL.json missing")
        mtl = json.loads(mtl_path.read_text())
        item_id = str(mtl.get("item_id") or "absent")
        bands = BANDS[product]
        missing = [b for b in (*bands, "fmask") if not (d / f"{b}.tif").exists()]
        if missing:
            raise RuntimeError(f"{product}/{d.name}: missing bands {missing}")
        scenes.append({
            "date": date, "dir": d, "item_id": item_id,
            "product": product, "mtl": mtl,
        })
    scenes.sort(key=lambda s: (s["date"], s["item_id"]))
    if limit is not None:
        scenes = scenes[:limit]
    if not scenes:
        raise RuntimeError(f"No scenes found under {src / product}")
    return scenes


def canonical_grid(src: Path) -> Affine:
    """Origin/res from a 30 m reference scene; fail if origins disagree."""
    ref = None
    for product in ("L30", "S30"):
        for d in sorted((src / product).iterdir()):
            if not d.is_dir():
                continue
            with rasterio.open(d / "blue.tif") as r:
                if abs(r.res[0] - CANON_RES) < 1e-6:
                    ref = r.transform
                    break
        if ref is not None:
            break
    if ref is None:
        raise RuntimeError("No 30 m reference scene found in source archive")
    for product in ("L30", "S30"):
        for d in sorted((src / product).iterdir()):
            if not d.is_dir():
                continue
            with rasterio.open(d / "blue.tif") as r:
                if abs(r.transform.c - ref.c) > 1e-6 or abs(r.transform.f - ref.f) > 1e-6:
                    raise RuntimeError(
                        f"{d}: origin {r.transform.c, r.transform.f} differs from "
                        f"canonical {(ref.c, ref.f)} — one grid cannot cover all scenes"
                    )
    return ref


def crop_window(roi: Path, ref: Affine, buffer_px: int) -> dict[str, Any]:
    """Single bbox covering all farms (gaps included) + buffer, snapped to grid."""
    import geopandas as gpd

    gdf = gpd.read_file(roi)
    if gdf.empty:
        raise RuntimeError(f"Empty ROI: {roi}")
    if gdf.crs is None:
        raise RuntimeError(f"{roi} has no CRS")
    b = transform_bounds(gdf.crs, "EPSG:32639", *gdf.total_bounds)
    farm_bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
    buf_m = buffer_px * CANON_RES
    buffered = (farm_bbox[0] - buf_m, farm_bbox[1] - buf_m,
                farm_bbox[2] + buf_m, farm_bbox[3] + buf_m)
    c0 = math.floor((buffered[0] - ref.c) / CANON_RES)
    c1 = math.ceil((buffered[2] - ref.c) / CANON_RES)
    r0 = math.floor((ref.f - buffered[3]) / CANON_RES)
    r1 = math.ceil((ref.f - buffered[1]) / CANON_RES)
    if c0 < 0 or r0 < 0:
        raise RuntimeError(f"Crop window starts outside source grid: {(r0, c0)}")
    dst = from_origin(ref.c + c0 * CANON_RES, ref.f - r0 * CANON_RES,
                      CANON_RES, CANON_RES)
    out_bounds = (dst.c, dst.f + dst.e * (r1 - r0),
                  dst.c + dst.a * (c1 - c0), dst.f)
    margins = {
        "left_px": (farm_bbox[0] - out_bounds[0]) / CANON_RES,
        "bottom_px": (farm_bbox[1] - out_bounds[1]) / CANON_RES,
        "right_px": (out_bounds[2] - farm_bbox[2]) / CANON_RES,
        "top_px": (out_bounds[3] - farm_bbox[3]) / CANON_RES,
    }
    if min(margins.values()) < buffer_px - 1e-6:
        raise RuntimeError(f"Grid-snapped margins {margins} < requested {buffer_px} px")
    return {
        "roi": str(roi), "crs": "EPSG:32639", "farm_bbox": farm_bbox,
        "buffer_px": buffer_px, "buffer_m": buf_m,
        "buffered_bbox": buffered, "window": {"row0": r0, "row1": r1,
                                              "col0": c0, "col1": c1},
        "shape": [r1 - r0, c1 - c0],
        "transform": [dst.a, dst.b, dst.c, dst.d, dst.e, dst.f],
        "out_bounds": out_bounds, "margins_px": margins,
    }


def read_band(path: Path, grid: dict[str, Any], dst_arr: np.ndarray,
              ref: Affine) -> bool:
    """Copy one band onto the canonical window. Returns True if resampled."""
    tr = Affine(*grid["transform"])
    r0, r1 = grid["window"]["row0"], grid["window"]["row1"]
    c0, c1 = grid["window"]["col0"], grid["window"]["col1"]
    with rasterio.open(path) as r:
        exact = (abs(r.res[0] - CANON_RES) < 1e-6
                 and abs(r.res[1] - CANON_RES) < 1e-6
                 and abs(r.transform.c - ref.c) < 1e-6
                 and abs(r.transform.f - ref.f) < 1e-6)
        if exact:
            arr = r.read(1, window=Window(c0, r0, c1 - c0, r1 - r0),
                         boundless=False)
            if arr.shape != dst_arr.shape:
                raise RuntimeError(f"{path}: window read shape {arr.shape} != {dst_arr.shape}")
            dst_arr[...] = arr
            return False
        reproject(
            r.read(1), dst_arr,
            src_transform=r.transform, src_crs=r.crs,
            dst_transform=tr, dst_crs=r.crs,
            src_nodata=r.nodata, dst_nodata=r.nodata,
            resampling=Resampling.nearest,
        )
        return True


def create_group(z: zarr.Group, product: str, n: int, grid: dict[str, Any],
                 meta: dict[str, Any], compressor: Any) -> zarr.Group:
    h, w = grid["shape"]
    bands = list(BANDS[product])
    g = z.create_group(product)

    def put(name: str, shape: tuple[int, ...], dtype: Any, dims: list[str],
            **kwargs: Any) -> None:
        a = g.create_array(name, shape=shape, dtype=dtype, **kwargs)
        a.attrs["_ARRAY_DIMENSIONS"] = dims

    put("data", (n, len(bands), h, w), "float32",
        ["time", "band", "y", "x"], chunks=(1, len(bands), h, w),
        compressor=compressor, fill_value=np.nan)
    put("fmask", (n, h, w), "uint8", ["time", "y", "x"],
        chunks=(1, h, w), compressor=compressor, fill_value=FMASK_NODATA)
    tr = Affine(*grid["transform"])
    x = tr.c + (np.arange(w) + 0.5) * tr.a
    y = tr.f + (np.arange(h) + 0.5) * tr.e
    coords = (("x", x, ["x"]), ("y", y, ["y"]),
              ("bands", np.array(bands, dtype="<U12"), ["band"]),
              ("time", np.full(n, np.datetime64("NaT"), dtype="datetime64[D]"),
               ["time"]))
    for name, arr, dims in coords:
        a = g.create_array(name, shape=arr.shape, dtype=arr.dtype)
        a[:] = arr
        a.attrs["_ARRAY_DIMENSIONS"] = dims
    for name, dtype, fill in (("dates", "<U10", ""), ("item_id", "<U96", ""),
                              ("source_dir", "<U200", "")):
        put(name, (n,), dtype, ["time"], fill_value=fill)
    for name in ("cloud_fraction", "scene_res"):
        put(name, (n,), "float32", ["time"], fill_value=np.nan)
    for name in ("resampled_to_grid", "status"):
        put(name, (n,), "uint8", ["time"], fill_value=0)
    g.attrs.update(jsonable({
        "description": (
            "HLS surface reflectance (already scaled in source GeoTIFFs; no "
            "rescaling applied) and raw bit-packed Fmask, clipped to the farm "
            "extent + buffer. NaN is preserved, never filled."
        ),
        "bands": bands,
        "band_note": {
            "lwir11": "L30 thermal band, stored verbatim (no unit conversion applied)",
            "nir08a": "S30 narrow NIR band",
            "rededge05/06/07": "S30 red-edge bands",
        },
        "fmask_nodata": FMASK_NODATA,
        "grid": grid,
        "source_product": product,
        "provenance": meta,
        "dimensions": {"data": ["time", "band", "y", "x"],
                       "fmask": ["time", "y", "x"]},
    }))
    return g


def group_complete(g: zarr.Group, scenes: list[dict[str, Any]]) -> bool:
    h, w = (int(v) for v in g.attrs["grid"]["shape"])
    expected = {
        "data": (len(scenes), len(BANDS[g.attrs["source_product"]]), h, w),
        "fmask": (len(scenes), h, w),
        "dates": (len(scenes),), "status": (len(scenes),),
    }
    if any(tuple(g[k].shape) != v for k, v in expected.items()):
        return False
    status = np.asarray(g["status"][:])
    ids = np.asarray(g["item_id"][:])
    return bool(np.all(status == 1) and
                all(ids[i] == s["item_id"] for i, s in enumerate(scenes)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=SRC_DEFAULT)
    ap.add_argument("--roi", type=Path, default=ROI_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--buffer-pixels", type=int, default=7)
    ap.add_argument("--smoke", type=int, default=None,
                    help="limit to N scenes per product (quick validation)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    started = time.monotonic()
    from numcodecs import Blosc
    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.SHUFFLE)

    ref = canonical_grid(args.src)
    grid = crop_window(args.roi, ref, args.buffer_pixels)
    manifest = load_manifest(args.src)
    meta = {
        "source_root": str(args.src),
        "roi": str(args.roi),
        "roi_sha256": sha256_file(args.roi),
        "manifest": str(args.src / MANIFEST),
        "canonical_res_m": CANON_RES,
        "grid_origin": [ref.c, ref.f],
        "clip_rule": (
            "single bounding box of all farm polygons (gaps between boundaries "
            "included), buffered outward by N pixels, snapped outwards to grid"
        ),
        "value_rule": "verbatim from GeoTIFF; no scaling; NaN preserved",
        "resampling": "nearest neighbour only where source grid differs from canonical",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha(),
    }

    scenes: dict[str, list[dict[str, Any]]] = {
        p: find_scenes(args.src, p, args.smoke) for p in ("L30", "S30")
    }
    all_dates = sorted(s["date"] for p in scenes.values() for s in p)
    meta["date_range"] = [all_dates[0], all_dates[-1]]
    meta["n_scenes"] = {p: len(v) for p, v in scenes.items()}

    mode = "w" if (args.overwrite or not args.out.exists()) else "a"
    if mode == "a" and not args.resume:
        raise RuntimeError(f"{args.out} exists; use --resume or --overwrite")
    z = zarr.open_group(str(args.out), mode=mode, zarr_format=ZARR_FORMAT)
    z.attrs.update(jsonable({"title": "HLS L30/S30 clipped to farms subset extent",
                             "config": meta, "grid": grid}))

    progress_path = args.out / ".progress.jsonl"
    progress = progress_path.open("a" if args.resume else "w")
    try:
        for product, items in scenes.items():
            if args.resume and product in z and group_complete(z[product], items):
                print(f"[{product}] complete, skipping {len(items)} scenes")
                continue
            g = (z[product] if product in z else
                 create_group(z, product, len(items), grid, meta, compressor))
            if g["data"].shape[0] != len(items):
                raise RuntimeError(
                    f"{product}: existing store has {g['data'].shape[0]} scenes, "
                    f"source has {len(items)}; use --overwrite"
                )
            bands = list(BANDS[product])
            status = np.asarray(g["status"][:])
            t0 = time.monotonic()
            for i, scene in enumerate(tqdm(items, desc=product, unit="scene")):
                if args.resume and status[i] == 1 and g["item_id"][i] == scene["item_id"]:
                    continue
                d = scene["dir"]
                arr = np.full((len(bands), *grid["shape"]), np.nan, dtype=np.float32)
                resampled = False
                with rasterio.Env():
                    for bi, band in enumerate(bands):
                        resampled |= read_band(
                            d / f"{band}.tif", grid, arr[bi], ref,
                        )
                    fmask = np.full(grid["shape"], FMASK_NODATA, dtype=np.uint8)
                    resampled |= read_band(
                        d / "fmask.tif", grid, fmask, ref,
                    )
                if not np.all(np.isfinite(arr)):
                    nan_n = int(np.count_nonzero(~np.isfinite(arr)))
                    tqdm.write(f"  {product} {scene['date']}: {nan_n} non-finite "
                               f"reflectance values preserved as NaN")
                g["data"][i] = arr
                g["fmask"][i] = fmask
                g["dates"][i] = scene["date"]
                g["time"][i] = np.datetime64(scene["date"], "D")
                g["item_id"][i] = scene["item_id"]
                g["source_dir"][i] = str(d.relative_to(args.src.parent))
                row = manifest.get((product, scene["date"]), {})
                g["cloud_fraction"][i] = float(row.get("cloud_fraction", np.nan))
                with rasterio.open(d / "blue.tif") as r:
                    g["scene_res"][i] = float(r.res[0])
                g["resampled_to_grid"][i] = int(resampled)
                g["status"][i] = 1
                progress.write(json.dumps(jsonable({
                    "product": product, "date": scene["date"],
                    "item_id": scene["item_id"], "bands": bands,
                    "shape": list(arr.shape), "resampled": bool(resampled),
                    "status": "written",
                })) + "\n")
                progress.flush()
            elapsed = time.monotonic() - t0
            print(f"[{product}] wrote {len(items)} scenes in {elapsed:.1f}s "
                  f"to {args.out / product}")
    finally:
        progress.close()

    report = {
        "config": jsonable(meta), "grid": jsonable(grid),
        "counts": {p: int(np.count_nonzero(np.asarray(z[p]["status"][:]) == 1))
                   for p in scenes},
        "resampled_scenes": {
            p: int(np.count_nonzero(np.asarray(z[p]["resampled_to_grid"][:]) == 1))
            for p in scenes
        },
        "wall_seconds": round(time.monotonic() - started, 2),
        "output": str(args.out),
    }
    (args.out / ".build_report.json").write_text(json.dumps(report, indent=2))
    zarr.consolidate_metadata(str(args.out))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
