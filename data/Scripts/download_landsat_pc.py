"""Standalone Landsat scene downloader (Microsoft Planetary Computer).

Scene-by-scene sequential processing with parallel band download.
Pre-checks coverage with red band before downloading rest.

& 'D:\Dev\Miniforge3\envs\geo\python.exe' 'D:\RS\Thesis\Data\Scripts\download_landsat_pc.py' --roi 'D:\RS\Thesis\Data\RoI\Extent.geojson' --output 'D:\RS\Thesis\Data\RoI\test2' --start-date 2013-12-21 --end-date 2013-12-31 --max-cloud 90 --min-coverage 0.95               
"""

import argparse
import gc
import json
import logging
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from pystac_client import Client
from shapely.geometry import box, shape
from shapely.ops import transform as shapely_transform, unary_union

logger = logging.getLogger("download_landsat_pc")

STAC_API_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"

BAND_MAPPING = {
    "blue": "blue", "green": "green", "red": "red", "nir08": "nir08",
    "swir16": "swir16", "swir22": "swir22", "lwir11": "lwir11", "qa_pixel": "qa_pixel",
}
DEFAULT_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22", "lwir11", "qa_pixel"]
PLATFORMS = ("landsat-8", "landsat-9")
MTL_ASSET_CANDIDATES = ("mtl.json", "mtl.txt", "mtl.xml")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Download Landsat scenes from PC.")
    p.add_argument("--roi", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--start-date", required=True)
    p.add_argument("--end-date", required=True)
    p.add_argument("--max-cloud", type=float, default=50.0)
    p.add_argument("--min-coverage", type=float, default=0.95)
    p.add_argument("--resolution", type=float, default=30.0)
    p.add_argument("--bands", default=",".join(DEFAULT_BANDS))
    p.add_argument("--source-crs", default="EPSG:4326")
    p.add_argument("--limit", type=int, default=0, help="Max STAC items (0=unlimited).")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--band-workers", type=int, default=6, help="Parallel bands per scene.")
    return p.parse_args(argv)


def load_roi_bbox(roi_path, source_crs):
    with open(roi_path) as f:
        roi = json.load(f)
    gtype = (roi.get("type") or "").lower()
    if gtype == "featurecollection":
        geoms = [shape(ft["geometry"]) for ft in roi.get("features", []) if ft.get("geometry")]
        geom = unary_union(geoms) if len(geoms) > 1 else geoms[0]
    elif gtype == "feature":
        geom = shape(roi["geometry"])
    else:
        geom = shape(roi)
    if geom.is_empty:
        raise ValueError("ROI geometry is empty")
    if source_crs.upper() != "EPSG:4326":
        transformer = Transformer.from_crs(source_crs, "EPSG:4326", always_xy=True)
        geom = shapely_transform(transformer.transform, geom)
    return list(geom.bounds)


def normalize_dates(start, end):
    s = datetime.fromisoformat(start)
    e = datetime.fromisoformat(end)
    if e.time() == datetime.min.time():
        e = e + timedelta(days=1) - timedelta(seconds=1)
    if s > e:
        raise ValueError("start-date is after end-date")
    return s, e


def utm_epsg_for_bbox(bbox):
    lon_c = (bbox[0] + bbox[2]) / 2
    lat_c = (bbox[1] + bbox[3]) / 2
    zone = int((lon_c + 180) / 6) + 1
    return (32600 if lat_c >= 0 else 32700) + zone


def cloud_of(props):
    for key in ("eo:cloud_cover", "cloud_cover"):
        val = props.get(key)
        if val is not None:
            return float(val)
    return 0.0


def search_items(client, bbox, start, end, limit):
    search = client.search(
        collections=[COLLECTION], bbox=bbox,
        datetime=f"{start.isoformat()}/{end.isoformat()}",
        limit=limit if limit > 0 else None,
    )
    return list(search.items())


def filter_items(items, bbox, max_cloud):
    roi_box = box(*bbox)
    kept = []
    for item in items:
        try:
            footprint = shape(item.geometry)
        except Exception:
            continue
        if not roi_box.intersects(footprint):
            continue
        platform = (item.properties.get("platform") or "").lower()
        if platform and platform not in PLATFORMS:
            continue
        if cloud_of(item.properties) > max_cloud:
            continue
        kept.append(item)
    kept.sort(key=lambda it: it.datetime or datetime.max)
    return kept


def scene_dir_name(item):
    dt = item.datetime.strftime("%Y%m%d") if item.datetime else "unknown"
    path = item.properties.get("landsat:wrs_path", "xxx")
    row = item.properties.get("landsat:wrs_row", "xxx")
    return f"landsat_{dt}_{path}_{row}"


def download_real_mtl_asset(signed_item, scene_dir):
    for asset_key, asset in signed_item.assets.items():
        if asset_key.lower() in MTL_ASSET_CANDIDATES:
            dest = scene_dir / asset_key
            if dest.exists() and dest.stat().st_size > 0:
                return dest
            req = urllib.request.Request(asset.href, headers={"User-Agent": "METRIC-ETa/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
                f.write(resp.read())
            logger.info("Downloaded real MTL asset %s", asset_key)
            return dest
    return None


def write_mtl_json(item, scene_dir):
    props = item.properties
    scene_date = (item.datetime.strftime("%Y-%m-%d") if item.datetime
                  else str(props.get("datetime", ""))[:10])
    mtl = {
        "item_id": item.id, "datetime": scene_date,
        "cloud_cover": cloud_of(props),
        "path": props.get("landsat:wrs_path"),
        "row": props.get("landsat:wrs_row"),
        "sun_elevation": props.get("view:sun_elevation"),
        "sun_azimuth": props.get("view:sun_azimuth"),
        "geometry": item.geometry, "bbox": item.bbox,
        "collection": item.collection_id,
        "properties": props, "assets": list(item.assets.keys()),
    }
    mtl_path = scene_dir / "MTL.json"
    with open(mtl_path, "w") as f:
        json.dump(mtl, f, indent=2, default=str)
    return mtl_path


def open_cog_window(href, utm_bounds, out_crs):
    """Open a COG over HTTP and read the AOI window."""
    with rasterio.open(href) as src:
        if str(src.crs) != out_crs:
            from rasterio.warp import calculate_default_transform, reproject, Resampling
            dst_tfm, dst_w, dst_h = calculate_default_transform(
                src.crs, out_crs, src.width, src.height, *utm_bounds)
            data = np.zeros((dst_h, dst_w), dtype=np.float32)
            reproject(source=rasterio.band(src, 1), destination=data,
                      src_crs=src.crs, src_transform=src.transform,
                      dst_crs=out_crs, dst_transform=dst_tfm,
                      resampling=Resampling.bilinear)
            return data, dst_tfm
        else:
            from rasterio.windows import from_bounds
            window = from_bounds(*utm_bounds, src.transform)
            return src.read(1, window=window), src.window_transform(window)


def download_bands_for_item(signed_item, bands, bbox, scene_dir, min_coverage, band_workers):
    """Download bands: red first for coverage check, then rest in parallel."""
    epsg = utm_epsg_for_bbox(bbox)
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    min_x, min_y = transformer.transform(bbox[0], bbox[1])
    max_x, max_y = transformer.transform(bbox[2], bbox[3])
    utm_bounds = (min_x, min_y, max_x, max_y)

    asset_keys = [b for b in bands if b in signed_item.assets]
    if not asset_keys:
        raise RuntimeError(f"No requested bands in item {signed_item.id}")

    out_crs = f"EPSG:{epsg}"

    # Phase 1: Download red band for coverage check
    check_band = "red" if "red" in asset_keys else asset_keys[0]
    logger.info("  [pre-check] downloading %s ...", check_band)
    check_href = signed_item.assets[check_band].href
    check_data, check_transform = open_cog_window(check_href, utm_bounds, out_crs)

    nodata = -9999
    valid = (check_data != nodata) & (check_data > 0) & (~np.isnan(check_data))
    ratio = float(np.count_nonzero(valid)) / valid.size
    logger.info("  [pre-check] coverage: %.3f (need %.3f)", ratio, min_coverage)
    if ratio < min_coverage:
        raise RuntimeError(f"Coverage {ratio:.1%} < {min_coverage:.1%}")

    # Save check band
    check_path = scene_dir / f"{check_band}.tif"
    with rasterio.open(check_path, "w", driver="GTiff",
                       height=check_data.shape[0], width=check_data.shape[1],
                       count=1, dtype=check_data.dtype, crs=out_crs,
                       transform=check_transform, compress="lzw") as dst:
        dst.write(check_data, 1)
    check_shape = check_data.shape
    del check_data
    gc.collect()

    # Phase 2: Download remaining bands in parallel
    remaining = [ak for ak in asset_keys if ak != check_band]
    if not remaining:
        return {check_band: check_path}

    logger.info("  downloading %d remaining bands in parallel ...", len(remaining))

    def fetch_band(ak):
        href = signed_item.assets[ak].href
        data, transform = open_cog_window(href, utm_bounds, out_crs)
        return ak, data, transform

    fetched = []
    with ThreadPoolExecutor(max_workers=min(len(remaining), band_workers)) as pool:
        futures = {pool.submit(fetch_band, ak): ak for ak in remaining}
        for future in as_completed(futures):
            try:
                result = future.result()
                fetched.append(result)
                logger.info("    fetched %s", result[0])
            except Exception as exc:
                logger.warning("    failed %s: %s", futures[future], exc)

    files = {check_band: check_path}
    for ak, data, transform in fetched:
        out_path = scene_dir / f"{ak}.tif"
        with rasterio.open(out_path, "w", driver="GTiff",
                           height=data.shape[0], width=data.shape[1],
                           count=1, dtype=data.dtype, crs=out_crs,
                           transform=transform, compress="lzw") as dst:
            dst.write(data, 1)
        files[ak] = out_path
        logger.info("    saved %s -> %s (%d KB)", ak, out_path.name, out_path.stat().st_size // 1024)
        del data
        gc.collect()

    return files


def scene_complete(scene_dir, bands):
    if not (scene_dir / "MTL.json").exists():
        return False
    return all((scene_dir / f"{b}.tif").exists() for b in bands)


def process_item(item, bbox, bands, out, args, idx, total):
    name = scene_dir_name(item)
    scene_dir = out / name

    if args.skip_existing and scene_complete(scene_dir, bands):
        logger.info("[%d/%d] Skipping completed: %s", idx, total, name)
        return {"skipped": name}

    logger.info("[%d/%d] Processing: %s", idx, total, item.id)
    try:
        import planetary_computer
        signed = planetary_computer.sign(item)
        scene_dir.mkdir(parents=True, exist_ok=True)

        files = download_bands_for_item(signed, bands, bbox, scene_dir,
                                        args.min_coverage, args.band_workers)
        download_real_mtl_asset(signed, scene_dir)
        mtl_path = write_mtl_json(item, scene_dir)
        logger.info("[%d/%d] Done: %s (%d bands)", idx, total, name, len(files))
        return {"downloaded": {"scene_id": item.id, "date": item.datetime.strftime("%Y-%m-%d") if item.datetime else "",
                               "cloud_cover": cloud_of(item.properties), "directory": str(scene_dir),
                               "bands_downloaded": len(files), "mtl_file": str(mtl_path)}}
    except Exception as exc:
        logger.warning("[%d/%d] Skipping %s: %s", idx, total, item.id, exc)
        if scene_dir.exists():
            import shutil
            shutil.rmtree(scene_dir, ignore_errors=True)
        return {"failed": {"scene_id": item.id, "error": str(exc)}}


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = parse_args(argv)
    bands = [b.strip() for b in args.bands.split(",") if b.strip()]

    bbox = load_roi_bbox(args.roi, args.source_crs)
    start, end = normalize_dates(args.start_date, args.end_date)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    client = Client.open(STAC_API_URL)
    items = filter_items(search_items(client, bbox, start, end, args.limit), bbox, args.max_cloud)
    logger.info("Found %d scenes after pre-filter", len(items))

    results, skipped, failed = [], [], []
    total = len(items)
    for idx, item in enumerate(items, 1):
        result = process_item(item, bbox, bands, out, args, idx, total)
        if "skipped" in result:
            skipped.append(result["skipped"])
        elif "downloaded" in result:
            results.append(result["downloaded"])
        elif "failed" in result:
            failed.append(result["failed"])

    manifest = out / "download_manifest.json"
    manifest.write_text(json.dumps(
        {"downloaded": results, "skipped_existing": skipped, "failed": failed}, indent=2, default=str))
    logger.info("Downloaded %d, skipped %d, failed %d. Manifest: %s",
                len(results), len(skipped), len(failed), manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
