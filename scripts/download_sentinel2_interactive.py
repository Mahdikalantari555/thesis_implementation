"""Interactive Sentinel-2 L2A downloader with pixel-level SCL screening.

The script uses GeoDataEngine's SentinelPlanetaryComputerFetcher for MPC
catalog access, signing, clipped band downloads, and MTL metadata. Before any
reflectance download it reads only the Sentinel-2 Scene Classification Layer
(SCL) over the actual ROI and presents qualifying acquisitions for selection.

Screening policy (ROI pixels only):
- Scene footprint must cover the complete ROI.
- SCL cloud/shadow/cirrus/snow classes (3, 8, 9, 10, 11) must occupy <= 20%.
- SCL no-data (0) and defective/saturated (1) pixels must both be absent.
- STAC eo:cloud_cover is displayed as metadata, never used as the pixel QA.

Examples (run from the thesis repository):

1) Screen scenes with at most 20% ROI cloud, then interactively select dates:
    python -X utf8 scripts/download_sentinel2_interactive.py \\
        --roi ../Data/RoI/Farms_subset.geojson \\
        --start 2020-01-01 --end 2025-12-31 \\
        --max-cloud-percent 20 --out ../Data/Processed/s2_l2a \\
        --resolution 20 --min-band-coverage 95 \\
        --workers 8 --download-workers 4 --mask-clouds

2) Same workflow, but do not mask cloudy pixels (default):
    python -X utf8 scripts/download_sentinel2_interactive.py \\
        --roi ../Data/RoI/Farms_subset.geojson \\
        --start 2020-01-01 --end 2025-12-31 \\
        --max-cloud-percent 10 --out ../Data/Processed/s2_l2a \\
        --no-mask-clouds --limit 0

Cloud percentage is measured from SCL pixels inside the ROI (not STAC metadata).
--min-band-coverage accepts either a fraction (0.95) or percentage (95).
Cloud masking is disabled by default. --mask-clouds masks SCL cloud, shadow,
cirrus, snow, no-data and defective pixels in spectral bands only.
--no-mask-clouds explicitly disables cloud masking.
GeoDataEngine source can be supplied with GEODATAENGINE_SRC if it is not in
the sibling Projects/GeoDataEngine checkout.
"""

from __future__ import annotations

import argparse
import csv
import json
import inspect
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, time as datetime_time
from pathlib import Path
from typing import Any

# Resolve the sibling GeoDataEngine checkout without hard-coding one machine.
_REPO = Path(__file__).resolve().parents[1]
_GDE_CANDIDATES = [
    Path(os.environ["GEODATAENGINE_SRC"]) if os.environ.get("GEODATAENGINE_SRC") else None,
    Path.home() / "RS" / "Projects" / "GeoDataEngine" / "src",
    _REPO.parents[1] / "Projects" / "GeoDataEngine" / "src",
]
for _candidate in _GDE_CANDIDATES:
    if _candidate is not None and (_candidate / "data_engine").is_dir():
        sys.path.insert(0, str(_candidate))
        break

import geopandas as gpd
import numpy as np
import planetary_computer
import rasterio
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window
from shapely.geometry import mapping, shape
from shapely.ops import transform as transform_geometry, unary_union
from pyproj import Transformer
from tqdm import tqdm

from data_engine.io.compression import CompressionSettings
from data_engine.io.planetary_computer_fetcher import SentinelPlanetaryComputerFetcher


COLLECTION = "sentinel-2-l2a"
DEFAULT_CLOUD_LIMIT = 0.20
SCL_CLOUD_CLASSES = frozenset({3, 8, 9, 10, 11})
SCL_NODATA_CLASS = 0
SCL_DEFECTIVE_CLASS = 1
DEFAULT_BANDS = (
    "blue,green,red,rededge05,rededge06,rededge07,nir08,nir08a,"
    "swir16,swir22,qa60,scl"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", type=Path, default=_REPO.parent / "Data" / "RoI" / "Farms_subset.geojson")
    parser.add_argument("--start", default="2020-01-01", help="Inclusive start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-12-31", help="Inclusive end date (YYYY-MM-DD)")
    parser.add_argument("--output", "--out", dest="output", type=Path,
                        default=_REPO.parent / "Data" / "Processed" / "satellite" / "mpc_sentinel2_l2a_farms_subset_2020_2025",
                        help="Output directory (--out is an alias)")
    cloud_group = parser.add_mutually_exclusive_group()
    cloud_group.add_argument("--max-cloud-percent", type=float, default=None,
                             help="Maximum SCL cloud percentage inside ROI (0..100; default 20)")
    cloud_group.add_argument("--max-cloud", type=float, default=None,
                             help=argparse.SUPPRESS)
    parser.add_argument("--mask-clouds", dest="mask_clouds", action="store_true",
                        help="Mask SCL cloud/shadow/cirrus/snow and invalid pixels in spectral bands")
    parser.add_argument("--no-mask-clouds", dest="mask_clouds", action="store_false",
                        help="Do not mask cloudy pixels (default)")
    parser.set_defaults(mask_clouds=False)
    parser.add_argument("--resolution", type=float, default=10.0)
    parser.add_argument("--min-band-coverage", type=float, default=0.95,
                        help="Minimum valid red-band coverage (fraction 0..1 or percent 0..100)")
    parser.add_argument("--bands", default=DEFAULT_BANDS,
                        help="Comma-separated GeoDataEngine band names")
    parser.add_argument("--workers", type=int, default=8, help="Parallel SCL screening workers")
    parser.add_argument(
        "--download-workers", type=int, default=4,
        help="Parallel Sentinel-2 band COG reads per scene (default: 4)",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional catalog item cap (0 = unlimited)")
    parser.add_argument("--smoke", action="store_true", help="Run offline synthetic self-checks; do not contact MPC or write scene data")
    return parser.parse_args(argv)


def parse_date_range(start_text: str, end_text: str) -> tuple[datetime, datetime]:
    try:
        start = datetime.combine(date.fromisoformat(start_text), datetime_time.min)
        end = datetime.combine(date.fromisoformat(end_text), datetime_time.max)
    except ValueError as exc:
        raise ValueError("Dates must use YYYY-MM-DD format") from exc
    if start > end:
        raise ValueError("--start must be on or before --end")
    return start, end


def load_roi(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"ROI file does not exist: {path}")
    frame = gpd.read_file(path)
    if frame.empty or frame.crs is None:
        raise ValueError(f"ROI must contain non-empty geometries and a defined CRS: {path}")
    geometries = [geom for geom in frame.geometry if geom is not None and not geom.is_empty]
    if not geometries:
        raise ValueError(f"ROI has no usable geometry: {path}")
    roi = unary_union(geometries)
    if not roi.is_valid:
        roi = roi.buffer(0)
    roi = transform_geometry(
        Transformer.from_crs(frame.crs, "EPSG:4326", always_xy=True).transform,
        roi,
    )
    if roi.is_empty or not roi.is_valid:
        raise ValueError("ROI is empty or invalid after conversion to EPSG:4326")
    return roi, [float(value) for value in roi.bounds]


def _scl_roi_pixels(item: Any, roi_wgs84) -> tuple[np.ndarray, dict[str, Any]]:
    """Read only the SCL COG window and return pixels whose centres lie in ROI."""
    signed = planetary_computer.sign(item)
    if "SCL" not in signed.assets:
        raise RuntimeError(f"{item.id}: Sentinel-2 item has no SCL asset")

    with rasterio.open(signed.assets["SCL"].href) as source:
        if source.crs is None:
            raise RuntimeError(f"{item.id}: SCL asset has no CRS")
        roi_source = transform_geometry(
            Transformer.from_crs("EPSG:4326", source.crs, always_xy=True).transform,
            roi_wgs84,
        )
        window = geometry_window(source, [mapping(roi_source)])
        window = window.intersection(Window(0, 0, source.width, source.height))
        if window.width <= 0 or window.height <= 0:
            raise RuntimeError(f"{item.id}: ROI does not intersect the SCL raster")
        scl = source.read(1, window=window)
        transform = source.window_transform(window)
        inside = geometry_mask(
            [mapping(roi_source)],
            out_shape=scl.shape,
            transform=transform,
            invert=True,
            all_touched=False,
        )

    values = np.asarray(scl)[inside]
    if values.size == 0:
        raise RuntimeError(f"{item.id}: ROI contains no SCL pixel centres")
    return values, {"shape": list(scl.shape), "roi_pixels": int(values.size)}


def scl_metrics(values: np.ndarray) -> dict[str, Any]:
    """Compute SCL fractions from a one-dimensional array of ROI pixels."""
    values = np.asarray(values)
    if values.size == 0:
        raise ValueError("No SCL pixels inside ROI")
    total = int(values.size)
    return {
        "cloud_fraction": float(np.count_nonzero(np.isin(values, tuple(SCL_CLOUD_CLASSES))) / total),
        "nodata_fraction": float(np.count_nonzero(values == SCL_NODATA_CLASS) / total),
        "defective_fraction": float(np.count_nonzero(values == SCL_DEFECTIVE_CLASS) / total),
        "roi_pixels": total,
    }


def measure_scl(item: Any, roi_wgs84) -> dict[str, Any]:
    values, details = _scl_roi_pixels(item, roi_wgs84)
    return {
        **scl_metrics(values),
        "scl_window_shape": f"{details['shape'][0]}x{details['shape'][1]}",
        "status": "ok",
        "reason": None,
    }


def run_smoke() -> int:
    """Offline deterministic checks using an explicitly synthetic SCL fixture."""
    fixture = np.array([2, 4, 5, 6, 7, 3, 8, 9, 10, 11, 0, 1], dtype=np.uint8)
    metrics = scl_metrics(fixture)
    assert metrics["cloud_fraction"] == 5 / 12
    assert metrics["nodata_fraction"] == 1 / 12
    assert metrics["defective_fraction"] == 1 / 12
    assert normalize_fraction(95.0, "--min-band-coverage") == 0.95
    assert normalize_fraction(0.95, "--min-band-coverage") == 0.95
    cli = parse_args(["--out", "/tmp/s2-test", "--max-cloud-percent", "15", "--mask-clouds"])
    assert cli.output == Path("/tmp/s2-test")
    default_cli = parse_args(["--out", "/tmp/s2-test"])
    assert default_cli.mask_clouds is False
    assert cli.max_cloud_percent == 15.0 and cli.mask_clouds is True
    rows = [
        {"date": "2025-01-01", "item_id": "synthetic-a"},
        {"date": "2025-01-02", "item_id": "synthetic-b"},
    ]
    assert [row["item_id"] for row in parse_selection("1,2025-01-02", rows)] == [
        "synthetic-a", "synthetic-b"
    ]
    assert len(parse_selection("all", rows)) == 2
    print(
        "SMOKE PASS (synthetic fixture only): "
        f"cloud={metrics['cloud_fraction']:.1%}, "
        f"nodata={metrics['nodata_fraction']:.1%}, "
        f"defective={metrics['defective_fraction']:.1%}, selection=PASS"
    )
    return 0


def screen_item(item: Any, roi_wgs84, cloud_limit: float) -> dict[str, Any]:
    scene_date = item.properties.get("datetime") or (
        item.datetime.isoformat() if item.datetime else ""
    )
    tile = item.properties.get("s2:mgrs_tile") or item.properties.get("mgrs:grid_code") or "unknown"
    base = {
        "date": scene_date[:10],
        "item_id": str(item.id),
        "tile": str(tile),
        "stac_cloud_cover": item.properties.get("eo:cloud_cover", item.properties.get("cloud_cover")),
    }
    try:
        metrics = measure_scl(item, roi_wgs84)
        qualifies = (
            metrics["cloud_fraction"] <= cloud_limit
            and metrics["nodata_fraction"] == 0.0
            and metrics["defective_fraction"] == 0.0
        )
        return {**base, **metrics, "qualifies": bool(qualifies)}
    except Exception as exc:
        return {
            **base,
            "cloud_fraction": None,
            "nodata_fraction": None,
            "defective_fraction": None,
            "roi_pixels": None,
            "scl_window_shape": None,
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
            "qualifies": False,
        }


def parse_selection(raw: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accept row numbers, ranges, ISO dates, 'all', or 'q'."""
    value = raw.strip().lower()
    if value in {"q", "quit", "exit"}:
        return []
    if value == "all":
        return list(records)
    selected_indices: set[int] = set()
    selected_dates: set[str] = set()
    for token in (part.strip() for part in raw.split(",")):
        if not token:
            continue
        if re.fullmatch(r"\d+-\d+", token):
            first, last = (int(part) for part in token.split("-", 1))
            if first > last:
                first, last = last, first
            selected_indices.update(range(first, last + 1))
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", token):
            selected_dates.add(token)
        elif token.isdigit():
            selected_indices.add(int(token))
        else:
            raise ValueError(f"Unrecognized selection token: {token!r}")
    if any(index < 1 or index > len(records) for index in selected_indices):
        raise ValueError(f"Choose row numbers between 1 and {len(records)}")
    chosen = [
        record for index, record in enumerate(records, start=1)
        if index in selected_indices or record["date"] in selected_dates
    ]
    # Preserve catalogue order and avoid duplicate rows.
    return chosen


def display_candidates(records: list[dict[str, Any]], cloud_limit: float) -> None:
    print("\nSENTINEL-2 L2A — PIXEL-LEVEL SCL SCREENING")
    print(f"Qualifying rule: cloud <= {cloud_limit:.1%}; no SCL nodata or defective pixels")
    print("-" * 112)
    print(f"{'#':>3}  {'DATE':10}  {'TILE':12}  {'SCL CLOUD':>10}  {'NODATA':>8}  {'STAC CLOUD':>10}  ITEM")
    print("-" * 112)
    for index, row in enumerate(records, start=1):
        cloud = f"{row['cloud_fraction']:.1%}" if row["cloud_fraction"] is not None else "ERROR"
        nodata = f"{row['nodata_fraction']:.1%}" if row["nodata_fraction"] is not None else "-"
        stac = row["stac_cloud_cover"]
        stac_text = f"{float(stac):.1f}%" if stac is not None else "n/a"
        print(f"{index:>3}  {row['date']:10}  {row['tile'][:12]:12}  {cloud:>10}  {nodata:>8}  {stac_text:>10}  {row['item_id']}")
    print("-" * 112)


def interactive_select(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not records:
        return []
    print("\nSelection syntax: row numbers (1,3,5), ranges (1-4), dates (2024-06-01),")
    print("                  'all' for every qualifying scene, or 'q' to cancel.")
    while True:
        try:
            raw = input("Select scenes to download: ")
        except (EOFError, KeyboardInterrupt):
            print("\nSelection cancelled.")
            return []
        try:
            chosen = parse_selection(raw, records)
        except ValueError as exc:
            print(f"Invalid selection: {exc}")
            continue
        if not chosen and raw.strip().lower() not in {"q", "quit", "exit"}:
            print("No scenes selected. Enter a selection or 'q'.")
            continue
        return chosen


def normalize_fraction(value: float, option_name: str) -> float:
    """Accept a fraction (0..1) or percentage (0..100)."""
    if not 0.0 <= value <= 100.0:
        raise ValueError(f"{option_name} must be between 0 and 100")
    return value / 100.0 if value > 1.0 else value


def mask_cloudy_pixels(scene_dir: Path) -> list[str]:
    """Apply SCL cloud/invalid classes to spectral reflectance bands only."""
    scl_path = scene_dir / "scl.tif"
    if not scl_path.is_file():
        raise FileNotFoundError(f"Cloud masking requires SCL raster: {scl_path}")
    with rasterio.open(scl_path) as scl_source:
        scl = scl_source.read(1)
        scl_transform, scl_crs = scl_source.transform, scl_source.crs
        if scl_crs is None:
            raise RuntimeError("SCL raster has no CRS")
        scl_width, scl_height = scl_source.width, scl_source.height

    invalid_classes = set(SCL_CLOUD_CLASSES) | {SCL_NODATA_CLASS, SCL_DEFECTIVE_CLASS}
    masked: list[str] = []
    for raster_path in sorted(scene_dir.glob("*.tif")):
        if raster_path.stem.lower() in {"scl", "qa60"}:
            continue
        temporary_path = raster_path.with_name(raster_path.stem + ".masked.tmp.tif")
        with rasterio.open(raster_path) as source:
            if source.crs is None:
                raise RuntimeError(f"Raster has no CRS: {raster_path}")
            if (source.crs == scl_crs and source.transform == scl_transform
                    and source.width == scl_width and source.height == scl_height):
                target_scl = scl
            else:
                from rasterio.warp import Resampling, reproject
                target_scl = np.zeros((source.height, source.width), dtype=scl.dtype)
                reproject(
                    source=scl, destination=target_scl,
                    src_transform=scl_transform, src_crs=scl_crs,
                    dst_transform=source.transform, dst_crs=source.crs,
                    resampling=Resampling.nearest,
                )
            invalid = np.isin(target_scl, tuple(invalid_classes))
            profile = source.profile.copy()
            data = source.read()
            nodata = source.nodata
            if nodata is None:
                nodata = int(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype, np.integer) else -9999.0
                profile["nodata"] = nodata
            data[:, invalid] = nodata
            with rasterio.open(temporary_path, "w", **profile) as target:
                target.write(data)
        temporary_path.replace(raster_path)
        masked.append(raster_path.name)
    return masked


def download_selected(
    fetcher: SentinelPlanetaryComputerFetcher,
    selected: list[dict[str, Any]],
    items_by_id: dict[str, Any],
    roi_wgs84,
    bbox: list[float],
    output: Path,
    resolution: float,
    min_coverage: float,
    mask_clouds: bool,
) -> list[dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=True)
    settings = CompressionSettings()
    manifest: list[dict[str, Any]] = []
    for index, record in enumerate(selected, start=1):
        item = items_by_id[record["item_id"]]
        date_tag = record["date"].replace("-", "")
        tile_tag = re.sub(r"[^A-Za-z0-9_-]", "", record["tile"])[:12] or "tile"
        id_tag = re.sub(r"[^A-Za-z0-9_-]", "", record["item_id"])[-8:]
        scene_dir = output / f"sentinel_{date_tag}_{tile_tag}_{id_tag}"
        if scene_dir.exists() and any(scene_dir.iterdir()):
            expected = [scene_dir / f"{band}.tif" for band in fetcher.bands]
            complete = (scene_dir / "MTL.json").is_file() and all(path.is_file() for path in expected)
            if complete:
                print(f"[{index}/{len(selected)}] SKIP completed scene: {scene_dir}")
                manifest.append({**record, "status": "skipped_existing", "directory": str(scene_dir), "bands": ",".join(fetcher.bands)})
                continue
            raise FileExistsError(
                f"Output directory exists but is incomplete; preserving it: {scene_dir}"
            )

        scene_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{index}/{len(selected)}] Downloading {record['date']} | {record['tile']} | {record['item_id']}")
        try:
            files = fetcher.download_and_clip_bands(
                item,
                bbox,
                scene_dir,
                resolution=resolution,
                min_coverage_ratio=min_coverage,
                settings=settings,
            )
            mtl_path = fetcher._create_mtl_metadata(item, scene_dir)
            masked_bands = mask_cloudy_pixels(scene_dir) if mask_clouds else []
            band_names = sorted(files)
            row = {
                **record,
                "status": "downloaded",
                "directory": str(scene_dir),
                "bands": ",".join(band_names),
                "mtl_file": str(mtl_path),
                "cloud_mask_applied": bool(mask_clouds),
                "cloud_masked_bands": ",".join(masked_bands),
            }
            manifest.append(row)
            print(f"  DONE: {len(band_names)} bands -> {scene_dir}")
        except Exception as exc:
            shutil.rmtree(scene_dir, ignore_errors=True)
            row = {
                **record,
                "status": "failed",
                "directory": str(scene_dir),
                "bands": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
            manifest.append(row)
            print(f"  FAILED: {row['error']}")

    return manifest


def build_fetcher(bands: list[str], download_workers: int) -> SentinelPlanetaryComputerFetcher:
    """Construct GeoDataEngine fetcher across old and current source versions."""
    kwargs: dict[str, Any] = {
        "collection": COLLECTION,
        "bands": bands,
        "max_cloud_cover": 100.0,  # STAC cloud metadata is not the QA decision.
    }
    parameters = inspect.signature(SentinelPlanetaryComputerFetcher).parameters
    supports_workers = (
        "download_workers" in parameters
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    )
    if supports_workers:
        kwargs["download_workers"] = download_workers
    else:
        source = inspect.getfile(SentinelPlanetaryComputerFetcher)
        print(
            "WARNING: this GeoDataEngine checkout does not support "
            f"--download-workers (loaded from {source}). "
            "Continuing with serial band downloads. Update GeoDataEngine "
            "to enable parallel band reads."
        )
    return SentinelPlanetaryComputerFetcher(**kwargs)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke:
        return run_smoke()
    if args.max_cloud_percent is not None:
        cloud_limit = args.max_cloud_percent / 100.0
        if not 0.0 <= args.max_cloud_percent <= 100.0:
            raise SystemExit("--max-cloud-percent must be between 0 and 100")
    elif args.max_cloud is not None:
        if not 0.0 <= args.max_cloud <= 1.0:
            raise SystemExit("Legacy --max-cloud must be between 0 and 1 (e.g. 0.20)")
        cloud_limit = args.max_cloud
    else:
        cloud_limit = DEFAULT_CLOUD_LIMIT
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.download_workers < 1:
        raise SystemExit("--download-workers must be >= 1")
    try:
        min_band_coverage = normalize_fraction(args.min_band_coverage, "--min-band-coverage")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if min_band_coverage <= 0.0:
        raise SystemExit("--min-band-coverage must be greater than zero")

    start, end = parse_date_range(args.start, args.end)
    roi, bbox = load_roi(args.roi)
    bands = [part.strip() for part in args.bands.split(",") if part.strip()]
    if "scl" not in bands:
        raise SystemExit("The download band list must include 'scl' for QA provenance")
    if "red" not in bands:
        raise SystemExit("The download band list must include 'red' for valid-pixel coverage validation")

    print("GeoDataEngine / Microsoft Planetary Computer")
    print(f"Collection : {COLLECTION}")
    print(f"ROI        : {args.roi}")
    print(f"Date range : {start.date()} .. {end.date()} (inclusive)")
    print(f"Cloud limit: {cloud_limit:.1%} (measured from SCL pixels inside ROI)")
    print(f"Resolution : {args.resolution:g} m")
    print(f"Band coverage: {min_band_coverage:.1%} (red-band valid pixels)")
    print(f"Cloud mask: {'enabled' if args.mask_clouds else 'disabled (default)'}")
    print(f"Bands      : {', '.join(bands)}")
    print(f"Workers    : screening={args.workers}, band-download={args.download_workers}")
    print(f"Output     : {args.output}")
    print("Phase 1/2  : searching and screening SCL only; no reflectance bands downloaded")

    fetcher = build_fetcher(bands, args.download_workers)
    items = fetcher._search_scenes_by_bbox(bbox, start, end, 0.0)
    if args.limit > 0:
        items = items[:args.limit]
    covered = []
    for item in items:
        try:
            if shape(item.geometry).covers(roi):
                covered.append(item)
        except Exception:
            continue
    print(f"Catalog items: {len(items)} | complete ROI footprints: {len(covered)}")
    if not covered:
        print("No Sentinel-2 L2A scene footprint fully covers the ROI.")
        return 0

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(screen_item, item, roi, cloud_limit): item for item in covered}
        for future in tqdm(as_completed(futures), total=len(futures), desc="SCL screening", unit="scene"):
            records.append(future.result())
    records.sort(key=lambda row: (row["date"], row["tile"], row["item_id"]))
    qualifying = [row for row in records if row["qualifies"]]
    failed = sum(row["status"] == "error" for row in records)
    args.output.mkdir(parents=True, exist_ok=True)
    screening_path = args.output / "screening_report.csv"
    screening_fields = sorted({key for row in records for key in row})
    with screening_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=screening_fields)
        writer.writeheader()
        writer.writerows(records)
    print(f"Screening report: {screening_path}")

    print(f"\nScreened: {len(records)} | qualifying: {len(qualifying)} | rejected/errors: {len(records) - len(qualifying)} (screen errors: {failed})")
    if not qualifying:
        print("No scenes passed the pixel-level SCL criteria. Nothing was downloaded.")
        return 0

    display_candidates(qualifying, cloud_limit)
    selected = interactive_select(qualifying)
    if not selected:
        print("No download requested.")
        return 0

    selected_ids = {row["item_id"] for row in selected}
    items_by_id = {str(item.id): item for item in covered if str(item.id) in selected_ids}
    if set(items_by_id) != selected_ids:
        raise RuntimeError("Internal selection mismatch: one or more selected catalog items are missing")

    print(f"\nSelected {len(selected)} scene(s) across {len({row['date'] for row in selected})} date(s).")
    confirm = input("Start downloads? [y/N]: ").strip().lower()
    if confirm not in {"y", "yes"}:
        print("Download cancelled.")
        return 0

    started = time.monotonic()
    manifest = download_selected(
        fetcher, selected, items_by_id, roi, bbox, args.output,
        args.resolution, min_band_coverage, args.mask_clouds,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "download_manifest.csv"
    fields = sorted({key for row in manifest for key in row})
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    summary = {
        "collection": COLLECTION,
        "roi": str(args.roi),
        "date_range": {"start": args.start, "end": args.end},
        "scl_cloud_limit_fraction": cloud_limit,
        "scl_cloud_limit_percent": cloud_limit * 100.0,
        "cloud_mask_applied": args.mask_clouds,
        "scl_cloud_classes": sorted(SCL_CLOUD_CLASSES),
        "resolution_m": args.resolution,
        "min_band_coverage": min_band_coverage,
        "bands": bands,
        "screening_workers": args.workers,
        "download_workers": args.download_workers,
        "nodata_class": SCL_NODATA_CLASS,
        "defective_class": SCL_DEFECTIVE_CLASS,
        "screened_scenes": len(records),
        "qualifying_scenes": len(qualifying),
        "selected_scenes": len(selected),
        "downloaded": sum(row["status"] == "downloaded" for row in manifest),
        "skipped_existing": sum(row["status"] == "skipped_existing" for row in manifest),
        "failed_downloads": sum(row["status"] == "failed" for row in manifest),
        "selected_dates": sorted({row["date"] for row in selected}),
        "manifest": str(manifest_path),
        "screening_report": str(screening_path),
        "wall_time_s": round(time.monotonic() - started, 2),
    }
    (args.output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    return 1 if summary["failed_downloads"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
