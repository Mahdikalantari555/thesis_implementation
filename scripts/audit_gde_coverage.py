#!/usr/bin/env python3
"""Read-only ROI scene-coverage and cloud-free pixel audit.

Counts archived Landsat scenes intersecting a study ROI from a chosen start
date, and counts cloud-free pixels inside the ROI using Landsat Collection 2
QA_PIXEL condition bits 0-5. GeoDataEngine and raw METRIC archives are kept
separate. Weather is an optional online Open-Meteo retrieval, never mixed with
satellite counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import geopandas as gpd
import numpy as np
import rasterio
import requests
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from shapely.geometry import box, mapping
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
THESIS = REPO.parent
DEFAULT_ROI = THESIS / "Data" / "RoI" / "Extent.geojson"
DEFAULT_GDE_ROOT = THESIS / "Data" / "Processed" / "cropstress_scenes"
DEFAULT_RAW_ROOT = THESIS / "Data" / "Metric"
DEFAULT_OUT = REPO / "reports" / "audits" / "gde_roi_coverage"

QA_CLEAR_BITS = 0b111111  # fill, dilated cloud, cirrus, cloud, cloud shadow, snow
QA_RULE = (
    "Landsat C2 QA_PIXEL bits 0-5 all clear (fill=0, dilated_cloud=0, "
    "cirrus=0, cloud=0, cloud_shadow=0, snow=0); water bit 7 remains valid; "
    "NaN/invalid QA counted as invalid; confidence bits 8-13 diagnostic only"
)
NAME_DATE_RE = re.compile(r"(?<!\d)(20\d{6})(?!\d)")
DIR_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "et0_fao_evapotranspiration",
]


@dataclass
class Scene:
    scene_id: str
    path: str
    date: str | None
    date_status: str
    qa_path: str | None
    source: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "absent"


def parse_scene_date(scene_dir: Path) -> tuple[str | None, str]:
    for meta in sorted(scene_dir.glob("MTL*.json")):
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        value = payload.get("datetime") or payload.get("DATE_ACQUIRED")
        if isinstance(value, str) and re.match(r"^\d{4}-\d{2}-\d{2}", value):
            return value[:10], "mtl"
    name = scene_dir.name
    if DIR_DATE_RE.match(name):
        try:
            date.fromisoformat(name)
            return name, "dirname"
        except ValueError:
            pass
    m = NAME_DATE_RE.search(name)
    if m:
        raw = m.group(1)
        try:
            return datetime.strptime(raw, "%Y%m%d").date().isoformat(), "name_segment"
        except ValueError:
            pass
    return None, "unparseable"


def find_qa(scene_dir: Path, source: str) -> Path | None:
    preferred = "qa_pixel.tif" if source == "raw" else "qa.tif"
    for name in (preferred, "qa_pixel.tif", "qa.tif"):
        candidate = scene_dir / name
        if candidate.exists():
            return candidate
    return None


def discover_scenes(root: Path, source: str) -> list[Scene]:
    scenes_dir = root / "scenes"
    if not scenes_dir.is_dir():
        raise FileNotFoundError(f"scene directory not found: {scenes_dir}")
    out: list[Scene] = []
    for path in sorted(p for p in scenes_dir.iterdir() if p.is_dir()):
        acquisition, status = parse_scene_date(path)
        out.append(
            Scene(
                scene_id=path.name,
                path=str(path),
                date=acquisition,
                date_status=status,
                qa_path=str(find_qa(path, source)) if find_qa(path, source) else None,
                source=source,
            )
        )
    return out


def in_range(scene: Scene, start: str, end: str | None) -> bool:
    if scene.date is None:
        return False
    return scene.date >= start and (end is None or scene.date <= end)


def load_roi(path: Path) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"ROI not found: {path}")
    gdf = gpd.read_file(path)
    if len(gdf) != 1 or gdf.geometry.iloc[0] is None or gdf.geometry.iloc[0].is_empty:
        raise ValueError(f"ROI must contain exactly one non-empty geometry: {path}")
    geometry = gdf.geometry.iloc[0]
    if geometry.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError(f"ROI geometry must be a polygon, got {geometry.geom_type}")
    meta = {
        "path": str(path),
        "sha256": sha256_file(path),
        "crs": str(gdf.crs) if gdf.crs else "absent",
        "bounds_wgs84": [float(v) for v in geometry.bounds],
        "geom_type": geometry.geom_type,
    }
    return gdf, meta


def roi_window(qa_path: str, roi_gdf: gpd.GeoDataFrame) -> tuple[Window, Any, Any]:
    with rasterio.open(qa_path) as ds:
        crs = str(ds.crs)
        roi = roi_gdf.to_crs(ds.crs).geometry.iloc[0]
        bounds = roi.bounds
        if not shapely_intersects(box(*ds.bounds), roi):
            return Window(0, 0, 0, 0), None, crs
        raw = from_bounds(*bounds, transform=ds.transform)
        window = Window(
            col_off=math.floor(raw.col_off),
            row_off=math.floor(raw.row_off),
            width=math.ceil(raw.width) + 1,
            height=math.ceil(raw.height) + 1,
        ).intersection(Window(0, 0, ds.width, ds.height))
        if window.width <= 0 or window.height <= 0:
            return Window(0, 0, 0, 0), None, crs
        transform = ds.window_transform(window)
    return window, mapping(roi), crs


def shapely_intersects(a: Any, b: Any) -> bool:
    return bool(a.intersects(b))


def qa_clear_mask(values: np.ndarray) -> np.ndarray:
    """True where Landsat C2 QA_PIXEL condition bits 0-5 are all clear."""
    arr = np.asarray(values)
    finite = np.isfinite(arr.astype(np.float64))
    out = np.zeros(arr.shape, dtype=bool)
    out[finite] = (arr[finite].astype(np.uint32) & QA_CLEAR_BITS) == 0
    return out


def count_clear(scene: Scene, roi_gdf: gpd.GeoDataFrame) -> dict[str, Any]:
    record: dict[str, Any] = {
        "scene_id": scene.scene_id,
        "date": scene.date,
        "date_status": scene.date_status,
        "source": scene.source,
        "qa_path": scene.qa_path,
        "status": "ok",
        "roi_pixels": 0,
        "clear_pixels": 0,
        "cloud_or_invalid_pixels": 0,
        "clear_fraction": None,
        "qa_top_values": [],
    }
    if scene.qa_path is None:
        record["status"] = "unmaskable"
        record["reason"] = "qa_band_absent"
        return record
    try:
        window, geom_mapping, crs = roi_window(scene.qa_path, roi_gdf)
        record["raster_crs"] = crs
        if geom_mapping is None or window.width <= 0 or window.height <= 0:
            record["status"] = "outside_roi"
            return record
        with rasterio.open(scene.qa_path) as ds:
            qa = ds.read(1, window=window)
            transform = ds.window_transform(window)
        mask = geometry_mask(
            [geom_mapping],
            out_shape=qa.shape,
            transform=transform,
            invert=True,
            all_touched=False,
        )
        inside = qa[mask]
        finite = np.isfinite(inside.astype(np.float64))
        values = inside[finite].astype(np.uint32)
        uniques, counts = np.unique(values, return_counts=True)
        top = sorted(
            zip(uniques.tolist(), counts.tolist()), key=lambda pair: -pair[1]
        )[:5]
        record["qa_top_values"] = [[int(v), int(n)] for v, n in top]
        roi_pixels = int(mask.sum())
        clear = int(np.count_nonzero(qa_clear_mask(inside)))
        clear = min(clear, roi_pixels)
        record["roi_pixels"] = roi_pixels
        record["clear_pixels"] = clear
        record["cloud_or_invalid_pixels"] = roi_pixels - clear
        record["clear_fraction"] = clear / roi_pixels if roi_pixels else None
    except Exception as exc:  # noqa: BLE001 - failure must be explicit in report
        record["status"] = "unmaskable"
        record["reason"] = f"{type(exc).__name__}: {exc}"
    return record


def build_summary(
    args: argparse.Namespace,
    roi_meta: dict[str, Any],
    scenes: list[Scene],
    records: list[dict[str, Any]],
    manifest_sha: str,
    elapsed: float,
    outputs: dict[str, str],
    weather: dict[str, Any] | None,
    root: Path | None = None,
) -> dict[str, Any]:
    years: dict[str, dict[str, int]] = {}
    for rec in records:
        year = str(rec["date"])[:4] if rec["date"] else "unknown"
        bucket = years.setdefault(
            year, {"scenes": 0, "roi_pixels": 0, "clear_pixels": 0}
        )
        bucket["scenes"] += 1
        bucket["roi_pixels"] += int(rec["roi_pixels"])
        bucket["clear_pixels"] += int(rec["clear_pixels"])
    by_year = {
        year: {
            **values,
            "clear_fraction": (
                values["clear_pixels"] / values["roi_pixels"]
                if values["roi_pixels"]
                else None
            ),
        }
        for year, values in sorted(years.items())
    }
    total_roi = sum(int(r["roi_pixels"]) for r in records)
    total_clear = sum(int(r["clear_pixels"]) for r in records)
    intersecting = sum(1 for r in records if r["status"] != "outside_roi")
    with_clear = sum(1 for r in records if int(r["clear_pixels"]) > 0)
    return {
        "data_source": args.source,
        "root": str((root if root is not None else args.root).resolve()),
        "roi": roi_meta,
        "manifest_sha256": manifest_sha,
        "git_sha": git_sha(),
        "script_sha256": sha256_file(Path(__file__)),
        "date_range": {
            "start": args.start_date,
            "end": args.end_date,
            "scenes": args.source,
        },
        "qa_rule": QA_RULE,
        "n_scenes_discovered": len(scenes),
        "n_scenes_in_range": len([s for s in scenes if in_range(s, args.start_date, args.end_date)]),
        "n_intersecting_roi": intersecting,
        "n_with_clear_pixels": with_clear,
        "n_unmaskable": sum(1 for r in records if r["status"] == "unmaskable"),
        "total_roi_pixels": total_roi,
        "total_clear_pixels": total_clear,
        "overall_clear_fraction": total_clear / total_roi if total_roi else None,
        "clear_fraction_by_year": by_year,
        "absence_reason": (
            "no_scene_in_date_range"
            if not [s for s in scenes if in_range(s, args.start_date, args.end_date)]
            else (
                "no_scene_intersects_roi"
                if intersecting == 0
                else ("no_clear_pixels_in_roi" if total_clear == 0 else None)
            )
        ),
        "weather": weather,
        "wall_time_s": round(elapsed, 3),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "outputs": outputs,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, records: Iterable[dict[str, Any]]) -> None:
    rows = list(records)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scene_id",
        "date",
        "date_status",
        "source",
        "qa_path",
        "status",
        "roi_pixels",
        "clear_pixels",
        "cloud_or_invalid_pixels",
        "clear_fraction",
        "qa_top_values",
        "reason",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            flat["qa_top_values"] = json.dumps(row.get("qa_top_values", []))
            writer.writerow(flat)


def write_report_md(path: Path, summary: dict[str, Any]) -> None:
    s = summary
    lines = [
        "# ROI coverage audit",
        "",
        f"- data_source: `{s['data_source']}`",
        f"- root: `{s['root']}`",
        f"- ROI: `{s['roi']['path']}` (sha256 `{s['roi']['sha256'][:12]}…`)",
        f"- date range: {s['date_range']['start']} … {s['date_range']['end'] or 'open'}",
        f"- scenes discovered: {s['n_scenes_discovered']}",
        f"- scenes in range: {s['n_scenes_in_range']}",
        f"- scenes intersecting ROI: {s['n_intersecting_roi']}",
        f"- scenes with cloud-free ROI pixels: {s['n_with_clear_pixels']}",
        f"- total ROI pixels inspected: {s['total_roi_pixels']}",
        f"- total cloud-free ROI pixels: {s['total_clear_pixels']}",
        f"- overall clear fraction: {s['overall_clear_fraction']}",
        f"- unmaskable scenes: {s['n_unmaskable']}",
        f"- absence_reason: {s['absence_reason']}",
        f"- wall time: {s['wall_time_s']} s",
        f"- git SHA: {s['git_sha']}",
        f"- QA rule: {s['qa_rule']}",
        "",
        "Generated from `summary.json`; no value in this file was entered by hand.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def fetch_weather(
    lat: float, lon: float, start: str, end: str, cache_dir: Path
) -> dict[str, Any] | None:
    end = min(end, date.today().isoformat())
    key_payload = {
        "latitude": round(lat, 6),
        "longitude": round(lon, 6),
        "start_date": start,
        "end_date": end,
        "daily": WEATHER_VARS,
        "timezone": "Asia/Tehran",
    }
    key = hashlib.sha256(
        json.dumps(key_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"openmeteo_{key}.json"
    retrieved_at = datetime.now(timezone.utc).isoformat()
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["cache_hit"] = True
        cached["cache_path"] = str(cache_path)
        return cached
    try:
        response = requests.get(
            OPEN_METEO_URL,
            params={**key_payload, "daily": ",".join(WEATHER_VARS)},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
            "source_kind": "reanalysis",
            "endpoint": OPEN_METEO_URL,
            "requested": key_payload,
            "retrieved_at": retrieved_at,
        }
    result = {
        "status": "ok",
        "source": "open-meteo",
        "source_kind": "reanalysis",
        "endpoint": OPEN_METEO_URL,
        "requested": key_payload,
        "coordinates": {"latitude": payload.get("latitude"), "longitude": payload.get("longitude")},
        "timezone": payload.get("timezone"),
        "model": payload.get("model"),
        "daily_units": payload.get("daily_units", {}),
        "daily": payload.get("daily", {}),
        "retrieved_at": retrieved_at,
        "cache_hit": False,
        "cache_path": str(cache_path),
    }
    write_json(cache_path, result)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roi", type=Path, default=DEFAULT_ROI)
    p.add_argument("--source", choices=("gde", "raw"), default="gde")
    p.add_argument("--root", type=Path, default=None, help="override GDE root")
    p.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    p.add_argument("--start-date", default="2015-01-01")
    p.add_argument("--end-date", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--weather", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    if args.root is None:
        env_root = os.environ.get("GEO_DATA_ENGINE_ROOT")
        args.root = Path(env_root) if env_root else DEFAULT_GDE_ROOT
    date.fromisoformat(args.start_date)
    if args.end_date:
        date.fromisoformat(args.end_date)
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be >= 1")
    if args.smoke:
        args.limit = 3 if args.limit is None else min(args.limit, 3)
    return args


def main(argv: list[str] | None = None) -> int:
    started = time.monotonic()
    args = parse_args(argv)
    root = args.root if args.source == "gde" else args.raw_root
    try:
        roi_gdf, roi_meta = load_roi(args.roi)
        scenes = discover_scenes(root, args.source)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    selected = [s for s in scenes if in_range(s, args.start_date, args.end_date)]
    if args.limit is not None:
        selected = selected[: args.limit]
    manifest = root / "manifest.json"
    manifest_sha = sha256_file(manifest) if manifest.is_file() else "absent"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.out_dir / "dry_run_plan.json"
    if args.dry_run:
        plan: list[dict[str, Any]] = []
        for scene in tqdm(selected, desc="dry-run inventory", unit="scene"):
            intersects = False
            raster_crs = None
            if scene.qa_path:
                window, geom, raster_crs = roi_window(scene.qa_path, roi_gdf)
                intersects = geom is not None and window.width > 0
            plan.append(
                {
                    **asdict(scene),
                    "intersects_roi": intersects,
                    "raster_crs": str(raster_crs) if raster_crs else None,
                }
            )
        plan_payload = {
            "mode": "dry_run",
            "data_source": args.source,
            "root": str(root.resolve()),
            "roi": roi_meta,
            "manifest_sha256": manifest_sha,
            "date_filter": {"start": args.start_date, "end": args.end_date},
            "n_discovered": len(scenes),
            "n_in_range": len([s for s in scenes if in_range(s, args.start_date, args.end_date)]),
            "n_in_plan": len(plan),
            "qa_raster_read": False,
            "scenes": plan,
            "wall_time_s": round(time.monotonic() - started, 3),
            "git_sha": git_sha(),
        }
        try:
            write_json(plan_path, plan_payload)
        except OSError as exc:
            print(f"ERROR: cannot write plan: {exc}", file=sys.stderr)
            return 4
        print(
            "DRY-RUN source={source} discovered={d} in_range={r} plan={p} "
            "qa_raster_read=false out={out}".format(
                source=args.source,
                d=len(scenes),
                r=plan_payload["n_in_range"],
                p=len(plan),
                out=plan_path,
            )
        )
        return 0

    progress_path = args.out_dir / "progress.jsonl"
    records: list[dict[str, Any]] = []
    try:
        with progress_path.open("w", encoding="utf-8") as progress:
            for scene in tqdm(selected, desc="cloud-free audit", unit="scene"):
                record = count_clear(scene, roi_gdf)
                records.append(record)
                progress.write(json.dumps(record, allow_nan=False) + "\n")
                progress.flush()
    except OSError as exc:
        print(f"ERROR: cannot write progress: {exc}", file=sys.stderr)
        return 4

    weather: dict[str, Any] | None = None
    if args.weather:
        centroid = roi_gdf.geometry.iloc[0].centroid
        weather_end = args.end_date or date.today().isoformat()
        weather = fetch_weather(
            centroid.y, centroid.x, args.start_date, weather_end,
            args.out_dir / ".weather_cache",
        )

    elapsed = time.monotonic() - started
    outputs = {
        "progress": str(progress_path),
        "per_scene_csv": str(args.out_dir / "per_scene.csv"),
        "summary_json": str(args.out_dir / "summary.json"),
        "report_md": str(args.out_dir / "report.md"),
        "dry_run_plan": str(plan_path),
    }
    summary = build_summary(
        args, roi_meta, scenes, records, manifest_sha, elapsed, outputs, weather, root=root
    )
    if args.smoke:
        bad = [
            r["scene_id"]
            for r in records
            if r["clear_pixels"] < 0
            or r["roi_pixels"] < 0
            or (r["clear_fraction"] is not None and not math.isfinite(r["clear_fraction"]))
        ]
        if bad or not records:
            print(f"SMOKE FAILED: invalid counts for {bad or 'no scenes'}", file=sys.stderr)
            return 3
    try:
        write_csv(args.out_dir / "per_scene.csv", records)
        write_json(args.out_dir / "summary.json", summary)
        write_report_md(args.out_dir / "report.md", summary)
    except OSError as exc:
        print(f"ERROR: cannot write reports: {exc}", file=sys.stderr)
        return 4
    print(
        "SUMMARY wall_time_s={w:.3f} source={s} scenes_in_range={r} "
        "intersecting={i} with_clear={c} clear_pixels={p} out={o}".format(
            w=elapsed,
            s=args.source,
            r=summary["n_scenes_in_range"],
            i=summary["n_intersecting_roi"],
            c=summary["n_with_clear_pixels"],
            p=summary["total_clear_pixels"],
            o=args.out_dir,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
