"""GDE/Planetary-Computer HLS date audit: which ROI-covered dates are <20% cloudy.

Uses GeoDataEngine's own fetchers for the MPC search, item signing, windowed
Fmask clipping and HlsFmaskMasker cloud fraction.  No reflectance band is
downloaded.  The two HLS products are reported separately and then merged into
a single date list for gap analysis.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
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
from tqdm import tqdm

from data_engine.io.planetary_computer_fetcher import (
    HLSL30Fetcher,
    HLSS30Fetcher,
)
from data_engine.preprocess.cloud_mask import HlsFmaskMasker

REPO = Path(__file__).resolve().parents[1]
THESIS = REPO.parent
DEFAULT_ROI = THESIS / "Data" / "RoI" / "Extent.geojson"
DEFAULT_OUT = REPO / "reports" / "audits" / "gde_mpc_hls_dates"
CLOUD_LIMIT = 0.20
WORKERS = 24
MPC_COLLECTIONS = ("hls2-l30", "hls2-s30")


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


def measure(item: Any, fetcher: Any, bbox: list[float], epsg: int) -> dict[str, Any]:
    masker = HlsFmaskMasker()
    signed = fetcher._sign_item(item)
    data, _transform, _crs, _nodata = fetcher._windowed_read(
        signed, "Fmask", bbox, epsg, is_fmask=True
    )
    arr = np.asarray(data)
    return {
        "roi_cloud_fraction": float(masker.roi_cloud_fraction(arr)),
        "fmask_nodata_fraction": float(np.count_nonzero(arr == 255) / arr.size),
        "fmask_shape": f"{arr.shape[0]}x{arr.shape[1]}",
        "status": "ok",
        "reason": None,
    }


def gap_stats(dates: list[date]) -> dict[str, Any]:
    if len(dates) < 2:
        return {"n_gaps": 0, "note": "fewer than two qualifying dates"}
    gaps = [(b - a).days for a, b in zip(dates, dates[1:])]
    pairs = [
        {"from": a.isoformat(), "to": b.isoformat(), "days": (b - a).days}
        for a, b in zip(dates, dates[1:])
    ]
    ordered = sorted(pairs, key=lambda p: -p["days"])
    return {
        "n_gaps": len(gaps),
        "min_days": min(gaps),
        "median_days": statistics.median(gaps),
        "mean_days": round(statistics.fmean(gaps), 3),
        "p90_days": round(float(np.percentile(gaps, 90)), 3),
        "max_days": max(gaps),
        "gaps_ge_30d": sum(g >= 30 for g in gaps),
        "gaps_ge_60d": sum(g >= 60 for g in gaps),
        "gaps_ge_90d": sum(g >= 90 for g in gaps),
        "longest_gaps": ordered[:12],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi", type=Path, default=DEFAULT_ROI)
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=None, help="cap candidates per product")
    args = parser.parse_args(argv)

    started = time.monotonic()
    roi = gpd.read_file(args.roi)
    if len(roi) != 1 or roi.geometry.iloc[0] is None:
        raise SystemExit(f"ROI must contain one non-empty geometry: {args.roi}")
    geom = roi.geometry.iloc[0]
    bbox = [float(v) for v in geom.bounds]
    roi_sha = sha256_file(args.roi)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Any, Any]] = []
    search_counts: dict[str, dict[str, int]] = {}
    for label, cls, collection in (
        ("L30", HLSL30Fetcher, "hls2-l30"),
        ("S30", HLSS30Fetcher, "hls2-s30"),
    ):
        fetcher = cls(max_cloud_cover=100.0)
        items = fetcher._search_scenes_by_bbox(
            bbox,
            datetime.fromisoformat(args.start),
            datetime.fromisoformat(args.end),
            0.0,
        )
        covered = [it for it in items if shape(it.geometry).covers(geom)]
        if args.limit is not None:
            items = items[: args.limit]
            covered = covered[: args.limit]
        search_counts[collection] = {
            "mpc_items": len(items),
            "geometry_covers_roi": len(covered),
        }
        jobs.extend((label, item, fetcher) for item in covered)
        print(f"GDE MPC search {collection}: {len(items)} items, {len(covered)} cover ROI")

    progress_path = out_dir / "progress.jsonl"
    records: list[dict[str, Any]] = []
    with progress_path.open("w", encoding="utf-8") as progress:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {
                pool.submit(measure, item, fetcher, bbox, fetcher._get_utm_epsg(bbox)): (
                    label,
                    item,
                    fetcher,
                )
                for label, item, fetcher in jobs
            }
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="GDE Fmask audit", unit="scene"
            ):
                label, item, scene_fetcher = futures[future]
                try:
                    measured = future.result()
                except Exception as exc:  # noqa: BLE001
                    measured = {
                        "roi_cloud_fraction": None,
                        "fmask_nodata_fraction": None,
                        "fmask_shape": None,
                        "status": "error",
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                scene_date = item.properties["datetime"][:10]
                record = {
                    "product": label,
                    "collection": f"hls2-{label.lower()}",
                    "date": scene_date,
                    "item_id": item.id,
                    "tile": scene_fetcher._tile_from_item(item),
                    "stac_cloud_cover": item.properties.get("eo:cloud_cover"),
                    "geometry_covers_roi": True,
                    **measured,
                }
                record["qualifies"] = bool(
                    measured["status"] == "ok"
                    and measured["roi_cloud_fraction"] is not None
                    and measured["roi_cloud_fraction"] <= CLOUD_LIMIT
                    and measured["fmask_nodata_fraction"] == 0.0
                )
                records.append(record)
                progress.write(json.dumps(record, ensure_ascii=False) + "\n")

    records.sort(key=lambda r: (r["date"], r["product"], r["item_id"]))
    csv_path = out_dir / "per_scene.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    qualified = [r for r in records if r["qualifies"]]
    all_dates = sorted({date.fromisoformat(r["date"]) for r in qualified})
    by_product = {
        label: sorted({date.fromisoformat(r["date"]) for r in qualified if r["product"] == label})
        for label in ("L30", "S30")
    }
    span_days = (all_dates[-1] - all_dates[0]).days if len(all_dates) > 1 else 0
    summary = {
        "data_source": "GDE -> Microsoft Planetary Computer STAC",
        "endpoint": "https://planetarycomputer.microsoft.com/api/stac/v1",
        "collections": list(MPC_COLLECTIONS),
        "roi": {"path": str(args.roi), "sha256": roi_sha, "bbox_wgs84": bbox},
        "date_range": {"start": args.start, "end": args.end},
        "cloud_rule": (
            "HlsFmaskMasker roi_cloud_fraction on ROI-clipped Fmask <= 0.20; "
            "geometry covers ROI; Fmask nodata fraction == 0"
        ),
        "search": search_counts,
        "scenes_measured": len(records),
        "scenes_error": sum(r["status"] == "error" for r in records),
        "scenes_qualifying": len(qualified),
        "qualifying_dates_merged": [d.isoformat() for d in all_dates],
        "qualifying_dates_by_product": {
            k: [d.isoformat() for d in v] for k, v in by_product.items()
        },
        "qualifying_dates_by_year": {
            str(y): sum(1 for d in all_dates if d.year == y)
            for y in range(int(args.start[:4]), int(args.end[:4]) + 1)
        },
        "merged_date_span_days": span_days,
        "calendar_days_span": span_days + 1,
        "days_with_qualifying_data": len(all_dates),
        "gaps": gap_stats(all_dates),
        "gaps_by_product": {k: gap_stats(v) for k, v in by_product.items()},
        "git_sha": git_sha(),
        "script_sha256": sha256_file(Path(__file__)),
        "wall_time_s": round(time.monotonic() - started, 3),
        "outputs": {
            "progress": str(progress_path),
            "per_scene_csv": str(csv_path),
            "summary_json": str(out_dir / "summary.json"),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# GDE / Planetary Computer HLS date audit",
        "",
        f"- ROI: `{args.roi}` (sha256 `{roi_sha}`)",
        f"- Range: {args.start} … {args.end}",
        "- Cloud rule: GDE `HlsFmaskMasker` on ROI-clipped Fmask ≤ 20 %, footprint covers ROI, Fmask nodata = 0",
        f"- GDE MPC items: L30 {search_counts['hls2-l30']['mpc_items']}, S30 {search_counts['hls2-s30']['mpc_items']}",
        f"- Full-ROI footprints: L30 {search_counts['hls2-l30']['geometry_covers_roi']}, S30 {search_counts['hls2-s30']['geometry_covers_roi']}",
        f"- Scenes measured: {len(records)}; errors: {summary['scenes_error']}",
        f"- Qualifying scenes: {len(qualified)}; distinct dates: {len(all_dates)}",
        f"- Median merged gap: {summary['gaps'].get('median_days')} d; max gap: {summary['gaps'].get('max_days')} d",
        f"- Wall time: {summary['wall_time_s']} s; git SHA: {summary['git_sha']}",
        "",
        "All values are computed from GDE's MPC search and ROI-clipped Fmask reads; no reflectance band was downloaded.",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"SUMMARY dates={len(all_dates)} scenes={len(records)} qualifying={len(qualified)} "
        f"median_gap={summary['gaps'].get('median_days')} max_gap={summary['gaps'].get('max_days')} "
        f"out={out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
