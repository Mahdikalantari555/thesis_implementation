#!/usr/bin/env python3
"""Dataset validation workflow (openspec D7).

Runs the scientific-integrity checks of the CropStress Agent against an
actual GeoData Engine-compatible raster archive:

    scene discovery -> band read + calibration ranges -> grid alignment
    -> QA mask fractions -> index ranges + NaN propagation
    -> field aggregation -> pixel-selection round-trip
    -> export correctness on a sample -> timing / RAM

Writes a machine-readable ``validation_report.json`` and a human-readable
``validation_summary.md`` into ``--out`` (default ``var/validation/``).

Usage
-----
Self-test against the synthetic demo tree (sandbox-safe)::

    PYTHONPATH=backend python3 scripts/validate_real_dataset.py \
        --root demo_data --dates 8

Real METRIC archive (OWNER machine only — the archive is not present in
the development sandbox)::

    python3 scripts/validate_real_dataset.py \
        --root /path/to/GeoDataEngine --fields /path/to/fields.geojson \
        --product landsat_c2_level2 --dates 30 --out reports/validation

Exit codes: 0 = all checks passed, 1 = one or more checks failed,
2 = fatal error (dataset unreadable, crash).

Honesty rule (source-request §10.3): passing these software checks is
NEVER reported as scientific validation of results; the report and the
summary say so verbatim.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

TOOL_VERSION = "1.0.0"
SPECTRAL_BANDS = ("blue", "green", "red", "nir", "swir1", "swir2", "lst")
INDEX_NAMES = ("ndvi", "savi", "ndmi", "ndwi", "evi", "msi")

DISCLAIMER = (
    "SOFTWARE VALIDATION ONLY. These checks verify that the platform reads, "
    "calibrates, masks, aggregates and exports this dataset correctly. "
    "Passing them is NOT scientific validation of crop-stress results; "
    "scientific conclusions require expert review of real observations."
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Report:
    """Collects checks; failures are stored verbatim."""

    def __init__(self) -> None:
        self.checks: List[Dict[str, Any]] = []

    def add(self, check_id: str, status: str, detail: Any = "",
            date: Optional[str] = None, **extra: Any) -> None:
        entry = {"id": check_id, "status": status, "detail": detail}
        if date:
            entry["date"] = date
        entry.update(extra)
        self.checks.append(entry)

    @property
    def failures(self) -> List[Dict[str, Any]]:
        return [c for c in self.checks if c["status"] == "fail"]

    @property
    def warnings(self) -> List[Dict[str, Any]]:
        return [c for c in self.checks if c["status"] == "warn"]

    @property
    def status(self) -> str:
        return "fail" if self.failures else "pass"


def _frac(arr: np.ndarray) -> float:
    return round(float(arr.mean()), 6) if arr.size else 0.0


# --------------------------------------------------------------------------- #
# Stage checks
# --------------------------------------------------------------------------- #

def check_discovery(prov, dates: List[str], rep: Report) -> None:
    scenes = prov.list_scenes()
    rep.add("scene_discovery", "pass" if scenes else "fail",
            f"{len(scenes)} scene(s) discovered: {[s.date for s in scenes]}",
            n_scenes=len(scenes))
    for s in scenes:
        if s.raster is None:
            # Zarr-only GeoDataEngine scene: declared bands, no readable grid
            # in this deployment — reported explicitly, never silently skipped.
            rep.add("scene_metadata", "warn",
                    f"scene {s.date}: no readable raster grid "
                    f"({s.extra.get('read_error', 'zarr-only scene')})",
                    date=s.date)
            continue
        if not s.raster.crs or not s.raster.width or not s.raster.height:
            rep.add("scene_metadata", "fail",
                    f"scene {s.date}: incomplete raster metadata "
                    f"(crs={s.raster.crs!r}, w={s.raster.width}, h={s.raster.height})",
                    date=s.date)
    fields = prov.list_fields()
    rep.add("field_discovery", "pass" if fields else "warn",
            f"{len(fields)} field polygon(s)", n_fields=len(fields))


def check_alignment(prov, dates: List[str], rep: Report) -> None:
    for d in dates:
        report = prov.validate_alignment(d)
        rep.add("grid_alignment", "pass" if report.aligned else "fail",
                report.to_dict(), date=d)


def check_calibration(prov, dates: List[str], rep: Report, rng) -> Dict[str, Dict[str, Any]]:
    """Read every band with its calibration record; verify once-only scaling."""
    from app.science.calibration import VALID_RANGES

    per_band: Dict[str, Dict[str, Any]] = {}
    for d in dates:
        scene = prov.get_scene(d)
        for band in SPECTRAL_BANDS:
            info = scene.bands.get(band)
            if info is None or str(info.path).startswith("computed:"):
                continue
            rec: Dict[str, Any] = {}
            arr = prov.read_band(d, band, record=rec)
            key = f"{band}"
            agg = per_band.setdefault(key, {
                "unit": rec.get("unit"), "dates_checked": 0,
                "scale_applied": rec.get("scale_applied"),
                "source_dtypes": set(), "problems": set(),
                "max_out_of_range_fraction": 0.0, "max_invalid_fraction": 0.0,
            })
            agg["dates_checked"] += 1
            agg["source_dtypes"].add(str(rec.get("source_dtype")))
            agg["problems"].update(rec.get("problems") or [])
            agg["max_out_of_range_fraction"] = max(
                agg["max_out_of_range_fraction"], float(rec.get("out_of_range_fraction") or 0.0))
            n = int(arr.size)
            agg["max_invalid_fraction"] = max(
                agg["max_invalid_fraction"],
                float(np.count_nonzero(~np.isfinite(arr))) / n if n else 0.0)

            # integer DN source with physical unit MUST be scaled exactly once
            dt = str(rec.get("source_dtype", ""))
            integer_src = dt.startswith(("int", "uint"))
            physical = rec.get("unit") in ("reflectance", "kelvin", "celsius", "index")
            if integer_src and physical and rec.get("scale", 1.0) != 1.0 \
                    and not rec.get("scale_applied"):
                rep.add("calibration_scale_applied", "fail",
                        f"{d}/{band}: integer source (dtype={dt}, unit={rec.get('unit')}, "
                        f"scale={rec.get('scale')}) was NOT scaled — values are raw DN. "
                        f"record={rec}", date=d)
            # direct spot check: returned value == raw*scale+offset (never twice)
            if rec.get("scale_applied"):
                try:
                    import rasterio
                    with rasterio.open(info.path) as ds:
                        rows = rng.integers(0, ds.height, size=64)
                        cols = rng.integers(0, ds.width, size=64)
                        raw = ds.read(1)
                        sample_raw = raw[rows, cols].astype(np.float64)
                        got = arr[rows, cols]
                        nod = rec.get("nodata")
                        keep = np.isfinite(got)
                        if nod is not None:
                            keep &= sample_raw != float(nod)
                        if keep.any():
                            expected = sample_raw[keep] * float(rec["scale"]) + float(rec.get("offset") or 0.0)
                            if not np.allclose(got[keep], expected, rtol=0, atol=1e-9):
                                rep.add("calibration_once_only", "fail",
                                        f"{d}/{band}: returned values deviate from raw*scale+offset "
                                        f"(double-scaling or missing scaling suspected)", date=d)
                except Exception as exc:  # noqa: BLE001
                    rep.add("calibration_once_only", "warn",
                            f"{d}/{band}: spot check skipped: {exc!r}", date=d)

            oor = float(rec.get("out_of_range_fraction") or 0.0)
            bounds = VALID_RANGES.get(str(rec.get("unit")))
            if bounds and oor > 0.5:
                rep.add("calibration_range", "fail",
                        f"{d}/{band}: {oor:.1%} of finite values outside plausible "
                        f"{rec.get('unit')} range {bounds} — calibration metadata likely wrong. "
                        f"problems={rec.get('problems')}", date=d)
            elif bounds and oor > 0.0:
                rep.add("calibration_range", "warn",
                        f"{d}/{band}: {oor:.4%} of finite values outside {bounds}", date=d)
            for problem in rec.get("problems") or []:
                rep.add("calibration_problem_recorded", "warn",
                        f"{d}/{band}: {problem}", date=d)

    for band, agg in per_band.items():
        agg["source_dtypes"] = sorted(agg["source_dtypes"])
        agg["problems"] = sorted(agg["problems"])
    rep.add("calibration_summary", "pass" if per_band else "fail",
            f"{len(per_band)} band(s) checked across {len(dates)} date(s)",
            bands=per_band)
    return per_band


def check_qa(prov, dates: List[str], rep: Report) -> None:
    for d in dates:
        meta = prov.qa_metadata(d)
        convention = str(meta.get("convention", "none"))
        if convention == "none":
            rep.add("qa_convention", "warn",
                    f"{d}: no QA convention resolved — all pixels treated as valid "
                    f"(masking unavailable for this dataset)", date=d)
            continue
        mask = prov.qa_valid_mask(d)
        valid_fraction = _frac(mask)
        if valid_fraction == 0.0:
            rep.add("qa_valid_fraction", "fail",
                    f"{d}: QA convention '{convention}' masks 100% of pixels — "
                    f"convention/config mismatch suspected", date=d)
        elif valid_fraction < 0.05:
            rep.add("qa_valid_fraction", "warn",
                    f"{d}: only {valid_fraction:.2%} of pixels pass QA "
                    f"(convention '{convention}')", date=d)
        else:
            rep.add("qa_valid_fraction", "pass",
                    f"{d}: {valid_fraction:.2%} valid pixels (convention '{convention}')",
                    date=d, valid_fraction=valid_fraction)
        # Landsat C2 bitwise path: cross-check decode vs provider mask on a sample
        if convention == "landsat_c2_qa_pixel" and prov.has_band(d, "qa"):
            from app.science.qa import decode_qa_pixel, valid_mask, default_config

            qa = prov.read_band(d, "qa")
            qa = np.where(np.isfinite(qa), qa, 0).astype(np.int64)
            decoded = decode_qa_pixel(qa)
            direct = valid_mask(qa, default_config(convention))
            if not np.array_equal(direct, mask.astype(bool)):
                rep.add("qa_bitwise_consistency", "fail",
                        f"{d}: provider QA mask disagrees with science.qa decode "
                        f"({int(np.count_nonzero(direct != mask))} pixels differ)", date=d)
            else:
                rep.add("qa_bitwise_consistency", "pass",
                        f"{d}: provider mask == decode_qa_pixel-based mask", date=d,
                        fill_fraction=_frac(decoded["fill"].astype(bool)),
                        cloud_fraction=_frac(decoded["cloud"].astype(bool)),
                        cloud_confidence_levels=sorted(
                            {int(v) for v in np.unique(decoded["cloud_confidence"])}))


def check_indices(prov, dates: List[str], rep: Report) -> None:
    from app.science.indices import REGISTRY, REGISTRY_VERSION, compute_index
    from app.science.calibration import VALID_RANGES

    bounds = VALID_RANGES["index"]
    for d in dates:
        scene = prov.get_scene(d)
        stack = {}
        for band in ("blue", "green", "red", "nir", "swir1", "swir2"):
            info = scene.bands.get(band)
            if info is not None and not str(info.path).startswith("computed:"):
                stack[band] = prov.read_band(d, band)
        for name in INDEX_NAMES:
            definition = REGISTRY[name]
            if not all(b in stack for b in definition.required_bands):
                rep.add("index_computed", "warn",
                        f"{d}/{name}: required bands missing ({definition.required_bands}) "
                        f"— index not computable, no fabrication", date=d)
                continue
            src = {b: stack[b] for b in definition.required_bands}
            out = compute_index(name, src)
            inputs_valid = np.isfinite(src[definition.required_bands[0]])
            for b in definition.required_bands[1:]:
                inputs_valid &= np.isfinite(src[b])
            fabricated = np.isfinite(out) & ~inputs_valid
            n_fab = int(np.count_nonzero(fabricated))
            finite = out[np.isfinite(out)]
            oor = float(np.mean((finite < bounds[0]) | (finite > bounds[1]))) if finite.size else 0.0
            status = "pass"
            detail = (f"{d}/{name}: n={out.size}, nan={int(np.count_nonzero(~np.isfinite(out)))}, "
                      f"min={finite.min() if finite.size else None}, "
                      f"max={finite.max() if finite.size else None}, "
                      f"out_of_range_fraction={oor:.6f}")
            if n_fab:
                status = "fail"
                detail += (f" — FABRICATED VALUES: {n_fab} finite outputs where inputs "
                           f"were invalid (NaN propagation broken)")
            elif oor > 0.01:
                status = "warn"
                detail += f" — {oor:.2%} outside plausible index range {bounds}"
            rep.add("index_values", status, detail, date=d, index=name,
                    version=definition.version, fabricated=n_fab,
                    out_of_range_fraction=round(oor, 6))
    rep.add("index_registry", "pass", f"registry version {REGISTRY_VERSION}",
            registry_version=REGISTRY_VERSION)


def check_field_aggregation(prov, dates: List[str], rep: Report) -> None:
    from app.science.indices import compute_index

    d = dates[0]
    mask = prov.field_mask(d)
    valid = prov.qa_valid_mask(d)
    stack = {}
    for band in ("red", "nir"):
        if prov.has_band(d, band):
            stack[band] = prov.read_band(d, band)
    ndvi = compute_index("ndvi", stack) if {"red", "nir"} <= set(stack) else None
    fields = prov.list_fields()
    n_checked = 0
    for num, fld in enumerate(fields, start=1):
        fm = mask == num
        n_pix = int(fm.sum())
        if n_pix == 0:
            rep.add("field_mask_coverage", "warn",
                    f"{d}/{fld.id}: field polygon rasterizes to 0 pixels", date=d)
            continue
        fvalid = fm & valid
        entry: Dict[str, Any] = {"field_id": fld.id, "n_pixels": n_pix,
                                 "n_valid": int(fvalid.sum()),
                                 "valid_fraction": round(float(fvalid.sum() / n_pix), 4)}
        if ndvi is not None:
            vals = ndvi[fvalid]
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                if fvalid.any():
                    entry["ndvi_mean"] = None
                    entry["note"] = "no finite NDVI among valid pixels"
            else:
                entry["ndvi_mean"] = round(float(vals.mean()), 4)
                if not (-1.5 <= entry["ndvi_mean"] <= 2.5):
                    rep.add("field_aggregation", "fail",
                            f"{d}/{fld.id}: mean NDVI {entry['ndvi_mean']} outside plausible "
                            f"index range — aggregation bug", date=d)
        # no-valid-pixel fields must NOT yield a numeric aggregate
        if entry.get("n_valid") == 0 and entry.get("ndvi_mean") is not None:
            rep.add("field_aggregation", "fail",
                    f"{d}/{fld.id}: numeric NDVI mean reported with 0 valid pixels "
                    f"(fabrication)", date=d)
        n_checked += 1
    rep.add("field_aggregation_summary", "pass" if n_checked else "fail",
            f"{d}: aggregated {n_checked}/{len(fields)} fields (valid pixels only)",
            date=d, fields_checked=n_checked)


def check_pixel_roundtrip(prov, dates: List[str], rep: Report, rng) -> None:
    from app.science.spatial import (
        pixel_center_xy, pixel_to_lonlat, lonlat_to_pixel, xy_to_lonlat,
        pixel_centers_xy,
    )

    n_bad = 0
    n_checked = 0
    for d in dates[:3]:
        scene = prov.get_scene(d)
        H, W = scene.raster.height, scene.raster.width
        rows = rng.integers(0, H, size=25)
        cols = rng.integers(0, W, size=25)
        for r, c in zip(rows, cols):
            r, c = int(r), int(c)
            lon, lat = pixel_to_lonlat(scene.raster.transform, scene.raster.crs, r, c)
            r2, c2 = lonlat_to_pixel(scene.raster.transform, scene.raster.crs, lon, lat)
            n_checked += 1
            if (r2, c2) != (r, c):
                n_bad += 1
                rep.add("pixel_roundtrip", "fail",
                        f"{d}: pixel ({r},{c}) -> lonlat ({lon:.6f},{lat:.6f}) -> pixel "
                        f"({r2},{c2}) — inverse affine inconsistent", date=d)
        # vectorized path must equal the scalar path
        xs, ys = pixel_centers_xy(scene.raster.transform, rows.astype(int), cols.astype(int))
        lons, lats = xy_to_lonlat(scene.raster.crs, xs, ys)
        for i, (r, c) in enumerate(zip(rows, cols)):
            lon_s, lat_s = pixel_to_lonlat(scene.raster.transform, scene.raster.crs,
                                           int(r), int(c))
            if not (math.isclose(float(lons[i]), lon_s, abs_tol=1e-9)
                    and math.isclose(float(lats[i]), lat_s, abs_tol=1e-9)):
                n_bad += 1
                rep.add("pixel_roundtrip_vectorized", "fail",
                        f"{d}: vectorized center for ({int(r)},{int(c)}) deviates from "
                        f"scalar computation", date=d)
        # explicit affine formula check on one pixel
        a, b, c0, d0, e, f = scene.raster.transform
        x, y = pixel_center_xy(scene.raster.transform, 3, 5)
        if not (math.isclose(x, c0 + 5.5 * a + 3 * b, abs_tol=1e-9)
                and math.isclose(y, f + 5 * d0 + 3.5 * e, abs_tol=1e-9)):
            rep.add("pixel_center_affine", "fail",
                    f"{d}: pixel_center_xy does not match the affine transform formula",
                    date=d)
    if n_bad == 0:
        rep.add("pixel_roundtrip", "pass",
                f"{n_checked} pixel(s): row/col -> lon/lat -> row/col round-trip exact; "
                f"vectorized path agrees; centers follow the true affine transform")


def check_export_correctness(prov, dates: List[str], rep: Report, rng,
                             max_pixels: int) -> None:
    """Windowed reads (the export path) must equal full reads exactly."""
    d = dates[0]
    scene = prov.get_scene(d)
    H, W = scene.raster.height, scene.raster.width
    mask = prov.field_mask(d)
    valid = prov.qa_valid_mask(d)
    cand = np.argwhere((mask > 0) & valid)
    if cand.size == 0:
        cand = np.argwhere(mask > 0)
    if cand.size == 0:
        rep.add("export_sample", "warn", f"{d}: no candidate pixels for export check",
                date=d)
        return
    take = min(max_pixels, len(cand))
    sel = cand[rng.choice(len(cand), size=take, replace=False)]
    rows, cols = sel[:, 0], sel[:, 1]
    order = np.lexsort((cols, rows))
    rows, cols = rows[order], cols[order]

    CHUNK = 4096
    mismatches = 0
    for band in ("red", "nir"):
        if not prov.has_band(d, band):
            continue
        full = prov.read_band(d, band)
        got = np.full(rows.shape, np.nan)
        for start in range(0, rows.size, CHUNK):
            idx = np.arange(start, min(start + CHUNK, rows.size))
            br, bc = rows[idx], cols[idx]
            r0, r1 = int(br.min()), int(br.max()) + 1
            win = prov.read_band(d, band, window=(r0, 0, r1 - r0, W))
            got[idx] = win[br - r0, bc]
        both = np.isfinite(full[rows, cols]) & np.isfinite(got)
        diff = np.abs(full[rows, cols][both] - got[both])
        n_bad = int(np.count_nonzero(diff > 1e-12)) + int(
            np.count_nonzero(np.isfinite(full[rows, cols]) != np.isfinite(got)))
        mismatches += n_bad
        if n_bad:
            rep.add("export_windowed_reads", "fail",
                    f"{d}/{band}: windowed chunk reads differ from the full read at "
                    f"{n_bad}/{take} sampled pixels (max |diff|={float(diff.max()) if diff.size else 0:.3e})",
                    date=d)
    if mismatches == 0:
        rep.add("export_windowed_reads", "pass",
                f"{d}: {take} sampled pixels; chunked windowed reads are bit-identical "
                f"to full-array reads for red/nir", date=d, sample_size=take)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def build_provider(args) -> Tuple[Any, str, Dict[str, Any]]:
    from app.providers.geodataengine import GeoDataEngineAdapter

    root = Path(args.root).expanduser().resolve()
    manifest_path = root / "manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    synthetic = bool(manifest.get("synthetic", False))
    fields_path = Path(args.fields).expanduser().resolve() if args.fields \
        else root / manifest.get("fields_file", "fields.geojson")
    prov = GeoDataEngineAdapter(
        root=root,
        fields_path=fields_path if fields_path.exists() else None,
        manifest=manifest,
        synthetic=synthetic,
        scene_subdir=manifest.get("scene_subdir", "scenes"),
        qa_convention=args.qa_convention or manifest.get("qa_convention"),
        product=args.product or manifest.get("product"),
    )
    kind = "synthetic" if synthetic else "real"
    dataset = {
        "root": str(root),
        "dataset_id": manifest.get("dataset_id"),
        "dataset_kind": kind,
        "product": prov.product,
        "fields_file": str(fields_path) if fields_path.exists() else None,
        "manifest_synthetic_flag": synthetic,
    }
    return prov, kind, dataset


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="GeoData Engine-compatible dataset root")
    ap.add_argument("--fields", default=None, help="fields GeoJSON (default: root/fields.geojson)")
    ap.add_argument("--dates", type=int, default=30, help="max dates to validate (default 30)")
    ap.add_argument("--out", default=str(ROOT / "var" / "validation"),
                    help="output directory (default var/validation)")
    ap.add_argument("--product", default=None,
                    help="dataset product, e.g. landsat_c2_level2 (enables C2 defaults)")
    ap.add_argument("--qa-convention", default=None,
                    help="force a QA convention (default: manifest/auto)")
    ap.add_argument("--max-pixels", type=int, default=5000,
                    help="export sample size (default 5000)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed (default 42)")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    rep = Report()
    rng = np.random.default_rng(args.seed)
    timings: Dict[str, float] = {}
    fatal: Optional[str] = None
    dataset: Dict[str, Any] = {}
    kind = "unknown"
    n_dates = 0
    n_dates_available: Optional[int] = None
    prov = None

    try:
        prov, kind, dataset = build_provider(args)
        all_dates = prov.scene_dates()
        n_dates_available = len(all_dates)
        # Zarr-only scenes (no readable grid without the zarr stack) are
        # excluded from raster stages and reported explicitly instead of
        # crashing the run.
        readable_dates: List[str] = []
        unreadable_dates: List[str] = []
        for d in all_dates:
            try:
                scene = prov.get_scene(d)
            except Exception:
                readable_dates.append(d)  # let the discovery stage report it
                continue
            if getattr(scene, "raster", None) is None:
                unreadable_dates.append(d)
            else:
                readable_dates.append(d)
        if unreadable_dates:
            rep.add("discovery", "warn",
                    f"{len(unreadable_dates)} scene(s) excluded from raster "
                    f"stages (no readable grid, e.g. zarr-only): {unreadable_dates[:10]}")
        dates = (readable_dates or all_dates)[: max(1, args.dates)]
        n_dates = len(dates)

        for stage, fn in (
            ("discovery", lambda: check_discovery(prov, dates, rep)),
            ("alignment", lambda: check_alignment(prov, dates, rep)),
            ("calibration", lambda: check_calibration(prov, dates, rep, rng)),
            ("qa", lambda: check_qa(prov, dates, rep)),
            ("indices", lambda: check_indices(prov, dates, rep)),
            ("field_aggregation", lambda: check_field_aggregation(prov, dates, rep)),
            ("pixel_roundtrip", lambda: check_pixel_roundtrip(prov, dates, rep, rng)),
            ("export_correctness", lambda: check_export_correctness(
                prov, dates, rep, rng, args.max_pixels)),
        ):
            ts = time.perf_counter()
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                rep.add(stage, "fail", f"stage crashed: {exc!r}\n{traceback.format_exc()}")
            timings[stage] = round(time.perf_counter() - ts, 3)
    except Exception as exc:  # noqa: BLE001
        fatal = f"{exc!r}\n{traceback.format_exc()}"

    ru = resource.getrusage(resource.RUSAGE_SELF)
    ram_mb = round(ru.ru_maxrss / 1024.0, 1) if platform.system() != "Darwin" \
        else round(ru.ru_maxrss / (1024.0 * 1024.0), 1)
    total_s = round(time.perf_counter() - t0, 2)

    report: Dict[str, Any] = {
        "tool": "validate_real_dataset.py",
        "tool_version": TOOL_VERSION,
        "generated_at": _now(),
        "dataset": dataset,
        "dataset_kind": kind,
        "n_dates_available": n_dates_available,
        "n_dates_checked": n_dates,
        "status": "fatal" if fatal else rep.status,
        "fatal_error": fatal,
        "counts": {
            "checks": len(rep.checks),
            "pass": sum(1 for c in rep.checks if c["status"] == "pass"),
            "warn": len(rep.warnings),
            "fail": len(rep.failures),
        },
        "checks": rep.checks,
        "failures_verbatim": [c["detail"] for c in rep.failures],
        "performance": {
            "total_seconds": total_s,
            "stage_seconds": timings,
            "peak_ram_mb": ram_mb,
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "software_validation_only": True,
        "disclaimer": DISCLAIMER,
    }
    # simplify non-JSON types defensively
    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, set):
            return sorted(_clean(v) for v in obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    report = _clean(report)

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation_report.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    (out_dir / "validation_summary.md").write_text(
        _summary_md(report), encoding="utf-8")

    print(f"[validate] status={report['status']} "
          f"checks={report['counts']['checks']} pass={report['counts']['pass']} "
          f"warn={report['counts']['warn']} fail={report['counts']['fail']} "
          f"time={total_s}s peak_ram={ram_mb}MB")
    print(f"[validate] report -> {out_dir / 'validation_report.json'}")
    for f in report["failures_verbatim"][:10]:
        print(f"[validate] FAILURE: {f}")
    return 2 if fatal else (1 if rep.failures else 0)


def _summary_md(report: Dict[str, Any]) -> str:
    ds = report["dataset"]
    lines = [
        "# Dataset validation summary",
        "",
        f"- Generated: `{report['generated_at']}` · tool `{report['tool']}` "
        f"v{report['tool_version']}",
        f"- Dataset: `{ds.get('root')}` · id: `{ds.get('dataset_id')}` · "
        f"kind: **{report['dataset_kind']}** · product: `{ds.get('product')}`",
        f"- Dates checked: {report['n_dates_checked']}",
        f"- Status: **{report['status'].upper()}** — "
        f"{report['counts']['pass']} pass / {report['counts']['warn']} warn / "
        f"{report['counts']['fail']} fail",
        f"- Performance: {report['performance']['total_seconds']} s total, "
        f"peak RAM {report['performance']['peak_ram_mb']} MB "
        f"({report['performance']['platform']}, Python {report['performance']['python']})",
        "",
        "> " + DISCLAIMER,
        "",
    ]
    if report.get("fatal_error"):
        lines += ["## Fatal error", "", "```", str(report["fatal_error"]), "```", ""]
    lines += ["## Stage timings", "", "| stage | seconds |", "|---|---|"]
    for stage, secs in report["performance"]["stage_seconds"].items():
        lines.append(f"| {stage} | {secs} |")
    lines.append("")
    fails = [c for c in report["checks"] if c["status"] == "fail"]
    warns = [c for c in report["checks"] if c["status"] == "warn"]
    if fails:
        lines += ["## Failures (verbatim)", ""]
        lines += [f"- **{c['id']}**" + (f" ({c['date']})" if c.get("date") else "")
                  + f": {c['detail']}" for c in fails]
        lines.append("")
    if warns:
        lines += ["## Warnings", ""]
        lines += [f"- {c['id']}" + (f" ({c['date']})" if c.get("date") else "")
                  + f": {c['detail']}" for c in warns[:40]]
        if len(warns) > 40:
            lines.append(f"- … {len(warns) - 40} more (see JSON)")
        lines.append("")
    lines += ["## Checks", "", "| id | status | date | detail |", "|---|---|---|---|"]
    for c in report["checks"]:
        if c["id"] in ("calibration_summary",):
            continue
        detail = str(c["detail"]).replace("\n", " ").replace("|", "\\|")
        if len(detail) > 160:
            detail = detail[:157] + "..."
        lines.append(f"| {c['id']} | {c['status']} | {c.get('date', '')} | {detail} |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
