"""Deterministic synthetic agricultural demo dataset generator.

Produces a geographically coherent fake agricultural area (fictitious fields
near 51°N / 8.5°E) with per-date GeoTIFF band stacks in the same physical
layout the real GeoData Engine will provide::

    demo_data/
      manifest.json
      fields.geojson
      scenes/YYYY-MM-DD/{blue,green,red,nir,swir1,swir2,ndvi,ndmi,lst,qa}.tif

Everything is seeded (default seed=42) so regeneration is bit-identical.
All output is labelled synthetic — the UI and reports repeat this disclaimer.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import zoom as ndi_zoom

DEFAULT_SEED = 42
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024

# Fictitious but plausible agricultural window in Hesse, Germany
WEST, SOUTH = 8.34, 50.87
DLON = 0.34
DLAT = DLON * math.cos(math.radians(51.0))  # square pixels at ~51°N

DEFAULT_DATES = [
    "2025-04-12", "2025-04-26", "2025-05-10", "2025-05-24",
    "2025-06-07", "2025-06-21", "2025-07-05", "2025-07-19",
]

# Seasonal green-up curve (April -> July)
PHENOLOGY = [0.40, 0.55, 0.72, 0.87, 0.96, 1.00, 0.92, 0.82]
WARMING = [0, 1, 3, 5, 7, 8, 7, 6]

CROPS = [
    "winter_wheat", "spring_barley", "maize", "rapeseed",
    "sugar_beet", "soybean", "winter_wheat", "triticale",
    "maize", "barley", "rapeseed", "winter_wheat",
]

# Field grid in raster-fraction space (x: west->east, y: north->south)
N_COLS, N_ROWS = 4, 3
FIELD_W, FIELD_H = 0.19, 0.24
GAP_X, GAP_Y = 0.045, 0.07
START_X = (1.0 - (N_COLS * FIELD_W + (N_COLS - 1) * GAP_X)) / 2.0
START_Y = (1.0 - (N_ROWS * FIELD_H + (N_ROWS - 1) * GAP_Y)) / 2.0

RIVER_PTS = [(0.00, 0.70), (0.28, 0.615), (0.55, 0.70), (0.80, 0.635), (1.00, 0.695)]
ROAD_PTS = [(0.185, 1.00), (0.225, 0.00)]
ROAD2_PTS = [(0.00, 0.30), (1.00, 0.265)]


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def _smooth_noise(rng: np.random.Generator, h: int, w: int, low: int, order: int = 1) -> np.ndarray:
    """Smooth noise in [0, 1] at (h, w) generated from a coarse grid."""
    g = rng.random((max(2, low), max(2, int(low * w / h))))
    z = ndi_zoom(g, (h / g.shape[0], w / g.shape[1]), order=order, mode="reflect")
    z = z[:h, :w]
    if z.shape != (h, w):  # pragma: no cover
        z = np.resize(z, (h, w))
    lo, hi = z.min(), z.max()
    if hi - lo < 1e-9:
        return np.zeros((h, w))
    return (z - lo) / (hi - lo)


def _field_boxes(fx: float, fy: float, fw: float, fh: float) -> Tuple[float, float, float, float]:
    """Field rectangle in raster-fraction space -> (x0, y0, x1, y1)."""
    return fx, fy, fx + fw, fy + fh


def _ellipse_mask(h: int, w: int, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    """Boolean ellipse mask; center/radii in pixel coordinates."""
    ys, xs = np.ogrid[:h, :w]
    return ((xs - cx) / max(rx, 1e-6)) ** 2 + ((ys - cy) / max(ry, 1e-6)) ** 2 <= 1.0


def _rasterize_line(pts_px: List[Tuple[float, float]], h: int, w: int, width_px: float) -> np.ndarray:
    from shapely.geometry import LineString
    from rasterio import features as rio_features
    from affine import Affine

    line = LineString(pts_px).buffer(width_px, cap_style=2, join_style=1)
    return rio_features.rasterize(
        [(line, 1)],
        out_shape=(h, w),
        transform=Affine(1, 0, 0, 0, -1, h),
        fill=0,
        dtype=np.uint8,
    ).astype(bool)


# --------------------------------------------------------------------------- #
# Main generator
# --------------------------------------------------------------------------- #
def generate(
    root: Path | str,
    seed: int = DEFAULT_SEED,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    dates: Optional[List[str]] = None,
    force: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Generate the synthetic demo dataset. Idempotent unless ``force``."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and not force:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        if (
            existing.get("seed") == seed
            and existing.get("width") == width
            and existing.get("height") == height
            and (dates is None or existing.get("dates") == list(dates))
        ):
            return existing

    import rasterio
    from affine import Affine
    from shapely.geometry import Polygon, mapping

    dates = list(dates or DEFAULT_DATES)
    rng = np.random.default_rng(seed)
    def say(msg: str) -> None:
        if not quiet:
            print(f"[demo] {msg}")

    root.mkdir(parents=True, exist_ok=True)
    scenes_root = root / "scenes"
    scenes_root.mkdir(exist_ok=True)

    north = SOUTH + DLAT
    res_x = DLON / width
    res_y = DLAT / height
    transform = Affine(res_x, 0.0, WEST, 0.0, -res_y, north)
    bounds = (WEST, SOUTH, WEST + DLON, SOUTH + DLAT)

    # ------------------------------------------------------------------ #
    # 1. Field polygons (fraction space -> lon/lat, with corner jitter)
    # ------------------------------------------------------------------ #
    fields = []
    for r in range(N_ROWS):
        for c in range(N_COLS):
            idx = r * N_COLS + c
            fid = f"R12-{idx + 1:02d}"
            x0 = START_X + c * (FIELD_W + GAP_X)
            y0 = START_Y + r * (FIELD_H + GAP_Y)
            x1, y1 = x0 + FIELD_W, y0 + FIELD_H
            # jitter corners deterministically
            corners_frac = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            jitter = rng.uniform(-1, 1, size=(4, 2)) * np.array([0.004, 0.006])
            coords = []
            for (fx, fy), (jx, jy) in zip(corners_frac, jitter):
                lon = WEST + min(max(fx + jx, 0.01), 0.99) * DLON
                lat = north - min(max(fy + jy, 0.01), 0.99) * DLAT
                coords.append((lon, lat))
            poly = Polygon(coords)
            area_m2 = abs(poly.area) * (111_320.0 ** 2) * math.cos(math.radians(51.0))
            fields.append(
                {
                    "id": fid,
                    "name": fid,
                    "crop": CROPS[idx % len(CROPS)],
                    "geometry": mapping(poly),
                    "area_ha": area_m2 / 10_000.0,
                    "centroid": [poly.centroid.x, poly.centroid.y],
                    # fraction-space bbox (used by injections)
                    "_fx0": x0, "_fy0": y0, "_fx1": x1, "_fy1": y1,
                }
            )
    say(f"{len(fields)} fields laid out ({N_COLS}x{N_ROWS} grid)")

    # ------------------------------------------------------------------ #
    # 2. Static spatial fields (shared across dates)
    # ------------------------------------------------------------------ #
    h, w = height, width
    yy = np.linspace(0, 1, h)[:, None] * np.ones((1, w))
    xx = np.ones((h, 1)) * np.linspace(0, 1, w)[None, :]

    # Soil brightness varies at ~170px scale: nearly constant inside a field
    # (between-field soil differences remain and are removed by per-field
    # normalization at detection time).
    soil_b = _smooth_noise(rng, h, w, low=max(4, h // 6), order=3)
    veg_bg = _smooth_noise(rng, h, w, low=14, order=2)       # natural vegetation
    # Within-field texture at ~4px scale: averages out at patch level so
    # natural intra-field variation has thin (Gaussian-like) tails.
    texture = _smooth_noise(rng, h, w, low=max(8, w // 4), order=1)
    cloud_noise = _smooth_noise(rng, h, w, low=8, order=3)   # cloud field
    inj_texture = _smooth_noise(rng, h, w, low=max(8, w // 8), order=1)

    # River + roads (static masks; qa=3 = water/road, excluded from detection)
    def to_px(fx: float, fy: float) -> Tuple[float, float]:
        return fx * w, fy * h

    river = _rasterize_line([to_px(*p) for p in RIVER_PTS], h, w, width_px=max(3.0, w / 200))
    road = _rasterize_line([to_px(*p) for p in ROAD_PTS], h, w, width_px=max(1.5, w / 420))
    road |= _rasterize_line([to_px(*p) for p in ROAD2_PTS], h, w, width_px=max(1.5, w / 420))

    # Field index raster (for masking injections to their own field)
    from rasterio import features as rio_features

    field_shapes = [(f["geometry"], i + 1) for i, f in enumerate(fields)]
    field_idx = rio_features.rasterize(
        field_shapes, out_shape=(h, w), transform=transform, fill=0, dtype=np.int32
    )

    def field_pixel_bbox(field: Dict[str, Any]) -> Tuple[int, int, int, int]:
        """(row0, col0, row1, col1) pixel bbox of a field (clipped)."""
        r0 = int(np.clip(round(field["_fy0"] * h), 0, h))
        r1 = int(np.clip(round(field["_fy1"] * h), 0, h))
        c0 = int(np.clip(round(field["_fx0"] * w), 0, w))
        c1 = int(np.clip(round(field["_fx1"] * w), 0, w))
        return r0, c0, r1, c1

    field_bboxes = {f["id"]: field_pixel_bbox(f) for f in fields}
    field_by_id = {f["id"]: f for f in fields}

    # ------------------------------------------------------------------ #
    # 3. Phenology parameters per field
    # ------------------------------------------------------------------ #
    phen = {}
    for f in fields:
        phen[f["id"]] = {
            "ndvi_max": float(rng.uniform(0.74, 0.87)),
            "offset": float(rng.uniform(-0.04, 0.04)),
            "phase": float(rng.uniform(-0.4, 0.4)),
        }

    # ------------------------------------------------------------------ #
    # 4. Injection catalogue (synthetic anomalies; fraction-of-field space)
    # ------------------------------------------------------------------ #
    injections = [
        {
            "id": "INJ-01", "field_id": "R12-06", "kind": "temporal_growth_decline",
            "dates": dates[4:], "center": (0.72, 0.50), "radii": (0.24, 0.28),
            "amounts": [0.35, 0.55, 0.75, 0.85],
            "description": "Progressive browning in the eastern part of R12-06 from 2025-06-07.",
        },
        {
            "id": "INJ-02", "field_id": "R12-03", "kind": "spectral_artifact",
            "dates": [dates[5]], "rect": (0.34, 0.34, 0.66, 0.62),
            "description": "Single-date stripe artifact (odd rows: blue/swir boosted, nir dropped).",
        },
        {
            "id": "INJ-03", "field_id": "R12-09", "kind": "spatial_persistent",
            "dates": dates, "center": (0.50, 0.48), "radii": (0.17, 0.15),
            "nir_scale": 0.74, "red_scale": 1.30,
            "description": "Constant circular low-vigour patch (center-pivot-like) in R12-09.",
        },
        {
            "id": "INJ-04", "field_id": "R12-11", "kind": "temporal_late_drop",
            "dates": dates[6:], "center": (0.30, 0.68), "radii": (0.17, 0.16),
            "amount": 0.60,
            "description": "Late-season NDVI drop in the south-west of R12-11.",
        },
        {
            "id": "INJ-05", "field_id": "R12-05", "kind": "subtle_weak",
            "dates": dates, "center": (0.60, 0.35), "radii": (0.16, 0.14),
            "nir_scale": 0.93, "red_scale": 1.10,
            "description": "Weak, borderline depression in R12-05 (may yield uncertain observations).",
        },
        {
            "id": "INJ-06", "field_id": "R12-02", "kind": "normal_variation",
            "dates": dates, "description": "Naturally sandier, brighter soil -> lower baseline NDVI (normal).",
        },
    ]

    def field_mask_of(field_id: str) -> np.ndarray:
        return field_idx == (list(field_by_id).index(field_id) + 1)

    # ------------------------------------------------------------------ #
    # 5. Per-date rendering
    # ------------------------------------------------------------------ #
    manifest_scenes: Dict[str, Any] = {}
    for t, date in enumerate(dates):
        scene_dir = scenes_root / date
        scene_dir.mkdir(parents=True, exist_ok=True)

        # ---- base reflectance via soil/vegetation endmember mixing -------- #
        ndvi_target = np.full((h, w), np.nan, dtype=np.float64)
        for f in fields:
            p = phen[f["id"]]
            frac_t = PHENOLOGY[min(t, len(PHENOLOGY) - 1)]
            # gentle phase shift of the season per field
            shifted = np.clip(frac_t + p["phase"] * 0.03, 0.0, 1.0)
            base = shifted * p["ndvi_max"] + p["offset"]
            ndvi_target[field_mask_of(f["id"])] = base
        # background natural vegetation
        bg = 0.14 + 0.42 * veg_bg
        ndvi_target = np.where(np.isfinite(ndvi_target), ndvi_target, bg)
        ndvi_target = ndvi_target + (texture - 0.5) * 0.05
        # per-date small noise
        ndvi_target = ndvi_target + rng.normal(0, 0.02, size=(h, w))
        ndvi_target = np.clip(ndvi_target, -0.1, 0.95)

        # soil & vegetation endmembers
        sb = soil_b  # [0,1]
        soil = {
            "red": 0.10 + 0.20 * sb, "green": 0.11 + 0.19 * sb, "blue": 0.10 + 0.16 * sb,
            "nir": 0.15 + 0.22 * sb, "swir1": 0.20 + 0.28 * sb, "swir2": 0.22 + 0.28 * sb,
        }
        veg = {"red": 0.045, "green": 0.095, "blue": 0.04, "nir": 0.52, "swir1": 0.13, "swir2": 0.11}
        m = np.clip((ndvi_target - 0.08) / 0.75, 0.0, 1.0)[..., None]
        bands = {}
        for b in ("red", "green", "blue", "nir", "swir1", "swir2"):
            mixed = soil[b] * (1 - m[..., 0]) + veg[b] * m[..., 0]
            mixed = mixed + rng.normal(0, 0.010, size=(h, w))
            bands[b] = np.clip(mixed, 0.004, 0.95)

        # ---- river & roads ------------------------------------------------ #
        water = {"blue": 0.055, "green": 0.075, "red": 0.038, "nir": 0.016, "swir1": 0.010, "swir2": 0.008}
        for b in bands:
            bands[b] = np.where(river, water[b] + rng.normal(0, 0.004, (h, w)), bands[b])
        for b in bands:
            bands[b] = np.where(road, np.clip(0.30 + rng.normal(0, 0.02, (h, w)), 0, 0.95), bands[b])

        # ---- injections ---------------------------------------------------- #
        def apply_temporal_decline(field_id: str, center, radii, amount: float) -> None:
            r0, c0, r1, c1 = field_bboxes[field_id]
            fh_, fw_ = r1 - r0, c1 - c0
            cy = r0 + center[1] * fh_
            cx = c0 + center[0] * fw_
            ry, rx = radii[1] * fh_, radii[0] * fw_
            em = _ellipse_mask(h, w, cx, cy, rx, ry)
            mod = 0.75 + 0.5 * inj_texture
            amt = amount * mod
            bands["nir"] = np.where(em, bands["nir"] * (1 - 0.45 * amt), bands["nir"])
            bands["red"] = np.where(em, bands["red"] * (1 + 0.55 * amt), bands["red"])
            bands["swir1"] = np.where(em, bands["swir1"] * (1 + 0.35 * amt), bands["swir1"])

        def apply_ratio(field_id: str, center, radii, nir_s: float, red_s: float) -> None:
            r0, c0, r1, c1 = field_bboxes[field_id]
            fh_, fw_ = r1 - r0, c1 - c0
            cy = r0 + center[1] * fh_
            cx = c0 + center[0] * fw_
            ry, rx = radii[1] * fh_, radii[0] * fw_
            em = _ellipse_mask(h, w, cx, cy, rx, ry)
            bands["nir"] = np.where(em, bands["nir"] * nir_s, bands["nir"])
            bands["red"] = np.where(em, bands["red"] * red_s, bands["red"])
            bands["swir1"] = np.where(em, bands["swir1"] * (1 + (1 - nir_s) * 0.4), bands["swir1"])

        active = {i["id"]: i for i in injections}
        # INJ-01 progressive decline
        inj = active["INJ-01"]
        if date in inj["dates"]:
            k = inj["dates"].index(date)
            apply_temporal_decline(inj["field_id"], inj["center"], inj["radii"], inj["amounts"][k])
        # INJ-02 single-date artifact
        inj = active["INJ-02"]
        if date in inj["dates"]:
            r0, c0, r1, c1 = field_bboxes[inj["field_id"]]
            x0i = int(c0 + inj["rect"][0] * (c1 - c0))
            x1i = int(c0 + inj["rect"][2] * (c1 - c0))
            y0i = int(r0 + inj["rect"][1] * (r1 - r0))
            y1i = int(r0 + inj["rect"][3] * (r1 - r0))
            rows = np.arange(h)[:, None]
            stripe = ((rows // 2) % 2 == 0)
            rect = np.zeros((h, w), dtype=bool)
            rect[y0i:y1i, x0i:x1i] = True
            sel = rect & stripe
            bands["blue"] = np.where(sel, np.clip(bands["blue"] * 2.2, 0, 0.95), bands["blue"])
            bands["swir1"] = np.where(sel, np.clip(bands["swir1"] * 1.9, 0, 0.95), bands["swir1"])
            bands["nir"] = np.where(sel, bands["nir"] * 0.45, bands["nir"])
            bands["red"] = np.where(sel, bands["red"] * 1.35, bands["red"])
            bands["green"] = np.where(sel, bands["green"] * 1.5, bands["green"])
            rect2 = np.zeros((h, w), dtype=bool)
            rect2[y0i:y1i, x0i:x1i] = True
            noise_sel = rect2 & (~stripe)
            for b in bands:
                bands[b] = np.where(noise_sel, np.clip(bands[b] + rng.normal(0, 0.06, (h, w)), 0.004, 0.95), bands[b])
        # INJ-03 persistent circle
        inj = active["INJ-03"]
        if date in inj["dates"]:
            apply_ratio(inj["field_id"], inj["center"], inj["radii"], inj["nir_scale"], inj["red_scale"])
        # INJ-04 late drop
        inj = active["INJ-04"]
        if date in inj["dates"]:
            apply_temporal_decline(inj["field_id"], inj["center"], inj["radii"], inj["amount"])
        # INJ-05 weak
        inj = active["INJ-05"]
        if date in inj["dates"]:
            apply_ratio(inj["field_id"], inj["center"], inj["radii"], inj["nir_scale"], inj["red_scale"])

        for b in bands:
            bands[b] = np.clip(bands[b], 0.004, 0.95)

        # ---- QA / clouds / missing observations --------------------------- #
        qa = np.zeros((h, w), dtype=np.uint8)
        cloud_fraction = 0.0
        quality_flag = "good"
        notes = ""
        missing_fields: List[str] = []

        if date == "2025-05-24":  # partial cloud in the north-west
            cloud = (xx < 0.55) & (yy < 0.60) & (cloud_noise > 0.58)
            if cloud.any():
                for b in bands:
                    bands[b] = np.where(
                        cloud, np.clip(0.70 + rng.normal(0, 0.05, (h, w)), 0, 0.95), bands[b]
                    )
                qa[cloud] = 1
                cloud_fraction = float(cloud.mean())
                quality_flag = "partial_cloud"
                notes = "Synthetic partial cloud cover in the north-west quadrant."
        if date == "2025-06-07":  # missing observation block over R12-04
            r0, c0, r1, c1 = field_bboxes["R12-04"]
            pad_r, pad_c = int(0.08 * (r1 - r0)), int(0.08 * (c1 - c0))
            gap = np.zeros((h, w), dtype=bool)
            gap[max(0, r0 - pad_r):r1 + pad_r, max(0, c0 - pad_c):c1 + pad_c] = True
            for b in bands:
                bands[b] = np.where(gap, 0.0, bands[b])
            qa[gap] = 2
            missing_fields = ["R12-04"]
            quality_flag = "partial_cloud"
            notes = "Simulated missing observation block over field R12-04 (qa=2)."

        qa[river | road] = 3  # water/road: excluded from anomaly detection

        # ---- derived indices --------------------------------------------- #
        with np.errstate(invalid="ignore", divide="ignore"):
            denom = bands["nir"] + bands["red"]
            ndvi = np.where(np.abs(denom) > 1e-6, (bands["nir"] - bands["red"]) / denom, 0.0)
            denom2 = bands["nir"] + bands["swir1"]
            ndmi = np.where(np.abs(denom2) > 1e-6, (bands["nir"] - bands["swir1"]) / denom2, 0.0)
        lst = (
            289.0
            + 16.0 * (1 - m[..., 0])
            + WARMING[min(t, len(WARMING) - 1)]
            + 3.0 * (1 - sb)
            + rng.normal(0, 0.8, (h, w))
        )
        lst = np.where(river, lst - 6.0, lst)
        lst = np.where(qa == 1, lst - 10.0, lst)  # cold cloud tops
        lst = np.where(qa == 2, 0.0, lst)

        # invalid pixels -> nodata conventions (int16 sentinel -32768 fits int16 cleanly)
        ndvi = np.where(qa == 2, -3.2768, ndvi)
        ndmi = np.where(qa == 2, -3.2768, ndmi)
        for b in bands:
            bands[b] = np.where(qa == 2, 0.0, bands[b])

        # ---- write GeoTIFFs ------------------------------------------------ #
        def write_band(name: str, arr: np.ndarray, dtype: str, scale: float,
                       nodata: float, unit: str) -> Dict[str, Any]:
            if dtype == "uint16":
                data = np.clip(np.rint(arr * (1.0 / scale)), 0, 65535).astype(np.uint16)
            elif dtype == "int16":
                data = np.clip(np.rint(arr * (1.0 / scale)), -32768, 32767).astype(np.int16)
            else:
                data = arr.astype(dtype)
            profile = {
                "driver": "GTiff", "width": w, "height": h, "count": 1,
                "dtype": dtype, "crs": "EPSG:4326", "transform": transform,
                "nodata": nodata, "compress": "DEFLATE", "predictor": 2,
                "tiled": True, "blockxsize": 256, "blockysize": 256,
            }
            path = scene_dir / f"{name}.tif"
            with rasterio.open(path, "w", **profile) as dst:
                dst.write(data, 1)
                dst.update_tags(1, SCALE=str(scale), OFFSET="0", UNIT=unit)
                dst.set_band_description(1, name)
            return {
                "name": name, "file": f"{name}.tif", "dtype": dtype,
                "scale": scale, "offset": 0.0, "nodata": nodata, "unit": unit,
                "optional": name not in ("red", "nir", "green", "blue"),
            }

        band_entries = []
        for b in ("blue", "green", "red", "nir", "swir1", "swir2"):
            band_entries.append(write_band(b, bands[b], "uint16", 0.0001, 0.0, "reflectance"))
        band_entries.append(write_band("ndvi", ndvi, "int16", 0.0001, -32768.0, "index"))
        band_entries.append(write_band("ndmi", ndmi, "int16", 0.0001, -32768.0, "index"))
        # LST intentionally absent on the first date (optional-band demo)
        if date != DEFAULT_DATES[0] or dates[0] != DEFAULT_DATES[0] or t > 0:
            band_entries.append(write_band("lst", lst, "uint16", 0.01, 0.0, "K"))
        band_entries.append(write_band("qa", qa, "uint8", 1.0, 255.0, "flag"))

        manifest_scenes[date] = {
            "date": date,
            "quality": {
                "flag": quality_flag,
                "cloud_fraction": round(cloud_fraction, 4),
                "notes": notes,
                "missing_fields": missing_fields,
            },
            "bands": band_entries,
        }
        say(f"scene {date} written ({quality_flag}, cloud={cloud_fraction:.2%})")

    # ------------------------------------------------------------------ #
    # 6. Fields GeoJSON
    # ------------------------------------------------------------------ #
    fc = {
        "type": "FeatureCollection",
        "name": "cropstress_demo_fields",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": [
            {
                "type": "Feature",
                "geometry": f["geometry"],
                "properties": {
                    "id": f["id"], "name": f["name"], "crop": f["crop"],
                    "area_ha": round(f["area_ha"], 2), "centroid": f["centroid"],
                },
            }
            for f in fields
        ],
    }
    with open(root / "fields.geojson", "w", encoding="utf-8") as fh:
        json.dump(fc, fh, indent=1)

    # ------------------------------------------------------------------ #
    # 7. Manifest
    # ------------------------------------------------------------------ #
    res_m_x = DLON * 111_320.0 * math.cos(math.radians(51.0)) / width
    res_m_y = DLAT * 110_574.0 / height
    manifest = {
        "dataset_id": "cropstress-synthetic-demo",
        "synthetic": True,
        "disclaimer": (
            "SYNTHETIC DEMONSTRATION DATA. Simulated reflectance and anomalies — "
            "not real satellite observations and not actual crop stress."
        ),
        "seed": seed,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "crs": "EPSG:4326",
        "bounds": {"west": WEST, "south": SOUTH, "east": WEST + DLON, "north": SOUTH + DLAT},
        "width": width,
        "height": height,
        "resolution_m": [round(res_m_x, 1), round(res_m_y, 1)],
        "scene_subdir": "scenes",
        "fields_file": "fields.geojson",
        "dates": dates,
        "phenology_curve": PHENOLOGY,
        "scenes": manifest_scenes,
        "synthetic_injections": [
            {k: v for k, v in inj.items() if not k.startswith("_")} for inj in injections
        ],
        "quality_legend": {
            "qa=0": "clear", "qa=1": "cloud", "qa=2": "missing observation",
            "qa=3": "water/road (excluded from detection)",
        },
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    say(f"manifest written -> {manifest_path}")
    return manifest


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate the CropStress synthetic demo dataset")
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[3] / "demo_data"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--small", action="store_true", help="256x256 quick dataset (tests)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.small:
        args.width = args.height = 256
    generate(
        Path(args.root), seed=args.seed, width=args.width, height=args.height, force=args.force
    )


if __name__ == "__main__":
    main()
