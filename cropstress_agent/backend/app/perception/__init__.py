"""Visual evidence module.

Renders publication-quality previews (RGB, false colour, index maps,
anomaly overlays, before/after panels) with PIL only — no matplotlib.
Every bundle is labelled as synthetic demo data and saved as PNG + JSON
under ``var/evidence/<bundle_id>/`` so the API and reports can reference
stable URLs.

Works fully offline. The optional vision API is wired at the agent layer
(see ``app.agent.vision``); this module only produces pixels + metadata.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from ..config import load_settings
from ..detection.models import AnomalyRegion
from ..providers import SceneMetadata
from ..providers.base import GeoDataProvider
from ..logging_conf import get_logger

logger = get_logger("perception")

# --------------------------------------------------------------------- #
# Colormaps (numpy ramps)
# --------------------------------------------------------------------- #


def _linear_ramp(stops: Sequence[Tuple[float, Tuple[int, int, int]]]) -> np.ndarray:
    """Build a 256x3 uint8 LUT from (position, color) stops."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    pos = np.array([s[0] for s in stops], dtype=float)
    cols = np.array([s[1] for s in stops], dtype=float)
    x = np.linspace(0.0, 1.0, 256)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(x, pos, cols[:, c]), 0, 255).astype(np.uint8)
    return lut


NDVI_LUT = _linear_ramp(
    [
        (0.0, (84, 20, 63)),
        (0.2, (160, 60, 90)),
        (0.35, (226, 120, 70)),
        (0.5, (245, 200, 90)),
        (0.65, (180, 210, 100)),
        (0.8, (90, 180, 100)),
        (1.0, (20, 110, 70)),
    ]
)
NDMI_LUT = _linear_ramp(
    [
        (0.0, (120, 40, 30)),
        (0.3, (210, 140, 60)),
        (0.5, (240, 225, 150)),
        (0.7, (110, 190, 170)),
        (1.0, (30, 90, 150)),
    ]
)
SAVI_LUT = _linear_ramp(
    [
        (0.0, (120, 40, 30)),
        (0.3, (210, 140, 60)),
        (0.5, (240, 225, 150)),
        (0.7, (110, 190, 170)),
        (1.0, (30, 90, 150)),
    ]
)
NDWI_LUT = _linear_ramp(
    [
        (0.0, (84, 20, 63)),
        (0.35, (226, 120, 70)),
        (0.5, (245, 200, 90)),
        (0.65, (90, 180, 100)),
        (1.0, (20, 110, 70)),
    ]
)
NDRE_LUT = _linear_ramp(
    [
        (0.0, (90, 24, 69)),
        (0.3, (214, 110, 68)),
        (0.55, (240, 210, 100)),
        (0.75, (110, 190, 95)),
        (1.0, (16, 105, 65)),
    ]
)
SAR_LUT = _linear_ramp(
    [
        (0.0, (15, 23, 42)),
        (0.35, (56, 89, 140)),
        (0.65, (160, 196, 226)),
        (1.0, (248, 250, 252)),
    ]
)
VHVV_LUT = _linear_ramp(
    [
        (0.0, (68, 1, 84)),
        (0.35, (49, 104, 142)),
        (0.65, (53, 183, 121)),
        (1.0, (253, 231, 37)),
    ]
)
LST_LUT = _linear_ramp(
    [
        (0.0, (30, 60, 140)),
        (0.35, (70, 160, 190)),
        (0.55, (240, 220, 120)),
        (0.75, (235, 130, 60)),
        (1.0, (180, 40, 30)),
    ]
)
ANOMALY_LUT = _linear_ramp(
    [
        (0.0, (13, 20, 28)),
        (0.5, (60, 55, 30)),
        (0.75, (251, 191, 36)),
        (1.0, (248, 113, 113)),
    ]
)

TYPE_COLORS = {
    "spectral_anomaly": (251, 191, 36),
    "ndvi_trend_deviation": (244, 114, 182),
    "temporal_growth_anomaly": (244, 114, 182),  # deprecated report alias
    "spatial_anomaly": (167, 139, 250),
    "persistent_anomaly": (251, 113, 133),
    "uncertain_observation": (148, 163, 184),
}


# --------------------------------------------------------------------- #
# Rendering primitives
# --------------------------------------------------------------------- #


def _stretch(
    arr: np.ndarray,
    lo_pct: float = 2.0,
    hi_pct: float = 98.0,
    gamma: float = 0.9,
    valid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Percentile stretch to uint8 with gamma."""
    a = arr.astype(np.float64)
    m = np.isfinite(a)
    if valid is not None:
        m &= valid
    if not m.any():
        return np.zeros(a.shape, dtype=np.uint8)
    lo, hi = np.percentile(a[m], [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1e-6
    out = np.clip((a - lo) / (hi - lo), 0, 1)
    out = np.power(out, gamma)
    out[~m] = 0.0
    return (out * 255).astype(np.uint8)


def _to_index(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    span = max(1e-6, vmax - vmin)
    with np.errstate(invalid="ignore"):
        idx = np.where(np.isfinite(arr), np.clip((arr - vmin) / span, 0.0, 1.0), 0.0)
    return (idx * 255).astype(np.uint8)


def _colormap(g8: np.ndarray, lut: np.ndarray, valid: np.ndarray) -> np.ndarray:
    rgb = lut[g8]
    rgb[~valid] = (10, 14, 20)
    return rgb


def _false_color(nir: np.ndarray, red: np.ndarray, green: np.ndarray) -> np.ndarray:
    r = _stretch(nir, 2, 98, gamma=0.85)
    g = _stretch(red, 2, 98, gamma=0.95)
    b = _stretch(green, 2, 98, gamma=1.0)
    return np.dstack([r, g, b])


def _rgb(red: np.ndarray, green: np.ndarray, blue: np.ndarray) -> np.ndarray:
    r = _stretch(red, 2, 98, gamma=0.85)
    g = _stretch(green, 2, 98, gamma=0.9)
    b = _stretch(blue, 2, 98, gamma=0.9)
    return np.dstack([r, g, b])


def _fmask_rgb(qa_arr: np.ndarray, convention: str) -> np.ndarray:
    """Color-coded QA / HLS v2.0 Fmask bitmask overlay."""
    h, w = qa_arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:] = (22, 101, 52)  # clear = dark emerald
    finite = np.isfinite(qa_arr)
    rgb[~finite] = (15, 23, 42)
    q = np.where(finite, qa_arr, 0).astype(np.int64)
    if convention == "hls_fmask_v2":
        from ..science.qa import decode_hls_fmask_v2

        dec = decode_hls_fmask_v2(q)
        rgb[dec["water"]] = (37, 99, 235)
        rgb[dec["snow"]] = (125, 211, 252)          # informational ice/bright soil
        rgb[dec["cloud_adjacent"]] = (250, 204, 21)
        rgb[dec["cloud_shadow"]] = (147, 51, 234)
        rgb[dec["cloud"]] = (239, 68, 68)
        rgb[dec["nodata"]] = (15, 23, 42)
    else:
        rgb[q == 1] = (239, 68, 68)
        rgb[q == 2] = (15, 23, 42)
        rgb[q == 3] = (37, 99, 235)
    return rgb


# --------------------------------------------------------------------- #
# Evidence renderer
# --------------------------------------------------------------------- #


class EvidenceRenderer:
    """Renders layer previews and evidence bundles for a provider."""

    def __init__(self, provider: GeoDataProvider, evidence_dir: Optional[Path] = None):
        self.provider = provider
        settings = load_settings()
        self.root = Path(evidence_dir) if evidence_dir else settings.evidence_dir
        self.root.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------- #
    # Layer previews
    # --------------------------------------------------------------- #

    def layer_png(
        self,
        layer: str,
        date: str,
        field_id: Optional[str] = None,
        max_size: int = 1024,
        qa_mode: Optional[str] = None,
        regions: Optional[List[AnomalyRegion]] = None,
    ) -> bytes:
        """Render a named map layer to PNG bytes."""
        arrs: Dict[str, np.ndarray] = {}
        if layer in ("rgb", "false_color"):
            for b in ("red", "green", "blue", "nir"):
                arrs[b] = self.provider.read_band(date, b)
            if layer == "rgb":
                rgb = _rgb(arrs["red"], arrs["green"], arrs["blue"])
            else:
                rgb = _false_color(arrs["nir"], arrs["red"], arrs["green"])
        elif layer == "ndvi":
            ndvi = self.provider.read_band(date, "ndvi")
            valid = np.isfinite(ndvi)
            rgb = _colormap(_to_index(ndvi, -0.2, 0.95), NDVI_LUT, valid)
        elif layer == "ndmi":
            ndmi = self.provider.read_band(date, "ndmi")
            valid = np.isfinite(ndmi)
            rgb = _colormap(_to_index(ndmi, -0.4, 0.6), NDMI_LUT, valid)
        elif layer == "savi":
            savi = self.provider.read_band(date, "savi")
            valid = np.isfinite(savi)
            rgb = _colormap(_to_index(savi, 0.0, 1.0), SAVI_LUT, valid)
        elif layer == "ndwi":
            ndwi = self.provider.read_band(date, "ndwi")
            valid = np.isfinite(ndwi)
            rgb = _colormap(_to_index(ndwi, -0.8, 0.8), NDWI_LUT, valid)
        elif layer == "ndre":
            ndre = self.provider.read_band(date, "ndre")
            valid = np.isfinite(ndre)
            rgb = _colormap(_to_index(ndre, -0.1, 0.8), NDRE_LUT, valid)
        elif layer == "vv":
            vv = self.provider.read_band(date, "vv")
            valid = np.isfinite(vv)
            rgb = _colormap(_to_index(vv, -22.0, -4.0), SAR_LUT, valid)
        elif layer == "vh":
            vh = self.provider.read_band(date, "vh")
            valid = np.isfinite(vh)
            rgb = _colormap(_to_index(vh, -28.0, -10.0), SAR_LUT, valid)
        elif layer == "vh_vv":
            ratio = self.provider.read_band(date, "vh_vv")
            valid = np.isfinite(ratio)
            rgb = _colormap(_to_index(ratio, -14.0, -2.0), VHVV_LUT, valid)
        elif layer == "s1_rgb":
            vv = self.provider.read_band(date, "vv")
            vh = self.provider.read_band(date, "vh")
            diff = vv - vh
            r = _to_index(vv, -22.0, -4.0)
            g = _to_index(vh, -28.0, -10.0)
            b = _to_index(diff, 2.0, 14.0)
            rgb = np.dstack([r, g, b])
            invalid = ~(np.isfinite(vv) & np.isfinite(vh))
            rgb[invalid] = (10, 14, 20)
        elif layer == "fmask":
            qa_arr = self.provider.read_band(date, "qa")
            qa_meta = self.provider.qa_metadata(date)
            rgb = _fmask_rgb(qa_arr, str(qa_meta.get("convention", "none")))
        elif layer == "lst":
            lst = self.provider.read_band(date, "lst")
            valid = np.isfinite(lst)
            rgb = _colormap(_to_index(lst, 285.0, 315.0), LST_LUT, valid)
        elif layer == "anomaly":
            rgb = self._anomaly_rgb(date, regions=regions)
        else:
            raise ValueError(f"unknown layer: {layer}")

        if qa_mode in ("strict_cloud", "spatial_outlier_cloud") and layer not in ("fmask", "anomaly"):
            valid_qa = self.provider.qa_valid_mask(date, qa_filter_mode=qa_mode)
            rgb[~valid_qa] = (18, 24, 34)

        img = Image.fromarray(rgb, "RGB")
        if img.width > max_size or img.height > max_size:
            img.thumbnail((max_size, max_size), Image.BILINEAR)
        import io

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def _anomaly_rgb(
        self, date: str, regions: Optional[List[AnomalyRegion]] = None
    ) -> np.ndarray:
        """Anomaly heatmap from canonical regions (uses supplied regions or computes via engine)."""
        if regions is None:
            from ..detection.engine import AnomalyEngine

            engine = AnomalyEngine(self.provider)
            regions = engine.regions_for_date(date)
        scene = self.provider.get_scene(date)
        rgb = np.zeros((scene.raster.height, scene.raster.width, 3), dtype=np.uint8)
        rgb[:] = (10, 14, 20)
        self._draw_regions(rgb, regions, outline_only=False)
        return rgb

    def _draw_regions(
        self, rgb: np.ndarray, regions: List[AnomalyRegion], outline_only: bool = True
    ) -> None:
        if not regions:
            return
        from ..science.spatial import lonlat_to_xy, to_affine

        img = Image.fromarray(rgb, "RGB")
        draw = ImageDraw.Draw(img, "RGBA")
        scene = self.provider.get_scene(regions[0].date)
        meta = scene.raster
        if meta is None:
            return
        west, south, east, north = meta.bounds
        W, H = meta.width, meta.height
        inv_aff = ~to_affine(meta.transform) if getattr(meta, "transform", None) else None

        def px(lon: float, lat: float) -> Tuple[float, float]:
            if inv_aff is not None:
                x_s, y_s = lonlat_to_xy(meta.crs, lon, lat)
                col_f, row_f = inv_aff @ (x_s, y_s)
                return float(col_f), float(row_f)
            x = (lon - west) / (east - west) * W
            y = (north - lat) / (north - south) * H
            return x, y

        for reg in regions:
            geom = reg.geometry
            color = TYPE_COLORS.get(reg.anomaly_type, (255, 255, 255))
            polys = []
            if geom.get("type") == "MultiPolygon":
                for poly in geom.get("coordinates", []):
                    polys.append(poly[0])
            elif geom.get("type") == "Polygon":
                polys.append(geom.get("coordinates", [])[0])
            for ring in polys:
                pts = [px(c[0], c[1]) for c in ring]
                if len(pts) >= 3:
                    draw.line(pts + [pts[0]], fill=color + (255,), width=2, joint="curve")
                    if not outline_only:
                        draw.polygon(pts, fill=color + (40,))
        rgb[:] = np.array(img)

    # --------------------------------------------------------------- #
    # Field-scoped crops
    # --------------------------------------------------------------- #

    def field_crop(self, date: str, layer: str, field_id: str, pad: int = 24) -> Image.Image:
        from shapely.geometry import shape as _shape
        from ..science.spatial import lonlat_to_xy, to_affine

        field = self.provider.get_field(field_id)
        scene = self.provider.get_scene(date)
        meta = scene.raster
        west, south, east, north = meta.bounds
        minx, miny, maxx, maxy = _shape(field.geometry).bounds
        W, H = meta.width, meta.height
        inv_aff = ~to_affine(meta.transform) if getattr(meta, "transform", None) else None

        def to_px(lon, lat):
            if inv_aff is not None:
                xs, ys = lonlat_to_xy(meta.crs, lon, lat)
                cf, rf = inv_aff @ (xs, ys)
                return int(round(cf)), int(round(rf))
            x = int((lon - west) / (east - west) * W)
            y = int((north - lat) / (north - south) * H)
            return x, y

        corners = [
            to_px(minx, miny),
            to_px(maxx, maxy),
            to_px(minx, maxy),
            to_px(maxx, miny),
        ]
        x0 = max(0, min(c[0] for c in corners) - pad)
        y0 = max(0, min(c[1] for c in corners) - pad)
        x1 = min(W, max(c[0] for c in corners) + pad)
        y1 = min(H, max(c[1] for c in corners) + pad)
        png = self.layer_png(layer, date, max_size=4096)
        import io

        full = Image.open(io.BytesIO(png)).convert("RGB")
        # layer_png may have downscaled; compute scale
        sx = full.width / W
        sy = full.height / H
        box = (int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy))
        return full.crop(box)

    # --------------------------------------------------------------- #
    # Bundles
    # --------------------------------------------------------------- #

    def render_bundle(
        self,
        title: str,
        date: str,
        field_id: Optional[str] = None,
        regions: Optional[List[AnomalyRegion]] = None,
        compare_date: Optional[str] = None,
        layers: Sequence[str] = ("rgb", "false_color", "ndvi", "anomaly"),
        synthetic: bool = False,
    ) -> Dict[str, Any]:
        """Render a multi-panel evidence bundle; returns metadata with paths."""
        bundle_id = f"ev_{uuid.uuid4().hex[:12]}"
        out_dir = self.root / bundle_id
        out_dir.mkdir(parents=True, exist_ok=True)

        panels: List[Dict[str, Any]] = []
        for layer in layers:
            try:
                if field_id:
                    img = self.field_crop(date, layer, field_id)
                else:
                    import io

                    img = Image.open(io.BytesIO(self.layer_png(layer, date))).convert("RGB")
                fname = f"{layer}.png"
                img.save(out_dir / fname, format="PNG", optimize=True)
                panels.append({"layer": layer, "date": date, "file": fname, "width": img.width, "height": img.height})
            except Exception as exc:  # noqa: BLE001 — evidence must not abort
                logger.warning("evidence panel %s failed: %s", layer, exc)

        # before/after strip
        if compare_date and date:
            try:
                a = self.field_crop(date, "ndvi", field_id) if field_id else Image.open(
                    __import__("io").BytesIO(self.layer_png("ndvi", date))
                ).convert("RGB")
                b = (
                    self.field_crop(compare_date, "ndvi", field_id)
                    if field_id
                    else Image.open(__import__("io").BytesIO(self.layer_png("ndvi", compare_date))).convert("RGB")
                )
                h = min(a.height, b.height, 512)
                a.thumbnail((512, h), Image.BILINEAR)
                b.thumbnail((512, h), Image.BILINEAR)
                strip = Image.new("RGB", (a.width + b.width + 6, max(a.height, b.height)), (7, 11, 16))
                strip.paste(a, (0, 0))
                strip.paste(b, (a.width + 6, 0))
                fname = "before_after.png"
                strip.save(out_dir / fname, format="PNG", optimize=True)
                panels.append(
                    {
                        "layer": "before_after_ndvi",
                        "date": compare_date,
                        "date2": date,
                        "file": fname,
                        "width": strip.width,
                        "height": strip.height,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("before/after panel failed: %s", exc)

        meta = {
            "bundle_id": bundle_id,
            "title": title,
            "date": date,
            "compare_date": compare_date,
            "field_id": field_id,
            "synthetic": bool(synthetic),
            "disclaimer": (
                "Synthetic demonstration imagery — not real satellite observations."
                if synthetic
                else "Real satellite imagery — anomaly overlays are statistical deviations, not diagnosed causes."
            ),
            "region_ids": [r.id for r in (regions or [])],
            "panels": panels,
            "created_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    def render_region_bundle(self, region: AnomalyRegion, compare: bool = True) -> Dict[str, Any]:
        compare_date = None
        if compare:
            dates = [d for d in self.provider.scene_dates() if d < region.date]
            if dates:
                compare_date = dates[-1]
        title = f"{region.anomaly_type} · {region.field_id or 'scene'} · {region.date}"
        return self.render_bundle(
            title=title,
            date=region.date,
            field_id=region.field_id,
            regions=[region],
            compare_date=compare_date,
            layers=("rgb", "false_color", "ndvi", "anomaly"),
            synthetic=bool(self.provider.provider_info().synthetic),
        )

    def bundle_path(self, bundle_id: str, fname: str) -> Path:
        return self.root / bundle_id / fname

    def bundle_meta(self, bundle_id: str) -> Optional[Dict[str, Any]]:
        p = self.root / bundle_id / "meta.json"
        if not p.exists():
            return None
        return json.loads(p.read_text())
