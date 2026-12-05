"""FastAPI application: REST + XYZ tiles + agent endpoints.

CPU-only, windowed raster access, LRU PNG tile cache, graceful failures.
Credentials are read from Settings (env/.env) — never from source.
"""

from __future__ import annotations

import hmac
import io
import json
import math
import re
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

import numpy as np

from ..config import ConfigError, Settings, load_settings
from ..logging_conf import get_logger, setup_logging
from ..science.spatial import (
    WGS84,
    pixel_center_xy,
    pixel_centers_xy,
    wgs84_bounds,
    xy_to_lonlat,
)


def _scene_metadata_payload(scene) -> Dict[str, Any]:
    """Scene metadata with an explicit WGS84 extent for map clients.

    ``raster.bounds``/``raster.crs`` stay exactly as discovered. The additive
    ``raster.bounds_wgs84`` (+ ``bounds_wgs84_crs``) is the same extent
    transformed to EPSG:4326, or ``None`` with a machine-readable
    ``bounds_wgs84_error`` — projected metres are never relabelled as
    longitude/latitude.
    """
    payload = scene.to_dict()
    raster = payload.get("raster")
    if isinstance(raster, dict):
        wgs84, reason = wgs84_bounds(raster.get("bounds"), raster.get("crs"))
        raster["bounds_wgs84"] = list(wgs84) if wgs84 is not None else None
        raster["bounds_wgs84_crs"] = WGS84
        if reason is not None:
            raster["bounds_wgs84_error"] = reason
    return payload


logger = get_logger("api")

from ..providers.base import ProviderError as _ProviderError  # noqa: E402
from ..providers.models import filter_scene_dates, parse_acquisition_date  # noqa: E402
from ..providers.parallel import call_read_bands, parallel_map_ordered  # noqa: E402

# Unhandled provider errors (missing scenes/bands, misalignment) → 404/400

TILE_CACHE_MAX = 384
_TILE_CACHE: "OrderedDict[str, bytes]" = OrderedDict()
_TILE_LOCK = threading.Lock()


def _json_clean(obj: Any) -> Any:
    """Recursively replace non-finite floats with None for RFC-8259 JSON compliance."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    return obj


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "export"))
    return cleaned.strip("._") or "export"


def _is_valid_http_url(url: str) -> bool:
    parsed = urlparse(str(url or "").strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


# --------------------------------------------------------------------- #
# Payloads
# --------------------------------------------------------------------- #


class InvestigateRequest(BaseModel):
    request: str = Field(..., min_length=3, max_length=2000)
    intent: Optional[str] = None


class FeedbackRequest(BaseModel):
    record_id: int
    feedback: str = Field(..., min_length=1, max_length=500)


class AnnotationCreate(BaseModel):
    """Expert annotation payload (observational interpretation)."""

    entity_type: str = Field(..., pattern="^(pixel|field)$")
    label: str = Field(..., min_length=1, max_length=100)
    annotator: str = Field(..., min_length=1, max_length=200)
    field_id: Optional[str] = None
    pixel_row: Optional[int] = None
    pixel_col: Optional[int] = None
    lon: Optional[float] = None
    lat: Optional[float] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    cause: Optional[str] = None          # optional, never mandatory
    observed_status: Optional[str] = None
    agronomic_interpretation: Optional[str] = None
    evidence_source: Optional[str] = None
    blind_review: bool = False
    confidence: Optional[float] = None
    notes: Optional[str] = None
    evidence_refs: Optional[List[Any]] = None
    status: str = "submitted"
    dataset_version: Optional[str] = None
    feature_version: Optional[str] = None


class AnnotationRevise(BaseModel):
    editor: str = Field(..., min_length=1, max_length=200)
    comment: Optional[str] = None
    label: Optional[str] = None
    cause: Optional[str] = None
    observed_status: Optional[str] = None
    agronomic_interpretation: Optional[str] = None
    evidence_source: Optional[str] = None
    blind_review: Optional[bool] = None
    confidence: Optional[float] = None
    notes: Optional[str] = None
    evidence_refs: Optional[List[Any]] = None
    status: Optional[str] = None
    reviewer: Optional[str] = None
    review_comment: Optional[str] = None
    date_start: Optional[str] = None
    date_end: Optional[str] = None


class AnnotationReview(BaseModel):
    editor: str = Field(..., min_length=1, max_length=200)
    status: str = Field(..., pattern="^(draft|submitted|reviewed|revoked)$")
    reviewer: Optional[str] = None
    comment: Optional[str] = None


class PixelPoint(BaseModel):
    pixel_row: Optional[int] = None
    pixel_col: Optional[int] = None
    lon: Optional[float] = None
    lat: Optional[float] = None
    field_id: Optional[str] = None


class AnnotationBatchCreate(BaseModel):
    """Multi-pixel ROI/patch labeling payload creating pixel-level annotations."""

    pixels: List[PixelPoint] = Field(..., min_length=1, max_length=256)
    label: str = Field(..., min_length=1, max_length=100)
    annotator: str = Field(..., min_length=1, max_length=200)
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    cause: Optional[str] = None
    observed_status: Optional[str] = None
    agronomic_interpretation: Optional[str] = None
    evidence_source: Optional[str] = None
    blind_review: bool = False
    confidence: Optional[float] = None
    notes: Optional[str] = None
    status: str = "submitted"


class BenchmarkCalibrateRequest(BaseModel):
    qa_mode: Optional[str] = None
    crop_type: str = Field("sugarcane", pattern="^(sugarcane|wheat|rice)$")
    cal_fraction: float = Field(0.4, gt=0.1, lt=0.9)
    cal_fields: Optional[List[str]] = None
    max_dates: Optional[int] = None


class SettingsUpdate(BaseModel):
    values: Dict[str, Any] = Field(default_factory=dict)


# NOTE: must be module-level — with `from __future__ import annotations`
# FastAPI cannot resolve function-local models from string annotations.
SettingsPut = SettingsUpdate


# --------------------------------------------------------------------- #
# Tile math (Web Mercator)
# --------------------------------------------------------------------- #


def _lonlat_to_tile(lon: float, lat: float, z: int) -> tuple:
    n = 2 ** z
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


def _tile_to_lonlat(x: float, y: float, z: int) -> tuple:
    n = 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


# Web Mercator sphere half-width in metres (EPSG:3857).
_WEB_MERCATOR_HALF = math.pi * 6378137.0
_TILE_SIZE = 256


def _tile_webmercator_bounds(z: int, x: int, y: int) -> tuple:
    """EPSG:3857 (xmin, ymin, xmax, ymax) of an XYZ tile.

    Used by the raster tile renderer so a tile is sampled from the *real*
    georeferenced scene, not from a rubber-sheet stretch of its native grid.
    """
    n = 2 ** z
    res = 2 * _WEB_MERCATOR_HALF / n / _TILE_SIZE
    xmin = -_WEB_MERCATOR_HALF + x * _TILE_SIZE * res
    ymax = _WEB_MERCATOR_HALF - y * _TILE_SIZE * res
    return xmin, ymax - _TILE_SIZE * res, xmin + _TILE_SIZE * res, ymax


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# --------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------- #


def create_app(settings: Optional[Settings] = None, weather_provider=None) -> FastAPI:
    settings = settings or load_settings()
    setup_logging(settings.log_level)

    app = FastAPI(
        title="CropStress Agent",
        version="1.1.0",
        description=(
            "Lightweight agentic GeoAI platform for unsupervised crop anomaly "
            "discovery with expert-in-the-loop inspection and annotation."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from ..agent import get_services

    services = get_services(settings)

    def _require_auth(request: Request) -> None:
        token = str(getattr(services.settings, "api_token", "") or "").strip()
        if not token:
            return
        auth = request.headers.get("authorization") or ""
        if not auth.lower().startswith("bearer "):
            raise HTTPException(401, "Missing bearer token")
        supplied = auth.split(" ", 1)[1].strip()
        if not hmac.compare_digest(supplied, token):
            raise HTTPException(403, "Invalid bearer token")

    def provider():
        return services.ctx.provider

    def engine():
        return services.ctx.engine

    def memory():
        return services.ctx.memory

    def _is_synth() -> bool:
        # Honest provenance: report the provider's real flag, never hardcode True.
        return bool(provider().provider_info().synthetic)

    def _is_configured() -> bool:
        return bool(getattr(provider(), "is_configured", True))

    # ---- annotation store (independent from detection outputs) ---- #
    _annotation_store = None
    _annotation_lock = threading.Lock()

    def annotations():
        nonlocal _annotation_store
        with _annotation_lock:
            if _annotation_store is None:
                from ..annotations.store import AnnotationStore

                def _csv(value: str):
                    items = [v.strip() for v in (value or "").split(",") if v.strip()]
                    return tuple(items) or None

                _annotation_store = AnnotationStore(
                    settings.db_path,
                    labels=_csv(settings.annotation_labels),
                    causes=_csv(settings.annotation_causes),
                )
        return _annotation_store

    # ---- weather provider (Open-Meteo; injectable for tests) ---- #
    _weather_provider = weather_provider
    _weather_tried = weather_provider is not None
    _weather_lock = threading.Lock()

    def weather():
        nonlocal _weather_provider, _weather_tried
        with _weather_lock:
            if not _weather_tried:
                _weather_tried = True
                from ..weather.factory import create_weather_provider

                try:
                    _weather_provider = create_weather_provider(settings)
                except Exception as exc:  # noqa: BLE001 — weather must never block the app
                    logger.warning("weather provider init failed: %s", exc)
                    _weather_provider = None
        return _weather_provider

    def _dataset_version() -> str:
        info = provider().provider_info()
        ds_id = getattr(provider(), "dataset_id", None) or Path(info.root).name
        return f"{info.name}:{ds_id}"

    def _feature_version() -> str:
        from ..science.indices import REGISTRY_VERSION

        return f"indices-{REGISTRY_VERSION}"

    # ------------------------------------------------------------ #
    # Base
    # ------------------------------------------------------------ #

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        try:
            prov_obj = provider()
            info = prov_obj.provider_info()
            configured = bool(getattr(prov_obj, "is_configured", True))
            prov = {
                "name": info.name,
                "synthetic": info.synthetic,
                "configured": configured,
                "scenes": info.scene_count,
                "fields": info.field_count,
                "ok": True,
            }
            status = "ok" if configured else "unconfigured"
        except Exception as exc:  # noqa: BLE001
            prov = {"ok": False, "configured": False, "error": str(exc)}
            status = "degraded"
        return {
            "status": status,
            "provider": prov,
            "qa_filter_mode": services.settings.qa_filter_mode,
            "llm": {
                "configured": services.ctx.llm.configured,
                "provider": services.settings.llm_provider,
                "model": services.settings.llm_model,
            },
            "vision_enabled": services.ctx.vision.enabled,
            "synthetic_demo": prov.get("synthetic"),
            "time": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/overview")
    def overview() -> Dict[str, Any]:
        """Dashboard metrics from the configured provider with explicit provenance."""
        try:
            prov_obj = provider()
            info = prov_obj.provider_info()
            configured = bool(getattr(prov_obj, "is_configured", True))
            if not configured:
                inv_stats = memory().stats()
                return {
                    "configured": False,
                    "synthetic": False,
                    "disclaimer": "No satellite archive configured. Configure GEO_DATA_ENGINE_ROOT in Settings.",
                    "provider": info.to_dict(),
                    "qa_filter_mode": services.settings.qa_filter_mode,
                    "scenes": 0,
                    "scene_dates": [],
                    "scene_summaries": [],
                    "fields": 0,
                    "total_area_ha": 0.0,
                    "anomaly_regions": 0,
                    "anomaly_by_type": {},
                    "persistent_tracks": 0,
                    "tracks": 0,
                    "flagged_by_date": {},
                    "investigations": inv_stats.get("investigations", 0),
                    "memory_records": inv_stats.get("memory_records", 0),
                    "quality_flags": [],
                    "coverage": {"start": None, "end": None},
                }

            scenes = prov_obj.list_scenes()
            fields = prov_obj.list_fields()
            engine().regions_all()
            summary = engine().summary()
            types = summary.get("by_type", {})
            inv_stats = memory().stats()
            tracks = engine().tracklets()

            scene_summaries = [
                {
                    "date": s.date,
                    "sensor": s.sensor,
                    "sensor_group": s.sensor_group,
                    "acquisition_date": s.acquisition_date,
                    "is_sar": s.is_sar,
                    "raster": _scene_metadata_payload(s).get("raster"),
                }
                for s in scenes
            ]

            qa_records = parallel_map_ordered(
                lambda s: prov_obj.qa_summary(s.date),
                scenes,
                max_workers=services.settings.io_max_workers,
            )
            quality = []
            for s, qa_record in zip(scenes, qa_records):
                state = qa_record.get("temporal_validity", "unknown")
                cloud_fraction = qa_record.get("cloud_fraction")
                if state != "clear" or cloud_fraction or s.quality.missing_fields or qa_record.get("snow_fraction"):
                    quality.append({
                        "date": s.date,
                        "sensor": s.sensor,
                        "sensor_group": s.sensor_group,
                        "cloud_fraction": cloud_fraction,
                        "snow_fraction": qa_record.get("snow_fraction"),
                        "cloud_fraction_source": qa_record.get("cloud_fraction_source"),
                        "flag": state,
                        "validity_state": state,
                        "reason": qa_record.get("reason"),
                        "missing_fields": s.quality.missing_fields,
                    })

            return _json_clean({
                "configured": True,
                "synthetic": _is_synth(),
                "disclaimer": ("Synthetic demonstration metrics generated by the seeded demo data provider."
                               if _is_synth() else
                               "Real raster archive; statistical anomaly scores are not diagnoses."),
                "provider": info.to_dict(),
                "qa_filter_mode": services.settings.qa_filter_mode,
                "scenes": len(scenes),
                "scene_dates": [s.date for s in scenes],
                "scene_summaries": scene_summaries,
                "fields": len(fields),
                "total_area_ha": round(sum(f.area_ha for f in fields), 1),
                "anomaly_regions": summary.get("total_regions", 0),
                "anomaly_by_type": types,
                "persistent_tracks": summary.get("persistent_tracks", 0),
                "tracks": len(tracks),
                "flagged_by_date": summary.get("by_date", {}),
                "investigations": inv_stats.get("investigations", 0),
                "memory_records": inv_stats.get("memory_records", 0),
                "quality_flags": quality,
                "coverage": {
                    "start": scenes[0].date if scenes else None,
                    "end": scenes[-1].date if scenes else None,
                },
            })
        except Exception as exc:  # noqa: BLE001
            logger.exception("overview failed")
            raise HTTPException(500, f"overview failed: {exc}") from exc

    # ------------------------------------------------------------ #
    # Catalog
    # ------------------------------------------------------------ #

    @app.get("/api/fields")
    def fields() -> Dict[str, Any]:
        if not _is_configured():
            return {"fields": [], "count": 0, "configured": False, "synthetic": False}
        fs = [f.to_dict() for f in provider().list_fields()]
        return {"fields": fs, "count": len(fs), "configured": True, "synthetic": _is_synth()}

    @app.get("/api/scenes")
    def scenes() -> Dict[str, Any]:
        if not _is_configured():
            return {"scenes": [], "count": 0, "configured": False, "synthetic": False}
        out = []
        for s in provider().list_scenes():
            d = _scene_metadata_payload(s)
            d["n_bands"] = len(s.bands)
            out.append(d)
        return {"scenes": out, "count": len(out), "configured": True, "synthetic": _is_synth()}

    @app.get("/api/scenes/{date}")
    def scene_meta(date: str) -> Dict[str, Any]:
        from ..providers.base import ProviderError

        try:
            return _scene_metadata_payload(provider().get_scene(date))
        except (ProviderError, KeyError) as exc:
            raise HTTPException(404, str(exc)) from exc

    # ------------------------------------------------------------ #
    # Tiles
    # ------------------------------------------------------------ #

    @app.get("/api/tiles/{layer}/{date}/{z}/{x}/{y}.png")
    def tile(
        layer: str,
        date: str,
        z: int,
        x: int,
        y: int,
        qa_mode: Optional[str] = None,
    ) -> Response:
        max_tile = 1 << z if 0 <= z <= 22 else 0
        if z < 0 or z > 22 or x < 0 or y < 0 or x >= max_tile or y >= max_tile:
            raise HTTPException(400, "invalid tile coordinates")
        eff_mode = qa_mode or services.settings.qa_filter_mode
        key = f"{layer}/{date}/{eff_mode}/{z}/{x}/{y}"
        with _TILE_LOCK:
            cached = _TILE_CACHE.get(key)
            if cached is not None:
                _TILE_CACHE.move_to_end(key)
                return Response(content=cached, media_type="image/png",
                                headers={"X-Cache": "HIT", "Cache-Control": "public, max-age=3600"})
        try:
            png = _render_tile(services, layer, date, z, x, y, qa_mode=eff_mode)
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            logger.exception("tile render failed %s", key)
            raise HTTPException(500, f"tile render failed: {exc}") from exc
        with _TILE_LOCK:
            _TILE_CACHE[key] = png
            while len(_TILE_CACHE) > TILE_CACHE_MAX:
                _TILE_CACHE.popitem(last=False)
        return Response(content=png, media_type="image/png",
                        headers={"X-Cache": "MISS", "Cache-Control": "public, max-age=3600"})

    @app.get("/api/preview/{layer}/{date}.png")
    def preview(layer: str, date: str, qa_mode: Optional[str] = None) -> Response:
        """Full-scene layer preview PNG (for before/after panels)."""
        try:
            png = _scene_layer_png(services, layer, date, qa_mode=qa_mode)
        except _ProviderError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"preview failed: {exc}") from exc
        return Response(content=png, media_type="image/png",
                        headers={"Cache-Control": "public, max-age=3600"})

    # ------------------------------------------------------------ #
    # Inspection & anomalies
    # ------------------------------------------------------------ #

    def _qa_at_pixel(
        prov,
        date: str,
        row: int,
        col: int,
        window,
        qa_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """QA decode at a single pixel (convention-aware; never bit-guessed)."""
        from ..science import qa as science_qa

        qa_meta = prov.qa_metadata(date)
        convention = str(qa_meta.get("convention", "none"))
        out: Dict[str, Any] = {
            "convention": convention,
            "qa_mode": qa_mode or services.settings.qa_filter_mode,
            "valid": None,
            "raw": None,
            "flags": None,
        }
        try:
            out["valid"] = bool(
                prov.qa_valid_mask(date, window=window, qa_filter_mode=qa_mode)[0, 0]
            )
        except Exception:  # noqa: BLE001
            out["valid"] = None
        if not prov.has_band(date, "qa"):
            return out
        try:
            qa_val = float(prov.read_band(date, "qa", window=window)[0, 0])
        except Exception:  # noqa: BLE001
            return out
        if not math.isfinite(qa_val):
            out["raw"] = None
            return out
        qa_int = int(qa_val)
        out["raw"] = qa_int
        if convention == "landsat_c2_qa_pixel":
            decoded = science_qa.decode_qa_pixel(np.array([qa_int], dtype=np.uint16))
            out["flags"] = {
                name: bool(decoded[name][0])
                for name in ("fill", "dilated_cloud", "cirrus", "cloud",
                             "cloud_shadow", "snow", "clear", "water")
            }
            out["confidence"] = {
                f"{name}_confidence": science_qa.CONFIDENCE_LEVELS[int(decoded[f"{name}_confidence"][0])]
                for name in ("cloud", "cloud_shadow", "snow", "cirrus")
            }
        elif convention == "hls_fmask_v2":
            decoded = science_qa.decode_hls_fmask_v2(np.array([qa_int], dtype=np.uint8))
            out["flags"] = {
                name: bool(decoded[name][0])
                for name in ("cloud", "cloud_adjacent", "cloud_shadow", "snow", "water", "nodata", "clear")
            }
        elif convention in ("demo_categorical", "sentinel2_scl"):
            out["class"] = qa_int
        return out

    @app.get("/api/inspect")
    def inspect(
        date: str,
        lon: float = Query(..., ge=-180.0, le=180.0),
        lat: float = Query(..., ge=-90.0, le=90.0),
        blind: bool = False,
        qa_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        prov = provider()
        try:
            scene = prov.get_scene(date)
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, f"no scene {date}") from exc

        rc = prov.pixel_from_lonlat(date, lon, lat)
        if rc is None:
            raise HTTPException(400, "point outside scene bounds")
        row, col = rc
        window = (row, col, 1, 1)

        inspect_bands = (
            "blue", "green", "red", "nir", "nir_narrow",
            "rededge1", "rededge2", "rededge3", "swir1", "swir2",
            "ndvi", "savi", "ndmi", "ndwi", "evi", "msi", "ndre",
            "lst", "vv", "vh", "vh_vv",
        )
        avail_vars = [band for band in inspect_bands if prov.has_band(date, band)]
        rec_map: Dict[str, Dict[str, Any]] = {}
        band_arrays = call_read_bands(
            prov,
            date,
            avail_vars,
            window=window,
            records=rec_map,
            max_workers=services.settings.io_max_workers,
        )
        values: Dict[str, Any] = {}
        quarantined_bands: Dict[str, str] = {}
        derived_bands: List[str] = []
        for band in avail_vars:
            if band not in band_arrays:
                continue
            rec = rec_map.get(band, {})
            if rec.get("quarantined"):
                quarantined_bands[band] = str(rec.get("quarantine_reason") or "quarantined")
                values[band] = None
                continue
            b_meta = scene.bands.get(band)
            if b_meta is not None and getattr(b_meta, "derived", False):
                derived_bands.append(band)
            v = float(band_arrays[band][0, 0])
            values[band] = None if not math.isfinite(v) else round(v, 6)

        fm = prov.field_mask(date)
        fnum = int(fm[row, col])
        field_id = None
        if fnum:
            fl = prov.list_fields()
            if 1 <= fnum <= len(fl):
                field_id = fl[fnum - 1].id

        x, y = pixel_center_xy(scene.raster.transform, row, col)

        near: List[Dict[str, Any]] = []
        if not blind:
            try:
                west, south, east, north = scene.raster.bounds
                from shapely.geometry import shape, Point

                for reg in engine().regions_for_date(date):
                    g = reg.geometry
                    if not g:
                        continue
                    dist = shape(g).distance(Point(lon, lat))
                    if dist < (east - west) * 0.02:
                        near.append({
                            "id": reg.id,
                            "type": reg.anomaly_type,
                            "score": reg.score,
                            "confidence": reg.confidence,
                            "field_id": reg.field_id,
                            "distance_deg": round(dist, 6),
                        })
            except Exception as exc:  # noqa: BLE001
                logger.warning("nearby anomaly lookup failed for %s: %s", date, exc)

        return _json_clean({
            "date": date,
            "sensor": scene.sensor,
            "sensor_group": scene.sensor_group,
            "acquisition_date": scene.acquisition_date,
            "lon": lon,
            "lat": lat,
            "row": row,
            "col": col,
            "x": round(float(x), 3),
            "y": round(float(y), 3),
            "crs": scene.raster.crs,
            "field_id": field_id,
            "values": values,
            "derived_bands": derived_bands,
            "quarantined_bands": quarantined_bands,
            "qa": _qa_at_pixel(prov, date, row, col, window, qa_mode=qa_mode),
            "nearby_anomalies": near,
            "blind_mode": blind,
            "synthetic": _is_synth(),
        })

    @app.get("/api/anomalies")
    def anomalies(date: Optional[str] = None, field_id: Optional[str] = None,
                  min_confidence: float = 0.0) -> Dict[str, Any]:
        if not _is_configured():
            return {"anomalies": [], "count": 0, "synthetic": False, "engine": {}}
        canon = engine().regions_all()
        dates = [date] if date else sorted(canon)
        out = []
        for d in dates:
            for r in canon.get(d, []):
                if field_id and r.field_id != field_id:
                    continue
                if r.confidence < min_confidence:
                    continue
                out.append({
                    "id": r.id, "date": r.date, "field_id": r.field_id,
                    "anomaly_type": r.anomaly_type, "score": r.score,
                    "confidence": r.confidence, "persistence": r.persistence,
                    "n_dates": r.n_dates, "area_ha": r.area_ha,
                    "track_id": r.track_id, "geometry": r.geometry,
                    "notes": r.notes, "stats": r.stats,
                })
        return _json_clean({
            "anomalies": out,
            "count": len(out),
            "synthetic": _is_synth(),
            "engine": engine().summary(),
        })

    @app.get("/api/anomaly-tracks")
    def anomaly_tracks() -> Dict[str, Any]:
        if not _is_configured():
            return {"tracks": [], "count": 0, "synthetic": False}
        tracks = engine().tracklets()
        return _json_clean({"tracks": tracks, "count": len(tracks), "synthetic": _is_synth()})

    @app.post("/api/detection/run")
    def detection_run(request: Request, date: Optional[str] = None) -> Dict[str, Any]:
        _require_auth(request)
        if not _is_configured():
            raise HTTPException(400, "No archive configured.")
        t0 = time.time()
        try:
            if date:
                result = engine().detect(date)
                regs = engine().extract_regions(result)
                return {"date": date, "regions": len(regs), "flagged": int(result.flag.sum()),
                        "duration_ms": int((time.time() - t0) * 1000)}
            engine().warm()
            return {"summary": engine().summary(),
                    "duration_ms": int((time.time() - t0) * 1000)}
        except Exception as exc:  # noqa: BLE001
            logger.exception("detection run failed")
            raise HTTPException(500, f"detection failed: {exc}") from exc

    # ------------------------------------------------------------ #
    # Evidence
    # ------------------------------------------------------------ #

    @app.get("/api/evidence/{bundle_id}")
    def evidence_meta(bundle_id: str) -> Dict[str, Any]:
        if "/" in bundle_id or "\\" in bundle_id or ".." in bundle_id:
            raise HTTPException(400, "invalid bundle id")
        meta = services.ctx.evidence.bundle_meta(bundle_id)
        if meta is None:
            raise HTTPException(404, "bundle not found")
        return meta

    @app.get("/api/evidence/{bundle_id}/{fname}")
    def evidence_file(bundle_id: str, fname: str):
        if "/" in bundle_id or "/" in fname or "\\" in bundle_id + fname or ".." in bundle_id + fname:
            raise HTTPException(400, "invalid path")
        base_dir = services.ctx.evidence.root.resolve()
        path = services.ctx.evidence.bundle_path(bundle_id, fname).resolve()
        try:
            path.relative_to(base_dir)
        except ValueError:
            raise HTTPException(400, "invalid path") from None
        if not path.exists() or not path.is_file():
            raise HTTPException(404, "file not found")
        media = "application/json" if path.suffix.lower() == ".json" else "image/png"
        return FileResponse(path, media_type=media)

    # ------------------------------------------------------------ #
    # Agent
    # ------------------------------------------------------------ #

    @app.post("/api/agent/investigate")
    def agent_investigate(request: Request, req: InvestigateRequest, background: bool = True) -> Dict[str, Any]:
        _require_auth(request)
        if background:
            job_id = services.jobs.start(req.request)
            return {"job_id": job_id, "status": "queued", "mode": "background"}
        try:
            result = services.runner().run(req.request)
            return _json_clean({"mode": "sync", **result.to_dict()})
        except Exception as exc:  # noqa: BLE001
            logger.exception("investigation failed")
            raise HTTPException(500, f"investigation failed: {exc}") from exc

    @app.get("/api/agent/jobs")
    def agent_jobs() -> Dict[str, Any]:
        return {"jobs": services.jobs.list()}

    @app.get("/api/agent/jobs/{job_id}")
    def agent_job(job_id: str) -> Dict[str, Any]:
        job = services.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        out = dict(job)
        if job.get("investigation_id"):
            inv = memory().get_investigation(job["investigation_id"])
            if inv:
                out["investigation"] = _inv_brief(inv)
        return _json_clean(out)

    @app.get("/api/agent/tools")
    def agent_tools() -> Dict[str, Any]:
        return {"tools": services.ctx.registry.schemas()}

    # ------------------------------------------------------------ #
    # Investigations
    # ------------------------------------------------------------ #

    def _inv_brief(inv: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": inv.get("id"),
            "request": inv.get("request"),
            "intent": inv.get("intent"),
            "status": inv.get("status"),
            "created_at": inv.get("created_at"),
            "duration_ms": inv.get("duration_ms"),
            "provider_used": inv.get("provider_used"),
            "n_trace": len(inv.get("trace") or []),
            "n_regions": len(((inv.get("report") or {}).get("regions")) or []),
            "synthetic": inv.get("synthetic"),
        }

    @app.get("/api/investigations")
    def investigations(limit: int = Query(50, ge=1, le=200), status: Optional[str] = None) -> Dict[str, Any]:
        rows = memory().list_investigations(limit=limit, status=status)
        return _json_clean({"investigations": [_inv_brief(r) for r in rows], "count": len(rows)})

    @app.get("/api/investigations/{inv_id}")
    def investigation(inv_id: str) -> Dict[str, Any]:
        inv = memory().get_investigation(inv_id)
        if inv is None:
            raise HTTPException(404, "investigation not found")
        return _json_clean(inv)

    @app.get("/api/investigations/{inv_id}/export/{fmt}")
    def investigation_export(inv_id: str, fmt: str):
        inv = memory().get_investigation(inv_id)
        if inv is None:
            raise HTTPException(404, "investigation not found")
        if fmt == "json":
            body = json.dumps(_json_clean(inv), indent=2, ensure_ascii=False, default=str)
            media = "application/json"
            ext = "json"
        elif fmt in ("md", "markdown"):
            body = inv.get("report_md") or "# No report"
            media = "text/markdown"
            ext = "md"
        else:
            raise HTTPException(400, "format must be json or md")
        safe_id = _safe_filename(inv_id)
        return Response(
            content=body,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{safe_id}.{ext}"'},
        )

    @app.delete("/api/investigations/{inv_id}")
    def investigation_delete(request: Request, inv_id: str) -> Dict[str, Any]:
        _require_auth(request)
        ok = memory().delete_investigation(inv_id)
        if not ok:
            raise HTTPException(404, "investigation not found")
        return {"deleted": inv_id}

    # ------------------------------------------------------------ #
    # Pixel export (research data — never manufactures labels)
    # ------------------------------------------------------------ #
    #
    # Design rules (source-request §9):
    #   * the `label` column is NULL unless an expert annotation exists for
    #     that pixel/field and date scope — the old percentile-derived
    #     stress-class labeling is gone for good;
    #   * pixel coordinates come from the true affine transform;
    #   * QA is decoded with the scene's convention and exported as flags;
    #   * anomaly evidence comes only from the detection engine (patch
    #     granularity, declared) — null when detection did not run;
    #   * windowed/chunked processing; truncation and exact exported extent
    #     are reported, never silent;
    #   * a provenance sidecar JSON accompanies every export.

    EXPORT_SPECTRAL_BANDS = (
        "blue", "green", "red", "nir", "nir_narrow",
        "rededge1", "rededge2", "rededge3", "swir1", "swir2",
        "lst", "vv", "vh",
    )
    EXPORT_INDEX_ORDER = ("ndvi", "savi", "ndmi", "ndwi", "evi", "msi", "ndre", "vh_vv")
    _STATUS_RANK = {"reviewed": 3, "submitted": 2, "draft": 1}

    def _annotation_lookup(date: str):
        """Best-matching expert annotations for one date, keyed for O(1) joins.

        Returns (pixel_map, field_map): pixel annotations win over field
        annotations; within a scope, reviewed > submitted > draft, then most
        recently updated. Nothing is propagated between scopes — the join
        records where each label came from.
        """
        store = annotations()
        pixel_map: Dict[Any, Dict[str, Any]] = {}
        field_map: Dict[str, Dict[str, Any]] = {}

        def _better(new: Dict[str, Any], old: Optional[Dict[str, Any]]) -> bool:
            if old is None:
                return True
            nr = _STATUS_RANK.get(new["status"], 0)
            orr = _STATUS_RANK.get(old["status"], 0)
            if nr != orr:
                return nr > orr
            return str(new["updated_at"]) >= str(old["updated_at"])

        try:
            candidates = store.query(date=date[:10], limit=10000)
        except Exception as exc:  # noqa: BLE001
            logger.exception("annotation lookup failed: %s", exc)
            raise HTTPException(500, f"annotation lookup failed: {exc}") from exc
        for ann in candidates:
            if ann.get("status") == "revoked":
                continue
            if ann["entity_type"] == "pixel" and ann["pixel_row"] is not None:
                key = (ann.get("field_id"), int(ann["pixel_row"]), int(ann["pixel_col"]))
                if _better(ann, pixel_map.get(key)):
                    pixel_map[key] = ann
            elif ann["entity_type"] == "field" and ann.get("field_id"):
                fid = ann["field_id"]
                if _better(ann, field_map.get(fid)):
                    field_map[fid] = ann
        return pixel_map, field_map

    @app.get("/api/export/pixels")
    def export_pixels(
        date: str,
        field_id: Optional[str] = None,
        max_pixels: int = Query(200000, ge=1, le=2000000),
        fmt: str = Query("csv", pattern="^(csv)$"),
        include_unannotated: bool = Query(
            True, description="false = export only pixels with an expert annotation"
        ),
        valid_only: bool = Query(
            True, description="exclude QA-invalid observations (default); false keeps them flagged"
        ),
        scope: str = Query("fields", pattern="^(fields|scene)$",
                           description="fields = field pixels only; scene = every pixel"),
        include_detection: bool = Query(True),
        qa_mode: Optional[str] = Query(None),
    ) -> Dict[str, Any]:
        import csv
        import time as _t

        from ..science import qa as science_qa
        from ..science.indices import REGISTRY, compute_index

        prov = provider()
        try:
            scene = prov.get_scene(date)
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, str(exc)) from exc
        H, W = scene.raster.height, scene.raster.width
        transform, crs = scene.raster.transform, scene.raster.crs

        # ---- fields -------------------------------------------------- #
        field_list = prov.list_fields()
        id_by_num = {i + 1: f.id for i, f in enumerate(field_list)}
        fm = prov.field_mask(date)
        target_num: Optional[int] = None
        if field_id:
            target_num = next((n for n, fid in id_by_num.items() if fid == str(field_id)), None)
            if target_num is None:
                raise HTTPException(404, f"unknown field_id '{field_id}'")

        # ---- QA ------------------------------------------------------- #
        qa_meta = prov.qa_metadata(date)
        convention = str(qa_meta.get("convention", "none"))
        eff_qa_mode = qa_mode or services.settings.qa_filter_mode
        valid_full = prov.qa_valid_mask(date, qa_filter_mode=eff_qa_mode)

        # ---- pixel selection (vectorized, row-major) ------------------- #
        if target_num is not None:
            sel = fm == target_num
        elif scope == "fields":
            sel = fm > 0
        else:
            sel = np.ones((H, W), dtype=bool)
        if valid_only:
            sel &= valid_full

        pixel_annots, field_annots = _annotation_lookup(date)

        # Annotation-aware selection: expert labels must survive truncation.
        num_by_id = {fid: n for n, fid in id_by_num.items()}
        annotated_mask = np.zeros((H, W), dtype=bool)
        for (key_fid, a_r, a_c) in pixel_annots:
            if not (0 <= a_r < H and 0 <= a_c < W):
                continue
            if key_fid is None:
                if int(fm[a_r, a_c]) == 0:
                    annotated_mask[a_r, a_c] = True
            else:
                key_num = num_by_id.get(key_fid)
                if key_num is not None and int(fm[a_r, a_c]) == key_num:
                    annotated_mask[a_r, a_c] = True
        for fid in field_annots:
            fid_num = num_by_id.get(fid)
            if fid_num is not None:
                annotated_mask |= fm == fid_num

        if not include_unannotated:
            sel &= annotated_mask

        rows, cols = np.nonzero(sel)
        n_candidates = int(rows.size)
        if n_candidates == 0:
            raise HTTPException(
                404,
                f"no pixels match the request for {date} "
                f"(field_id={field_id}, scope={scope}, valid_only={valid_only}"
                + (", include_unannotated=false: no expert annotation matches"
                   if not include_unannotated else "")
                + ")",
            )
        truncated = n_candidates > max_pixels
        if truncated:
            if include_unannotated and annotated_mask.any():
                ann_sel = annotated_mask[rows, cols]
                priority = np.concatenate([np.nonzero(ann_sel)[0], np.nonzero(~ann_sel)[0]])
                rows, cols = rows[priority][:max_pixels], cols[priority][:max_pixels]
            else:
                rows, cols = rows[:max_pixels], cols[:max_pixels]

        # annotation join (exact scope, no propagation between scopes)
        fids = np.array([id_by_num.get(int(fm[r, c]), "") for r, c in zip(rows, cols)])
        labels = np.full(rows.shape, "", dtype=object)
        label_sources = np.full(rows.shape, "", dtype=object)
        label_confs = np.full(rows.shape, "", dtype=object)
        annotation_ids = np.full(rows.shape, "", dtype=object)
        for i in range(rows.size):
            fid = fids[i] or None
            ann = pixel_annots.get((fid, int(rows[i]), int(cols[i])))
            src = "expert_pixel"
            if ann is None and fid is not None:
                ann = field_annots.get(fid)
                src = "expert_field"
            if ann is None and fid is None:
                ann = pixel_annots.get((None, int(rows[i]), int(cols[i])))
                src = "expert_pixel"
            if ann is not None:
                labels[i] = ann["label"]
                label_sources[i] = src
                label_confs[i] = "" if ann.get("confidence") is None else f"{ann['confidence']:.3f}"
                annotation_ids[i] = ann["id"]
        if not include_unannotated:
            keep = labels != ""
            rows, cols, fids = rows[keep], cols[keep], fids[keep]
            labels, label_sources = labels[keep], label_sources[keep]
            label_confs, annotation_ids = label_confs[keep], annotation_ids[keep]

        # ---- detection evidence (patch granularity; null when absent) --- #
        det = None
        if include_detection:
            try:
                det = engine().detect(date)
            except Exception as exc:  # noqa: BLE001 — evidence must not break the export
                logger.warning("detection evidence unavailable for %s: %s", date, exc)
                det = None
        det_cols: List[str] = []
        det_by_pixel: Dict[str, np.ndarray] = {}
        if det is not None:
            ps = int(det.patch_size)
            gh, gw = det.grid_shape
            prow, pcol = rows // ps, cols // ps
            in_grid = (prow < gh) & (pcol < gw) & det.valid[
                np.clip(prow, 0, gh - 1) * gw + np.clip(pcol, 0, gw - 1)
            ]
            pidx = np.where(in_grid, prow * gw + pcol, 0)

            def _pick(values: np.ndarray) -> np.ndarray:
                out = values[pidx].astype(np.float64)
                out[~in_grid] = np.nan
                return out

            det_by_pixel["anomaly_score"] = _pick(det.ensemble)
            det_by_pixel["anomaly_support"] = _pick(det.support)
            det_by_pixel["anomaly_flag"] = det.flag[pidx].astype(np.float64)
            det_by_pixel["anomaly_flag"][~in_grid] = np.nan
            for m_name, m_ranks in det.method_ranks.items():
                det_by_pixel[f"rank_{m_name}"] = _pick(m_ranks)
            det_cols = list(det_by_pixel.keys())

        # ---- coordinates (true affine transform) ------------------------ #
        xs, ys = pixel_centers_xy(transform, rows, cols)
        lons, lats = xy_to_lonlat(crs, xs, ys)

        # ---- CSV schema -------------------------------------------------- #
        qa_flag_cols: List[str] = []
        qa_conf_cols: List[str] = []
        if convention == "landsat_c2_qa_pixel":
            qa_flag_cols = [
                f"qa_{name}" for name in
                ("fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow", "snow", "clear", "water")
            ]
            qa_conf_cols = [
                f"qa_{name}_confidence" for name in ("cloud", "cloud_shadow", "snow", "cirrus")
            ]
        elif convention == "hls_fmask_v2":
            qa_flag_cols = [
                f"qa_{name}" for name in
                ("cloud", "cloud_adjacent", "cloud_shadow", "snow", "water", "nodata", "clear")
            ]
        qa_class_col = ["qa_class"] if convention in ("demo_categorical", "sentinel2_scl") else []

        header = (
            ["field_id", "date", "row", "col", "x", "y", "lon", "lat", "crs"]
            + list(EXPORT_SPECTRAL_BANDS)
            + list(EXPORT_INDEX_ORDER)
            + ["qa_raw", "observation_valid"] + qa_flag_cols + qa_conf_cols + qa_class_col
            + det_cols
            + ["label", "label_source", "label_confidence", "annotation_id"]
        )

        out_dir = Path(__file__).resolve().parents[3] / "var" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"pixels_{_safe_filename(date.replace('-', ''))}_{int(_t.time())}_{uuid.uuid4().hex[:6]}.csv"
        fpath = out_dir / fname

        # ---- chunked band/index/QA reads (bounded memory) ---------------- #
        calib_records: Dict[str, Dict[str, Any]] = {}
        index_sources: Dict[str, str] = {name: "absent" for name in EXPORT_INDEX_ORDER}
        qa_raw_all = np.full(rows.shape, np.nan)
        valid_sel = valid_full[rows, cols]
        CHUNK = 65536
        band_vals: Dict[str, np.ndarray] = {
            name: np.full(rows.shape, np.nan) for name in EXPORT_SPECTRAL_BANDS
        }
        idx_vals: Dict[str, np.ndarray] = {
            name: np.full(rows.shape, np.nan) for name in EXPORT_INDEX_ORDER
        }
        qa_decoded: Dict[str, np.ndarray] = {}

        order = np.lexsort((cols, rows))  # group by row blocks for windowed reads
        for start in range(0, rows.size, CHUNK):
            idx = order[start:start + CHUNK]
            br, bc = rows[idx], cols[idx]
            r0, r1 = int(br.min()), int(br.max()) + 1
            window = (r0, 0, r1 - r0, W)
            block_bands: Dict[str, np.ndarray] = {}
            for name in EXPORT_SPECTRAL_BANDS:
                if not prov.has_band(date, name):
                    continue
                rec: Dict[str, Any] = {}
                arr = prov.read_band(date, name, window=window, record=rec)
                if name not in calib_records:
                    calib_records[name] = rec
                if rec.get("quarantined"):
                    continue
                block_bands[name] = arr
                band_vals[name][idx] = arr[br - r0, bc]
            for name in EXPORT_INDEX_ORDER:
                definition = REGISTRY[name]
                have_src = all(b in block_bands for b in definition.required_bands)
                if have_src:
                    try:
                        sub = compute_index(
                            name, {b: block_bands[b] for b in definition.required_bands}
                        )
                        idx_vals[name][idx] = sub[br - r0, bc]
                        index_sources[name] = "computed"
                        continue
                    except Exception:  # noqa: BLE001
                        pass
                if prov.has_band(date, name):
                    arr = prov.read_band(date, name, window=window)
                    idx_vals[name][idx] = arr[br - r0, bc]
                    index_sources[name] = "file"
            if prov.has_band(date, "qa"):
                qa_block = prov.read_band(date, "qa", window=window)
                qa_sel = qa_block[br - r0, bc]
                qa_raw_all[idx] = qa_sel
                if convention == "landsat_c2_qa_pixel":
                    decoded = science_qa.decode_qa_pixel(qa_sel.astype(np.float64))
                    for col_name in qa_flag_cols + qa_conf_cols:
                        qa_decoded.setdefault(col_name, np.full(rows.shape, np.nan))
                    for name in ("fill", "dilated_cloud", "cirrus", "cloud",
                                 "cloud_shadow", "snow", "clear", "water"):
                        qa_decoded[f"qa_{name}"][idx] = decoded[name].astype(np.float64)
                    for name in ("cloud", "cloud_shadow", "snow", "cirrus"):
                        qa_decoded[f"qa_{name}_confidence"][idx] = decoded[
                            f"{name}_confidence"
                        ].astype(np.float64)
                elif convention == "hls_fmask_v2":
                    decoded = science_qa.decode_hls_fmask_v2(qa_sel.astype(np.float64))
                    for col_name in qa_flag_cols:
                        qa_decoded.setdefault(col_name, np.full(rows.shape, np.nan))
                    for name in ("cloud", "cloud_adjacent", "cloud_shadow", "snow", "water", "nodata", "clear"):
                        qa_decoded[f"qa_{name}"][idx] = decoded[name].astype(np.float64)

        def _fmt(value, nd=6):
            if value is None:
                return ""
            v = float(value)
            return "" if not math.isfinite(v) else round(v, nd)

        def _qa_flag(col_name, i):
            arr = qa_decoded.get(col_name)
            if arr is None:
                return ""
            v = arr[i]
            if not math.isfinite(float(v)):
                return ""
            if col_name.endswith("_confidence"):
                return science_qa.CONFIDENCE_LEVELS[int(v)]
            return int(v)

        def _qa_int(v):
            v = float(v)
            return "" if not math.isfinite(v) else int(v)

        n_written = 0
        with open(fpath, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for i in range(rows.size):
                row_out = [
                    fids[i], date, int(rows[i]), int(cols[i]),
                    _fmt(xs[i], 3), _fmt(ys[i], 3),
                    _fmt(lons[i], 6), _fmt(lats[i], 6), str(crs),
                ]
                row_out += [_fmt(band_vals[b][i]) for b in EXPORT_SPECTRAL_BANDS]
                row_out += [_fmt(idx_vals[nm][i]) for nm in EXPORT_INDEX_ORDER]
                row_out += [_qa_int(qa_raw_all[i]), int(bool(valid_sel[i]))]
                row_out += [_qa_flag(c, i) for c in qa_flag_cols + qa_conf_cols]
                if qa_class_col:
                    row_out.append(_qa_int(qa_raw_all[i]))
                row_out += [_fmt(det_by_pixel[c][i]) for c in det_cols]
                row_out += [labels[i], label_sources[i], label_confs[i], annotation_ids[i]]
                w.writerow(row_out)
                n_written += 1

        n_annotated = int(np.sum(labels != ""))
        label_source_counts = {
            src: int(np.sum(label_sources == src))
            for src in ("expert_pixel", "expert_field")
        }
        exported_rows = [int(rows.min()), int(rows.max())] if rows.size else None
        try:
            lon_min, lon_max = float(np.nanmin(lons)), float(np.nanmax(lons))
            lat_min, lat_max = float(np.nanmin(lats)), float(np.nanmax(lats))
            exported_extent = _json_clean({"west": lon_min, "south": lat_min, "east": lon_max, "north": lat_max})
        except ValueError:
            exported_extent = None

        info = prov.provider_info()
        detector_records: List[Dict[str, Any]] = []
        if det is not None:
            for score_name in det.method_ranks:
                record = dict(det.method_provenance.get(score_name) or {})
                record.setdefault("method", score_name)
                record.setdefault("estimator", score_name)
                record.setdefault("fallback", None)
                record.setdefault("reason", None)
                record["score_name"] = score_name
                detector_records.append(record)
        provenance: Dict[str, Any] = _json_clean({
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "endpoint": "/api/export/pixels",
            "dataset": {
                "provider": info.name,
                "root": Path(info.root).name if info.root else "",
                "synthetic": bool(info.synthetic),
                "dataset_id": getattr(prov, "dataset_id", None),
                "dataset_version": _dataset_version(),
                "scene_count": info.scene_count,
            },
            "scene": {
                "date": date,
                "sensor": scene.sensor,
                "crs": str(crs),
                "transform": list(transform),
                "width": W,
                "height": H,
                "bands": scene.band_names,
            },
            "calibration": calib_records,
            "qa": {
                "convention": convention,
                "qa_mode": eff_qa_mode,
                "config": qa_meta.get("config"),
                "valid_only": bool(valid_only),
            },
            "indices": {
                name: {
                    "version": REGISTRY[name].version,
                    "formula": REGISTRY[name].formula,
                    "source": index_sources[name],
                }
                for name in EXPORT_INDEX_ORDER
            },
            "detection": (
                None if det is None else {
                    "engine": "cropstress-detection-ensemble-v1",
                    "mode": det.mode,
                    "granularity": f"patch_{det.patch_size}px",
                    "methods": detector_records,
                    "score_columns": list(det.method_ranks.keys()),
                    "fallbacks": [record for record in detector_records if record["fallback"]],
                    "threshold": det.threshold,
                    "min_agreement": det.min_agreement,
                    "note": (
                        "scores are patch-level percentile ranks assigned to every pixel "
                        "inside the patch — statistical deviations, NOT verified stress labels"
                    ),
                }
            ),
            "annotations": {
                "store": Path(annotations().db_path).name,
                "labels_matched": n_annotated,
                "label_semantics": "expert observational interpretation; null when absent",
                "taxonomy": list(annotations().labels),
            },
            "weather": None,
            "feature_version": _feature_version(),
            "export": {
                "scope": scope if not field_id else f"field:{field_id}",
                "n_candidates": n_candidates,
                "n_pixels": n_written,
                "max_pixels": max_pixels,
                "truncated": bool(truncated),
                "exported_rows": exported_rows,
                "columns": header,
            },
        })
        prov_path = fpath.with_suffix(".provenance.json")
        try:
            prov_path.write_text(json.dumps(provenance, indent=2, default=str), encoding="utf-8")
        except OSError as exc:
            logger.warning("provenance sidecar write failed: %s", exc)

        return _json_clean({
            "date": date,
            "field_id": field_id,
            "scope": scope if not field_id else f"field:{field_id}",
            "n_pixels": n_written,
            "n_candidates": n_candidates,
            "max_pixels": max_pixels,
            "truncated": bool(truncated),
            "exported_rows": exported_rows,
            "exported_extent": exported_extent,
            "annotated_pixels": n_annotated,
            "label_source_counts": label_source_counts,
            "qa": {"convention": convention, "qa_mode": eff_qa_mode, "valid_only": bool(valid_only)},
            "indices": index_sources,
            "detection_available": det is not None,
            "filename": fname,
            "download_url": f"/api/exports/{fname}",
            "provenance_file": prov_path.name,
            "provenance": provenance,
            "synthetic": _is_synth(),
            "note": (
                "The label column is null unless an expert annotation exists — "
                "anomaly scores are statistical deviations, never ground truth."
            ),
        })

    @app.get("/api/exports/{fname}")
    def download_export(fname: str):
        if "/" in fname or "\\" in fname or ".." in fname:
            raise HTTPException(400, "invalid filename")
        base = (Path(__file__).resolve().parents[3] / "var" / "exports").resolve()
        path = (base / fname).resolve()
        try:
            path.relative_to(base)
        except ValueError:
            raise HTTPException(400, "invalid filename") from None
        if not path.exists() or not path.is_file():
            raise HTTPException(404, "file not found")
        return FileResponse(path, media_type="text/csv", filename=path.name)

    # ------------------------------------------------------------ #
    # Weather (Open-Meteo — reanalysis, never "field measurements")
    # ------------------------------------------------------------ #

    def _weather_unavailable_payload(exc) -> Dict[str, Any]:
        return {
            "available": False,
            "reason": getattr(exc, "reason", "error"),
            "detail": getattr(exc, "detail", str(exc))[:400],
            "weather": None,
        }

    def _resolve_weather_point(
        lon: Optional[float], lat: Optional[float], field_id: Optional[str]
    ) -> tuple:
        """(lon, lat, location_kind) — pixel coordinates or field centroid."""
        if lon is not None and lat is not None:
            return float(lon), float(lat), "point"
        if field_id:
            try:
                fld = provider().get_field(field_id)
            except (KeyError, _ProviderError) as exc:
                raise HTTPException(404, f"unknown field_id: {exc}") from exc
            cx, cy = fld.centroid
            return float(cx), float(cy), "field_centroid"
        raise HTTPException(400, "provide lon+lat or field_id")

    @app.get("/api/weather")
    def weather_history(
        lon: float = Query(..., ge=-180.0, le=180.0),
        lat: float = Query(..., ge=-90.0, le=90.0),
        start: str = ...,
        end: str = ...,
        variables: Optional[str] = None,
        derive_vpd: bool = True,
    ) -> Dict[str, Any]:
        from ..weather.base import WeatherUnavailableError

        wp = weather()
        if wp is None:
            return {"available": False, "reason": "weather_disabled", "weather": None}
        var_list = [v.strip() for v in variables.split(",") if v.strip()] if variables else None
        try:
            series = wp.daily_history(lon, lat, start[:10], end[:10], variables=var_list, derive_vpd=derive_vpd)
        except WeatherUnavailableError as exc:
            return _weather_unavailable_payload(exc)
        except Exception as exc:  # noqa: BLE001 — weather must never break the app
            logger.warning("weather history failed: %s", exc)
            return {"available": False, "reason": "error", "detail": str(exc)[:400], "weather": None}
        return _json_clean({"available": True, "weather": series.to_dict()})

    @app.get("/api/weather/at-date")
    def weather_at_date(
        date: str,
        lon: Optional[float] = Query(None, ge=-180.0, le=180.0),
        lat: Optional[float] = Query(None, ge=-90.0, le=90.0),
        field_id: Optional[str] = None,
        windows: str = "0,3,7,14,30",
        variables: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Window aggregates aligned to one satellite acquisition date."""
        from datetime import timedelta

        from ..weather.aggregation import aggregate_series_for_date
        from ..weather.base import WeatherUnavailableError

        wp = weather()
        if wp is None:
            return {"available": False, "reason": "weather_disabled", "weather": None}
        wx_lon, wx_lat, location_kind = _resolve_weather_point(lon, lat, field_id)
        try:
            window_list = sorted({int(w) for w in windows.split(",") if w.strip() != ""})
        except ValueError as exc:
            raise HTTPException(400, "windows must be comma-separated integers") from exc
        if not window_list or min(window_list) < 0 or max(window_list) > 365:
            raise HTTPException(400, "windows must be within [0, 365] days")
        try:
            clean_date = date[:10]
            acq = datetime.strptime(clean_date, "%Y-%m-%d").date()
        except ValueError as exc:
            raise HTTPException(400, "date must be YYYY-MM-DD") from exc
        start = (acq - timedelta(days=max(window_list))).isoformat()
        var_list = [v.strip() for v in variables.split(",") if v.strip()] if variables else None
        try:
            series = wp.daily_history(wx_lon, wx_lat, start, clean_date, variables=var_list)
        except WeatherUnavailableError as exc:
            return _weather_unavailable_payload(exc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("weather at-date failed: %s", exc)
            return {"available": False, "reason": "error", "detail": str(exc)[:400], "weather": None}
        aggregates = aggregate_series_for_date(series, clean_date, windows=window_list, variables=var_list)
        return _json_clean({
            "available": True,
            "location": {"lon": wx_lon, "lat": wx_lat, "kind": location_kind,
                         "field_id": field_id},
            "aggregates": aggregates,
            "weather": series.to_dict(),
        })

    # ------------------------------------------------------------ #
    # Expert annotations (independent from detection outputs)
    # ------------------------------------------------------------ #

    def _resolve_pixel_geometry(payload: AnnotationCreate) -> AnnotationCreate:
        """Fill in the missing pixel coordinate pair from the scene grid.

        Row/col come from the exact inverse affine transform; lon/lat from the
        pixel center — never bounds interpolation, never a field centroid.
        """
        if payload.entity_type != "pixel":
            return payload
        prov = provider()
        dates = prov.scene_dates()
        if not dates:
            return payload
        ref_date = dates[-1]
        has_rc = payload.pixel_row is not None and payload.pixel_col is not None
        has_lonlat = payload.lon is not None and payload.lat is not None
        try:
            if has_lonlat and not has_rc:
                rc = prov.pixel_from_lonlat(ref_date, payload.lon, payload.lat)
                if rc is None:
                    raise HTTPException(
                        400, f"pixel ({payload.lon}, {payload.lat}) outside scene {ref_date}"
                    )
                payload.pixel_row, payload.pixel_col = int(rc[0]), int(rc[1])
            elif has_rc and not has_lonlat:
                lon, lat = prov.pixel_lonlat(ref_date, payload.pixel_row, payload.pixel_col)
                payload.lon, payload.lat = round(lon, 6), round(lat, 6)
            elif has_rc and has_lonlat:
                pass  # both provided: stored as given (grid of record: ref_date)
        except _ProviderError as exc:
            raise HTTPException(400, f"cannot resolve pixel geometry: {exc}") from exc
        return payload

    @app.get("/api/annotations/taxonomy")
    def annotation_taxonomy() -> Dict[str, Any]:
        return {**annotations().taxonomy(), "synthetic_dataset": _is_synth()}

    @app.get("/api/annotations")
    def annotations_list(
        entity_type: Optional[str] = None,
        field_id: Optional[str] = None,
        label: Optional[str] = None,
        annotator: Optional[str] = None,
        status: Optional[str] = None,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = Query(200, le=2000),
    ) -> Dict[str, Any]:
        from ..annotations.store import AnnotationValidationError

        try:
            rows = annotations().query(
                entity_type=entity_type, field_id=field_id, label=label,
                annotator=annotator, status=status, date=date,
                date_from=date_from, date_to=date_to, limit=limit,
            )
        except AnnotationValidationError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"annotations": rows, "count": len(rows)}

    @app.post("/api/annotations", status_code=201)
    def annotation_create(request: Request, body: AnnotationCreate) -> Dict[str, Any]:
        from ..annotations.store import AnnotationValidationError

        _require_auth(request)
        store = annotations()
        if body.entity_type == "field":
            try:
                fld = provider().get_field(body.field_id or "")
                if body.lon is None and body.lat is None:
                    body.lon, body.lat = (round(float(fld.centroid[0]), 6),
                                          round(float(fld.centroid[1]), 6))
            except (KeyError, _ProviderError) as exc:
                raise HTTPException(404, f"unknown field_id: {exc}") from exc
        else:
            body = _resolve_pixel_geometry(body)
        try:
            ann = store.create(
                entity_type=body.entity_type,
                label=body.label,
                annotator=body.annotator,
                field_id=body.field_id,
                pixel_row=body.pixel_row,
                pixel_col=body.pixel_col,
                lon=body.lon,
                lat=body.lat,
                date_start=body.date_start,
                date_end=body.date_end,
                cause=body.cause,
                observed_status=body.observed_status,
                agronomic_interpretation=body.agronomic_interpretation,
                evidence_source=body.evidence_source,
                blind_review=body.blind_review,
                confidence=body.confidence,
                notes=body.notes,
                evidence_refs=body.evidence_refs,
                status=body.status,
                dataset_version=body.dataset_version or _dataset_version(),
                feature_version=body.feature_version or _feature_version(),
            )
        except AnnotationValidationError as exc:
            raise HTTPException(400, str(exc)) from exc
        return _json_clean(ann)

    @app.post("/api/annotations/batch", status_code=201)
    def annotation_create_batch(request: Request, body: AnnotationBatchCreate) -> Dict[str, Any]:
        from ..annotations.store import AnnotationValidationError

        _require_auth(request)
        store = annotations()
        created: List[Dict[str, Any]] = []
        seen_rc = set()
        for pt in body.pixels:
            single = AnnotationCreate(
                entity_type="pixel",
                label=body.label,
                annotator=body.annotator,
                field_id=pt.field_id,
                pixel_row=pt.pixel_row,
                pixel_col=pt.pixel_col,
                lon=pt.lon,
                lat=pt.lat,
                date_start=body.date_start,
                date_end=body.date_end,
                cause=body.cause,
                observed_status=body.observed_status,
                agronomic_interpretation=body.agronomic_interpretation,
                evidence_source=body.evidence_source,
                blind_review=body.blind_review,
                confidence=body.confidence,
                notes=body.notes,
                status=body.status,
            )
            single = _resolve_pixel_geometry(single)
            rc_key = (single.pixel_row, single.pixel_col)
            if rc_key in seen_rc:
                continue
            seen_rc.add(rc_key)
            try:
                ann = store.create(
                    entity_type="pixel",
                    label=single.label,
                    annotator=single.annotator,
                    field_id=single.field_id,
                    pixel_row=single.pixel_row,
                    pixel_col=single.pixel_col,
                    lon=single.lon,
                    lat=single.lat,
                    date_start=single.date_start,
                    date_end=single.date_end,
                    cause=single.cause,
                    observed_status=single.observed_status,
                    agronomic_interpretation=single.agronomic_interpretation,
                    evidence_source=single.evidence_source,
                    blind_review=single.blind_review,
                    confidence=single.confidence,
                    notes=single.notes,
                    status=single.status,
                    dataset_version=_dataset_version(),
                    feature_version=_feature_version(),
                )
                created.append(ann)
            except AnnotationValidationError as exc:
                raise HTTPException(400, str(exc)) from exc
        return _json_clean({"created": created, "count": len(created)})

    @app.get("/api/annotations/sampling-queue")
    def annotations_sampling_queue(
        n: int = Query(24, ge=4, le=200),
        blind: bool = True,
        qa_mode: Optional[str] = None,
        crop_type: str = Query("sugarcane", pattern="^(sugarcane|wheat|rice)$"),
    ) -> Dict[str, Any]:
        if not _is_configured():
            return {"configured": False, "candidates": [], "count": 0}
        res = _get_benchmark_run(qa_mode=qa_mode, crop_type=crop_type)
        recs = res.get("pixel_records") or []
        if not recs:
            return {"configured": True, "candidates": [], "count": 0}

        # Stratified sampling across 4 unbiased buckets (quarter each):
        # 1) high_anomaly (>=0.85), 2) disagreement (max_m - min_m high),
        # 3) moderate (0.45..0.75), 4) low_score_control (<0.35)
        with_spread = []
        for r in recs:
            vals = [v for v in (r.get("scores") or {}).values() if v is not None]
            spread = (max(vals) - min(vals)) if len(vals) >= 2 else 0.0
            with_spread.append((r, spread))

        high = [r for r, _ in with_spread if (r["ensemble_score"] or 0.0) >= 0.85]
        dis = [r for r, sp in sorted(with_spread, key=lambda t: t[1], reverse=True) if sp >= 0.35]
        mod = [r for r, _ in with_spread if 0.45 <= (r["ensemble_score"] or 0.0) <= 0.75]
        low = [r for r, _ in with_spread if (r["ensemble_score"] or 0.0) < 0.35]

        per_bucket = max(1, n // 4)
        selected: List[Dict[str, Any]] = []
        seen = set()
        for stratum, pool in (
            ("high_anomaly", high),
            ("model_disagreement", dis),
            ("moderate_candidate", mod),
            ("low_score_control", low),
        ):
            if not pool:
                continue
            step = max(1, len(pool) // per_bucket)
            taken = 0
            for idx in range(0, len(pool), step):
                if taken >= per_bucket:
                    break
                r = pool[idx]
                k = (r["date"], r["row"], r["col"])
                if k in seen:
                    continue
                seen.add(k)
                item = {
                    "date": r["date"],
                    "acquisition_date": r["acquisition_date"],
                    "sensor": r["sensor"],
                    "field_id": r["field_id"],
                    "row": r["row"],
                    "col": r["col"],
                    "lon": r["lon"],
                    "lat": r["lat"],
                    "tau": r["tau"],
                    "stratum": stratum,
                }
                if not blind:
                    item["scores"] = r["scores"]
                    item["ensemble_score"] = r["ensemble_score"]
                selected.append(item)
                taken += 1

        return _json_clean({
            "configured": True,
            "blind": blind,
            "qa_mode": res["qa_mode"],
            "candidates": selected[:n],
            "count": min(len(selected), n),
        })

    @app.get("/api/annotations/export/csv")
    def annotations_export_csv(
        field_id: Optional[str] = None, label: Optional[str] = None,
        annotator: Optional[str] = None, status: Optional[str] = None,
        date_from: Optional[str] = None, date_to: Optional[str] = None,
    ):
        import csv
        import io as _io

        rows = annotations().export_rows(
            field_id=field_id, label=label, annotator=annotator, status=status,
            date_from=date_from, date_to=date_to, limit=10000,
        )
        buf = _io.StringIO()
        if rows:
            w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        else:
            buf.write("")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="annotations_{stamp}.csv"'},
        )

    @app.get("/api/annotations/export/geojson")
    def annotations_export_geojson(
        field_id: Optional[str] = None, label: Optional[str] = None,
        annotator: Optional[str] = None, status: Optional[str] = None,
        date_from: Optional[str] = None, date_to: Optional[str] = None,
    ):
        prov = provider()

        def _field_geometry(fid: str):
            try:
                return prov.get_field(fid).geometry
            except (KeyError, _ProviderError):
                return None

        gj = annotations().export_geojson(
            field_geometry_resolver=_field_geometry,
            field_id=field_id, label=label, annotator=annotator, status=status,
            date_from=date_from, date_to=date_to, limit=10000,
        )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        return Response(
            content=json.dumps(_json_clean(gj), ensure_ascii=False, default=str),
            media_type="application/geo+json",
            headers={"Content-Disposition": f'attachment; filename="annotations_{stamp}.geojson"'},
        )

    @app.get("/api/annotations/{ann_id}")
    def annotation_get(ann_id: str, revisions: bool = False) -> Dict[str, Any]:
        ann = annotations().get(ann_id, with_revisions=revisions)
        if ann is None:
            raise HTTPException(404, "annotation not found")
        return _json_clean(ann)

    @app.put("/api/annotations/{ann_id}")
    def annotation_revise(request: Request, ann_id: str, body: AnnotationRevise) -> Dict[str, Any]:
        from ..annotations.store import AnnotationValidationError

        _require_auth(request)
        changes = {k: v for k, v in body.model_dump().items()
                   if k not in ("editor", "comment") and v is not None}
        try:
            return _json_clean(annotations().revise(
                ann_id, editor=body.editor, comment=body.comment, **changes
            ))
        except AnnotationValidationError as exc:
            raise HTTPException(400, str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/annotations/{ann_id}/review")
    def annotation_review(request: Request, ann_id: str, body: AnnotationReview) -> Dict[str, Any]:
        from ..annotations.store import AnnotationValidationError

        _require_auth(request)
        try:
            return _json_clean(annotations().revise(
                ann_id,
                editor=body.editor,
                comment=body.comment,
                status=body.status,
                reviewer=body.reviewer or body.editor,
                review_comment=body.comment,
            ))
        except AnnotationValidationError as exc:
            raise HTTPException(400, str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    # ------------------------------------------------------------ #
    # Expert inspection — complete temporal evidence
    # ------------------------------------------------------------ #

    INSPECT_SPECTRAL_VARS = (
        "blue", "green", "red", "nir", "nir_narrow",
        "rededge1", "rededge2", "rededge3", "swir1", "swir2",
        "lst", "vv", "vh",
    )
    INSPECT_INDEX_VARS = ("ndvi", "savi", "ndmi", "ndwi", "evi", "msi", "ndre", "vh_vv")

    def _parse_variables(variables: Optional[str]) -> List[str]:
        all_vars = list(INSPECT_SPECTRAL_VARS) + list(INSPECT_INDEX_VARS)
        if not variables:
            return all_vars
        wanted = [v.strip() for v in variables.split(",") if v.strip()]
        unknown = [v for v in wanted if v not in all_vars]
        if unknown:
            raise HTTPException(400, f"unknown variables {unknown}; available: {all_vars}")
        return wanted

    def _variable_meta(var_list: List[str]) -> Dict[str, Any]:
        from ..science.indices import REGISTRY

        meta: Dict[str, Any] = {}
        for name in var_list:
            if name == "vh_vv" and name in REGISTRY:
                meta[name] = {
                    "kind": "derived_sar_ratio",
                    "version": REGISTRY[name].version,
                    "formula": REGISTRY[name].formula,
                    "unit": "dB",
                }
            elif name in REGISTRY:
                meta[name] = {
                    "kind": "derived_index",
                    "version": REGISTRY[name].version,
                    "formula": REGISTRY[name].formula,
                    "unit": "index",
                }
            elif name == "lst":
                meta[name] = {"kind": "thermal", "unit": "kelvin"}
            elif name in ("vv", "vh"):
                meta[name] = {"kind": "sar_backscatter", "unit": "dB"}
            else:
                meta[name] = {"kind": "spectral_band", "unit": "reflectance"}
        return meta

    def _weather_for_dates(
        lon: float, lat: float, dates: List[str], windows: List[int], location_kind: str,
        field_id: Optional[str],
    ) -> Dict[str, Any]:
        from ..weather.aggregation import aggregate_series_for_dates
        from ..weather.base import WeatherUnavailableError

        wp = weather()
        if wp is None:
            return {"available": False, "reason": "weather_disabled"}
        if not dates:
            return {"available": False, "reason": "no_dates"}
        from datetime import timedelta

        clean_dates = [str(d)[:10] for d in dates if len(str(d)) >= 10]
        if not clean_dates:
            return {"available": False, "reason": "no_valid_dates"}
        d_min = min(clean_dates)
        d_max = max(clean_dates)
        try:
            start = (
                datetime.strptime(d_min, "%Y-%m-%d").date()
                - timedelta(days=max(windows) if windows else 0)
            ).isoformat()
            series = wp.daily_history(lon, lat, start, d_max)
        except WeatherUnavailableError as exc:
            return {"available": False, "reason": exc.reason, "detail": exc.detail[:400]}
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "reason": "error", "detail": str(exc)[:400]}
        return {
            "available": True,
            "location": {"lon": lon, "lat": lat, "kind": location_kind, "field_id": field_id},
            "aggregates_by_date": aggregate_series_for_dates(series, dates, windows=windows),
            "provenance": series.provenance.to_dict(),
            "units": series.units,
            "derived": series.derived,
            "disclaimer": (
                "Open-Meteo historical data is reanalysis (model-derived), "
                "not direct field measurements."
            ),
        }

    def _patch_evidence(det, row: int, col: int) -> Optional[Dict[str, Any]]:
        ps = int(det.patch_size)
        gh, gw = det.grid_shape
        prow, pcol = row // ps, col // ps
        if prow >= gh or pcol >= gw:
            return None
        p = prow * gw + pcol
        if not bool(det.valid[p]):
            return {"granularity": f"patch_{ps}px", "patch_valid": False}

        def _f(v):
            v = float(v)
            return None if not math.isfinite(v) else round(v, 6)

        return {
            "granularity": f"patch_{ps}px",
            "patch_valid": True,
            "ensemble_rank": _f(det.ensemble[p]),
            "support_rank": _f(det.support[p]),
            "flagged": bool(det.flag[p]),
            "method_agreement": int(det.agreement[p]),
            "method_ranks": {m: _f(r[p]) for m, r in det.method_ranks.items()},
            "threshold": det.threshold,
            "note": "patch-level statistical deviation — not a verified stress label",
        }

    @app.get("/api/inspect/pixel/history")
    def inspect_pixel_history(
        lon: float = Query(..., ge=-180.0, le=180.0),
        lat: float = Query(..., ge=-90.0, le=90.0),
        variables: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        include_weather: bool = True,
        weather_windows: str = "0,7",
        include_detection: bool = True,
        blind: bool = False,
        qa_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Every observation of one exact pixel across the whole timeline.

        The pixel is resolved per date with the inverse affine transform;
        missing/invalid observations are explicit nulls with validity flags —
        never interpolated.
        """
        prov = provider()
        var_list = _parse_variables(variables)
        eff_det = False if blind else include_detection
        dates = filter_scene_dates(prov.scene_dates(), date_from=date_from, date_to=date_to)
        fl = prov.list_fields()
        if eff_det and dates:
            eng = engine()
            has_opt = any(prov.get_scene(d).sensor_group != "sar" for d in dates)
            has_sar = any(prov.get_scene(d).sensor_group == "sar" for d in dates)
            for grp in (("optical",) if has_opt else ()) + (("sar",) if has_sar else ()):
                try:
                    eng.temporal_context(grp)
                except Exception:  # noqa: BLE001
                    pass

        def _inspect_pixel_date(date: str) -> tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
            scene = prov.get_scene(date)
            rc = prov.pixel_from_lonlat(date, lon, lat)
            entry: Dict[str, Any] = {
                "date": date,
                "sensor": scene.sensor,
                "sensor_group": scene.sensor_group,
                "acquisition_date": scene.acquisition_date,
            }
            if rc is None:
                entry.update({"in_scene": False, "values": {v: None for v in var_list}})
                return entry, None
            row, col = rc
            window = (row, col, 1, 1)
            entry["in_scene"] = True
            entry["row"] = int(row)
            entry["col"] = int(col)
            x, y = pixel_center_xy(scene.raster.transform, row, col)
            entry["x"], entry["y"] = round(float(x), 3), round(float(y), 3)
            entry["crs"] = scene.raster.crs

            avail_vars = [name for name in var_list if prov.has_band(date, name)]
            rec_map: Dict[str, Dict[str, Any]] = {}
            band_arrays = call_read_bands(
                prov,
                date,
                avail_vars,
                window=window,
                records=rec_map,
                max_workers=1,
            )

            values: Dict[str, Any] = {}
            quarantined_bands: Dict[str, str] = {}
            derived_bands: List[str] = []
            for name in var_list:
                if name not in band_arrays:
                    values[name] = None
                    continue
                rec = rec_map.get(name, {})
                if rec.get("quarantined"):
                    quarantined_bands[name] = str(rec.get("quarantine_reason") or "quarantined")
                    values[name] = None
                    continue
                b_meta = scene.bands.get(name)
                if b_meta is not None and getattr(b_meta, "derived", False):
                    derived_bands.append(name)
                v = float(band_arrays[name][0, 0])
                values[name] = None if not math.isfinite(v) else round(v, 6)
            entry["values"] = values
            if quarantined_bands:
                entry["quarantined_bands"] = quarantined_bands
            if derived_bands:
                entry["derived_bands"] = derived_bands

            qa = _qa_at_pixel(prov, date, row, col, window, qa_mode=qa_mode)
            entry["observation_valid"] = qa.get("valid")
            entry["qa"] = qa

            fm = prov.field_mask(date)
            fnum = int(fm[row, col])
            entry["field_id"] = fl[fnum - 1].id if 1 <= fnum <= len(fl) else None

            det_meta: Optional[Dict[str, Any]] = None
            if eff_det:
                try:
                    det = engine().detect(date)
                    entry["detection"] = _patch_evidence(det, row, col)
                    det_meta = {
                        "engine": "cropstress-detection-ensemble-v1",
                        "methods": list(det.method_ranks.keys()),
                        "granularity": f"patch_{det.patch_size}px",
                    }
                except Exception as exc:  # noqa: BLE001
                    entry["detection"] = None
                    entry["detection_error"] = str(exc)[:200]
            return entry, det_meta

        results = parallel_map_ordered(
            _inspect_pixel_date,
            dates,
            max_workers=services.settings.io_max_workers,
        )
        observations: List[Dict[str, Any]] = [item[0] for item in results]
        detection_meta: Optional[Dict[str, Any]] = next(
            (item[1] for item in results if item[1] is not None),
            None,
        )

        try:
            windows = sorted({int(w) for w in weather_windows.split(",") if w.strip() != ""})
        except ValueError:
            windows = [0, 7]
        wx: Optional[Dict[str, Any]] = (
            _weather_for_dates(lon, lat, dates, windows, "point", None)
            if include_weather
            else {"available": False, "reason": "not_requested"}
        )

        in_scene_dates = [o["date"] for o in observations if o.get("in_scene")]
        field_ids = sorted({o.get("field_id") for o in observations if o.get("field_id")})
        pixel_annots = []
        for fid in (field_ids or [None]):
            for o in observations:
                if not o.get("in_scene"):
                    continue
                if fid is not None and o.get("field_id") != fid:
                    continue
                pixel_annots.extend(
                    annotations().matching_for_pixel(
                        field_id=o.get("field_id"), pixel_row=o["row"], pixel_col=o["col"],
                        date=o.get("acquisition_date") or parse_acquisition_date(o["date"]) or o["date"][:10],
                    )
                )
        seen = set()
        unique_annots = []
        for a in pixel_annots:
            if a["id"] not in seen:
                seen.add(a["id"])
                unique_annots.append(a)

        return _json_clean({
            "entity": {"type": "pixel", "lon": lon, "lat": lat},
            "variables": _variable_meta(var_list),
            "observations": observations,
            "n_dates": len(dates),
            "n_in_scene": len(in_scene_dates),
            "detection": None if blind else detection_meta,
            "blind_mode": blind,
            "qa_mode": qa_mode or services.settings.qa_filter_mode,
            "weather": wx,
            "annotations": unique_annots,
            "provenance": {
                "dataset_version": _dataset_version(),
                "feature_version": _feature_version(),
                "coordinate_method": "inverse affine transform (exact pixel)",
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "synthetic": _is_synth(),
            "note": (
                "Anomaly scores are statistical deviations, not verified stress "
                "labels; missing observations are null, never interpolated."
            ),
        })

    @app.get("/api/inspect/field/history")
    def inspect_field_history(
        field_id: str,
        variables: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        include_weather: bool = True,
        weather_windows: str = "0,7,30",
        include_detection: bool = True,
        blind: bool = False,
        qa_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Per-date statistics over the valid pixels of one field.

        Aggregates cover only pixels inside the field mask that pass QA
        validity; invalid/cloudy pixels are counted but excluded. Missing
        dates stay missing — nothing is interpolated.
        """
        prov = provider()
        try:
            fld = prov.get_field(field_id)
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, f"unknown field_id: {exc}") from exc
        var_list = _parse_variables(variables)
        eff_det = False if blind else include_detection
        eff_qa_mode = qa_mode or services.settings.qa_filter_mode
        dates = filter_scene_dates(prov.scene_dates(), date_from=date_from, date_to=date_to)

        series: Dict[str, List[Dict[str, Any]]] = {v: [] for v in var_list}
        fl = prov.list_fields()
        num = next((i + 1 for i, f in enumerate(fl) if f.id == field_id), None)
        if eff_det and dates:
            try:
                engine().regions_all()
            except Exception:  # noqa: BLE001
                pass

        def _inspect_field_date(date: str) -> tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
            scene = prov.get_scene(date)
            fm = prov.field_mask(date)
            field_sel = fm == num if num else np.zeros_like(fm, dtype=bool)
            n_field = int(field_sel.sum())
            valid = prov.qa_valid_mask(date, qa_filter_mode=eff_qa_mode)
            sel = field_sel & valid
            n_valid = int(sel.sum())
            entry: Dict[str, Any] = {
                "date": date,
                "sensor": scene.sensor,
                "sensor_group": scene.sensor_group,
                "acquisition_date": scene.acquisition_date,
                "is_sar": scene.is_sar,
                "n_field_pixels": n_field,
                "n_valid_pixels": n_valid,
                "valid_fraction": round(n_valid / n_field, 4) if n_field else None,
            }
            per_var: Dict[str, Dict[str, Any]] = {}
            if n_field == 0:
                entry["in_scene"] = False
                for v in var_list:
                    per_var[v] = {"date": date, "stats": None, "reason": "field not in scene"}
                return entry, per_var

            entry["in_scene"] = True
            fr, fc = np.nonzero(field_sel)
            r0, r1 = int(fr.min()), int(fr.max()) + 1
            c0, c1 = int(fc.min()), int(fc.max()) + 1
            window = (r0, c0, r1 - r0, c1 - c0)
            local_sel = sel[r0:r1, c0:c1]
            avail_vars = [v for v in var_list if prov.has_band(date, v)]
            rec_map: Dict[str, Dict[str, Any]] = {}
            band_arrays = call_read_bands(
                prov,
                date,
                avail_vars,
                window=window,
                records=rec_map,
                max_workers=1,
            )

            quarantined_bands: Dict[str, str] = {}
            derived_bands: List[str] = []
            for v in var_list:
                if not prov.has_band(date, v):
                    per_var[v] = {"date": date, "stats": None, "reason": "band absent"}
                    continue
                if v not in band_arrays:
                    per_var[v] = {"date": date, "stats": None, "reason": "band unreadable"}
                    continue
                rec = rec_map.get(v, {})
                if rec.get("quarantined"):
                    reason = str(rec.get("quarantine_reason") or "quarantined")
                    quarantined_bands[v] = reason
                    per_var[v] = {"date": date, "stats": None, "reason": reason, "quarantined": True}
                    continue
                b_meta = scene.bands.get(v)
                is_derived = bool(b_meta is not None and getattr(b_meta, "derived", False))
                if is_derived:
                    derived_bands.append(v)
                vals = band_arrays[v][local_sel]
                finite = vals[np.isfinite(vals)]
                if finite.size == 0:
                    per_var[v] = {"date": date, "stats": None, "reason": "no valid observations"}
                    continue
                per_var[v] = {
                    "date": date,
                    "derived": is_derived,
                    "stats": {
                        "n": int(finite.size),
                        "mean": round(float(np.mean(finite)), 6),
                        "min": round(float(np.min(finite)), 6),
                        "max": round(float(np.max(finite)), 6),
                        "p10": round(float(np.percentile(finite, 10)), 6),
                        "p50": round(float(np.percentile(finite, 50)), 6),
                        "p90": round(float(np.percentile(finite, 90)), 6),
                    },
                }
            if quarantined_bands:
                entry["quarantined_bands"] = quarantined_bands
            if derived_bands:
                entry["derived_bands"] = derived_bands
            if eff_det:
                try:
                    regs = engine().regions_for_date(date, field_id=field_id)
                    entry["anomaly_regions"] = [r.to_dict() for r in regs]
                except Exception as exc:  # noqa: BLE001
                    entry["anomaly_regions"] = []
                    entry["detection_error"] = str(exc)[:200]
            return entry, per_var

        field_results = parallel_map_ordered(
            _inspect_field_date,
            dates,
            max_workers=services.settings.io_max_workers,
        )
        date_rows: List[Dict[str, Any]] = []
        for entry, per_var in field_results:
            date_rows.append(entry)
            for v in var_list:
                series[v].append(per_var[v])

        try:
            windows = sorted({int(w) for w in weather_windows.split(",") if w.strip() != ""})
        except ValueError:
            windows = [0, 7, 30]
        if include_weather:
            cx, cy = fld.centroid
            wx = _weather_for_dates(float(cx), float(cy), dates, windows,
                                    "field_centroid", field_id)
        else:
            wx = {"available": False, "reason": "not_requested"}

        if blind:
            tracks = []
        else:
            try:
                tracks = [t for t in engine().tracklets() if t.get("field_id") == field_id]
            except Exception:  # noqa: BLE001
                tracks = []

        return _json_clean({
            "entity": {"type": "field", "field_id": field_id,
                       "centroid": list(fld.centroid), "area_ha": fld.area_ha},
            "variables": _variable_meta(var_list),
            "series": series,
            "dates": date_rows,
            "n_dates": len(dates),
            "tracklets": tracks,
            "blind_mode": blind,
            "qa_mode": eff_qa_mode,
            "weather": wx,
            "annotations": annotations().matching_for_field(field_id=field_id),
            "provenance": {
                "dataset_version": _dataset_version(),
                "feature_version": _feature_version(),
                "aggregation": "valid field pixels only (QA-masked)",
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "synthetic": _is_synth(),
            "note": (
                "Anomaly scores are statistical deviations, not verified stress "
                "labels; weather is reanalysis, not field measurements."
            ),
        })

    # ------------------------------------------------------------ #
    # Causal cycle extraction & QA ablation
    # ------------------------------------------------------------ #

    def _field_series_for_qa_mode(
        field_id: str,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        blind: bool = False,
        qa_mode: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        prov = provider()
        eff_mode = qa_mode or getattr(prov, "qa_filter_mode", None) or services.settings.qa_filter_mode
        if eff_mode == getattr(prov, "qa_filter_mode", eff_mode):
            return engine().field_timeseries(field_id, date_from=date_from, date_to=date_to, blind=blind)

        fl = prov.list_fields()
        num = next((i + 1 for i, f in enumerate(fl) if f.id == field_id), None)
        if num is None:
            raise KeyError(f"unknown field: {field_id}")
        dates = filter_scene_dates(prov.scene_dates(), date_from=date_from, date_to=date_to)
        canon = {} if blind else engine().regions_all()
        target_bands = (
            ("ndvi", "ndvi_median"),
            ("ndmi", "ndmi_median"),
            ("ndre", "ndre_median"),
            ("vv", "vv_median"),
            ("vh", "vh_median"),
            ("vh_vv", "vh_vv_median"),
        )

        def _qa_mode_date(d: str) -> Dict[str, Any]:
            scene = prov.get_scene(d)
            fm = prov.field_mask(d)
            valid = prov.qa_valid_mask(d, qa_filter_mode=eff_mode)
            sel = (fm == num) & valid
            row: Dict[str, Any] = {
                "date": d,
                "acquisition_date": scene.acquisition_date,
                "sensor": scene.sensor,
                "sensor_group": scene.sensor_group,
            }
            present = [b for b, _ in target_bands if b in scene.bands]
            rec_map: Dict[str, Dict[str, Any]] = {}
            band_arrays: Dict[str, Any] = {}
            if present and sel.any():
                fr, fc = np.nonzero(sel)
                r0, r1 = int(fr.min()), int(fr.max()) + 1
                c0, c1 = int(fc.min()), int(fc.max()) + 1
                window = (r0, c0, r1 - r0, c1 - c0)
                local_sel = sel[r0:r1, c0:c1]
                band_arrays = call_read_bands(
                    prov,
                    d,
                    present,
                    window=window,
                    records=rec_map,
                    max_workers=1,
                )
            else:
                local_sel = None

            for band, out_key in target_bands:
                if band not in scene.bands:
                    if band == "ndvi":
                        row["ndvi_median"] = None
                        row["ndvi_mad"] = None
                    continue
                if local_sel is None:
                    row[out_key] = None
                    if band == "ndvi":
                        row["ndvi_mad"] = None
                    continue
                if band not in band_arrays:
                    row[out_key] = None
                    continue
                rec = rec_map.get(band, {})
                if rec.get("quarantined"):
                    row[out_key] = None
                    continue
                try:
                    v = band_arrays[band][local_sel]
                    fin = v[np.isfinite(v)]
                    if fin.size:
                        med = float(np.median(fin))
                        row[out_key] = med
                        if band == "ndvi":
                            row["ndvi_mad"] = float(np.median(np.abs(fin - med)))
                    else:
                        row[out_key] = None
                except Exception:  # noqa: BLE001
                    row[out_key] = None
            if not blind:
                regs = [r for r in canon.get(d, []) if r.field_id == field_id]
                row["anomaly_regions"] = len(regs)
                row["anomaly_types"] = sorted({r.anomaly_type for r in regs})
                row["max_anomaly_score"] = max((r.score for r in regs), default=None)
            return row

        return parallel_map_ordered(
            _qa_mode_date,
            dates,
            max_workers=services.settings.io_max_workers,
        )

    @app.get("/api/fields/{field_id}/timeseries")
    def field_timeseries_route(
        field_id: str,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        blind: bool = False,
        qa_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not _is_configured():
            raise HTTPException(400, "No archive configured.")
        try:
            provider().get_field(field_id)
            rows = _field_series_for_qa_mode(
                field_id, date_from=date_from, date_to=date_to, blind=blind, qa_mode=qa_mode
            )
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, f"unknown field_id: {exc}") from exc
        return _json_clean({
            "field_id": field_id,
            "blind_mode": blind,
            "qa_mode": qa_mode or services.settings.qa_filter_mode,
            "series": rows,
            "count": len(rows),
            "synthetic": _is_synth(),
        })

    @app.get("/api/cycles/extract")
    def cycles_extract_route(
        field_id: str,
        crop: str = Query("sugarcane", pattern="^(sugarcane|wheat|rice)$"),
        qa_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        from ..science.cycle_extraction import extract_field_cycles

        if not _is_configured():
            raise HTTPException(400, "No archive configured.")
        try:
            provider().get_field(field_id)
            rows = _field_series_for_qa_mode(field_id, blind=True, qa_mode=qa_mode)
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, f"unknown field_id: {exc}") from exc
        result = extract_field_cycles(field_id, rows, crop=crop)
        result["qa_mode"] = qa_mode or services.settings.qa_filter_mode
        result["synthetic"] = _is_synth()
        return _json_clean(result)

    @app.get("/api/qa/ablation")
    def qa_ablation_route(
        crop: str = Query("sugarcane", pattern="^(sugarcane|wheat|rice)$"),
        field_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        from ..science.cycle_extraction import run_qa_ablation

        if not _is_configured():
            raise HTTPException(400, "No archive configured.")
        if field_id:
            try:
                provider().get_field(field_id)
            except (KeyError, _ProviderError) as exc:
                raise HTTPException(404, f"unknown field_id: {exc}") from exc
        res = run_qa_ablation(
            provider(),
            engine(),
            field_ids=[field_id] if field_id else None,
            crop=crop,
        )
        res["synthetic"] = _is_synth()
        return _json_clean(res)

    # ------------------------------------------------------------ #
    # Multi-method phenology-aware benchmark & persistent farms
    # ------------------------------------------------------------ #
    _BENCHMARK_CACHE: Dict[Tuple[str, str, Optional[int]], Dict[str, Any]] = {}
    _CALIBRATION_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _get_benchmark_run(
        *,
        qa_mode: Optional[str] = None,
        crop_type: str = "sugarcane",
        max_dates: Optional[int] = None,
    ) -> Dict[str, Any]:
        from ..detection.benchmark import MultiMethodBenchmarkRunner

        eff_qa = (qa_mode or services.settings.qa_filter_mode or "flags_only").strip().lower()
        ck = (eff_qa, crop_type, max_dates)
        if ck in _BENCHMARK_CACHE:
            return _BENCHMARK_CACHE[ck]
        runner = MultiMethodBenchmarkRunner(
            provider(),
            qa_filter_mode=eff_qa,
            crop_type=crop_type,
        )
        res = runner.run_archive(max_dates=max_dates)
        if len(_BENCHMARK_CACHE) > 6:
            _BENCHMARK_CACHE.clear()
        _BENCHMARK_CACHE[ck] = res
        return res

    @app.get("/api/benchmark/methods")
    def benchmark_methods_info() -> Dict[str, Any]:
        from ..detection.benchmark import BENCHMARK_METHODS

        return {
            "methods": [
                {
                    "id": "phenology_robust_z",
                    "name": "Phenology-Aware Robust Z (M1)",
                    "family": "statistical",
                    "description": "Causal stage tau-aligned median + 1.4826*MAD multi-sensor residual (zero SSL).",
                },
                {
                    "id": "isolation_forest",
                    "name": "Phase-Normalized Isolation Forest (M2)",
                    "family": "classical_unsupervised",
                    "description": "Unsupervised IsolationForest over tau-normalized optical, thermal TOA BT & SAR dB.",
                },
                {
                    "id": "ssl_temporal_ae",
                    "name": "Lightweight SSL Masked Temporal AE (M3)",
                    "family": "self_supervised",
                    "description": "Masked temporal autoencoder trained from zero strictly on unflagged training windows.",
                },
                {
                    "id": "olmoearth_phase_if",
                    "name": "OlmoEarth v1.2 Nano Phase + IF (M4)",
                    "family": "foundation_adapted",
                    "description": "Frozen OlmoEarth stage-conditioned representation + IF (absent when weights unmounted).",
                },
            ],
            "method_ids": list(BENCHMARK_METHODS),
        }

    @app.get("/api/benchmark/pixel-anomalies")
    def benchmark_pixel_anomalies(
        date: Optional[str] = None,
        field_id: Optional[str] = None,
        qa_mode: Optional[str] = None,
        crop_type: str = Query("sugarcane", pattern="^(sugarcane|wheat|rice)$"),
        max_dates: Optional[int] = Query(None, ge=3, le=1000),
        limit: int = Query(500, ge=1, le=20000),
    ) -> Dict[str, Any]:
        if not _is_configured():
            return {"configured": False, "records": [], "count": 0}
        res = _get_benchmark_run(qa_mode=qa_mode, crop_type=crop_type, max_dates=max_dates)
        rows = res.get("pixel_records") or []
        if date:
            rows = [r for r in rows if r["date"] == date or r["acquisition_date"] == date]
        if field_id:
            rows = [r for r in rows if r["field_id"] == field_id]
        return _json_clean({
            "configured": True,
            "qa_mode": res["qa_mode"],
            "crop_type": res["crop_type"],
            "methods": res["methods"],
            "grid_meta": res["grid_meta"],
            "total_matched": len(rows),
            "records": rows[:limit],
        })

    @app.get("/api/benchmark/persistent-farms")
    def benchmark_persistent_farms(
        qa_mode: Optional[str] = None,
        crop_type: str = Query("sugarcane", pattern="^(sugarcane|wheat|rice)$"),
        max_dates: Optional[int] = Query(None, ge=3, le=1000),
    ) -> Dict[str, Any]:
        if not _is_configured():
            return {"configured": False, "farms": [], "count": 0}
        res = _get_benchmark_run(qa_mode=qa_mode, crop_type=crop_type, max_dates=max_dates)
        farms = res.get("persistent_farms") or []
        return _json_clean({
            "configured": True,
            "qa_mode": res["qa_mode"],
            "crop_type": res["crop_type"],
            "n_dates": res["n_dates"],
            "methods": res["methods"],
            "farms": farms,
            "count": len(farms),
        })

    @app.get("/api/fields/{field_id}/persistent-anomalies")
    def field_persistent_anomalies_route(
        field_id: str,
        qa_mode: Optional[str] = None,
        crop_type: str = Query("sugarcane", pattern="^(sugarcane|wheat|rice)$"),
    ) -> Dict[str, Any]:
        if not _is_configured():
            raise HTTPException(400, "No archive configured.")
        try:
            provider().get_field(field_id)
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, f"unknown field_id: {exc}") from exc
        res = _get_benchmark_run(qa_mode=qa_mode, crop_type=crop_type)
        summary = next((f for f in res["persistent_farms"] if f["field_id"] == field_id), None)
        px_rows = [r for r in res["pixel_records"] if r["field_id"] == field_id]
        by_date: Dict[str, List[Dict[str, Any]]] = {}
        for r in px_rows:
            by_date.setdefault(r["date"], []).append(r)
        date_timeline = []
        for dt, drows in sorted(by_date.items()):
            ens_vals = [d["ensemble_score"] for d in drows if d["ensemble_score"] is not None]
            taus = [d["tau"] for d in drows if d["tau"] is not None]
            m_means = {}
            for m in ("phenology_robust_z", "isolation_forest", "ssl_temporal_ae", "olmoearth_phase_if"):
                mv = [d["scores"].get(m) for d in drows if d["scores"].get(m) is not None]
                m_means[m] = round(float(sum(mv) / len(mv)), 4) if mv else None
            date_timeline.append({
                "date": dt,
                "acquisition_date": drows[0]["acquisition_date"],
                "sensor": drows[0]["sensor"],
                "tau": round(float(sum(taus) / len(taus)), 4) if taus else None,
                "ensemble_mean": round(float(sum(ens_vals) / len(ens_vals)), 4) if ens_vals else None,
                "flagged_pixel_fraction": round(
                    sum(1 for d in drows if d["flagged"]) / max(1, len(drows)), 4
                ),
                "method_means": m_means,
                "n_pixels": len(drows),
            })
        return _json_clean({
            "field_id": field_id,
            "qa_mode": res["qa_mode"],
            "crop_type": crop_type,
            "summary": summary,
            "timeline": date_timeline,
        })

    @app.post("/api/benchmark/calibrate")
    def benchmark_calibrate_route(request: Request, body: BenchmarkCalibrateRequest) -> Dict[str, Any]:
        from ..detection.benchmark import calibrate_from_pixel_labels

        _require_auth(request)
        if not _is_configured():
            raise HTTPException(400, "No archive configured.")
        res = _get_benchmark_run(
            qa_mode=body.qa_mode, crop_type=body.crop_type, max_dates=body.max_dates
        )
        anns = annotations().query(entity_type="pixel", limit=10000)
        cal = calibrate_from_pixel_labels(
            anns,
            res["pixel_records"],
            cal_fraction=body.cal_fraction,
            explicit_cal_fields=body.cal_fields,
        )
        _CALIBRATION_CACHE[(res["qa_mode"], body.crop_type)] = cal
        return _json_clean(cal)

    @app.get("/api/benchmark/evaluate")
    def benchmark_evaluate_route(
        qa_mode: Optional[str] = None,
        crop_type: str = Query("sugarcane", pattern="^(sugarcane|wheat|rice)$"),
        cal_fraction: float = Query(0.4, gt=0.1, lt=0.9),
        blind_only: bool = False,
        max_dates: Optional[int] = Query(None, ge=3, le=1000),
    ) -> Dict[str, Any]:
        from ..detection.benchmark import calibrate_from_pixel_labels, evaluate_on_held_out_labels

        if not _is_configured():
            return {"configured": False, "status": "unconfigured"}
        res = _get_benchmark_run(qa_mode=qa_mode, crop_type=crop_type, max_dates=max_dates)
        anns = annotations().query(entity_type="pixel", limit=10000)
        ck = (res["qa_mode"], crop_type)
        cal = _CALIBRATION_CACHE.get(ck)
        if cal is None:
            cal = calibrate_from_pixel_labels(anns, res["pixel_records"], cal_fraction=cal_fraction)
        ev = evaluate_on_held_out_labels(
            anns,
            res["pixel_records"],
            calibration=cal,
            cal_fraction=cal_fraction,
            blind_only=blind_only,
        )
        ev["calibration"] = cal
        ev["methods_provenance"] = res["methods"]
        return _json_clean(ev)

    @app.get("/api/export/pixel-anomalies")
    def export_pixel_anomalies_csv(
        field_id: Optional[str] = None,
        qa_mode: Optional[str] = None,
        crop_type: str = Query("sugarcane", pattern="^(sugarcane|wheat|rice)$"),
    ):
        import csv
        import io as _io

        if not _is_configured():
            raise HTTPException(400, "No archive configured.")
        res = _get_benchmark_run(qa_mode=qa_mode, crop_type=crop_type)
        rows = res["pixel_records"]
        if field_id:
            rows = [r for r in rows if r["field_id"] == field_id]
        buf = _io.StringIO()
        cols = [
            "date", "acquisition_date", "sensor", "field_id", "row", "col",
            "lon", "lat", "tau", "cycle_id", "qa_valid", "qa_mode",
            "phenology_robust_z", "isolation_forest", "ssl_temporal_ae",
            "olmoearth_phase_if", "ensemble_score", "persistent_pixel_score", "flagged",
        ]
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for r in rows:
            sc = r["scores"]
            w.writerow({
                "date": r["date"],
                "acquisition_date": r["acquisition_date"],
                "sensor": r["sensor"],
                "field_id": r["field_id"],
                "row": r["row"],
                "col": r["col"],
                "lon": r["lon"],
                "lat": r["lat"],
                "tau": r["tau"],
                "cycle_id": r["cycle_id"],
                "qa_valid": r["qa_valid"],
                "qa_mode": r["qa_mode"],
                "phenology_robust_z": sc.get("phenology_robust_z"),
                "isolation_forest": sc.get("isolation_forest"),
                "ssl_temporal_ae": sc.get("ssl_temporal_ae"),
                "olmoearth_phase_if": sc.get("olmoearth_phase_if"),
                "ensemble_score": r["ensemble_score"],
                "persistent_pixel_score": r["persistent_pixel_score"],
                "flagged": r["flagged"],
            })
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="pixel_anomalies_{stamp}.csv"'},
        )

    # ------------------------------------------------------------ #
    # Data sources (provenance overview for the UI)
    # ------------------------------------------------------------ #

    @app.get("/api/data-sources")
    def data_sources() -> Dict[str, Any]:
        from ..detection.models import METHOD_NAMES
        from ..science.indices import REGISTRY_VERSION, index_definitions
        from ..science.qa import QA_CONVENTIONS

        prov = provider()
        info = prov.provider_info()
        wp = weather()
        configured = _is_configured()
        qa_conventions = {}
        if configured:
            for s in prov.list_scenes():
                qa_conventions[s.date] = (s.quality.qa or {}).get("convention", "none")
        prov_dict = info.to_dict()
        if prov_dict.get("root"):
            prov_dict["root_name"] = Path(str(prov_dict["root"])).name
        return _json_clean({
            "configured": configured,
            "provider": prov_dict,
            "qa_filter_mode": services.settings.qa_filter_mode,
            "qa": {
                "known_conventions": list(QA_CONVENTIONS),
                "convention_by_scene": qa_conventions,
            },
            "indices": {"registry_version": REGISTRY_VERSION,
                        "definitions": index_definitions()},
            "detection": {
                "engine": "cropstress-detection-ensemble-v1",
                "methods": list(METHOD_NAMES),
                "clustering_used": False,
                "note": (
                    "Unsupervised statistical detection only — no clustering, no "
                    "automatic Healthy/Stress labels; scores are not ground truth."
                ),
            },
            "weather": wp.source_description() if wp is not None else {"enabled": False},
            "annotations": annotations().taxonomy(),
            "dataset_version": _dataset_version(),
            "feature_version": _feature_version(),
            "synthetic": _is_synth(),
        })

    # ------------------------------------------------------------ #
    # Validation report (written by scripts/validate_real_dataset.py)
    # ------------------------------------------------------------ #

    @app.get("/api/validation")
    def validation_report() -> Dict[str, Any]:
        from ..config import VAR_DIR

        report_path = VAR_DIR / "validation" / "validation_report.json"
        summary_path = VAR_DIR / "validation" / "validation_summary.md"
        if not report_path.exists():
            return {
                "available": False,
                "reason": "no_report",
                "hint": (
                    "Run: python scripts/validate_real_dataset.py --root <dataset> "
                    "--out var/validation"
                ),
                "expected_file": report_path.name,
            }
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {"available": False, "reason": "unreadable",
                    "detail": str(exc)[:400], "expected_file": report_path.name}
        try:
            summary = summary_path.read_text(encoding="utf-8") if summary_path.exists() else None
        except OSError:
            summary = None
        return _json_clean({
            "available": True,
            "report": report,
            "summary_markdown": summary,
            "file": report_path.name,
            "note": (
                "Software validation of dataset handling. Passing these checks "
                "is NOT scientific validation of results on real archives."
            ),
        })

    # ------------------------------------------------------------ #
    # Memory
    # ------------------------------------------------------------ #

    @app.get("/api/memory")
    def memory_query(
        field_id: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        anomaly_type: Optional[str] = None,
        bbox: Optional[str] = None,
        investigation_id: Optional[str] = None,
        limit: int = Query(100, ge=1, le=500),
    ) -> Dict[str, Any]:
        from ..memory import MemoryQuery

        intersects = None
        if bbox:
            try:
                intersects = [float(v) for v in bbox.split(",")]
                if len(intersects) != 4 or not all(math.isfinite(x) for x in intersects):
                    raise ValueError
            except ValueError as exc:
                raise HTTPException(400, "bbox must be minx,miny,maxx,maxy") from exc
        q = MemoryQuery(
            field_id=field_id, date_from=date_from, date_to=date_to,
            anomaly_type=anomaly_type, intersects=intersects,
            investigation_id=investigation_id, limit=limit,
        )
        rows = memory().query_memory(q)
        return _json_clean({"records": rows, "count": len(rows), "synthetic": _is_synth()})

    @app.post("/api/memory/feedback")
    def memory_feedback(request: Request, req: FeedbackRequest) -> Dict[str, Any]:
        _require_auth(request)
        ok = memory().set_feedback(req.record_id, req.feedback)
        if not ok:
            raise HTTPException(404, "record not found")
        return {"record_id": req.record_id, "feedback": req.feedback}

    # ------------------------------------------------------------ #
    # Settings
    # ------------------------------------------------------------ #

    @app.get("/api/settings")
    def get_settings_route() -> Dict[str, Any]:
        return {"settings": services.settings.public_dict(redact_secrets=True),
                "runtime_keys": list(_runtime_keys())}

    def _runtime_keys():
        from ..config import RUNTIME_SETTING_KEYS
        return RUNTIME_SETTING_KEYS

    @app.put("/api/settings")
    def put_settings(request: Request, body: SettingsPut) -> Dict[str, Any]:
        from ..config import RUNTIME_SETTING_KEYS

        _require_auth(request)
        allowed = set(RUNTIME_SETTING_KEYS)
        applied, rejected = {}, []
        for k, v in body.values.items():
            if k in allowed:
                if k in ("llm_api_key", "vision_api_key", "api_token") and not v:
                    continue
                applied[k] = v
            else:
                rejected.append(k)
        if applied:
            cur = services.settings
            if "llm_base_url" in applied and applied["llm_base_url"]:
                if not _is_valid_http_url(applied["llm_base_url"]):
                    raise HTTPException(400, "llm_base_url must be a valid http/https URL")
                if (
                    str(applied["llm_base_url"]).strip() != str(cur.llm_base_url or "").strip()
                    and bool(cur.llm_api_key)
                    and "llm_api_key" not in applied
                ):
                    raise HTTPException(400, "Re-enter llm_api_key when changing llm_base_url")
            if "vision_base_url" in applied and applied["vision_base_url"]:
                if not _is_valid_http_url(applied["vision_base_url"]):
                    raise HTTPException(400, "vision_base_url must be a valid http/https URL")
                if (
                    str(applied["vision_base_url"]).strip() != str(cur.vision_base_url or "").strip()
                    and bool(cur.vision_api_key)
                    and "vision_api_key" not in applied
                ):
                    raise HTTPException(400, "Re-enter vision_api_key when changing vision_base_url")
            try:
                new_settings = cur.overlay(applied)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(400, f"invalid settings: {exc}") from exc
            problems = new_settings.validate()
            if problems:
                raise HTTPException(400, {"validation": problems})
            memory().set_settings(applied)
            services.apply_settings(new_settings)
            if any(
                k in applied
                for k in (
                    "data_provider",
                    "geo_data_engine_root",
                    "fields_geojson",
                    "qa_filter_mode",
                    "qa_convention",
                    "data_product",
                    "demo_data_root",
                )
            ):
                with _TILE_LOCK:
                    _TILE_CACHE.clear()
                with _SCENE_LAYER_LOCK:
                    _SCENE_LAYER_CACHE.clear()
                _BENCHMARK_CACHE.clear()
                _CALIBRATION_CACHE.clear()
        redacted_applied = {
            k: ("***" if k in ("llm_api_key", "vision_api_key", "api_token") else v)
            for k, v in applied.items()
        }
        return {
            "applied": redacted_applied,
            "rejected": rejected,
            "note": "Applied now; provider/QA changes rebuild active dataset caches immediately.",
        }

    @app.post("/api/settings/test-llm")
    def test_llm(request: Request, body: Optional[SettingsPut] = None) -> Dict[str, Any]:
        # Test the values currently in the form, not the client cached at boot.
        from ..llm import LLMClient

        _require_auth(request)
        cur = services.settings
        values = dict((body.values if body else {}) or {})
        values = {
            k: v for k, v in values.items()
            if v is not None and not (k in ("llm_api_key", "vision_api_key", "api_token") and not v)
        }
        if values.get("llm_base_url"):
            if not _is_valid_http_url(values["llm_base_url"]):
                return {"ok": False, "error": "llm_base_url must be a valid http/https URL"}
            if (
                str(values["llm_base_url"]).strip() != str(cur.llm_base_url or "").strip()
                and bool(cur.llm_api_key)
                and "llm_api_key" not in values
            ):
                return {"ok": False, "error": "Re-enter llm_api_key when changing llm_base_url"}
        try:
            test_settings = cur.overlay(values) if values else cur
            problems = test_settings.validate()
            if problems:
                return {"ok": False, "error": "; ".join(problems)[:400]}
            llm = LLMClient(test_settings)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)[:400]}
        if not llm.configured:
            return {"ok": False, "message": "LLM not configured (offline mode is fully supported)."}
        try:
            resp = llm.chat([{"role": "user", "content": "Reply with the single word: ready"}],
                            temperature=0.0, max_tokens=10)
            return {"ok": True, "provider": resp.provider, "model": resp.model,
                    "reply": resp.text[:80]}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)[:400]}

    # ------------------------------------------------------------ #
    # Errors & root
    # ------------------------------------------------------------ #

    @app.exception_handler(_ProviderError)
    async def provider_error_handler(request: Request, exc: _ProviderError):
        code = 404 if "not" in str(exc).lower() or "no scene" in str(exc).lower() else 400
        return JSONResponse(status_code=code, content={"detail": str(exc)})

    @app.exception_handler(ConfigError)
    async def config_error_handler(request: Request, exc: ConfigError):
        return JSONResponse(status_code=500, content={"detail": f"config: {exc}"})

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.get("/api")
    def api_root() -> Dict[str, Any]:
        return {
            "name": "CropStress Agent API",
            "endpoints": [
                "/api/health", "/api/overview", "/api/fields", "/api/fields/{field_id}/timeseries",
                "/api/scenes", "/api/tiles/{layer}/{date}/{z}/{x}/{y}.png", "/api/inspect",
                "/api/inspect/pixel/history", "/api/inspect/field/history",
                "/api/cycles/extract", "/api/qa/ablation",
                "/api/anomalies", "/api/anomaly-tracks", "/api/detection/run",
                "/api/weather", "/api/weather/at-date",
                "/api/annotations", "/api/annotations/taxonomy",
                "/api/annotations/export/csv", "/api/annotations/export/geojson",
                "/api/export/pixels", "/api/data-sources",
                "/api/agent/investigate", "/api/agent/jobs", "/api/agent/tools",
                "/api/investigations", "/api/memory", "/api/settings",
            ],
            "synthetic_demo": _is_synth(),
        }

    # ------------------------------------------------------------ #
    # Serve the built frontend (single-command full app)
    # ------------------------------------------------------------ #
    build_dir = Path(__file__).resolve().parents[3] / "frontend" / "build"
    if build_dir.exists():

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            if full_path.startswith("api"):
                raise HTTPException(404, "unknown API route")
            if full_path:
                candidate = (build_dir / full_path).resolve()
                try:
                    candidate.relative_to(build_dir.resolve())
                except ValueError:
                    raise HTTPException(400, "invalid path") from None
                if candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(build_dir / "index.html")

    return app


# --------------------------------------------------------------------- #
# Tile renderer
# --------------------------------------------------------------------- #


def _render_tile(
    services,
    layer: str,
    date: str,
    z: int,
    x: int,
    y: int,
    qa_mode: Optional[str] = None,
) -> bytes:
    """Render an XYZ tile from the scene truly reprojected to EPSG:3857."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    prov = services.ctx.provider
    scene = prov.get_scene(date)
    meta = scene.raster
    if meta is None:
        raise ValueError(f"scene {date} has no reference raster")

    # Render the layer in the scene's native grid (the grid of its bands).
    layer_png = _scene_layer_png(services, layer, date, qa_mode=qa_mode)
    rgb = np.asarray(Image.open(io.BytesIO(layer_png)).convert("RGB"))
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"layer {layer} for {date} did not render to an RGB image")
    if (rgb.shape[1], rgb.shape[0]) != (meta.width, meta.height):
        # Defensive: the renderer may have downsampled a very large scene.
        rgb = np.asarray(
            Image.fromarray(rgb).resize((meta.width, meta.height), Image.Resampling.BILINEAR)
        )

    xmin, ymin, xmax, ymax = _tile_webmercator_bounds(z, x, y)
    tile = Image.new("RGBA", (_TILE_SIZE, _TILE_SIZE), (0, 0, 0, 0))

    with rasterio.MemoryFile() as mem:
        with mem.open(
            driver="GTiff",
            width=meta.width,
            height=meta.height,
            count=3,
            dtype="uint8",
            crs=meta.crs or "EPSG:4326",
            transform=Affine(*meta.transform),
        ) as dst:
            for i in range(3):
                dst.write(np.ascontiguousarray(rgb[:, :, i]), i + 1)
        with mem.open() as src:
            # add_alpha=True gives a validity band: outside the rotated scene
            # footprint the warped alpha is 0, so the basemap shows through.
            with WarpedVRT(
                src, crs="EPSG:3857", resampling=Resampling.bilinear, add_alpha=True
            ) as vrt:
                t = vrt.transform
                res_x, res_y = t.a, -t.e
                col = (xmin - t.c) / res_x
                row = (t.f - ymax) / res_y
                w = (xmax - xmin) / res_x
                h = (ymax - ymin) / res_y
                col0, row0 = max(col, 0.0), max(row, 0.0)
                col1, row1 = min(col + w, float(vrt.width)), min(row + h, float(vrt.height))
                if col1 > col0 and row1 > row0:
                    fx0, fy0 = (col0 - col) / w, (row0 - row) / h
                    fx1, fy1 = (col1 - col) / w, (row1 - row) / h
                    sub_cols = max(1, round((fx1 - fx0) * _TILE_SIZE))
                    sub_rows = max(1, round((fy1 - fy0) * _TILE_SIZE))
                    win = Window(
                        col_off=col0, row_off=row0, width=col1 - col0, height=row1 - row0
                    )
                    data = vrt.read(
                        window=win,
                        out_shape=(4, sub_rows, sub_cols),
                        resampling=Resampling.bilinear,
                    )
                    px0 = min(_TILE_SIZE, max(0, round(fx0 * _TILE_SIZE)))
                    py0 = min(_TILE_SIZE, max(0, round(fy0 * _TILE_SIZE)))
                    sub_cols = min(sub_cols, _TILE_SIZE - px0)
                    sub_rows = min(sub_rows, _TILE_SIZE - py0)
                    if sub_cols > 0 and sub_rows > 0:
                        block = np.empty((sub_rows, sub_cols, 4), dtype=np.uint8)
                        for i in range(4):
                            block[:, :, i] = data[i, :sub_rows, :sub_cols]
                        tile.paste(Image.fromarray(block, "RGBA"), (px0, py0))

    buf = io.BytesIO()
    tile.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


_SCENE_LAYER_CACHE: "OrderedDict[str, bytes]" = OrderedDict()
_SCENE_LAYER_LOCK = threading.Lock()


def _scene_layer_png(services, layer: str, date: str, qa_mode: Optional[str] = None) -> bytes:
    eff_mode = qa_mode or services.settings.qa_filter_mode
    key = f"{layer}/{date}/{eff_mode}"
    with _SCENE_LAYER_LOCK:
        cached = _SCENE_LAYER_CACHE.get(key)
        if cached is not None:
            _SCENE_LAYER_CACHE.move_to_end(key)
            return cached
    regions = services.ctx.detector.regions_for_date(date) if layer == "anomaly" else None
    png = services.ctx.evidence.layer_png(layer, date, max_size=2048, qa_mode=eff_mode, regions=regions)
    with _SCENE_LAYER_LOCK:
        _SCENE_LAYER_CACHE[key] = png
        while len(_SCENE_LAYER_CACHE) > 24:
            _SCENE_LAYER_CACHE.popitem(last=False)
    return png


def _blank_tile() -> bytes:
    """Fully transparent 256x256 PNG for every request outside a scene extent.

    A transparent tile (not a dark opaque square) is what lets the basemap show
    through where the scene does not reach; MapLibre treats it as "no data".
    """
    buf = io.BytesIO()
    Image.new("RGBA", (256, 256), (0, 0, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


# import Pillow at module use time
from PIL import Image  # noqa: E402
