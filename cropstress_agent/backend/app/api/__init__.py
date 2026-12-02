"""FastAPI application: REST + XYZ tiles + agent endpoints.

CPU-only, windowed raster access, LRU PNG tile cache, graceful failures.
Credentials are read from Settings (env/.env) — never from source.
"""

from __future__ import annotations

import io
import json
import math
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from ..config import ConfigError, Settings, load_settings
from ..logging_conf import get_logger, setup_logging
from pyproj import Transformer

logger = get_logger("api")

from ..providers.base import ProviderError as _ProviderError  # noqa: E402

# Unhandled provider errors (missing scenes/bands, misalignment) → 404/400

TILE_CACHE_MAX = 384
_TILE_CACHE: "OrderedDict[str, bytes]" = OrderedDict()
_TILE_LOCK = threading.Lock()


# --------------------------------------------------------------------- #
# Payloads
# --------------------------------------------------------------------- #


class InvestigateRequest(BaseModel):
    request: str = Field(..., min_length=3, max_length=2000)
    intent: Optional[str] = None


class FeedbackRequest(BaseModel):
    record_id: int
    feedback: str = Field(..., min_length=1, max_length=500)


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


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# --------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------- #


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or load_settings()
    setup_logging(settings.log_level)

    app = FastAPI(
        title="CropStress Agent",
        version="1.0.0",
        description="Lightweight agentic GeoAI platform for unsupervised crop anomaly discovery.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from ..agent import get_services

    services = get_services(settings)

    def provider():
        return services.ctx.provider

    def engine():
        return services.ctx.engine

    def memory():
        return services.ctx.memory

    def _is_synth() -> bool:
        # Honest provenance: report the provider's real flag, never hardcode True.
        return bool(provider().provider_info().synthetic)

    # ------------------------------------------------------------ #
    # Base
    # ------------------------------------------------------------ #

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        try:
            info = provider().provider_info()
            prov = {"name": info.name, "synthetic": info.synthetic, "scenes": info.scene_count,
                    "fields": info.field_count, "ok": True}
        except Exception as exc:  # noqa: BLE001
            prov = {"ok": False, "error": str(exc)}
        return {
            "status": "ok" if prov.get("ok") else "degraded",
            "provider": prov,
            "llm": {
                "configured": services.ctx.llm.configured,
                "provider": settings.llm_provider,
                "model": settings.llm_model,
            },
            "vision_enabled": services.ctx.vision.enabled,
            "synthetic_demo": prov.get("synthetic"),
            "time": datetime.now(timezone.utc).isoformat(),
        }

    @app.get("/api/overview")
    def overview() -> Dict[str, Any]:
        """Dashboard metrics — all from the demo data provider (synthetic)."""
        try:
            scenes = provider().list_scenes()
            fields = provider().list_fields()
            canon = engine().regions_all()
            summary = engine().summary()
            types = summary.get("by_type", {})
            inv_stats = memory().stats()
            tracks = engine().tracklets()

            # quality flags
            quality = []
            for s in scenes:
                q = s.quality
                if getattr(q, "cloud_fraction", 0) or getattr(q, "missing_fields", None):
                    quality.append({
                        "date": s.date,
                        "cloud_fraction": getattr(q, "cloud_fraction", 0.0),
                        "flag": getattr(q, "flag", "good"),
                        "missing_fields": getattr(q, "missing_fields", None),
                    })

            return {
                "synthetic": _is_synth(),
                "disclaimer": ("Synthetic demonstration metrics generated by the seeded demo data provider."
                               if _is_synth() else
                               "Real raster archive; statistical anomaly scores are not diagnoses."),
                "provider": provider().provider_info().to_dict(),
                "scenes": len(scenes),
                "scene_dates": [s.date for s in scenes],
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
            }
        except Exception as exc:  # noqa: BLE001
            logger.exception("overview failed")
            raise HTTPException(500, f"overview failed: {exc}") from exc

    # ------------------------------------------------------------ #
    # Catalog
    # ------------------------------------------------------------ #

    @app.get("/api/fields")
    def fields() -> Dict[str, Any]:
        fs = [f.to_dict() for f in provider().list_fields()]
        return {"fields": fs, "count": len(fs), "synthetic": _is_synth()}

    @app.get("/api/scenes")
    def scenes() -> Dict[str, Any]:
        out = []
        for s in provider().list_scenes():
            d = s.to_dict()
            d["n_bands"] = len(s.bands)
            out.append(d)
        return {"scenes": out, "count": len(out), "synthetic": _is_synth()}

    @app.get("/api/scenes/{date}")
    def scene_meta(date: str) -> Dict[str, Any]:
        from ..providers.base import ProviderError

        try:
            return provider().get_scene(date).to_dict()
        except (ProviderError, KeyError) as exc:
            raise HTTPException(404, str(exc)) from exc

    # ------------------------------------------------------------ #
    # Tiles
    # ------------------------------------------------------------ #

    @app.get("/api/tiles/{layer}/{date}/{z}/{x}/{y}.png")
    def tile(layer: str, date: str, z: int, x: int, y: int) -> Response:
        if z < 0 or z > 22 or x < 0 or y < 0:
            raise HTTPException(400, "invalid tile coordinates")
        key = f"{layer}/{date}/{z}/{x}/{y}"
        with _TILE_LOCK:
            cached = _TILE_CACHE.get(key)
            if cached is not None:
                _TILE_CACHE.move_to_end(key)
                return Response(content=cached, media_type="image/png",
                                headers={"X-Cache": "HIT", "Cache-Control": "public, max-age=3600"})
        try:
            png = _render_tile(services, layer, date, z, x, y)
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
    def preview(layer: str, date: str) -> Response:
        """Full-scene layer preview PNG (for before/after panels)."""
        try:
            png = _scene_layer_png(services, layer, date)
        except _ProviderError as exc:
            raise HTTPException(404, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"preview failed: {exc}") from exc
        return Response(content=png, media_type="image/png",
                        headers={"Cache-Control": "public, max-age=3600"})

    # ------------------------------------------------------------ #
    # Inspection & anomalies
    # ------------------------------------------------------------ #

    @app.get("/api/inspect")
    def inspect(date: str, lon: float, lat: float) -> Dict[str, Any]:
        prov = provider()
        try:
            scene = prov.get_scene(date)
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, f"no scene {date}") from exc
        west, south, east, north = scene.raster.bounds
        if not (west <= lon <= east and south <= lat <= north):
            raise HTTPException(400, "point outside scene bounds")
        W, H = scene.raster.width, scene.raster.height
        col = int((lon - west) / (east - west) * W)
        row = int((north - lat) / (north - south) * H)
        col, row = _clip(col, 0, W - 1), _clip(row, 0, H - 1)

        # windowed read 1x1 via provider read (rasterio window) — cheap
        values: Dict[str, Any] = {}
        for band in ("blue", "green", "red", "nir", "swir1", "swir2", "ndvi", "ndmi", "lst", "qa"):
            if not prov.has_band(date, band):
                continue
            arr = prov.read_band(date, band)
            v = arr[row, col]
            values[band] = None if not math.isfinite(float(v)) else round(float(v), 4)

        fm = prov.field_mask(date)
        fnum = int(fm[row, col])
        field_id = None
        if fnum:
            fl = prov.list_fields()
            if 1 <= fnum <= len(fl):
                field_id = fl[fnum - 1].id

        # nearby anomalies
        near = []
        try:
            for reg in engine().regions_for_date(date):
                g = reg.geometry
                if not g:
                    continue
                from shapely.geometry import shape, Point

                if shape(g).distance(Point(lon, lat)) < (east - west) * 0.02:
                    near.append({"id": reg.id, "type": reg.anomaly_type,
                                 "score": reg.score, "confidence": reg.confidence,
                                 "field_id": reg.field_id, "distance_deg": round(shape(g).distance(Point(lon, lat)), 6)})
        except Exception:  # noqa: BLE001
            pass

        return {
            "date": date, "lon": lon, "lat": lat, "row": row, "col": col,
            "field_id": field_id, "values": values, "nearby_anomalies": near,
            "synthetic": _is_synth(),
        }

    @app.get("/api/anomalies")
    def anomalies(date: Optional[str] = None, field_id: Optional[str] = None,
                  min_confidence: float = 0.0) -> Dict[str, Any]:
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
        return {"anomalies": out, "count": len(out), "synthetic": _is_synth(),
                "engine": engine().summary()}

    @app.get("/api/anomaly-tracks")
    def anomaly_tracks() -> Dict[str, Any]:
        tracks = engine().tracklets()
        # make JSON-safe (best_region already dict)
        return {"tracks": tracks, "count": len(tracks), "synthetic": _is_synth()}

    @app.post("/api/detection/run")
    def detection_run(date: Optional[str] = None) -> Dict[str, Any]:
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
        meta = services.ctx.evidence.bundle_meta(bundle_id)
        if meta is None:
            raise HTTPException(404, "bundle not found")
        return meta

    @app.get("/api/evidence/{bundle_id}/{fname}")
    def evidence_file(bundle_id: str, fname: str):
        if "/" in bundle_id or "/" in fname or ".." in bundle_id + fname:
            raise HTTPException(400, "invalid path")
        path = services.ctx.evidence.bundle_path(bundle_id, fname)
        if not path.exists():
            raise HTTPException(404, "file not found")
        return FileResponse(path, media_type="image/png")

    # ------------------------------------------------------------ #
    # Agent
    # ------------------------------------------------------------ #

    @app.post("/api/agent/investigate")
    def agent_investigate(req: InvestigateRequest, background: bool = True) -> Dict[str, Any]:
        if background:
            job_id = services.jobs.start(req.request)
            return {"job_id": job_id, "status": "queued", "mode": "background"}
        try:
            result = services.runner().run(req.request)
            return {"mode": "sync", **result.to_dict()}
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
        return out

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
    def investigations(limit: int = Query(50, le=200), status: Optional[str] = None) -> Dict[str, Any]:
        rows = memory().list_investigations(limit=limit, status=status)
        return {"investigations": [_inv_brief(r) for r in rows], "count": len(rows)}

    @app.get("/api/investigations/{inv_id}")
    def investigation(inv_id: str) -> Dict[str, Any]:
        inv = memory().get_investigation(inv_id)
        if inv is None:
            raise HTTPException(404, "investigation not found")
        return inv

    @app.get("/api/investigations/{inv_id}/export/{fmt}")
    def investigation_export(inv_id: str, fmt: str):
        inv = memory().get_investigation(inv_id)
        if inv is None:
            raise HTTPException(404, "investigation not found")
        if fmt == "json":
            body = json.dumps(inv, indent=2, ensure_ascii=False, default=str)
            media = "application/json"
            ext = "json"
        elif fmt in ("md", "markdown"):
            body = inv.get("report_md") or "# No report"
            media = "text/markdown"
            ext = "md"
        else:
            raise HTTPException(400, "format must be json or md")
        return Response(
            content=body,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{inv_id}.{ext}"'},
        )

    @app.delete("/api/investigations/{inv_id}")
    def investigation_delete(inv_id: str) -> Dict[str, Any]:
        ok = memory().delete_investigation(inv_id)
        if not ok:
            raise HTTPException(404, "investigation not found")
        return {"deleted": inv_id}

    # ------------------------------------------------------------ #
    # Pixel export for training data
    # ------------------------------------------------------------ #

    @app.get("/api/export/pixels")
    def export_pixels(
        date: str,
        field_id: Optional[str] = None,
        max_pixels: int = Query(200000, le=2000000),
        fmt: str = Query("csv", pattern="^(csv)$"),
    ) -> Dict[str, Any]:
        import csv, time as _t
        import numpy as np
        prov = provider()
        try:
            scene = prov.get_scene(date)
        except (KeyError, _ProviderError) as exc:
            raise HTTPException(404, str(exc)) from exc
        west, south, east, north = scene.raster.bounds
        H, W = scene.raster.height, scene.raster.width

        # read raw bands (windowed full scene)
        def _read(band):
            if not prov.has_band(date, band):
                return None
            return prov.read_band(date, band)

        blue = _read("blue"); green = _read("green"); red = _read("red")
        nir = _read("nir"); swir1 = _read("swir1"); swir2 = _read("swir2")
        thermal = _read("thermal"); qa = _read("qa")

        if red is None or nir is None:
            raise HTTPException(400, "red and nir bands required")

        # field mask
        fm = None
        try:
            fm = prov.field_mask(date)
        except Exception:  # noqa: BLE001
            fm = None

        # build field id lookup
        field_list = prov.list_fields()
        def _field_id(num):
            if not num or num < 1 or num > len(field_list):
                return ""
            return str(field_list[num - 1].id)

        # compute indices
        from ..detection.indices import compute_index
        bands = {"blue": blue, "green": green, "red": red, "nir": nir,
                 "swir1": swir1 if swir1 is not None else np.zeros_like(red),
                 "swir2": swir2 if swir2 is not None else np.zeros_like(red)}
        idx_ndvi = compute_index("ndvi", bands)
        idx_savi = compute_index("savi", bands)
        idx_ndmi = compute_index("ndmi", bands)
        idx_ndwi = compute_index("ndwi", bands)

        # per-pixel anomaly score: abs NDVI deviation from scene median
        finite_ndvi = idx_ndvi[np.isfinite(idx_ndvi)]
        med = float(np.median(finite_ndvi)) if finite_ndvi.size else 0.0
        sd = float(np.std(finite_ndvi)) if finite_ndvi.size else 1.0
        if sd < 1e-8:
            sd = 1.0
        score = np.abs((idx_ndvi - med) / sd)
        score = np.where(np.isfinite(score), score, 0.0)

        # percentiles over finite
        finite_scores = score[np.isfinite(score)]
        p50 = float(np.percentile(finite_scores, 50)) if finite_scores.size else 0.0
        p90 = float(np.percentile(finite_scores, 90)) if finite_scores.size else 0.0

        # confidence: finite NDVI only; raw QA bitmask is exported but not used
        # for labeling (Landsat QA_PIXEL is a bitmask, not the 0/1/2/3 demo convention).
        def _conf(qv, ndv):
            if not math.isfinite(float(ndv)):
                return 0.0
            return 1.0

        out_dir = Path(__file__).resolve().parents[3] / "var" / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"pixels_{date.replace('-', '')}_{int(_t.time())}.csv"
        fpath = out_dir / fname

        n = 0
        counts = {"healthy": 0, "low_stress": 0, "high_stress": 0, "uncertain": 0}
        with open(fpath, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["field_id", "date", "row", "col", "easting", "northing", "crs",
                        "blue", "green", "red", "nir", "swir1", "swir2", "thermal", "qa",
                        "ndvi", "savi", "ndmi", "ndwi", "anomaly_score", "confidence", "label"])
            for r in range(H):
                for c in range(W):
                    if n >= max_pixels:
                        break
                    if field_id and fm is not None:
                        num = int(fm[r, c]) if math.isfinite(float(fm[r, c])) else 0
                        fid = _field_id(num)
                        if fid != str(field_id):
                            continue
                    ndv = float(idx_ndvi[r, c])
                    if not math.isfinite(ndv):
                        continue
                    qv = None
                    if qa is not None:
                        qv = qa[r, c]
                    fid_val = ""
                    if fm is not None:
                        num = int(fm[r, c]) if math.isfinite(float(fm[r, c])) else 0
                        fid_val = _field_id(num)
                    if field_id and fid_val != str(field_id):
                        continue
                    conf = _conf(qv, ndv)
                    sc = float(score[r, c])
                    if conf < 0.5:
                        label = "uncertain"
                    elif sc < p50:
                        label = "healthy"
                    elif sc < p90:
                        label = "low_stress"
                    else:
                        label = "high_stress"
                    counts[label] += 1
                    lon = west + (c + 0.5) / W * (east - west)
                    lat = north - (r + 0.5) / H * (north - south)
                    crs = str(scene.raster.crs)
                    w.writerow([
                        fid_val, date, r, c, round(lon, 6), round(lat, 6), crs,
                        _v(blue, r, c), _v(green, r, c), _v(red, r, c), _v(nir, r, c),
                        _v(swir1, r, c), _v(swir2, r, c), _v(thermal, r, c), _v(qa, r, c),
                        round(ndv, 6), round(float(idx_savi[r, c]), 6), round(float(idx_ndmi[r, c]), 6),
                        round(float(idx_ndwi[r, c]), 6), round(sc, 6), round(conf, 3), label,
                    ])
                    n += 1
                if n >= max_pixels:
                    break

        return {
            "date": date,
            "field_id": field_id,
            "n_pixels": n,
            "max_pixels": max_pixels,
            "classes": counts,
            "thresholds": {"p50": p50, "p90": p90},
            "filename": fname,
            "download_url": f"/api/exports/{fname}",
        }

    @app.get("/api/exports/{fname}")
    def download_export(fname: str):
        if "/" in fname or ".." in fname:
            raise HTTPException(400, "invalid filename")
        path = Path(__file__).resolve().parents[3] / "var" / "exports" / fname
        if not path.exists():
            raise HTTPException(404, "file not found")
        return FileResponse(path, media_type="text/csv", filename=fname)

    def _v(arr, r, c):
        if arr is None:
            return ""
        v = arr[r, c]
        if not (isinstance(v, (int, float)) and math.isfinite(float(v))):
            return ""
        return round(float(v), 6)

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
        limit: int = Query(100, le=500),
    ) -> Dict[str, Any]:
        from ..memory import MemoryQuery

        intersects = None
        if bbox:
            try:
                intersects = [float(v) for v in bbox.split(",")]
                if len(intersects) != 4:
                    raise ValueError
            except ValueError as exc:
                raise HTTPException(400, "bbox must be minx,miny,maxx,maxy") from exc
        q = MemoryQuery(
            field_id=field_id, date_from=date_from, date_to=date_to,
            anomaly_type=anomaly_type, intersects=intersects,
            investigation_id=investigation_id, limit=limit,
        )
        rows = memory().query_memory(q)
        return {"records": rows, "count": len(rows), "synthetic": _is_synth()}

    @app.post("/api/memory/feedback")
    def memory_feedback(req: FeedbackRequest) -> Dict[str, Any]:
        ok = memory().set_feedback(req.record_id, req.feedback)
        if not ok:
            raise HTTPException(404, "record not found")
        return {"record_id": req.record_id, "feedback": req.feedback}

    # ------------------------------------------------------------ #
    # Settings
    # ------------------------------------------------------------ #

    @app.get("/api/settings")
    def get_settings_route() -> Dict[str, Any]:
        return {"settings": settings.public_dict(redact_secrets=True),
                "runtime_keys": list(_runtime_keys())}

    def _runtime_keys():
        from ..config import RUNTIME_SETTING_KEYS
        return RUNTIME_SETTING_KEYS

    @app.put("/api/settings")
    def put_settings(body: SettingsPut) -> Dict[str, Any]:
        from ..config import RUNTIME_SETTING_KEYS
        allowed = set(RUNTIME_SETTING_KEYS)
        applied, rejected = {}, []
        for k, v in body.values.items():
            if k in allowed:
                applied[k] = v
            else:
                rejected.append(k)
        if applied:
            try:
                new_settings = settings.overlay(applied)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(400, f"invalid settings: {exc}") from exc
            problems = new_settings.validate()
            if problems:
                raise HTTPException(400, {"validation": problems})
            _persist_settings(memory(), applied)
        return {"applied": applied, "rejected": rejected,
                "note": "Runtime settings are persisted; restart the server to rebuild providers."}

    @app.post("/api/settings/test-llm")
    def test_llm() -> Dict[str, Any]:
        llm = services.ctx.llm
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
                "/api/health", "/api/overview", "/api/fields", "/api/scenes",
                "/api/tiles/{layer}/{date}/{z}/{x}/{y}.png", "/api/inspect",
                "/api/anomalies", "/api/anomaly-tracks", "/api/detection/run",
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


def _render_tile(services, layer: str, date: str, z: int, x: int, y: int) -> bytes:
    from PIL import Image

    prov = services.ctx.provider
    scene = prov.get_scene(date)
    west, south, east, north = scene.raster.bounds          # scene CRS (e.g. UTM)
    src_crs = scene.raster.crs or "EPSG:4326"

    # Reproject scene bounds to WGS84 lon/lat so Web Mercator tile math is correct.
    try:
        t = Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        lon_w, lat_s = t.transform(west, south)
        lon_e, lat_n = t.transform(east, north)
    except Exception:  # fall back: assume already lon/lat
        lon_w, lat_s, lon_e, lat_n = west, south, east, north

    # tile bounds in lon/lat
    lon0, lat0 = _tile_to_lonlat(x, y, z)          # NW corner
    lon1, lat1 = _tile_to_lonlat(x + 1, y + 1, z)  # SE corner (lat1 < lat0)

    # skip tiles fully outside the scene (blank).
    if lon1 <= lon_w or lon0 >= lon_e or lat1 >= lat_n or lat0 <= lat_s:
        return _blank_tile()

    # convert scene bounds to global tile pixel space at this zoom
    gx0, gy0 = _lonlat_to_tile(lon_w, lat_n, z)
    gx1, gy1 = _lonlat_to_tile(lon_e, lat_s, z)
    canvas_w = max(1e-9, (gx1 - gx0) * 256.0)
    canvas_h = max(1e-9, (gy1 - gy0) * 256.0)

    # render scene layer once (cached at full res) then crop into tile space
    layer_png = _scene_layer_png(services, layer, date)
    img = Image.open(io.BytesIO(layer_png)).convert("RGB")
    sx = img.width / canvas_w   # image pixels per tile-canvas pixel (x)
    sy = img.height / canvas_h  # image pixels per tile-canvas pixel (y)

    # crop region of virtual canvas for this tile
    vx0 = (x - gx0) * 256.0
    vy0 = (y - gy0) * 256.0
    box = (vx0 * sx, vy0 * sy, (vx0 + 256) * sx, (vy0 + 256) * sy)
    # intersect with the rendered scene image (edge tiles are partial)
    ix0 = max(0, int(math.floor(box[0])))
    iy0 = max(0, int(math.floor(box[1])))
    ix1 = min(img.width, int(math.ceil(box[2])))
    iy1 = min(img.height, int(math.ceil(box[3])))
    if ix1 <= ix0 or iy1 <= iy0:
        return _blank_tile()
    crop = img.crop((ix0, iy0, ix1, iy1))
    tx = int(round(ix0 / sx - vx0))
    ty = int(round(iy0 / sy - vy0))
    tile = Image.new("RGB", (256, 256), (7, 11, 16))
    tile.paste(crop, (tx, ty))
    buf = io.BytesIO()
    tile.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


_SCENE_LAYER_CACHE: "OrderedDict[str, bytes]" = OrderedDict()
_SCENE_LAYER_LOCK = threading.Lock()


def _scene_layer_png(services, layer: str, date: str) -> bytes:
    key = f"{layer}/{date}"
    with _SCENE_LAYER_LOCK:
        cached = _SCENE_LAYER_CACHE.get(key)
        if cached is not None:
            _SCENE_LAYER_CACHE.move_to_end(key)
            return cached
    png = services.ctx.evidence.layer_png(layer, date, max_size=2048)
    with _SCENE_LAYER_LOCK:
        _SCENE_LAYER_CACHE[key] = png
        while len(_SCENE_LAYER_CACHE) > 24:
            _SCENE_LAYER_CACHE.popitem(last=False)
    return png


def _blank_tile() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (7, 11, 16)).save(buf, format="PNG")
    return buf.getvalue()


def _persist_settings(memory, applied: Dict[str, Any]) -> None:
    import json as _json
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with memory._lock, memory._conn:
        for k, v in applied.items():
            memory._conn.execute(
                "INSERT INTO kv_settings (key, value, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (k, _json.dumps(v), now),
            )


# import Pillow at module use time
from PIL import Image  # noqa: E402
