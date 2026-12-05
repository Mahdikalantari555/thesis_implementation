"""Filesystem-based provider for GeoDataEngine & MPC HLS/Sentinel-1 archives.

Supported layouts:
1. **MPC multi-sensor HLS + Sentinel-1 subset**:
   ``<root>/{L30,S30,S1}/YYYY-MM-DD__*/`` + optional ``manifest.csv``.
   Coincident dates across L30, S30, and S1 are preserved as distinct scene
   keys ``YYYY-MM-DD__L30``, ``YYYY-MM-DD__S30``, ``YYYY-MM-DD__S1``.
   L30/S30 ``fmask.tif`` resolves to ``hls_fmask_v2`` (bitwise uint8; snow NEVER
   masked; configurable ``qa_filter_mode`` defaulting to ``flags_only``).
2. **Real GeoDataEngine downloads** — ``scenes/<scene_id>/`` with ``MTL*.json``.
3. **Date-directory layout** — ``scenes/YYYY-MM-DD/<band>.tif``.
4. **Manifest-declared scenes** (synthetic demo fixture).
"""

from __future__ import annotations

import csv
import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import (
    BandArray,
    BandNotFoundError,
    GeoDataProvider,
    LonLatBounds,
    ProviderError,
    RasterAlignmentError,
    SceneNotFoundError,
    Window,
)
from .models import (
    BAND_FILE_ALIASES,
    CORE_BANDS,
    DATE_DIR_RE,
    SAR_BANDS,
    AlignmentReport,
    BandInfo,
    FieldInfo,
    ProviderInfo,
    RasterMeta,
    SceneMetadata,
    SceneQuality,
    parse_acquisition_date,
)
from .parallel import parallel_map_ordered

try:
    import rasterio
    from rasterio.windows import Window as RioWindow
    from rasterio.windows import from_bounds as rio_from_bounds
except Exception as exc:  # pragma: no cover
    rasterio = None  # type: ignore[assignment]
    _RASTERIO_IMPORT_ERROR = exc
else:
    _RASTERIO_IMPORT_ERROR = None

try:
    from ..detection.indices import compute_index as _compute_index
except Exception:  # pragma: no cover
    _compute_index = None

from ..science.calibration import (
    ST_BAND_NAMES,
    apply_calibration,
    landsat_c2_defaults,
    normalize_unit,
    product_defaults,
)
from ..science import qa as science_qa

_COMPUTED_SOURCES = {
    "ndvi": ("red", "nir"),
    "savi": ("red", "nir"),
    "ndmi": ("nir", "swir1"),
    "ndwi": ("green", "nir"),
    "evi": ("blue", "red", "nir"),
    "msi": ("nir", "swir1"),
    "ndre": ("nir", "rededge1"),
    "vh_vv": ("vv", "vh"),
}
COMPUTED_BANDS = tuple(_COMPUTED_SOURCES)

MAX_TEMPORAL_CLOUD_FRACTION = 0.6

RASTER_SUFFIXES = (".tif", ".tiff", ".TIF", ".TIFF")
MPC_SENSOR_SUBDIRS = ("L30", "S30", "S1")

_QA_FAMILY_BANDS = frozenset({"qa", "qa60", "qa_pixel", "scl", "fmask", "cloud_mask"})

# Explicit QA stem -> convention (never value-guessed; unknown stems stay 'none')
_QA_BAND_CONVENTIONS: Sequence[Tuple[str, str]] = (
    ("qa_pixel", "landsat_c2_qa_pixel"),
    ("scl", "sentinel2_scl"),
    ("fmask", "hls_fmask"),
)


def _sanitize_scene_id(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in name)


def _extract_date_from_name(name: str) -> Optional[str]:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", name)
    if m and DATE_DIR_RE.match(m.group(1)):
        return m.group(1)
    m2 = re.search(r"(?:^|[_T])(\d{4})(\d{2})(\d{2})(?:$|[_T])", name)
    if m2:
        cand = f"{m2.group(1)}-{m2.group(2)}-{m2.group(3)}"
        if DATE_DIR_RE.match(cand):
            return cand
    return None


def _parse_gde_mtl(path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return out
    if not isinstance(raw, dict):
        return out

    props = raw.get("properties") if isinstance(raw.get("properties"), dict) else {}
    dt = props.get("datetime") or raw.get("datetime")
    if isinstance(dt, str) and len(dt) >= 10 and DATE_DIR_RE.match(dt[:10]):
        out["date"] = dt[:10]

    scene_id = None
    for key in ("item_id", "landsat:scene_id", "id"):
        val = props.get(key) or raw.get(key)
        if isinstance(val, str) and val:
            scene_id = val
            break
    if scene_id is None:
        md = raw.get("METADATA")
        if isinstance(md, dict):
            pm = md.get("PRODUCT_METADATA")
            if isinstance(pm, dict):
                for key in ("LANDSAT_PRODUCT_ID", "DATA_TYPE", "FILE_NAME"):
                    val = pm.get(key)
                    if isinstance(val, str) and val:
                        scene_id = val.rsplit(".", 1)[0]
                        break
    if scene_id:
        out["scene_id"] = scene_id

    platform = None
    for key in ("platform", "Platform", "PLATFORM"):
        val = props.get(key) or raw.get(key)
        if isinstance(val, str) and val:
            platform = val
            break
    if platform:
        out["platform"] = platform

    # Parse radiometry (e.g. Sentinel-1 RTC {"measure": "gamma0", "scale": "linear power", "output_nodata": 0.0})
    rad = raw.get("radiometry")
    if isinstance(rad, dict):
        out["radiometry"] = dict(rad)

    # Parse sr_scale (top-level or PROCESSING.SR_SCALE) for HLS L30/S30 provenance
    sr_raw = raw.get("sr_scale")
    if sr_raw is None and isinstance(raw.get("PROCESSING"), dict):
        sr_raw = raw["PROCESSING"].get("SR_SCALE")
    if sr_raw is not None:
        try:
            out["sr_scale"] = float(sr_raw)
        except (TypeError, ValueError):
            pass

    out["raw_keys"] = sorted(raw.keys())
    return out


def _gde_satellite_from_scene(
    scene_dir_name: str,
    platform: Optional[str] = None,
    sensor_hint: Optional[str] = None,
) -> str:
    sh = (sensor_hint or "").upper()
    if sh == "S1":
        return "sentinel-1"
    if sh in ("L30", "S30"):
        return "hls"
    low = scene_dir_name.lower()
    if low.startswith("sentinel1") or "s1a_" in low or "s1b_" in low or "s1_iw" in low:
        return "sentinel-1"
    if low.startswith(("s2a_", "s2b_", "s2msi")):
        return "sentinel-2"
    if "hls.l30" in low or "hls.s30" in low or low.startswith(("l30", "s30")):
        return "hls"
    if low.startswith(("lc0", "lc8", "lc9", "lt5", "lt4", "landsat")):
        return "landsat"
    plat = (platform or "").lower()
    if "sentinel-1" in plat or "sentinel1" in plat:
        return "sentinel-1"
    if "sentinel" in plat:
        return "sentinel-2"
    if "hls" in plat or "har" in plat:
        return "hls"
    if "landsat" in plat:
        return "landsat"
    return "unknown"


def _gde_product_for(
    satellite: str,
    scene_dir_name: str,
    sensor_hint: Optional[str] = None,
) -> Optional[str]:
    sh = (sensor_hint or "").upper()
    if satellite == "sentinel-1" or sh == "S1":
        return "sentinel1_grd"
    if satellite == "sentinel-2":
        return "sentinel2_l2a"
    if satellite == "hls" or sh in ("L30", "S30"):
        low = scene_dir_name.lower()
        if sh == "S30" or "hls.s30" in low or low.startswith("s30"):
            return "hls_s30"
        return "hls_l30"
    if satellite == "landsat":
        return "landsat_c2_level2"
    return None


def _require_rasterio() -> None:
    if rasterio is None:
        raise ProviderError(
            f"rasterio is required for raster access but failed to import: {_RASTERIO_IMPORT_ERROR}"
        )


class GeoDataEngineAdapter(GeoDataProvider):
    """Adapter for GeoDataEngine & MPC HLS/Sentinel-1 directory trees."""

    name = "geodataengine"
    is_synthetic = False
    is_configured = True

    def __init__(
        self,
        root: Path | str,
        fields_path: Optional[Path | str] = None,
        manifest: Optional[Dict[str, Any]] = None,
        synthetic: bool = False,
        scene_subdir: str = "scenes",
        products_subdir: str = "products",
        qa_convention: Optional[str] = None,
        qa_filter_mode: str = "flags_only",
        product: Optional[str] = None,
        io_max_workers: Optional[int] = None,
    ) -> None:
        _require_rasterio()
        self.io_max_workers = io_max_workers
        self.root = Path(root).expanduser().resolve()
        if not self.root.exists():
            raise ProviderError(f"Data root does not exist: {self.root}")
        if not self.root.is_dir():
            raise ProviderError(f"Data root is not a directory: {self.root}")

        scenes_root = self.root / scene_subdir
        self.scenes_root = scenes_root if scenes_root.is_dir() else self.root
        self.products_root = self.root / products_subdir
        self.manifest = manifest or {}
        self.is_synthetic = synthetic
        self.qa_convention_override = (qa_convention or "").strip().lower() or None
        mode = (qa_filter_mode or "flags_only").strip().lower()
        if mode not in science_qa.QA_FILTER_MODES:
            raise ProviderError(f"Invalid qa_filter_mode '{qa_filter_mode}'")
        self.qa_filter_mode = mode
        self.product = (
            product
            or str(self.manifest.get("product") or "").strip().lower()
            or None
        )

        self.fields_path: Optional[Path] = Path(fields_path) if fields_path else None
        self._fields_explicit = fields_path is not None
        if self.fields_path is None:
            for cand in (
                self.root / "fields.geojson",
                self.root / "Farms_subset.geojson",
                self.root.parent / "RoI" / "Farms_subset.geojson",
                self.root / "RoI" / "Farms_subset.geojson",
            ):
                if cand.is_file():
                    self.fields_path = cand
                    break

        self._manifest_csv_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._scene_dirs: Dict[str, Path] = {}
        self._scene_records: Dict[str, Dict[str, Any]] = {}
        self._scene_cache: Dict[str, SceneMetadata] = {}
        self._qa_summary_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._field_mask_cache: Dict[Tuple[Any, ...], np.ndarray] = {}
        self._fields_cache: Optional[List[FieldInfo]] = None
        # field_mask() per raster grid (all scenes of a sensor share one grid).
        self._field_mask_cache: Dict[Tuple[int, int, Tuple[float, ...], str], np.ndarray] = {}
        self._products_index: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._products_scanned = False
        self._scene_collisions: List[str] = []
        self._discovery_errors: List[str] = []
        self._lock = threading.RLock()
        self._load_manifest_csv()
        self._discover_scenes()

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #
    def _load_manifest_csv(self) -> None:
        csv_path = self.root / "manifest.csv"
        if not csv_path.is_file():
            return
        try:
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    dt = str(row.get("date") or row.get("acquisition_date") or row.get("datetime") or "")[:10]
                    sensor = str(row.get("sensor") or row.get("collection") or "").upper().strip()
                    if not sensor:
                        sid = str(row.get("scene_id") or row.get("item_id") or "").lower()
                        if "l30" in sid:
                            sensor = "L30"
                        elif "s30" in sid:
                            sensor = "S30"
                        elif "s1" in sid:
                            sensor = "S1"
                    if DATE_DIR_RE.match(dt):
                        self._manifest_csv_rows[(dt, sensor)] = dict(row)
        except Exception as exc:
            self._discovery_errors.append(f"manifest.csv unreadable: {exc}")

    def _discover_scenes(self) -> None:
        if not self.scenes_root.exists():
            raise ProviderError(f"Scenes directory not found: {self.scenes_root}")

        records: Dict[str, Dict[str, Any]] = {}
        collisions: List[str] = []
        errors: List[str] = []

        # Check MPC sensor subdirectory layout (L30/, S30/, S1/) under root
        mpc_dirs = [self.root / s for s in MPC_SENSOR_SUBDIRS if (self.root / s).is_dir()]
        if mpc_dirs:
            for sensor_dir in mpc_dirs:
                sensor_name = sensor_dir.name.upper()
                for entry in sorted(sensor_dir.iterdir()):
                    if not entry.is_dir():
                        continue
                    mtl_path = self._find_mtl(entry)
                    mtl = _parse_gde_mtl(mtl_path) if mtl_path else {}
                    acq_date = str(mtl.get("date") or "")
                    if not DATE_DIR_RE.match(acq_date):
                        acq_date = _extract_date_from_name(entry.name) or ""
                    if not DATE_DIR_RE.match(acq_date):
                        errors.append(f"Skipped scene with unparseable acquisition date: {entry}")
                        continue
                    scene_key = f"{acq_date}__{sensor_name}"
                    rec = self._scene_record(
                        entry,
                        scene_key=scene_key,
                        acquisition_date=acq_date,
                        layout="mpc_sensor_subdir",
                        mtl=mtl,
                        mtl_path=mtl_path,
                        sensor=sensor_name,
                    )
                    self._merge_discovered_record(records, collisions, rec)
        else:
            for entry in sorted(self.scenes_root.iterdir()):
                if not entry.is_dir():
                    continue
                if DATE_DIR_RE.match(entry.name):
                    rec = self._scene_record(
                        entry,
                        scene_key=entry.name,
                        acquisition_date=entry.name,
                        layout="date_dir",
                        mtl=None,
                    )
                else:
                    mtl_path = self._find_mtl(entry)
                    mtl = _parse_gde_mtl(mtl_path) if mtl_path else {}
                    acq_date = str(mtl.get("date") or "")
                    if not DATE_DIR_RE.match(acq_date):
                        acq_date = _extract_date_from_name(entry.name) or ""
                    if not DATE_DIR_RE.match(acq_date):
                        errors.append(f"Skipped scene with unparseable acquisition date: {entry.name}")
                        continue
                    rec = self._scene_record(
                        entry,
                        scene_key=acq_date,
                        acquisition_date=acq_date,
                        layout="gde_scene",
                        mtl=mtl,
                        mtl_path=mtl_path,
                    )
                self._merge_discovered_record(records, collisions, rec)

        self._discovery_errors.extend(errors)
        if not records and not self._discovery_errors:
            self._discovery_errors.append(
                f"No recognised scene folders found under {self.scenes_root}"
            )
        self._scene_records = records
        self._scene_dirs = {d: r["dir"] for d, r in records.items()}
        if collisions:
            self._scene_collisions = collisions

    @staticmethod
    def _merge_discovered_record(
        records: Dict[str, Dict[str, Any]],
        collisions: List[str],
        rec: Dict[str, Any],
    ) -> None:
        key = rec["date"]
        prev = records.get(key)
        if prev is not None:
            keep, drop = (rec, prev) if len(rec["rasters"]) >= len(prev["rasters"]) else (prev, rec)
            keep["extra"]["date_collisions"] = sorted(
                set(prev["extra"].get("date_collisions", []) + [drop["dir"].name])
            )
            records[key] = keep
            collisions.append(f"{key}: kept {keep['dir'].name}, dropped {drop['dir'].name}")
        else:
            records[key] = rec

    @staticmethod
    def _map_band_name(stem: str) -> Optional[str]:
        return BAND_FILE_ALIASES.get(stem.lower().strip())

    @staticmethod
    def _find_mtl(scene_dir: Path) -> Optional[Path]:
        candidates = sorted(scene_dir.glob("MTL*.json")) + sorted(scene_dir.glob("mtl*.json"))
        return candidates[0] if candidates else None

    def _scan_zarr_bands(self, scene_dir: Path) -> Dict[str, Tuple[str, bool]]:
        out: Dict[str, Tuple[str, bool]] = {}
        index = scene_dir / "bands.json"
        if not index.is_file():
            return out
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
        except Exception:
            return out
        bands = data.get("bands") if isinstance(data, dict) else None
        if not isinstance(bands, dict):
            return out
        for name, logical in bands.items():
            if not isinstance(logical, str):
                continue
            mapped = self._map_band_name(str(name))
            if mapped is not None:
                out[mapped] = (logical, False)
        return out

    def _scene_record(
        self,
        scene_dir: Path,
        *,
        scene_key: str,
        acquisition_date: str,
        layout: str,
        mtl: Optional[Dict[str, Any]],
        mtl_path: Optional[Path] = None,
        sensor: Optional[str] = None,
    ) -> Dict[str, Any]:
        mtl = mtl or {}
        rasters = self._scan_band_files(scene_dir)
        zarr_bands = self._scan_zarr_bands(scene_dir)
        satellite = _gde_satellite_from_scene(scene_dir.name, mtl.get("platform"), sensor_hint=sensor)
        qa_stems = {Path(p).stem.lower() for p in rasters.values()}
        qa_stems |= {str(n).lower() for n, (_lp, _f) in zarr_bands.items()}
        qa_convention = next(
            (conv for stem, conv in _QA_BAND_CONVENTIONS if stem in qa_stems),
            None,
        )
        # MPC HLS (L30/S30) archives carry uint8 bitwise HLS v2.0 Fmask files.
        if qa_convention == "hls_fmask" and layout == "mpc_sensor_subdir" and (sensor in ("L30", "S30")):
            qa_convention = "hls_fmask_v2"

        csv_row = self._manifest_csv_rows.get((acquisition_date, sensor or "")) or {}
        extra: Dict[str, Any] = {
            "layout": layout,
            "satellite": satellite,
            "acquisition_date": acquisition_date,
        }
        if sensor:
            extra["sensor"] = sensor
        if mtl.get("scene_id"):
            extra["scene_id"] = str(mtl["scene_id"])
        if mtl.get("platform"):
            extra["platform"] = str(mtl["platform"])
        if mtl_path is not None:
            extra["mtl_file"] = mtl_path.name
        if csv_row.get("cloud_fraction") not in (None, ""):
            try:
                extra["manifest_cloud_fraction"] = float(csv_row["cloud_fraction"])
            except (TypeError, ValueError):
                pass
        return {
            "date": scene_key,
            "acquisition_date": acquisition_date,
            "sensor": sensor,
            "dir": scene_dir,
            "rasters": rasters,
            "zarr_bands": zarr_bands,
            "satellite": satellite,
            "scene_id": str(mtl.get("scene_id") or scene_dir.name),
            "qa": qa_convention,
            "product": _gde_product_for(satellite, scene_dir.name, sensor_hint=sensor),
            "mtl": mtl,
            "extra": extra,
        }

    def _scan_band_files(self, scene_dir: Path) -> Dict[str, Path]:
        bands: Dict[str, Path] = {}
        for file in sorted(scene_dir.iterdir()):
            if not file.is_file() or file.suffix not in RASTER_SUFFIXES:
                continue
            band = self._map_band_name(file.stem)
            if band is not None:
                bands[band] = file
        return bands

    # ------------------------------------------------------------------ #
    # GeoDataEngine products
    # ------------------------------------------------------------------ #
    def _scan_products(self) -> None:
        with self._lock:
            if self._products_scanned:
                return
            self._products_scanned = True
        index: Dict[str, Dict[str, Dict[str, Any]]] = {}
        root = self.products_root
        if not root.is_dir():
            self._products_index = index
            return
        for prod_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            entries: Dict[str, Dict[str, Any]] = {}
            tifs = sorted(
                p for p in prod_dir.iterdir()
                if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
            )
            for raster in tifs:
                stem = raster.stem
                meta_path = prod_dir / "metadata" / f"{stem}.json"
                meta: Dict[str, Any] = {}
                if meta_path.is_file():
                    try:
                        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            meta = loaded
                    except Exception:
                        meta = {}
                sid = str(meta.get("scene_id") or meta.get("landsat:scene_id") or stem)
                entries[sid] = {
                    "scene_id": sid,
                    "raster": raster,
                    "metadata": meta_path if meta_path.is_file() else None,
                    "metadata_json": meta,
                }
            index[prod_dir.name] = entries
        self._products_index = index

    def list_products(self) -> Dict[str, Any]:
        self._scan_products()
        out: Dict[str, Any] = {}
        for prod, entries in self._products_index.items():
            scenes: Dict[str, Any] = {}
            for sid, e in entries.items():
                meta = e.get("metadata_json") or {}
                scenes[sid] = {
                    "raster": str(e["raster"]),
                    "has_metadata": e.get("metadata") is not None,
                    "date": str(meta.get("date") or "")[:10] or None,
                }
            out[prod] = {"scene_count": len(scenes), "scenes": scenes}
        return out

    # ------------------------------------------------------------------ #
    # Metadata
    # ------------------------------------------------------------------ #
    def _manifest_bands(self, date: str) -> Dict[str, Dict[str, Any]]:
        scenes = self.manifest.get("scenes") or {}
        entry = scenes.get(date) or {}
        out = {}
        for b in entry.get("bands", []):
            if isinstance(b, dict) and "name" in b:
                out[b["name"]] = b
        return out

    def _band_info(
        self,
        date: str,
        band: str,
        path: Path,
        ds: Any,
        record: Optional[Dict[str, Any]] = None,
    ) -> BandInfo:
        meta = self._manifest_bands(date).get(band, {})
        idx = 1
        try:
            idx = ds.indexes[0] if ds.count >= 1 else 1
            dtype = str(ds.dtypes[idx - 1]) if ds.count else "float32"
        except Exception:
            dtype = "float32"
        try:
            tags = ds.tags(idx) if ds.count else {}
        except Exception:
            tags = {}

        def _f(key: str, default: float) -> float:
            raw = meta.get(key, tags.get(key.upper(), tags.get(key, default)))
            try:
                return float(raw)
            except (TypeError, ValueError):
                return float(default)

        scale = _f("scale", 1.0)
        offset = _f("offset", 0.0)
        nodata_raw = meta.get("nodata", tags.get("NODATA", ds.nodata))
        try:
            nodata = float(nodata_raw) if nodata_raw is not None else None
        except (TypeError, ValueError):
            nodata = None
        mtl_meta = (record or {}).get("mtl") or {}
        mtl_rad = mtl_meta.get("radiometry") if isinstance(mtl_meta.get("radiometry"), dict) else {}
        if nodata is None and (band in SAR_BANDS or Path(str(path)).stem.lower() in SAR_BANDS):
            rad_nodata = mtl_rad.get("output_nodata")
            if rad_nodata is not None:
                try:
                    nodata = float(rad_nodata)
                except (TypeError, ValueError):
                    pass

        unit = str(meta.get("unit", ""))
        if not unit:
            stem = Path(str(path)).stem.lower()
            if band in _QA_FAMILY_BANDS or stem in _QA_FAMILY_BANDS:
                if (record or {}).get("qa") == "hls_fmask_v2" and stem == "fmask":
                    unit = "fmask_hls_v2"
                else:
                    unit = "flag"
            elif band in SAR_BANDS or stem in SAR_BANDS:
                rad_scale = str(mtl_rad.get("scale") or "").strip().lower()
                if "linear" in rad_scale or rad_scale == "power":
                    unit = "gamma0_linear"
                else:
                    unit = "db"
            elif band in ST_BAND_NAMES or stem in ST_BAND_NAMES:
                unit = "kelvin"
            else:
                unit = "reflectance"
        optional = bool(meta.get("optional", band not in CORE_BANDS))

        calibrated_raw = meta.get("calibrated", tags.get("CALIBRATED", tags.get("calibrated")))
        calibrated_on_disk: Optional[bool] = None
        if calibrated_raw is not None:
            text = str(calibrated_raw).strip().lower()
            if text in ("1", "true", "yes"):
                calibrated_on_disk = True
            elif text in ("0", "false", "no"):
                calibrated_on_disk = False

        return BandInfo(
            name=band,
            path=str(path),
            dtype=dtype,
            scale=scale,
            offset=offset,
            nodata=nodata,
            unit=unit,
            optional=optional,
            description=str(meta.get("description", "")),
            calibrated_on_disk=calibrated_on_disk,
            derived=False,
        )

    @staticmethod
    def _raster_meta(ds: Any) -> RasterMeta:
        t = ds.transform
        w, s, e, n = ds.bounds.left, ds.bounds.bottom, ds.bounds.right, ds.bounds.top
        return RasterMeta(
            width=ds.width,
            height=ds.height,
            crs=ds.crs.to_string() if ds.crs else "",
            transform=(t.a, t.b, t.c, t.d, t.e, t.f),
            bounds=(float(w), float(s), float(e), float(n)),
            res=(abs(t.a), abs(t.e)),
        )

    def get_scene(self, date: str) -> SceneMetadata:
        with self._lock:
            cached = self._scene_cache.get(date)
            if cached is not None:
                return cached
            record = self._scene_records.get(date)
            scene_dir = self._scene_dirs.get(date)
        if scene_dir is None or record is None:
            raise SceneNotFoundError(
                f"No scene directory for {date}. Available: {self.scene_dates()}"
            )
        band_files = dict(record["rasters"])
        zarr_bands: Dict[str, Tuple[str, bool]] = record.get("zarr_bands") or {}
        if not band_files and not zarr_bands:
            raise SceneNotFoundError(f"No recognised band files in {scene_dir}")
        if not band_files:
            bands = {
                name: BandInfo(
                    name=name,
                    path=f"{scene_dir / logical}",
                    dtype="zarr",
                    scale=1.0,
                    offset=0.0,
                    nodata=None,
                    unit="reflectance",
                    optional=True,
                    description=f"GeoDataEngine zarr band ({logical}) — reads require the zarr stack",
                )
                for name, (logical, _f) in sorted(zarr_bands.items())
            }
            scene = SceneMetadata(
                date=date,
                scene_dir=str(scene_dir),
                bands=bands,
                raster=None,
                quality=SceneQuality(),
                extra={
                    **record["extra"],
                    "complete": False,
                    "synthetic": self.is_synthetic,
                    "product": record.get("product") or self.product,
                    "scene_id": record.get("scene_id"),
                    "zarr_only": True,
                    "read_error": "zarr scene: raster reads unavailable in this deployment",
                },
            )
            with self._lock:
                return self._scene_cache.setdefault(date, scene)

        anchor_name = next(
            (b for b in ("red", "nir", "green", "blue", "vv", "vh") if b in band_files),
            next(iter(band_files)),
        )

        bands = {}
        raster: Optional[RasterMeta] = None
        problems: List[str] = []
        with rasterio.open(band_files[anchor_name]) as ds:
            raster = self._raster_meta(ds)
        for band, path in band_files.items():
            with rasterio.open(path) as ds:
                meta = self._raster_meta(ds)
                if raster is not None and (
                    meta.crs != raster.crs
                    or meta.transform != raster.transform
                    or (meta.width, meta.height) != (raster.width, raster.height)
                ):
                    problems.append(
                        f"band '{band}' grid does not match anchor band "
                        f"'{anchor_name}' (crs/transform/size mismatch)"
                    )
                bands[band] = self._band_info(date, band, path, ds, record=record)
        if problems:
            raise RasterAlignmentError(
                f"Scene {date} contains misaligned rasters — refusing to combine: "
                + "; ".join(problems)
            )

        if _compute_index is not None:
            for cband in COMPUTED_BANDS:
                if cband in bands:
                    continue
                sources = _COMPUTED_SOURCES[cband]
                if all(s in bands for s in sources):
                    bands[cband] = BandInfo(
                        name=cband,
                        path=f"computed:{cband}",
                        dtype="float32",
                        scale=1.0,
                        offset=0.0,
                        nodata=None,
                        unit="db" if cband == "vh_vv" else "index",
                        optional=True,
                        description=(
                            f"derived on-the-fly from {', '.join(sources)} "
                            f"via {cband.upper()}"
                        ),
                        derived=True,
                    )

        quality = SceneQuality()
        q_entry = (self.manifest.get("scenes") or {}).get(date, {}).get("quality")
        if isinstance(q_entry, dict):
            manifest_cloud = q_entry.get("cloud_fraction")
            quality = SceneQuality(
                flag=str(q_entry.get("flag", "unknown")),
                cloud_fraction=(
                    float(manifest_cloud) if manifest_cloud is not None else None
                ),
                notes=str(q_entry.get("notes", "")),
                missing_fields=list(q_entry.get("missing_fields", [])),
            )
        elif record["extra"].get("manifest_cloud_fraction") is not None:
            quality = SceneQuality(
                flag="clear" if record["extra"]["manifest_cloud_fraction"] < MAX_TEMPORAL_CLOUD_FRACTION else "flagged",
                cloud_fraction=float(record["extra"]["manifest_cloud_fraction"]),
            )
        quality.qa = self._resolve_qa(date, bands, record=record)

        # Per-scene product ALWAYS takes priority over global fallback DATA_PRODUCT
        resolved_product = record.get("product") or self.product
        scene = SceneMetadata(
            date=date,
            scene_dir=str(scene_dir),
            bands=bands,
            raster=raster,
            quality=quality,
            extra={
                **record["extra"],
                "complete": all(b in bands for b in CORE_BANDS),
                "synthetic": self.is_synthetic,
                "product": resolved_product,
                "scene_id": record.get("scene_id"),
            },
        )
        with self._lock:
            return self._scene_cache.setdefault(date, scene)

    def scene_dates(self) -> List[str]:
        return sorted(self._scene_dirs.keys())

    def list_scenes(self) -> List[SceneMetadata]:
        dates = self.scene_dates()
        if not dates:
            return []

        def _load(d: str) -> Tuple[str, Optional[SceneMetadata], Optional[str]]:
            try:
                return d, self.get_scene(d), None
            except ProviderError as exc:
                return d, None, f"{d}: {exc}"

        loaded = parallel_map_ordered(_load, dates, max_workers=self.io_max_workers)
        scenes: List[SceneMetadata] = []
        errors: List[str] = []
        for _d, sc, err in loaded:
            if sc is not None:
                scenes.append(sc)
            elif err is not None:
                errors.append(err)
                with self._lock:
                    if err not in self._discovery_errors:
                        self._discovery_errors.append(err)
        if errors and not scenes:
            raise ProviderError("No readable scenes: " + "; ".join(errors))
        return scenes

    def validate_alignment(self, date: str) -> AlignmentReport:
        scene = self.get_scene(date)
        if scene.raster is None:
            return AlignmentReport(
                aligned=False,
                checked_bands=[],
                problems=[str(scene.extra.get("read_error") or "zarr scene has no raster grid")],
            )
        problems: List[str] = []
        ref = scene.raster
        checked: List[str] = []
        for name, info in scene.bands.items():
            if str(info.path).startswith("computed:") or info.derived:
                continue
            if info.dtype == "zarr" or not Path(str(info.path)).is_file():
                continue
            checked.append(name)
            with rasterio.open(info.path) as ds:
                meta = self._raster_meta(ds)
            if meta.crs != ref.crs:
                problems.append(f"{name}: crs {meta.crs} != {ref.crs}")
            if meta.transform != ref.transform:
                problems.append(f"{name}: transform differs from anchor band")
            if (meta.width, meta.height) != (ref.width, ref.height):
                problems.append(
                    f"{name}: size {meta.width}x{meta.height} != {ref.width}x{ref.height}"
                )
        return AlignmentReport(
            aligned=not problems,
            checked_bands=checked,
            problems=problems,
        )

    # ------------------------------------------------------------------ #
    # QA conventions
    # ------------------------------------------------------------------ #
    def _resolve_qa(
        self, date: str, bands: Dict[str, BandInfo], record: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        qa_info = bands.get("qa")
        scene_manifest = (self.manifest.get("scenes") or {}).get(date) or {}
        # Do not guess landsat_c2_qa_pixel when scene has no known QA stem (e.g. SAR or unknown cloud_mask)
        provider_default = (
            self.qa_convention_override
            or (record or {}).get("qa")
            or ("demo_categorical" if self.is_synthetic else None)
        )
        convention = science_qa.resolve_convention(
            explicit=scene_manifest.get("qa_convention"),
            dataset_metadata=self.manifest,
            band_name=Path(qa_info.path).stem if qa_info else None,
            band_unit=qa_info.unit if qa_info else None,
            provider_default=provider_default,
        )
        if qa_info is None and convention != "none":
            convention = "none"
        config = self._qa_config(convention)
        return {
            "convention": convention,
            "config": config.to_dict(),
            "band": "qa" if qa_info is not None else None,
            "unit": normalize_unit(qa_info.unit) if qa_info else None,
        }

    def _qa_config(
        self, convention: str, qa_filter_mode: Optional[str] = None
    ) -> science_qa.QAMaskConfig:
        mode = (qa_filter_mode or self.qa_filter_mode or "flags_only").strip().lower()
        config = science_qa.default_config(convention, qa_filter_mode=mode)
        override = self.manifest.get("qa_mask")
        if isinstance(override, dict) and override:
            kwargs: Dict[str, Any] = {"convention": convention, "qa_filter_mode": mode}
            if "invalid_bits" in override:
                kwargs["invalid_bits"] = tuple(override["invalid_bits"])
            if "confidence_conditions" in override:
                kwargs["confidence_conditions"] = tuple(override["confidence_conditions"])
            if "min_confidence" in override:
                kwargs["min_confidence"] = str(override["min_confidence"])
            if "invalidate_water" in override:
                kwargs["invalidate_water"] = bool(override["invalidate_water"])
            if "invalid_classes" in override:
                kwargs["invalid_classes"] = tuple(int(v) for v in override["invalid_classes"])
            config = science_qa.QAMaskConfig(**kwargs)
        return config

    def _spatial_outlier_bands(
        self,
        date: str,
        scene: SceneMetadata,
        window: Optional[Window],
    ) -> Optional[Dict[str, np.ndarray]]:
        phys = [b for b in ("blue", "red", "swir1") if b in scene.bands and not scene.bands[b].derived]
        if not phys:
            return None
        out = self.read_bands(date, phys, window=window)
        return out or None

    def qa_metadata(self, date: str) -> Dict[str, Any]:
        scene = self.get_scene(date)
        return dict(scene.quality.qa or {"convention": "none", "config": None, "band": None})

    def qa_valid_mask(
        self,
        date: str,
        window: Optional[Window] = None,
        qa_filter_mode: Optional[str] = None,
    ) -> np.ndarray:
        scene = self.get_scene(date)
        qa_meta = scene.quality.qa or {}
        convention = str(qa_meta.get("convention", "none"))
        if convention == "none" or qa_meta.get("band") is None:
            if window is not None:
                shape = (int(window[2]), int(window[3]))
            elif scene.raster is not None:
                shape = (scene.raster.height, scene.raster.width)
            else:
                raise ProviderError(f"Scene {date} has no readable raster grid")
            return np.ones(shape, dtype=bool)
        config = self._qa_config(convention, qa_filter_mode=qa_filter_mode)
        qa_arr = self.read_band(date, "qa", window=window)
        spectral_bands = None
        if convention == "hls_fmask_v2" and config.qa_filter_mode == "spatial_outlier_cloud":
            spectral_bands = self._spatial_outlier_bands(date, scene, window)
        return science_qa.valid_mask(qa_arr, config, spectral_bands=spectral_bands)

    def qa_summary(
        self,
        date: str,
        window: Optional[Window] = None,
        qa_filter_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        effective_mode = (qa_filter_mode or self.qa_filter_mode or "flags_only").strip().lower()
        cache_key = (date, effective_mode)
        if window is None:
            with self._lock:
                cached = self._qa_summary_cache.get(cache_key)
            if cached is not None:
                return dict(cached)

        scene = self.get_scene(date)
        qa_meta = dict(scene.quality.qa or {})
        convention = str(qa_meta.get("convention", "none"))
        if convention == "none" or qa_meta.get("band") is None:
            result = {
                **qa_meta,
                "valid_fraction": None,
                "cloud_fraction": None,
                "cloud_fraction_source": None,
                "temporal_validity": "unknown",
                "reason": "SAR scene (no optical QA)" if scene.is_sar else "QA band unavailable or convention is 'none'",
            }
        else:
            config = self._qa_config(convention, qa_filter_mode=effective_mode)
            try:
                qa_arr = self.read_band(date, "qa", window=window)
                spectral_bands = None
                if convention == "hls_fmask_v2" and config.qa_filter_mode == "spatial_outlier_cloud":
                    spectral_bands = self._spatial_outlier_bands(date, scene, window)
                result = {
                    **qa_meta,
                    **science_qa.summarize_qa(qa_arr, config, spectral_bands=spectral_bands),
                }
            except Exception as exc:
                result = {
                    **qa_meta,
                    "valid_fraction": None,
                    "cloud_fraction": None,
                    "cloud_fraction_source": None,
                    "temporal_validity": "unknown",
                    "reason": f"QA band unreadable: {type(exc).__name__}: {exc}"[:400],
                }
            else:
                valid_fraction = result.get("valid_fraction")
                cloud_fraction = result.get("cloud_fraction")
                if valid_fraction is None or cloud_fraction is None:
                    result["temporal_validity"] = "unknown"
                    result["reason"] = "QA summary lacks validity or cloud fraction"
                elif float(valid_fraction) <= 0.0:
                    result["temporal_validity"] = "flagged"
                    result["reason"] = "QA marks every pixel invalid"
                elif float(cloud_fraction) >= MAX_TEMPORAL_CLOUD_FRACTION:
                    result["temporal_validity"] = "flagged"
                    result["reason"] = (
                        f"QA-derived cloud fraction {float(cloud_fraction):.3f} is at or above "
                        f"the {MAX_TEMPORAL_CLOUD_FRACTION:.3f} temporal threshold"
                    )
                else:
                    result["temporal_validity"] = "clear"
                    result["reason"] = None

        if window is None:
            with self._lock:
                self._qa_summary_cache[cache_key] = dict(result)
            scene.quality.cloud_fraction = result.get("cloud_fraction")
            state = result.get("temporal_validity")
            scene.quality.flag = str(state or "unknown")
            scene.quality.qa = {**scene.quality.qa, **result}
        return result

    def qa_water_mask(self, date: str, window: Optional[Window] = None) -> np.ndarray:
        scene = self.get_scene(date)
        qa_meta = scene.quality.qa or {}
        convention = str(qa_meta.get("convention", "none"))
        if convention == "none" or qa_meta.get("band") is None:
            if window is not None:
                shape = (int(window[2]), int(window[3]))
            elif scene.raster is not None:
                shape = (scene.raster.height, scene.raster.width)
            else:
                raise ProviderError(f"Scene {date} has no readable raster grid")
            return np.zeros(shape, dtype=bool)
        qa_arr = self.read_band(date, "qa", window=window)
        if convention == "landsat_c2_qa_pixel":
            return science_qa.decode_qa_pixel(qa_arr)["water"]
        if convention == "hls_fmask_v2":
            return science_qa.decode_hls_fmask_v2(qa_arr)["water"]
        if convention == "sentinel2_scl":
            classes = np.nan_to_num(qa_arr, nan=-1.0).astype(np.int64)
            return classes == 6
        if convention == "hls_fmask":
            classes = np.nan_to_num(qa_arr, nan=-1.0).astype(np.int64)
            return classes == 5
        if convention == "demo_categorical":
            classes = np.nan_to_num(qa_arr, nan=-1.0).astype(np.int64)
            return classes == 3
        return np.zeros(np.shape(qa_arr), dtype=bool)

    # ------------------------------------------------------------------ #
    # Raster reads
    # ------------------------------------------------------------------ #
    def _resolve_window(self, date: str, window: Optional[Window]) -> Optional[Any]:
        if window is None:
            return None
        row, col, h, w = window
        return RioWindow(int(col), int(row), int(w), int(h))

    def read_band(
        self,
        date: str,
        band: str,
        window: Optional[Window] = None,
        record: Optional[dict] = None,
    ) -> BandArray:
        scene = self.get_scene(date)
        info = scene.bands.get(band)
        if info is None:
            raise BandNotFoundError(
                f"Band '{band}' not available for {date}. "
                f"Available: {scene.band_names}"
            )
        rio_window = self._resolve_window(date, window)
        if str(info.path).startswith("computed:") or info.derived:
            if _compute_index is None:
                raise BandNotFoundError(
                    f"Computed band '{band}' unavailable: indices module not loaded"
                )
            sources = _COMPUTED_SOURCES[band]
            arrs = {}
            for s in sources:
                sinfo = scene.bands.get(s)
                if sinfo is None:
                    raise BandNotFoundError(
                        f"Cannot compute '{band}': source band '{s}' missing for {date}"
                    )
                arrs[s] = self.read_band(date, s, window=window)
            arr = _compute_index(band, arrs)
            if record is not None:
                record.update({
                    "unit": info.unit,
                    "derived": True,
                    "computed": band,
                    "sources": list(sources),
                    "n_pixels": int(arr.size),
                    "n_invalid": int(np.count_nonzero(~np.isfinite(arr))),
                    "problems": [],
                })
            return arr
        if info.dtype == "zarr" or not Path(str(info.path)).is_file():
            raise ProviderError(
                f"Band '{band}' of scene {date} is a GeoDataEngine zarr member "
                f"({info.path}); zarr reads require the GeoDataEngine stack, "
                "which is not installed in this deployment"
            )
        with rasterio.open(info.path) as ds:
            data = ds.read(1, window=rio_window, masked=False)

        scale, offset = float(info.scale), float(info.offset)
        calibration_source = "band_metadata"
        rec_meta = self._scene_records.get(date) or {}
        product_name = rec_meta.get("product") or self.product
        if scale == 1.0 and offset == 0.0 and band not in _QA_FAMILY_BANDS:
            defaults = product_defaults(product_name, band, info.unit)
            if defaults is None and product_name == "landsat_c2_level2":
                defaults = landsat_c2_defaults(band, info.unit)
            if defaults is not None:
                scale, offset = defaults
                calibration_source = f"product_default:{product_name}"

        is_qa_band = (
            band in _QA_FAMILY_BANDS
            or Path(str(info.path)).stem.lower() in _QA_FAMILY_BANDS
            or normalize_unit(info.unit) == "flag"
        )
        norm_unit = normalize_unit(info.unit)
        is_sar_db = (band in SAR_BANDS or norm_unit == "db") and norm_unit != "gamma0_linear"
        mtl_sr_scale = (rec_meta.get("mtl") or {}).get("sr_scale")
        result = apply_calibration(
            data,
            scale=scale,
            offset=offset,
            nodata=info.nodata,
            source_dtype=info.dtype,
            unit="flag" if is_qa_band else info.unit,
            band_name=band,
            calibrated_on_disk=info.calibrated_on_disk,
            zero_is_nodata=False if (is_qa_band or is_sar_db) else None,
            product=product_name,
            mtl_sr_scale=mtl_sr_scale,
        )
        if record is not None:
            record.update(result.record)
            record["band"] = band
            record["date"] = date
            record["derived"] = False
            record["product"] = product_name
            if result.record.get("scale_applied"):
                record["calibration_source"] = calibration_source
        return result.array

    def read_bands(
        self,
        date: str,
        bands: Sequence[str],
        window: Optional[Window] = None,
        records: Optional[Dict[str, dict]] = None,
        max_workers: Optional[int] = None,
    ) -> Dict[str, BandArray]:
        """Read multiple bands for a single ``(date, window)`` without redundant disk I/O.

        Each required physical TIFF is read at most once (optionally in parallel)
        and reused across all requested raw bands and derived spectral/SAR indices.
        """
        scene = self.get_scene(date)
        unique_bands: List[str] = []
        seen_req = set()
        for b in bands:
            if b not in seen_req and b in scene.bands:
                seen_req.add(b)
                unique_bands.append(b)
        if not unique_bands:
            return {}

        physical_order: List[str] = []
        seen_phys = set()
        derived_reqs: List[str] = []
        for b in unique_bands:
            info = scene.bands[b]
            if str(info.path).startswith("computed:") or info.derived:
                derived_reqs.append(b)
                for src in _COMPUTED_SOURCES.get(b, ()):
                    if src in scene.bands and src not in seen_phys:
                        seen_phys.add(src)
                        physical_order.append(src)
            else:
                if b not in seen_phys:
                    seen_phys.add(b)
                    physical_order.append(b)

        def _read_phys(b: str) -> Tuple[str, Optional[BandArray], Dict[str, Any], Optional[ProviderError]]:
            rec: Dict[str, Any] = {}
            try:
                arr = self.read_band(date, b, window=window, record=rec)
                return b, arr, rec, None
            except ProviderError as exc:
                return b, None, rec, exc

        effective_workers = self.io_max_workers if max_workers is None else max_workers
        phys_results = parallel_map_ordered(_read_phys, physical_order, max_workers=effective_workers)
        phys_arrays: Dict[str, BandArray] = {}
        phys_records: Dict[str, Dict[str, Any]] = {}
        for b, arr, rec, err in phys_results:
            if err is None and arr is not None:
                phys_arrays[b] = arr
                phys_records[b] = rec

        out: Dict[str, BandArray] = {}
        for b in unique_bands:
            info = scene.bands[b]
            if str(info.path).startswith("computed:") or info.derived:
                if _compute_index is None:
                    continue
                sources = _COMPUTED_SOURCES.get(b, ())
                if not sources or any(s not in phys_arrays for s in sources):
                    continue
                arr = _compute_index(b, {s: phys_arrays[s] for s in sources})
                out[b] = arr
                if records is not None:
                    records[b] = {
                        "unit": info.unit,
                        "derived": True,
                        "computed": b,
                        "sources": list(sources),
                        "n_pixels": int(arr.size),
                        "n_invalid": int(np.count_nonzero(~np.isfinite(arr))),
                        "problems": [],
                    }
            elif b in phys_arrays:
                out[b] = phys_arrays[b]
                if records is not None:
                    records[b] = phys_records[b]
        return out

    # ------------------------------------------------------------------ #
    # Geometry
    # ------------------------------------------------------------------ #
    def window_from_lonlat(self, date: str, bounds: LonLatBounds) -> Optional[Window]:
        west, south, east, north = bounds
        if west >= east or south >= north:
            return None
        scene = self.get_scene(date)
        ref = scene.raster
        if ref is None:
            raise ProviderError(f"Scene {date} has no readable raster grid")
        rw, rs, re, rn = ref.bounds
        if ref.is_geographic:
            if east <= rw or west >= re or north <= rs or south >= rn:
                return None
        first_real = next(
            (b for b in scene.bands.values() if not b.derived and not str(b.path).startswith("computed:") and Path(str(b.path)).is_file()),
            None,
        )
        if first_real is None:
            raise ProviderError(f"Scene {date} has no readable physical raster")
        with rasterio.open(first_real.path) as ds:
            try:
                if not ref.is_geographic:
                    from rasterio.warp import transform_bounds

                    w, s, e, n = transform_bounds(
                        "EPSG:4326", ds.crs, west, south, east, north, densify_pts=21
                    )
                else:
                    w, s, e, n = west, south, east, north
                win = rio_from_bounds(w, s, e, n, transform=ds.transform)
            except Exception:
                return None
        col_off = int(np.floor(win.col_off))
        row_off = int(np.floor(win.row_off))
        col_end = int(np.ceil(win.col_off + win.width))
        row_end = int(np.ceil(win.row_off + win.height))
        col_off = max(0, col_off)
        row_off = max(0, row_off)
        col_end = min(ref.width, col_end)
        row_end = min(ref.height, row_end)
        if col_end <= col_off or row_end <= row_off:
            return None
        return (row_off, col_off, row_end - row_off, col_end - col_off)

    # ------------------------------------------------------------------ #
    # Fields
    # ------------------------------------------------------------------ #
    def list_fields(self) -> List[FieldInfo]:
        with self._lock:
            if self._fields_cache is not None:
                return list(self._fields_cache)
            if self.fields_path is None or not self.fields_path.exists():
                if self._fields_explicit and self.fields_path is not None:
                    raise ProviderError(f"Configured fields GeoJSON does not exist: {self.fields_path}")
                self._fields_cache = []
                return []
            self._fields_cache = _load_fields(self.fields_path)
            return list(self._fields_cache)

    def get_field(self, field_id: str) -> FieldInfo:
        for f in self.list_fields():
            if f.id == field_id:
                return f
        raise KeyError(f"Unknown field id: {field_id}")

    def field_mask(self, date: str) -> np.ndarray:
        """Field-id raster for a scene's grid; read-only, cached per grid.

        The result is shared between callers (rasterizing once per scene made a
        whole-timeline pixel query cost ~1,000 rasterizations).
        """
        meta = self.get_scene(date).raster
        key = (meta.height, meta.width, tuple(float(v) for v in meta.transform), str(meta.crs))
        with self._lock:
            cached = self._field_mask_cache.get(key)
            if cached is not None:
                return cached
            mask = self._rasterize_field_mask(date)
            mask.flags.writeable = False
            self._field_mask_cache[key] = mask
            return mask

    def _rasterize_field_mask(self, date: str) -> np.ndarray:
        scene = self.get_scene(date)
        if scene.raster is None:
            raise ProviderError(f"Scene {date} has no readable raster grid")
        cache_key = (
            scene.raster.width,
            scene.raster.height,
            scene.raster.crs,
            scene.raster.transform,
            str(self.fields_path or ""),
        )
        with self._lock:
            cached = self._field_mask_cache.get(cache_key)
            if cached is not None:
                return cached
        fields = self.list_fields()
        if not fields:
            empty = np.zeros((scene.raster.height, scene.raster.width), dtype=np.int32)
            empty.setflags(write=False)
            with self._lock:
                return self._field_mask_cache.setdefault(cache_key, empty)
        from rasterio import features as rio_features
        from affine import Affine
        from shapely.geometry import shape as shapely_shape
        from shapely.ops import transform as shapely_transform
        from pyproj import CRS, Transformer

        src_crs = "EPSG:4326"
        if self.fields_path is not None and Path(self.fields_path).exists():
            try:
                gj = json.loads(Path(self.fields_path).read_text(encoding="utf-8"))
                crs_name = ((gj.get("crs") or {}).get("properties") or {}).get("name")
                if isinstance(crs_name, str) and crs_name.strip():
                    src_crs = crs_name.strip()
            except Exception as exc:
                raise ProviderError(f"Failed to read CRS from {self.fields_path}: {exc}") from exc

        transformer: Optional[Transformer] = None
        if not scene.raster.crs:
            raise ProviderError(f"Scene {date} raster has empty CRS")
        try:
            if CRS.from_user_input(src_crs) != CRS.from_user_input(scene.raster.crs):
                transformer = Transformer.from_crs(src_crs, scene.raster.crs, always_xy=True)
        except Exception as exc:
            raise ProviderError(
                f"CRS reprojection failed for {src_crs} -> {scene.raster.crs}: {exc}"
            ) from exc

        def _geom_in_raster_crs(geojson_geom):
            geom = shapely_shape(geojson_geom)
            if transformer is not None:
                geom = shapely_transform(lambda x, y, z=None: transformer.transform(x, y), geom)
            return geom

        t = Affine(*scene.raster.transform)
        reprojected = [(_geom_in_raster_crs(f.geometry), i + 1) for i, f in enumerate(fields)]
        mask = rio_features.rasterize(
            reprojected,
            out_shape=(scene.raster.height, scene.raster.width),
            transform=t,
            fill=0,
            dtype=np.int32,
            all_touched=False,
        )
        # Fallback for sub-pixel/narrow fields so tiny parcels do not silently vanish
        present = set(np.unique(mask).tolist())
        missing_geoms = [(g, idx) for g, idx in reprojected if idx not in present]
        if missing_geoms:
            touched = rio_features.rasterize(
                missing_geoms,
                out_shape=(scene.raster.height, scene.raster.width),
                transform=t,
                fill=0,
                dtype=np.int32,
                all_touched=True,
            )
            mask = np.where((mask == 0) & (touched > 0), touched, mask)
        mask.setflags(write=False)
        with self._lock:
            return self._field_mask_cache.setdefault(cache_key, mask)

    # ------------------------------------------------------------------ #
    def provider_info(self) -> ProviderInfo:
        scenes = self.list_scenes() if self._scene_dirs else []
        return ProviderInfo(
            name=self.name,
            root=str(self.root),
            synthetic=self.is_synthetic,
            configured=True,
            scene_count=len(scenes),
            field_count=len(self.list_fields()),
            description=(
                "Synthetic demonstration dataset (deterministic, seed-fixed)"
                if self.is_synthetic
                else "GeoData Engine / MPC multi-sensor raster archive"
            ),
            bands_by_scene={s.date: s.band_names for s in scenes},
            satellites_by_scene={
                d: str((self._scene_records.get(d) or {}).get("satellite") or "unknown")
                for d in self.scene_dates()
            },
            sensors_by_scene={
                d: str((self._scene_records.get(d) or {}).get("sensor") or "unknown")
                for d in self.scene_dates()
            },
            products=self.list_products(),
            collisions=list(self._scene_collisions),
            discovery_errors=list(self._discovery_errors),
        )


def _load_fields(path: Path) -> List[FieldInfo]:
    from shapely.geometry import shape as shapely_shape

    try:
        import geopandas as gpd

        gdf = gpd.read_file(path)
        if gdf.crs and not gdf.crs.is_geographic:
            gdf = gdf.to_crs("EPSG:4326")
        records = json.loads(gdf.to_json())["features"]
    except Exception:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        records = data.get("features", [])

    fields: List[FieldInfo] = []
    for i, feat in enumerate(records):
        props = dict(feat.get("properties") or {})
        geom = feat.get("geometry")
        if not geom:
            continue
        shp = shapely_shape(geom)
        c = shp.centroid
        area_deg2 = abs(shp.area)
        lat = float(props.get("centroid", [0, c.y])[1]) if "centroid" in props else c.y
        cos_lat = max(1e-6, abs(float(np.cos(np.deg2rad(lat)))))
        m_per_deg2 = (111_320.0 ** 2) * cos_lat
        area_ha = float(props.get("area_ha", area_deg2 * m_per_deg2 / 10_000.0))
        fid = str(
            props.get("id")
            or props.get("FID")
            or props.get("field_id")
            or props.get("Farm_ID")
            or feat.get("id")
            or f"FIELD-{i+1:02d}"
        )
        fields.append(
            FieldInfo(
                id=fid,
                name=str(props.get("name") or props.get("Name") or fid),
                crop=str(props.get("crop") or props.get("Crop") or "unknown"),
                geometry=geom,
                area_ha=area_ha,
                centroid=(float(c.x), float(c.y)),
                properties={k: v for k, v in props.items() if k not in ("id", "name", "crop")},
            )
        )
    fields.sort(key=lambda f: f.id)
    return fields
