"""Filesystem-based provider for GeoDataEngine archive outputs.

Supported layouts (documented in docs/GEODATA_ENGINE_INTEGRATION.md):

1. **Real GeoDataEngine downloads** — ``scenes/<scene_id>/`` where the
   scene directory holds one raster per band, named with GeoDataEngine's
   internal band stems (``blue.tif``, ``green.tif``, ``red.tif``,
   ``nir08.tif``, ``swir16.tif``, ``swir22.tif``, ``lwir11.tif``,
   ``qa_pixel.tif`` for Landsat C2; ``scl.tif``/``qa60.tif`` for
   Sentinel-2; ``fmask.tif`` for HLS) plus an ``MTL*.json`` sidecar that
   carries the acquisition date, scene id, and platform. Products live in
   ``products/<product>/<scene_id>.tif`` with
   ``products/<product>/metadata/<scene_id>.json`` sidecars (read but not
   yet consumed as bands). Zarr scenes (``scene.zarr`` + ``bands.json``)
   are discovered but reads require the zarr stack and raise a clear
   ProviderError when it is absent.
2. **Date-directory layout** (earlier convention / synthetic fixtures) —
   ``scenes/YYYY-MM-DD/<band>.tif``.
3. **Manifest-declared scenes** (synthetic fixture) — explicit band paths.

Band stems are mapped through :data:`BAND_FILE_ALIASES`; QA conventions
are resolved per scene from declared evidence (qa_pixel → Landsat C2
bitmask, scl → Sentinel-2 SCL classes, fmask → HLS Fmask classes), never
guessed from values. Products declare calibration defaults (Landsat C2,
Sentinel-2 L2A, HLS) applied when rasters carry no explicit scaling.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    KNOWN_BANDS,
    AlignmentReport,
    BandInfo,
    FieldInfo,
    ProviderInfo,
    RasterMeta,
    SceneMetadata,
    SceneQuality,
)

import numpy as np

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
except Exception:  # pragma: no cover - indices module always present
    _compute_index = None

from ..science.calibration import (
    ST_BAND_NAMES,
    apply_calibration,
    landsat_c2_defaults,
    normalize_unit,
    product_defaults,
)
from ..science import qa as science_qa

# Indices that can be computed on-the-fly from raw bands (keeps tile/export
# layers available even when no pre-computed index file exists on disk).
# Sources mirror app.science.indices.REGISTRY required bands.
_COMPUTED_SOURCES = {
    "ndvi": ("red", "nir"),
    "savi": ("red", "nir"),
    "ndmi": ("nir", "swir1"),
    "ndwi": ("green", "nir"),
    "evi": ("blue", "red", "nir"),
    "msi": ("nir", "swir1"),
}
COMPUTED_BANDS = tuple(_COMPUTED_SOURCES)

# Scene-level temporal eligibility is provider-derived from decoded QA. This
# threshold preserves the previous 60% cloud cutoff while removing the old
# manifest-default assumption that a missing value meant 0% cloud.
MAX_TEMPORAL_CLOUD_FRACTION = 0.6

RASTER_SUFFIXES = (".tif", ".tiff", ".TIF", ".TIFF")

# Band names carrying flags/classes rather than physical measurements —
# product calibration defaults must never be applied to them (they would
# silently rescale class codes into meaningless reflectances).
_QA_FAMILY_BANDS = frozenset({"qa", "qa60", "qa_pixel", "scl", "fmask", "cloud_mask"})

# QA stems that can act as the scene's primary validity mask, in priority
# order, with the convention they declare (GeoDataEngine band names).
_QA_BAND_CONVENTIONS: Sequence[Tuple[str, str]] = (
    ("qa_pixel", "landsat_c2_qa_pixel"),
    ("scl", "sentinel2_scl"),
    ("fmask", "hls_fmask"),
)


def _sanitize_scene_id(name: str) -> str:
    """Same scene-id normalization GeoDataEngine uses on disk."""
    return "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in name)


def _parse_gde_mtl(path: Path) -> Dict[str, Any]:
    """Parse a GeoDataEngine ``MTL*.json`` sidecar for date/scene/satellite.

    Mirrors the engine GUI's own MTL reading (``app/core/indices.py``):
    ``datetime``[:10] is the acquisition date; the scene id comes from
    ``item_id`` / ``landsat:scene_id`` /
    ``METADATA.PRODUCT_METADATA.LANDSAT_PRODUCT_ID``; the satellite from
    ``platform``. Unreadable or incomplete sidecars degrade gracefully —
    whatever cannot be parsed is simply absent from the result.
    """
    out: Dict[str, Any] = {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return out
    if not isinstance(raw, dict):
        return out

    dt = props_dt = None
    props_early = raw.get("properties") if isinstance(raw.get("properties"), dict) else {}
    dt = props_early.get("datetime") or raw.get("datetime")
    if isinstance(dt, str) and len(dt) >= 10 and DATE_DIR_RE.match(dt[:10]):
        out["date"] = dt[:10]

    scene_id = None
    props = raw.get("properties") if isinstance(raw.get("properties"), dict) else {}
    for key in ("item_id", "landsat:scene_id"):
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
    out["raw_keys"] = sorted(raw.keys())
    return out


def _gde_satellite_from_scene(scene_dir_name: str, platform: Optional[str] = None) -> str:
    """Satellite id per scene directory name, then MTL ``platform``.

    Matches the engine GUI's own inference order: a ``sentinel1_`` folder
    prefix wins, then Sentinel-2 (L2A names start ``S2``), then HLS from
    the scene-id prefix (``L30``/``S30``), then the platform string.
    """
    low = scene_dir_name.lower()
    if low.startswith("sentinel1"):
        return "sentinel-1"
    if low.startswith(("s2a_", "s2b_", "s2msi")):
        return "sentinel-2"
    if low.startswith(("l30", "hls.l30", "s30", "hls.s30")):
        return "hls"
    if low.startswith(("lc0", "lc8", "lc9", "lt5", "lt4", "landsat")):
        return "landsat"
    plat = (platform or "").lower()
    if "sentinel-1" in plat or "sentinel1" in plat:
        return "sentinel-1"
    if "sentinel" in plat:
        return "sentinel-2"
    if "har" in plat or ("hls" in plat):
        return "hls"
    if "landsat" in plat:
        return "landsat"
    return "unknown"


def _gde_product_for(satellite: str, scene_dir_name: str) -> Optional[str]:
    """Calibration-product declaration per satellite/scene naming."""
    if satellite == "sentinel-1":
        return "sentinel1_grd"
    if satellite == "sentinel-2":
        return "sentinel2_l2a"
    if satellite == "hls":
        return "hls_s30" if scene_dir_name.lower().startswith(("s30", "hls.s30")) else "hls_l30"
    if satellite == "landsat":
        return "landsat_c2_level2"
    return None


def _require_rasterio() -> None:
    if rasterio is None:
        raise ProviderError(
            f"rasterio is required for raster access but failed to import: {_RASTERIO_IMPORT_ERROR}"
        )


class GeoDataEngineAdapter(GeoDataProvider):
    """Adapter for a GeoData Engine directory tree (real data later on).

    Parameters
    ----------
    root:
        Path to the GeoDataEngine root (contains ``scenes/`` by default, or
        date directories directly).
    fields_path:
        Optional GeoJSON with field boundaries. If omitted, ``list_fields``
        returns an empty list.
    manifest:
        Optional manifest dict (used by the synthetic demo provider to attach
        quality flags / normalization metadata without changing this class).
    synthetic:
        Marks the data as synthetic demonstration data.
    scene_subdir:
        Subdirectory containing the date folders (default: ``scenes``).
    """

    name = "geodataengine"
    is_synthetic = False

    def __init__(
        self,
        root: Path | str,
        fields_path: Optional[Path | str] = None,
        manifest: Optional[Dict[str, Any]] = None,
        synthetic: bool = False,
        scene_subdir: str = "scenes",
        products_subdir: str = "products",
        qa_convention: Optional[str] = None,
        product: Optional[str] = None,
    ) -> None:
        _require_rasterio()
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
        # QA convention resolution: constructor/settings value wins over the
        # manifest, which wins over declared band hints (see science.qa).
        self.qa_convention_override = (qa_convention or "").strip().lower() or None
        # Declared source product, e.g. "landsat_c2_level2" — enables the
        # Collection 2 scale/offset defaults for integer DN bands. When not
        # declared, GeoDataEngine scene naming infers it per scene (Sentinel-2
        # L2A, HLS, Landsat C2); no inference for unknown satellites.
        self.product = (
            product
            or str(self.manifest.get("product") or "").strip().lower()
            or None
        )
        self.fields_path = Path(fields_path) if fields_path else None
        if self.fields_path is None and (self.root / "fields.geojson").exists():
            self.fields_path = self.root / "fields.geojson"

        self._scene_dirs: Dict[str, Path] = {}
        # Per-date discovery records (layout, satellite, scene id, QA/product
        # inference) keyed by the provider date; populated by _discover_scenes.
        self._scene_records: Dict[str, Dict[str, Any]] = {}
        self._scene_cache: Dict[str, SceneMetadata] = {}
        self._qa_summary_cache: Dict[str, Dict[str, Any]] = {}
        self._fields_cache: Optional[List[FieldInfo]] = None
        # Products written by GeoDataEngine: {product: {scene_key: {...}}}.
        self._products_index: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._products_scanned = False
        self._scene_collisions: List[str] = []
        self._lock = threading.RLock()
        self._discover_scenes()

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #
    def _discover_scenes(self) -> None:
        """Discover scenes across the supported GeoDataEngine layouts.

        - ``scenes/YYYY-MM-DD/``  — date-directory layout (older convention,
          synthetic fixtures); satellite/QA inferred from band stems.
        - ``scenes/<scene_id>/``  — real GeoDataEngine downloads; the date and
          scene id come from the ``MTL*.json`` sidecar when present, else
          from the directory name. Bands are ``*.tif`` stems or a Zarr
          ``bands.json`` index.
        """
        if not self.scenes_root.exists():
            raise ProviderError(f"Scenes directory not found: {self.scenes_root}")
        records: Dict[str, Dict[str, Any]] = {}
        collisions: List[str] = []
        for entry in sorted(self.scenes_root.iterdir()):
            if not entry.is_dir():
                continue
            if DATE_DIR_RE.match(entry.name):
                rec = self._scene_record(entry, date=entry.name, layout="date_dir", mtl=None)
            else:
                mtl_path = self._find_mtl(entry)
                mtl = _parse_gde_mtl(mtl_path) if mtl_path else {}
                date = str(mtl.get("date") or "")
                if not DATE_DIR_RE.match(date):
                    # Fallbacks: a date embedded in the scene id, then the
                    # sanitized directory name itself as an opaque scene key.
                    date = next(
                        (m.group(0) for m in re.finditer(r"\d{4}-\d{2}-\d{2}", entry.name)),
                        None,
                    )
                    if date is None:
                        # Compact Landsat-style acquisition date (YYYYMMDD).
                        m = re.search(r"_(\d{4})(\d{2})(\d{2})_", entry.name)
                        date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else _sanitize_scene_id(entry.name)
                rec = self._scene_record(
                    entry, date=date, layout="gde_scene", mtl=mtl, mtl_path=mtl_path
                )
            prev = records.get(rec["date"])
            if prev is not None:
                # Same acquisition date from two scene directories: keep the
                # richer one, deterministically; record the collision.
                keep, drop = (rec, prev) if len(rec["rasters"]) >= len(prev["rasters"]) else (prev, rec)
                keep["extra"]["date_collisions"] = sorted(
                    set(prev["extra"].get("date_collisions", []) + [drop["dir"].name])
                )
                records[rec["date"]] = keep
                collisions.append(f"{rec['date']}: kept {keep['dir'].name}, dropped {drop['dir'].name}")
            else:
                records[rec["date"]] = rec
        if not records:
            return
        self._scene_records = records
        self._scene_dirs = {d: r["dir"] for d, r in records.items()}
        if collisions:
            # Surfaced through provider diagnostics, never silently dropped.
            self._scene_collisions = collisions

    @staticmethod
    def _map_band_name(stem: str) -> Optional[str]:
        key = stem.lower().strip()
        if key in BAND_FILE_ALIASES:
            return BAND_FILE_ALIASES[key]
        return None

    @staticmethod
    def _find_mtl(scene_dir: Path) -> Optional[Path]:
        """The scene's ``MTL*.json`` sidecar, if GeoDataEngine wrote one."""
        candidates = sorted(scene_dir.glob("MTL*.json")) + sorted(scene_dir.glob("mtl*.json"))
        return candidates[0] if candidates else None

    def _scan_zarr_bands(self, scene_dir: Path) -> Dict[str, Tuple[str, bool]]:
        """Map bands declared by a Zarr scene's ``bands.json`` index.

        GeoDataEngine Zarr scenes store a ``bands.json`` sidecar with logical
        member paths (e.g. ``scene.zarr/red``). Those are not raster files —
        they are indexed here so scene metadata lists them, but reading them
        requires the zarr stack and raises a clear error without it.
        """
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
        date: str,
        layout: str,
        mtl: Optional[Dict[str, Any]],
        mtl_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """One discovery record: files, zarr bands, satellite, QA, product."""
        mtl = mtl or {}
        rasters = self._scan_band_files(scene_dir)
        zarr_bands = self._scan_zarr_bands(scene_dir)
        satellite = _gde_satellite_from_scene(scene_dir.name, mtl.get("platform"))
        # Primary QA band stems present (priority order): declared evidence
        # for the convention — never inferred from raster values.
        qa_stems = {Path(p).stem.lower() for p in rasters.values()}
        qa_stems |= {str(n).lower() for n, (_lp, _f) in zarr_bands.items()}
        qa_convention = next(
            (conv for stem, conv in _QA_BAND_CONVENTIONS if stem in qa_stems), None
        )
        extra: Dict[str, Any] = {"layout": layout, "satellite": satellite}
        if mtl.get("scene_id"):
            extra["scene_id"] = str(mtl["scene_id"])
        if mtl.get("platform"):
            extra["platform"] = str(mtl["platform"])
        if mtl_path is not None:
            extra["mtl_file"] = mtl_path.name
        return {
            "date": date,
            "dir": scene_dir,
            "rasters": rasters,
            "zarr_bands": zarr_bands,
            "satellite": satellite,
            "scene_id": str(mtl.get("scene_id") or scene_dir.name),
            "qa": qa_convention,
            "product": _gde_product_for(satellite, scene_dir.name),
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
    # GeoDataEngine products (products/<product>/<scene_id>.tif + metadata/)
    # ------------------------------------------------------------------ #
    def _scan_products(self) -> None:
        """Index ``products/<product>/`` outputs once (lazily).

        Product rasters are keyed by scene id — the metadata sidecar's
        ``scene_id`` wins; else the file stem (multi-scene variants written
        as ``<scene_id>_<product>`` fall back to the stem). Products are
        surfaced for provenance and future use; scene bands remain the
        provider's primary data path.
        """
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
            for raster in sorted(prod_dir.glob("*.tif")):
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
                sid = str(
                    meta.get("scene_id")
                    or meta.get("landsat:scene_id")
                    or stem
                )
                entries[sid] = {
                    "scene_id": sid,
                    "raster": raster,
                    "metadata": meta_path if meta_path.is_file() else None,
                    "metadata_json": meta,
                }
            index[prod_dir.name] = entries
        self._products_index = index

    def list_products(self) -> Dict[str, Any]:
        """JSON-safe inventory of GeoDataEngine product outputs.

        Returns ``{product_name: {"scene_count": int, "scenes": {scene_id:
        {"raster": path, "has_metadata": bool, "date": ...}}}}``. Dates come
        from the metadata sidecars when present.
        """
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

    def _band_info(self, date: str, band: str, path: Path, ds: Any) -> BandInfo:
        meta = self._manifest_bands(date).get(band, {})
        try:
            # rasterio band indexes are 1-based; the dtypes tuple is 0-based.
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
        unit = str(meta.get("unit", ""))
        if not unit:
            stem = Path(str(path)).stem.lower()
            if band in _QA_FAMILY_BANDS or stem in _QA_FAMILY_BANDS:
                unit = "flag"
            elif band in ST_BAND_NAMES or stem in ST_BAND_NAMES:
                # Thermal band (e.g. GeoDataEngine lwir11) — declare Kelvin,
                # never reflectance, so range validation and ST calibration
                # constants apply. Name-based only: SR bands of the same
                # product must keep the reflectance unit.
                unit = "kelvin"
            else:
                unit = "reflectance"
        optional = bool(meta.get("optional", band not in CORE_BANDS))

        # Explicit calibration declaration (manifest key or raster tag):
        # "true"/"false"; anything else leaves the integer-DN inference rule.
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
            if date in self._scene_cache:
                return self._scene_cache[date]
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
                # Zarr-only scene: list the declared bands but fail reads with
                # a clear message (the zarr stack is not part of this service).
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
                    raster=None,  # type: ignore[arg-type]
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
                self._scene_cache[date] = scene
                return scene

            # Anchor band: prefer red, else nir, else first available.
            anchor_name = next(
                (b for b in ("red", "nir", "green", "blue") if b in band_files),
                next(iter(band_files)),
            )

            bands: Dict[str, BandInfo] = {}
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
                    bands[band] = self._band_info(date, band, path, ds)
            if problems:
                raise RasterAlignmentError(
                    f"Scene {date} contains misaligned rasters — refusing to combine: "
                    + "; ".join(problems)
                )

            # Register computed indices as virtual bands on the anchor grid so
            # layers like /api/tiles/ndvi work for raw scenes with no index file.
            if _compute_index is not None:
                for cband in COMPUTED_BANDS:
                    if cband in bands:
                        continue  # a physical file takes precedence
                    sources = _COMPUTED_SOURCES[cband]
                    if all(s in bands for s in sources):
                        bands[cband] = BandInfo(
                            name=cband,
                            path=f"computed:{cband}",
                            dtype="float32",
                            scale=1.0,
                            offset=0.0,
                            nodata=None,
                            unit="index",
                            optional=True,
                            description=(
                                f"computed on-the-fly from {', '.join(sources)} "
                                f"via {cband.upper()}"
                            ),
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
            quality.qa = self._resolve_qa(date, bands, record=record)

            scene = SceneMetadata(
                date=date,
                scene_dir=str(scene_dir),
                bands=bands,
                raster=raster,  # type: ignore[arg-type]
                quality=quality,
                extra={
                    **record["extra"],
                    "complete": all(b in bands for b in CORE_BANDS),
                    "synthetic": self.is_synthetic,
                    "product": self.product or record.get("product"),
                    "scene_id": record.get("scene_id"),
                },
            )
            self._scene_cache[date] = scene
            return scene

    def scene_dates(self) -> List[str]:
        """Discovered acquisition dates (chronological, no metadata reads)."""
        return sorted(self._scene_dirs.keys())

    def list_scenes(self) -> List[SceneMetadata]:
        scenes: List[SceneMetadata] = []
        errors: List[str] = []
        for date in self.scene_dates():
            try:
                scenes.append(self.get_scene(date))
            except ProviderError as exc:
                errors.append(str(exc))
        if errors and not scenes:
            raise ProviderError("No readable scenes: " + "; ".join(errors))
        return scenes

    def validate_alignment(self, date: str) -> AlignmentReport:
        scene = self.get_scene(date)
        problems: List[str] = []
        ref = scene.raster
        checked: List[str] = []
        for name, info in scene.bands.items():
            if str(info.path).startswith("computed:"):
                continue  # virtual bands are derived on the anchor grid
            if info.dtype == "zarr" or not Path(str(info.path)).is_file():
                continue  # zarr members are not standalone raster files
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
    # QA conventions (sensor-aware; see app.science.qa)
    # ------------------------------------------------------------------ #
    def _resolve_qa(
        self, date: str, bands: Dict[str, BandInfo], record: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Resolve the QA convention + mask configuration for one scene.

        Evidence order: constructor/settings override → scene manifest →
        dataset manifest → declared band-name hints (``qa_pixel`` / ``scl`` /
        ``fmask``) → discovery inference (GeoDataEngine scene records) →
        synthetic default. Never inferred from raster values.
        """
        qa_info = bands.get("qa")
        scene_manifest = (self.manifest.get("scenes") or {}).get(date) or {}
        provider_default = (
            self.qa_convention_override
            or (record or {}).get("qa")
            or ("demo_categorical" if self.is_synthetic else "landsat_c2_qa_pixel")
        )
        convention = science_qa.resolve_convention(
            explicit=scene_manifest.get("qa_convention"),
            dataset_metadata=self.manifest,
            band_name=Path(qa_info.path).stem if qa_info else None,
            band_unit=qa_info.unit if qa_info else None,
            provider_default=provider_default,
        )
        if qa_info is None and convention != "none":
            convention = "none"  # declared convention without a QA band
        config = self._qa_config(convention)
        return {
            "convention": convention,
            "config": config.to_dict(),
            "band": "qa" if qa_info is not None else None,
            "unit": normalize_unit(qa_info.unit) if qa_info else None,
        }

    def _qa_config(self, convention: str) -> science_qa.QAMaskConfig:
        """Default mask config, optionally overridden by manifest ``qa_mask``."""
        config = science_qa.default_config(convention)
        override = self.manifest.get("qa_mask")
        if isinstance(override, dict) and override:
            kwargs: Dict[str, Any] = {"convention": convention}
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

    def qa_metadata(self, date: str) -> Dict[str, Any]:
        scene = self.get_scene(date)
        return dict(scene.quality.qa or {"convention": "none", "config": None, "band": None})

    def qa_valid_mask(self, date: str, window: Optional[Window] = None) -> np.ndarray:
        scene = self.get_scene(date)
        qa_meta = scene.quality.qa or {}
        convention = str(qa_meta.get("convention", "none"))
        if convention == "none" or qa_meta.get("band") is None:
            if window is not None:
                shape = (int(window[2]), int(window[3]))
            else:
                shape = (scene.raster.height, scene.raster.width)
            return np.ones(shape, dtype=bool)
        config = self._qa_config(convention)
        qa_arr = self.read_band(date, "qa", window=window)
        return science_qa.valid_mask(qa_arr, config)

    def qa_summary(self, date: str, window: Optional[Window] = None) -> Dict[str, Any]:
        if window is None:
            with self._lock:
                cached = self._qa_summary_cache.get(date)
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
                "reason": "QA band unavailable or convention is 'none'",
            }
        else:
            config = self._qa_config(convention)
            try:
                qa_arr = self.read_band(date, "qa", window=window)
                result = {**qa_meta, **science_qa.summarize_qa(qa_arr, config)}
            except Exception as exc:  # unreadable QA is absence, never a clear scene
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
                self._qa_summary_cache[date] = dict(result)
            # Scene quality shown by the API follows decoded QA rather than a
            # manifest default. Preserve missing-field notes from the manifest.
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
            else:
                shape = (scene.raster.height, scene.raster.width)
            return np.zeros(shape, dtype=bool)
        qa_arr = self.read_band(date, "qa", window=window)
        if convention == "landsat_c2_qa_pixel":
            return science_qa.decode_qa_pixel(qa_arr)["water"]
        if convention == "sentinel2_scl":
            classes = np.nan_to_num(qa_arr, nan=-1.0).astype(np.int64)
            return classes == 6  # SCL water class
        if convention == "hls_fmask":
            classes = np.nan_to_num(qa_arr, nan=-1.0).astype(np.int64)
            return classes == 5  # HLS Fmask water class
        if convention == "demo_categorical":
            classes = np.nan_to_num(qa_arr, nan=-1.0).astype(np.int64)
            return classes == 3  # demo water/road class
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
        if str(info.path).startswith("computed:"):
            if _compute_index is None:
                raise BandNotFoundError(
                    f"Computed band '{band}' unavailable: indices module not loaded"
                )
            scene = self.get_scene(date)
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
                    "unit": "index",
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

        # Calibration: nodata->NaN first, scale/offset applied exactly once
        # (integer DN sources only, unless metadata declares otherwise).
        scale, offset = float(info.scale), float(info.offset)
        calibration_source = "band_metadata"
        if scale == 1.0 and offset == 0.0 and band not in _QA_FAMILY_BANDS:
            product_name = self.product or (self._scene_records.get(date) or {}).get("product")
            defaults = product_defaults(product_name, band, info.unit)
            if defaults is None and product_name == "landsat_c2_level2":
                defaults = landsat_c2_defaults(band, info.unit)
            if defaults is not None:
                scale, offset = defaults
                calibration_source = f"product_default:{product_name}"
        # QA/flag bands: class 0 is meaningful (e.g. HLS Fmask 0 = valid),
        # so the implicit zero-is-nodata DN rule must never apply.
        is_qa_band = (
            band in _QA_FAMILY_BANDS
            or Path(str(info.path)).stem.lower() in _QA_FAMILY_BANDS
            or normalize_unit(info.unit) == "flag"
        )
        result = apply_calibration(
            data,
            scale=scale,
            offset=offset,
            nodata=info.nodata,
            source_dtype=info.dtype,
            unit="flag" if is_qa_band else info.unit,
            calibrated_on_disk=info.calibrated_on_disk,
            zero_is_nodata=False if is_qa_band else None,
        )
        if record is not None:
            record.update(result.record)
            record["band"] = band
            record["date"] = date
            record["product"] = self.product or (self._scene_records.get(date) or {}).get("product")
            if result.record.get("scale_applied"):
                record["calibration_source"] = calibration_source
        return result.array

    # ------------------------------------------------------------------ #
    # Geometry
    # ------------------------------------------------------------------ #
    def window_from_lonlat(self, date: str, bounds: LonLatBounds) -> Optional[Window]:
        west, south, east, north = bounds
        if west >= east or south >= north:
            return None
        scene = self.get_scene(date)
        ref = scene.raster
        rw, rs, re, rn = ref.bounds
        # Quick reject in geographic space when the raster is geographic.
        if ref.is_geographic:
            if east <= rw or west >= re or north <= rs or south >= rn:
                return None
        with rasterio.open(scene.bands[next(iter(scene.bands))].path) as ds:
            if not ref.is_geographic:
                from rasterio.warp import transform_bounds

                w, s, e, n = transform_bounds(
                    "EPSG:4326", ds.crs, west, south, east, north, densify_pts=21
                )
            else:
                w, s, e, n = west, south, east, north
            try:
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
        if self._fields_cache is not None:
            return list(self._fields_cache)
        if self.fields_path is None or not self.fields_path.exists():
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
        scene = self.get_scene(date)
        fields = self.list_fields()
        if not fields:
            return np.zeros((scene.raster.height, scene.raster.width), dtype=np.int32)
        from rasterio import features as rio_features
        from affine import Affine
        from shapely.geometry import shape as shapely_shape
        from shapely.ops import transform as shapely_transform
        from pyproj import Transformer

        # Fields are stored as GeoJSON (WGS84 by default); reproject to the
        # raster CRS before rasterizing so the mask aligns with the scene grid.
        src_crs = "EPSG:4326"
        if self.fields_path is not None and Path(self.fields_path).exists():
            try:
                gj = json.loads(Path(self.fields_path).read_text(encoding="utf-8"))
                crs_name = ((gj.get("crs") or {}).get("properties") or {}).get("name")
                if crs_name:
                    src_crs = crs_name
            except Exception:
                pass
        try:
            transformer = Transformer.from_crs(src_crs, scene.raster.crs, always_xy=True)
        except Exception:
            transformer = None

        def _geom_in_raster_crs(geojson_geom):
            geom = shapely_shape(geojson_geom)
            if transformer is not None:
                geom = shapely_transform(lambda x, y, z=None: transformer.transform(x, y), geom)
            return geom

        t = Affine(*scene.raster.transform)
        shapes = ((_geom_in_raster_crs(f.geometry), i + 1) for i, f in enumerate(fields))
        mask = rio_features.rasterize(
            shapes,
            out_shape=(scene.raster.height, scene.raster.width),
            transform=t,
            fill=0,
            dtype=np.int32,
            all_touched=False,
        )
        return mask

    # ------------------------------------------------------------------ #
    def provider_info(self) -> ProviderInfo:
        scenes = self.list_scenes()
        return ProviderInfo(
            name=self.name,
            root=str(self.root),
            synthetic=self.is_synthetic,
            scene_count=len(scenes),
            field_count=len(self.list_fields()),
            description=(
                "Synthetic demonstration dataset (deterministic, seed-fixed)"
                if self.is_synthetic
                else "GeoData Engine raster archive"
            ),
            bands_by_scene={s.date: s.band_names for s in scenes},
            satellites_by_scene={
                d: str((self._scene_records.get(d) or {}).get("satellite") or "unknown")
                for d in self.scene_dates()
            },
            products=self.list_products(),
        )


# --------------------------------------------------------------------------- #
# Shared field loading (GeoJSON) — used by both providers
# --------------------------------------------------------------------------- #
def _load_fields(path: Path) -> List[FieldInfo]:
    from shapely.geometry import shape as shapely_shape

    try:
        import geopandas as gpd

        gdf = gpd.read_file(path)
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
        area_deg2 = abs(shp.area)
        # Rough hectares conversion at mid-latitude (demo grids are small).
        lat = float(props.get("centroid", [0, 0])[1]) if "centroid" in props else shp.centroid.y
        m_per_deg2 = (111_320.0 ** 2) * max(0.2, np.cos(np.deg2rad(lat)))
        area_ha = float(props.get("area_ha", area_deg2 * m_per_deg2 / 10_000.0))
        fid = str(props.get("id") or feat.get("id") or f"FIELD-{i+1:02d}")
        fields.append(
            FieldInfo(
                id=fid,
                name=str(props.get("name", fid)),
                crop=str(props.get("crop", "unknown")),
                geometry=geom,
                area_ha=area_ha,
                centroid=(shp.centroid.x, shp.centroid.y),
                properties={k: v for k, v in props.items() if k not in ("id", "name", "crop")},
            )
        )
    # Stable field IDs and mask numbering: sort by id so neither depends on
    # GeoJSON feature ordering (source-request §3).
    fields.sort(key=lambda f: f.id)
    return fields
