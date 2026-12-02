"""Generic filesystem-based provider for the future GeoData Engine layout.

Expected layout (documented in docs/GEODATA_ENGINE_INTEGRATION.md)::

    GeoDataEngine/
      scenes/
        YYYY-MM-DD/
          blue.tif  green.tif  red.tif  nir.tif
          swir1.tif swir2.tif ndvi.tif ndmi.tif lst.tif qa.tif
          ...

The adapter discovers scenes by directory name, maps file stems to band
names, reads metadata lazily, validates raster alignment, and supports
window-based reads. It never assumes identical bands across scenes.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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

# Indices that can be computed on-the-fly from raw bands (keeps tile/export
# layers available even when no pre-computed index file exists on disk).
COMPUTED_BANDS = ("ndvi", "savi", "ndmi", "ndwi")
_COMPUTED_SOURCES = {
    "ndvi": ("red", "nir"),
    "savi": ("red", "nir"),
    "ndmi": ("nir", "swir1"),
    "ndwi": ("green", "nir"),
}

RASTER_SUFFIXES = (".tif", ".tiff", ".TIF", ".TIFF")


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
    ) -> None:
        _require_rasterio()
        self.root = Path(root).expanduser().resolve()
        if not self.root.exists():
            raise ProviderError(f"Data root does not exist: {self.root}")
        if not self.root.is_dir():
            raise ProviderError(f"Data root is not a directory: {self.root}")

        scenes_root = self.root / scene_subdir
        self.scenes_root = scenes_root if scenes_root.is_dir() else self.root
        self.manifest = manifest or {}
        self.is_synthetic = synthetic
        self.fields_path = Path(fields_path) if fields_path else None
        if self.fields_path is None and (self.root / "fields.geojson").exists():
            self.fields_path = self.root / "fields.geojson"

        self._scene_dirs: Dict[str, Path] = {}
        self._scene_cache: Dict[str, SceneMetadata] = {}
        self._fields_cache: Optional[List[FieldInfo]] = None
        self._lock = threading.RLock()
        self._discover_scenes()

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #
    def _discover_scenes(self) -> None:
        if not self.scenes_root.exists():
            raise ProviderError(f"Scenes directory not found: {self.scenes_root}")
        for entry in sorted(self.scenes_root.iterdir()):
            if entry.is_dir() and DATE_DIR_RE.match(entry.name):
                self._scene_dirs[entry.name] = entry

    @staticmethod
    def _map_band_name(stem: str) -> Optional[str]:
        key = stem.lower().strip()
        if key in BAND_FILE_ALIASES:
            return BAND_FILE_ALIASES[key]
        return None

    def _scan_band_files(self, scene_dir: Path) -> Dict[str, Path]:
        bands: Dict[str, Path] = {}
        for file in sorted(scene_dir.iterdir()):
            if file.suffix not in RASTER_SUFFIXES:
                continue
            band = self._map_band_name(file.stem)
            if band is not None:
                bands[band] = file
        return bands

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
            idx = ds.indexes[1] if ds.count >= 1 else 1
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
        unit = str(meta.get("unit", "reflectance"))
        optional = bool(meta.get("optional", band not in CORE_BANDS))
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
            scene_dir = self._scene_dirs.get(date)
            if scene_dir is None:
                raise SceneNotFoundError(
                    f"No scene directory for {date}. Available: {self.scene_dates()}"
                )
            band_files = self._scan_band_files(scene_dir)
            if not band_files:
                raise SceneNotFoundError(f"No recognised band files in {scene_dir}")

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
                quality = SceneQuality(
                    flag=str(q_entry.get("flag", "good")),
                    cloud_fraction=float(q_entry.get("cloud_fraction", 0.0)),
                    notes=str(q_entry.get("notes", "")),
                    missing_fields=list(q_entry.get("missing_fields", [])),
                )

            scene = SceneMetadata(
                date=date,
                scene_dir=str(scene_dir),
                bands=bands,
                raster=raster,  # type: ignore[arg-type]
                quality=quality,
                extra={
                    "complete": all(b in bands for b in CORE_BANDS),
                    "synthetic": self.is_synthetic,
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
        for name, info in scene.bands.items():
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
            checked_bands=list(scene.bands.keys()),
            problems=problems,
        )

    # ------------------------------------------------------------------ #
    # Raster reads
    # ------------------------------------------------------------------ #
    def _resolve_window(self, date: str, window: Optional[Window]) -> Optional[Any]:
        if window is None:
            return None
        row, col, h, w = window
        return RioWindow(int(col), int(row), int(w), int(h))

    def read_band(
        self, date: str, band: str, window: Optional[Window] = None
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
            return _compute_index(band, arrs)
        with rasterio.open(info.path) as ds:
            data = ds.read(1, window=rio_window, masked=False)
        arr = np.asarray(data, dtype=np.float64)
        if info.nodata is not None:
            arr = np.where(arr == info.nodata, np.nan, arr)
        elif np.issubdtype(np.asarray(data).dtype, np.integer):
            # Convention: 0 is nodata for integer reflectance rasters without
            # an explicit nodata tag.
            if band not in ("qa",) and float(np.nanmin(arr, initial=0.0)) >= 0.0:
                arr = np.where(arr == 0, np.nan, arr)
        arr = arr * float(info.scale) + float(info.offset)
        return arr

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
    return fields
