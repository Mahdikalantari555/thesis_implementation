"""Normalized metadata models decoupling the app from physical folder layouts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Directory names that look like acquisition dates: YYYY-MM-DD
DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# Composite multi-sensor scene key: YYYY-MM-DD or YYYY-MM-DD__L30 / S30 / S1
SCENE_KEY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:__([A-Za-z0-9_-]+))?$")


def parse_acquisition_date(scene_key: str) -> Optional[str]:
    """Return the pure YYYY-MM-DD acquisition date from a scene key, or None."""
    m = SCENE_KEY_RE.match((scene_key or "").strip())
    return m.group(1) if m else None


def parse_scene_sensor(scene_key: str) -> Optional[str]:
    """Return sensor suffix from ``YYYY-MM-DD__SENSOR``, or None."""
    m = SCENE_KEY_RE.match((scene_key or "").strip())
    return m.group(2) if m else None


def scene_date_in_range(
    scene_key: str,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> bool:
    """Inclusive date-range check on the acquisition date of a plain or composite scene key."""
    acq = parse_acquisition_date(scene_key) or str(scene_key or "")[:10]
    lo = (parse_acquisition_date(date_from) or str(date_from)[:10]) if date_from else None
    hi = (parse_acquisition_date(date_to) or str(date_to)[:10]) if date_to else None
    if lo and acq < lo:
        return False
    if hi and acq > hi:
        return False
    return True


def filter_scene_dates(
    scene_dates: Any,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> List[str]:
    """Filter plain or composite scene keys inclusively by acquisition date."""
    return [d for d in scene_dates if scene_date_in_range(d, date_from, date_to)]


# Band names known to the application. Core optical bands are required for
# optical spectral analysis; red-edge, SAR, thermal, and indices are optional.
CORE_BANDS: Tuple[str, ...] = ("blue", "green", "red", "nir")
SAR_BANDS: Tuple[str, ...] = ("vv", "vh", "vh_vv")
OPTIONAL_BANDS: Tuple[str, ...] = (
    "nir_narrow",
    "rededge1",
    "rededge2",
    "rededge3",
    "swir1",
    "swir2",
    "ndvi",
    "savi",
    "ndmi",
    "ndwi",
    "evi",
    "msi",
    "ndre",
    "lst",
    "qa",
    "vv",
    "vh",
    "vh_vv",
)
KNOWN_BANDS: Tuple[str, ...] = CORE_BANDS + OPTIONAL_BANDS

# File stem -> band name (case-insensitive).
BAND_FILE_ALIASES: Dict[str, str] = {
    "blue": "blue", "b02": "blue", "sr_b2": "blue", "sr_band2": "blue",
    "green": "green", "b03": "green", "sr_b3": "green", "sr_band3": "green",
    "red": "red", "b04": "red", "sr_b4": "red", "sr_band4": "red",
    "nir": "nir", "b08": "nir", "nir08": "nir", "sr_b5": "nir", "sr_b8": "nir", "sr_band5": "nir",
    "nir08a": "nir_narrow", "nir_narrow": "nir_narrow", "b8a": "nir_narrow", "b08a": "nir_narrow",
    "rededge05": "rededge1", "rededge1": "rededge1", "b05": "rededge1",
    "rededge06": "rededge2", "rededge2": "rededge2", "b06": "rededge2",
    "rededge07": "rededge3", "rededge3": "rededge3", "b07": "rededge3",
    "swir1": "swir1", "swir16": "swir1", "b11": "swir1", "sr_b6": "swir1",
    "sr_b11": "swir1", "swir_1": "swir1", "sr_band6": "swir1",
    "swir2": "swir2", "swir22": "swir2", "b12": "swir2", "sr_b7": "swir2",
    "sr_b12": "swir2", "swir_2": "swir2", "sr_band7": "swir2",
    "ndvi": "ndvi", "evi": "evi", "ndmi": "ndmi", "nbr": "nbr",
    "savi": "savi", "ndwi": "ndwi", "msi": "msi", "ndre": "ndre", "optram": "optram",
    "lst": "lst", "temperature": "lst", "thermal": "lst", "lwir11": "lst",
    "st_b10": "lst", "st_band10": "lst",
    # Sentinel-1 backscatter
    "vv": "vv", "vh": "vh", "vh_vv": "vh_vv",
    # QA bands
    "qa": "qa", "qa_pixel": "qa", "scl": "qa", "fmask": "qa", "cloud_mask": "qa",
    "qa60": "qa60",
}


@dataclass(frozen=True)
class BandInfo:
    """Physical or explicitly flagged derived band + its normalization parameters."""

    name: str
    path: str                      # path on disk or "computed:<name>"
    dtype: str = "float32"
    scale: float = 1.0
    offset: float = 0.0
    nodata: Optional[float] = None
    unit: str = "reflectance"
    optional: bool = True
    description: str = ""
    calibrated_on_disk: Optional[bool] = None
    derived: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "dtype": self.dtype,
            "scale": self.scale,
            "offset": self.offset,
            "nodata": self.nodata,
            "unit": self.unit,
            "optional": self.optional,
            "description": self.description,
            "calibrated_on_disk": self.calibrated_on_disk,
            "derived": self.derived,
        }


@dataclass(frozen=True)
class RasterMeta:
    """Reference raster grid for a scene (from the anchor band)."""

    width: int
    height: int
    crs: str
    transform: Tuple[float, float, float, float, float, float]
    bounds: Tuple[float, float, float, float]
    res: Tuple[float, float]

    @property
    def is_geographic(self) -> bool:
        crs = (self.crs or "").strip().upper()
        return crs in ("EPSG:4326", "WGS84", "OGC:CRS84", "EPSG:4269") or crs.startswith("GEOGCS[")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "crs": self.crs,
            "transform": list(self.transform),
            "bounds": list(self.bounds),
            "res": list(self.res),
        }


@dataclass
class SceneQuality:
    flag: str = "unknown"          # clear | flagged | unknown
    cloud_fraction: Optional[float] = None
    notes: str = ""
    missing_fields: List[str] = field(default_factory=list)
    qa: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flag": self.flag,
            "cloud_fraction": (
                round(float(self.cloud_fraction), 4)
                if self.cloud_fraction is not None
                else None
            ),
            "notes": self.notes,
            "missing_fields": list(self.missing_fields),
            "qa": dict(self.qa),
        }


@dataclass
class SceneMetadata:
    date: str                      # scene key (YYYY-MM-DD or YYYY-MM-DD__SENSOR)
    scene_dir: str
    bands: Dict[str, BandInfo]
    raster: Optional[RasterMeta]
    quality: SceneQuality = field(default_factory=SceneQuality)
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def acquisition_date(self) -> str:
        return parse_acquisition_date(self.date) or str(self.extra.get("acquisition_date") or self.date)

    @property
    def sensor(self) -> Optional[str]:
        return self.extra.get("sensor") or parse_scene_sensor(self.date)

    @property
    def band_names(self) -> List[str]:
        return list(self.bands.keys())

    @property
    def missing_optional(self) -> List[str]:
        return [b for b in OPTIONAL_BANDS if b not in self.bands]

    @property
    def has_core_bands(self) -> bool:
        return all(b in self.bands for b in CORE_BANDS)

    @property
    def is_sar(self) -> bool:
        has_sar_band = "vv" in self.bands or "vh" in self.bands or "vh_vv" in self.bands
        is_s1_sensor = str(self.sensor or "").upper() in ("S1", "SENTINEL-1", "SENTINEL1")
        return (has_sar_band or is_s1_sensor) and not self.has_core_bands

    @property
    def sensor_group(self) -> str:
        """Two-category data partition: ``'sar'`` (Sentinel-1) vs ``'optical'`` (HLS L30/S30 & optical)."""
        return "sar" if self.is_sar else "optical"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "date": self.date,
            "acquisition_date": self.acquisition_date,
            "sensor": self.sensor,
            "sensor_group": self.sensor_group,
            "scene_dir": self.scene_dir,
            "bands": {k: v.to_dict() for k, v in self.bands.items()},
            "band_names": self.band_names,
            "missing_optional": self.missing_optional,
            "has_core_bands": self.has_core_bands,
            "is_sar": self.is_sar,
            "raster": self.raster.to_dict() if self.raster is not None else None,
            "quality": self.quality.to_dict(),
            "extra": self.extra,
        }


@dataclass
class FieldInfo:
    id: str
    name: str
    crop: str
    geometry: Dict[str, Any]        # GeoJSON Polygon/MultiPolygon (EPSG:4326)
    area_ha: float
    centroid: Tuple[float, float]
    properties: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "Feature",
            "id": self.id,
            "geometry": self.geometry,
            "properties": {
                "id": self.id,
                "name": self.name,
                "crop": self.crop,
                "area_ha": round(self.area_ha, 2),
                "centroid": list(self.centroid),
                **self.properties,
            },
        }


@dataclass
class AlignmentReport:
    aligned: bool
    checked_bands: List[str]
    problems: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "aligned": self.aligned,
            "checked_bands": list(self.checked_bands),
            "problems": list(self.problems),
        }


@dataclass
class ProviderInfo:
    name: str
    root: str
    synthetic: bool
    scene_count: int
    field_count: int
    description: str
    configured: bool = True
    bands_by_scene: Dict[str, List[str]] = field(default_factory=dict)
    satellites_by_scene: Dict[str, str] = field(default_factory=dict)
    sensors_by_scene: Dict[str, str] = field(default_factory=dict)
    products: Dict[str, Any] = field(default_factory=dict)
    collisions: List[str] = field(default_factory=list)
    discovery_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "root": self.root,
            "synthetic": self.synthetic,
            "configured": self.configured,
            "scene_count": self.scene_count,
            "field_count": self.field_count,
            "description": self.description,
            "bands_by_scene": self.bands_by_scene,
            "satellites_by_scene": self.satellites_by_scene,
            "sensors_by_scene": self.sensors_by_scene,
            "products": self.products,
            "collisions": self.collisions,
            "discovery_errors": self.discovery_errors,
        }
