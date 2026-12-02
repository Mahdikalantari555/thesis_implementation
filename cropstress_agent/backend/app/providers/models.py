"""Normalized metadata models decoupling the app from physical folder layouts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Directory names that look like acquisition dates: YYYY-MM-DD
DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Band names known to the application. Core bands are required for spectral
# analysis; everything else is optional and must never be assumed present.
CORE_BANDS: Tuple[str, ...] = ("blue", "green", "red", "nir")
OPTIONAL_BANDS: Tuple[str, ...] = ("swir1", "swir2", "ndvi", "ndmi", "lst", "qa")
KNOWN_BANDS: Tuple[str, ...] = CORE_BANDS + OPTIONAL_BANDS

# File stem -> band name (case-insensitive). Future GeoDataEngine layouts may
# add aliases here without touching any other module.
BAND_FILE_ALIASES: Dict[str, str] = {
    "blue": "blue", "b02": "blue", "sr_b2": "blue",
    "green": "green", "b03": "green", "sr_b3": "green",
    "red": "red", "b04": "red", "sr_b4": "red",
    "nir": "nir", "b08": "nir", "nir08": "nir", "sr_b8": "nir",
    "swir1": "swir1", "b11": "swir1", "sr_b11": "swir1",
    "swir2": "swir2", "b12": "swir2", "sr_b12": "swir2",
    "ndvi": "ndvi", "evi": "evi", "ndmi": "ndmi", "nbr": "nbr",
    "lst": "lst", "temperature": "lst", "thermal": "lst",
    "qa": "qa", "scl": "qa", "cloud_mask": "qa",
}


@dataclass(frozen=True)
class BandInfo:
    """Physical band file + its normalization parameters."""

    name: str
    path: str                      # absolute path on disk
    dtype: str = "float32"
    scale: float = 1.0
    offset: float = 0.0
    nodata: Optional[float] = None
    unit: str = "reflectance"
    optional: bool = True
    description: str = ""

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
        }


@dataclass(frozen=True)
class RasterMeta:
    """Reference raster grid for a scene (from the anchor band)."""

    width: int
    height: int
    crs: str
    # Affine coefficients in GDAL/rasterio order: (a, b, c, d, e, f)
    transform: Tuple[float, float, float, float, float, float]
    # (west, south, east, north) expressed in the raster CRS
    bounds: Tuple[float, float, float, float]
    res: Tuple[float, float]

    @property
    def is_geographic(self) -> bool:
        crs = (self.crs or "").upper()
        return crs in ("EPSG:4326", "WGS84", "OGC:CRS84") or "4326" in crs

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
    flag: str = "good"             # good | partial_cloud | poor | missing
    cloud_fraction: float = 0.0
    notes: str = ""
    missing_fields: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flag": self.flag,
            "cloud_fraction": round(float(self.cloud_fraction), 4),
            "notes": self.notes,
            "missing_fields": list(self.missing_fields),
        }


@dataclass
class SceneMetadata:
    date: str
    scene_dir: str
    bands: Dict[str, BandInfo]
    raster: RasterMeta
    quality: SceneQuality = field(default_factory=SceneQuality)
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def band_names(self) -> List[str]:
        return list(self.bands.keys())

    @property
    def missing_optional(self) -> List[str]:
        return [b for b in OPTIONAL_BANDS if b not in self.bands]

    @property
    def has_core_bands(self) -> bool:
        return all(b in self.bands for b in CORE_BANDS)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "date": self.date,
            "scene_dir": self.scene_dir,
            "bands": {k: v.to_dict() for k, v in self.bands.items()},
            "band_names": self.band_names,
            "missing_optional": self.missing_optional,
            "has_core_bands": self.has_core_bands,
            "raster": self.raster.to_dict(),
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
    bands_by_scene: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "root": self.root,
            "synthetic": self.synthetic,
            "scene_count": self.scene_count,
            "field_count": self.field_count,
            "description": self.description,
            "bands_by_scene": self.bands_by_scene,
        }
