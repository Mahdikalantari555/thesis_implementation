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
OPTIONAL_BANDS: Tuple[str, ...] = (
    "swir1", "swir2", "ndvi", "savi", "ndmi", "ndwi", "evi", "msi", "lst", "qa",
)
KNOWN_BANDS: Tuple[str, ...] = CORE_BANDS + OPTIONAL_BANDS

# File stem -> band name (case-insensitive). Future GeoDataEngine layouts may
# add aliases here without touching any other module.
BAND_FILE_ALIASES: Dict[str, str] = {
    "blue": "blue", "b02": "blue", "sr_b2": "blue", "sr_band2": "blue",
    "green": "green", "b03": "green", "sr_b3": "green", "sr_band3": "green",
    "red": "red", "b04": "red", "sr_b4": "red", "sr_band4": "red",
    "nir": "nir", "b08": "nir", "nir08": "nir", "sr_b5": "nir", "sr_b8": "nir", "sr_band5": "nir",
    "swir1": "swir1", "swir16": "swir1", "b11": "swir1", "sr_b6": "swir1",
    "sr_b11": "swir1", "swir_1": "swir1", "sr_band6": "swir1",
    "swir2": "swir2", "swir22": "swir2", "b12": "swir2", "sr_b7": "swir2",
    "sr_b12": "swir2", "swir_2": "swir2", "sr_band7": "swir2",
    "ndvi": "ndvi", "evi": "evi", "ndmi": "ndmi", "nbr": "nbr",
    "savi": "savi", "ndwi": "ndwi", "msi": "msi", "optram": "optram",
    "lst": "lst", "temperature": "lst", "thermal": "lst", "lwir11": "lst",
    "st_b10": "lst", "st_band10": "lst",
    # QA bands: the primary validity mask per sensor (qa_pixel / scl / fmask).
    # Sentinel-2's qa60 (cirrus/cloud probability bits) is supplementary — it
    # keeps its own name and is never treated as the validity mask while scl
    # exists.
    "qa": "qa", "qa_pixel": "qa", "scl": "qa", "fmask": "qa", "cloud_mask": "qa",
    "qa60": "qa60",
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
    # None = infer from source dtype (integer DN -> apply scale/offset);
    # False = force application even for float sources; True = already
    # calibrated on disk (never rescale). See app.science.calibration.
    calibrated_on_disk: Optional[bool] = None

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
    flag: str = "unknown"          # clear | flagged | unknown (legacy flags may be read)
    cloud_fraction: Optional[float] = None
    notes: str = ""
    missing_fields: List[str] = field(default_factory=list)
    # QA decoding metadata: resolved convention, mask configuration, source
    # band, and (when computed) validity fractions. See app.science.qa.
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
    date: str
    scene_dir: str
    bands: Dict[str, BandInfo]
    # None for zarr-only GeoDataEngine scenes (declared bands, no readable
    # grid in this deployment); extra["read_error"] explains the limitation.
    raster: Optional[RasterMeta]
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
            # None for zarr-only scenes (declared bands, no readable grid);
            # extra.read_error explains why.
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
    bands_by_scene: Dict[str, List[str]] = field(default_factory=dict)
    # Per-date inferred satellite (GeoDataEngine archives mix sensors).
    satellites_by_scene: Dict[str, str] = field(default_factory=dict)
    # Product output folders found under products/ (GeoDataEngine indices).
    products: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "root": self.root,
            "synthetic": self.synthetic,
            "scene_count": self.scene_count,
            "field_count": self.field_count,
            "description": self.description,
            "bands_by_scene": self.bands_by_scene,
            "satellites_by_scene": self.satellites_by_scene,
            "products": self.products,
        }
