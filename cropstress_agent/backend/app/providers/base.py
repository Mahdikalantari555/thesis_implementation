"""GeoDataProvider contract.

Every data source (synthetic demo dataset, GeoDataEngine / MPC HLS+S1 archive,
or unconfigured state) is consumed through this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models import (
    AlignmentReport,
    BandInfo,
    FieldInfo,
    ProviderInfo,
    RasterMeta,
    SceneMetadata,
)

# Window in pixel space: (row_off, col_off, height, width)
Window = Tuple[int, int, int, int]
# Geographic bounds: (west, south, east, north) in EPSG:4326
LonLatBounds = Tuple[float, float, float, float]

BandArray = np.ndarray  # float64 with NaN for nodata, scale/offset applied


class ProviderError(Exception):
    """Base class for data-provider failures."""


class SceneNotFoundError(ProviderError):
    pass


class BandNotFoundError(ProviderError):
    pass


class RasterAlignmentError(ProviderError):
    """Rasters were misaligned — refusing to combine them."""


class GeoDataProvider(ABC):
    """Abstract data provider."""

    name: str = "abstract"
    is_synthetic: bool = False
    is_configured: bool = True

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #
    @abstractmethod
    def list_scenes(self) -> List[SceneMetadata]:
        """All discoverable scenes, ordered by acquisition date / scene key."""

    @abstractmethod
    def get_scene(self, date: str) -> SceneMetadata:
        """Scene metadata for ``date`` / scene key. Raises SceneNotFoundError."""

    @abstractmethod
    def list_fields(self) -> List[FieldInfo]:
        """Agricultural field boundaries."""

    @abstractmethod
    def get_field(self, field_id: str) -> FieldInfo:
        """Single field. Raises KeyError when unknown."""

    @abstractmethod
    def provider_info(self) -> ProviderInfo:
        """Human/UI facing description of the provider."""

    # ------------------------------------------------------------------ #
    # Raster access (lazy + windowed)
    # ------------------------------------------------------------------ #
    @abstractmethod
    def read_band(
        self,
        date: str,
        band: str,
        window: Optional[Window] = None,
        record: Optional[dict] = None,
    ) -> BandArray:
        """Read one band (optionally a pixel window) as normalized float64."""

    def read_stack(
        self,
        date: str,
        bands: Sequence[str],
        window: Optional[Window] = None,
    ) -> Dict[str, BandArray]:
        out: Dict[str, BandArray] = {}
        scene = self.get_scene(date)
        for band in bands:
            if band not in scene.bands:
                if band in ("blue", "green", "red", "nir"):
                    raise BandNotFoundError(
                        f"Scene {date} is missing required band '{band}'"
                    )
                continue
            out[band] = self.read_band(date, band, window=window)
        return out

    def read_bands(
        self,
        date: str,
        bands: Sequence[str],
        window: Optional[Window] = None,
        records: Optional[Dict[str, dict]] = None,
        max_workers: Optional[int] = None,
    ) -> Dict[str, BandArray]:
        """Read multiple bands for a single ``(date, window)``.

        Subclasses (such as ``GeoDataEngineAdapter``) override this to read each
        physical source TIFF only once and compute derived indices in memory.
        Callers that are already parallelizing across dates may pass
        ``max_workers=1`` to prevent nested thread pools.
        Missing bands are skipped cleanly rather than raising.
        """
        out: Dict[str, BandArray] = {}
        scene = self.get_scene(date)
        for band in bands:
            if band not in scene.bands:
                continue
            rec: Dict[str, object] = {}
            try:
                arr = self.read_band(date, band, window=window, record=rec)
            except ProviderError:
                continue
            out[band] = arr
            if records is not None:
                records[band] = rec
        return out

    def available_bands(self, date: str) -> List[str]:
        return self.get_scene(date).band_names

    # ------------------------------------------------------------------ #
    # Geometry helpers
    # ------------------------------------------------------------------ #
    @abstractmethod
    def field_mask(self, date: str) -> np.ndarray:
        """Rasterized field indices for the scene grid (0 = background)."""

    @abstractmethod
    def window_from_lonlat(self, date: str, bounds: LonLatBounds) -> Optional[Window]:
        """Map geographic bounds to a pixel window on the scene grid."""

    @abstractmethod
    def validate_alignment(self, date: str) -> AlignmentReport:
        """Verify all bands of a scene share crs/transform/dimensions."""

    # ------------------------------------------------------------------ #
    # QA validity
    # ------------------------------------------------------------------ #
    def qa_valid_mask(
        self,
        date: str,
        window: Optional[Window] = None,
        qa_filter_mode: Optional[str] = None,
    ) -> np.ndarray:
        scene = self.get_scene(date)
        if window is not None:
            shape = (int(window[2]), int(window[3]))
        elif scene.raster is not None:
            shape = (scene.raster.height, scene.raster.width)
        else:
            raise ProviderError(f"Scene {date} has no readable raster grid")
        return np.ones(shape, dtype=bool)

    def qa_metadata(self, date: str) -> Dict[str, object]:
        return {"convention": "none", "config": None, "band": None}

    def qa_summary(
        self,
        date: str,
        window: Optional[Window] = None,
        qa_filter_mode: Optional[str] = None,
    ) -> Dict[str, object]:
        return {
            **self.qa_metadata(date),
            "valid_fraction": None,
            "cloud_fraction": None,
            "cloud_fraction_source": None,
            "temporal_validity": "unknown",
            "reason": "QA information unavailable",
        }

    def qa_water_mask(self, date: str, window: Optional[Window] = None) -> np.ndarray:
        scene = self.get_scene(date)
        if window is not None:
            shape = (int(window[2]), int(window[3]))
        elif scene.raster is not None:
            shape = (scene.raster.height, scene.raster.width)
        else:
            raise ProviderError(f"Scene {date} has no readable raster grid")
        return np.zeros(shape, dtype=bool)

    # ------------------------------------------------------------------ #
    # Pixel geometry
    # ------------------------------------------------------------------ #
    def pixel_from_lonlat(self, date: str, lon: float, lat: float) -> Optional[Tuple[int, int]]:
        from ..science.spatial import lonlat_to_pixel, pixel_in_bounds

        scene = self.get_scene(date)
        if scene.raster is None:
            raise ProviderError(f"Scene {date} has no readable raster grid")
        row, col = lonlat_to_pixel(scene.raster.transform, scene.raster.crs, lon, lat)
        if not pixel_in_bounds(row, col, scene.raster.height, scene.raster.width):
            return None
        return (row, col)

    def pixel_lonlat(self, date: str, row: int, col: int) -> Tuple[float, float]:
        from ..science.spatial import pixel_to_lonlat

        scene = self.get_scene(date)
        if scene.raster is None:
            raise ProviderError(f"Scene {date} has no readable raster grid")
        return pixel_to_lonlat(scene.raster.transform, scene.raster.crs, row, col)

    # ------------------------------------------------------------------ #
    # Convenience
    # ------------------------------------------------------------------ #
    def scene_dates(self) -> List[str]:
        return [s.date for s in self.list_scenes()]

    def has_band(self, date: str, band: str) -> bool:
        return band in self.get_scene(date).bands

    def raster_meta(self, date: str) -> Optional[RasterMeta]:
        return self.get_scene(date).raster

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{self.__class__.__name__} name={self.name!r} configured={self.is_configured}>"
