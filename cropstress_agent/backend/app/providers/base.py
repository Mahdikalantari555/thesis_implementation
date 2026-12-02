"""GeoDataProvider contract.

Every data source (synthetic demo dataset or the real GeoData Engine) is
consumed through this interface. Implementations must:

* never assume all scenes contain identical bands,
* never silently combine misaligned rasters (raise ``RasterAlignmentError``),
* support window-based, lazy raster reading (no full-archive loads),
* report band/scene availability explicitly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Sequence, Tuple, Union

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

    # ------------------------------------------------------------------ #
    # Discovery
    # ------------------------------------------------------------------ #
    @abstractmethod
    def list_scenes(self) -> List[SceneMetadata]:
        """All discoverable scenes, ordered by acquisition date."""

    @abstractmethod
    def get_scene(self, date: str) -> SceneMetadata:
        """Scene metadata for ``date`` (YYYY-MM-DD). Raises SceneNotFoundError."""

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
    ) -> BandArray:
        """Read one band (optionally a pixel window) as normalized float64.

        Scale/offset are applied and nodata pixels become NaN.
        """

    def read_stack(
        self,
        date: str,
        bands: Sequence[str],
        window: Optional[Window] = None,
    ) -> Dict[str, BandArray]:
        """Read several bands. Missing optional bands are skipped silently,
        missing core bands raise ``BandNotFoundError``."""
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
        """Map geographic bounds to a pixel window on the scene grid.

        Returns None when the bounds do not intersect the raster.
        Handles CRS conversion when the raster is not geographic.
        """

    @abstractmethod
    def validate_alignment(self, date: str) -> AlignmentReport:
        """Verify all bands of a scene share crs/transform/dimensions."""

    # ------------------------------------------------------------------ #
    # Convenience
    # ------------------------------------------------------------------ #
    def scene_dates(self) -> List[str]:
        return [s.date for s in self.list_scenes()]

    def has_band(self, date: str, band: str) -> bool:
        return band in self.get_scene(date).bands

    def raster_meta(self, date: str) -> RasterMeta:
        return self.get_scene(date).raster

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{self.__class__.__name__} name={self.name!r}>"
