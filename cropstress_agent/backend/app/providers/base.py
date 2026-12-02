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
        record: Optional[dict] = None,
    ) -> BandArray:
        """Read one band (optionally a pixel window) as normalized float64.

        Scale/offset are applied exactly once (only to unscaled digital
        numbers) and nodata pixels become NaN. When ``record`` is given it is
        filled in-place with the calibration/provenance record of this read
        (see :mod:`app.science.calibration`).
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
    # QA validity (sensor-aware; no QA band => validity provenance unknown)
    # ------------------------------------------------------------------ #
    def qa_valid_mask(self, date: str, window: Optional[Window] = None) -> np.ndarray:
        """Boolean mask of scientifically valid observations for a scene.

        Implementations decode the scene's QA band with the resolved
        convention (bitwise for Landsat C2 QA_PIXEL, class-based for
        categorical conventions). The default returns an unmasked array for
        compatibility with non-temporal consumers; it is *not* evidence that
        observations are clear. ``qa_summary`` records that state as unknown,
        and temporal scoring must exclude it.
        """
        scene = self.get_scene(date)
        if window is not None:
            shape = (int(window[2]), int(window[3]))
        else:
            shape = (scene.raster.height, scene.raster.width)
        return np.ones(shape, dtype=bool)

    def qa_metadata(self, date: str) -> Dict[str, object]:
        """Resolved QA convention + mask configuration for a scene."""
        return {"convention": "none", "config": None, "band": None}

    def qa_summary(self, date: str, window: Optional[Window] = None) -> Dict[str, object]:
        """QA decision record including temporal-validity provenance."""
        return {
            **self.qa_metadata(date),
            "valid_fraction": None,
            "cloud_fraction": None,
            "cloud_fraction_source": None,
            "temporal_validity": "unknown",
            "reason": "QA information unavailable",
        }

    def qa_water_mask(self, date: str, window: Optional[Window] = None) -> np.ndarray:
        """Boolean mask of water observations (convention-aware; default False)."""
        scene = self.get_scene(date)
        if window is not None:
            shape = (int(window[2]), int(window[3]))
        else:
            shape = (scene.raster.height, scene.raster.width)
        return np.zeros(shape, dtype=bool)

    # ------------------------------------------------------------------ #
    # Pixel geometry (affine-correct, never bounds interpolation)
    # ------------------------------------------------------------------ #
    def pixel_from_lonlat(self, date: str, lon: float, lat: float) -> Optional[Tuple[int, int]]:
        """Exact (row, col) of the pixel containing a lon/lat point.

        Uses the inverse affine transform (with CRS reprojection when the
        scene grid is projected). Returns None when outside the scene.
        """
        from ..science.spatial import lonlat_to_pixel, pixel_in_bounds

        scene = self.get_scene(date)
        row, col = lonlat_to_pixel(scene.raster.transform, scene.raster.crs, lon, lat)
        if not pixel_in_bounds(row, col, scene.raster.height, scene.raster.width):
            return None
        return (row, col)

    def pixel_lonlat(self, date: str, row: int, col: int) -> Tuple[float, float]:
        """Lon/lat of a pixel center via the true affine transform."""
        from ..science.spatial import pixel_to_lonlat

        scene = self.get_scene(date)
        return pixel_to_lonlat(scene.raster.transform, scene.raster.crs, row, col)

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
