"""Typed models for unsupervised anomaly detection results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

# Canonical anomaly classes. Detection NEVER attributes causes (water stress,
# salinity, disease, phenological phase, ...) — classification describes the
# statistic only. ``temporal_growth_anomaly`` is accepted solely as a legacy
# alias when old caches/reports are read.
NDVI_TREND_DEVIATION = "ndvi_trend_deviation"
ANOMALY_TYPE_ALIASES = {
    "temporal_growth_anomaly": NDVI_TREND_DEVIATION,
}
ANOMALY_TYPES = (
    "spectral_anomaly",
    NDVI_TREND_DEVIATION,
    "spatial_anomaly",
    "persistent_anomaly",
    "uncertain_observation",
)


def canonical_anomaly_type(value: str) -> str:
    """Map deprecated report/cache names to their canonical statistic name."""
    return ANOMALY_TYPE_ALIASES.get(value, value)


def deprecated_aliases_for(value: str) -> List[str]:
    canonical = canonical_anomaly_type(value)
    return [alias for alias, target in ANOMALY_TYPE_ALIASES.items() if target == canonical]


TREND_SELECTION_DISCLOSURE = (
    "Track slopes are fitted after anomaly detection, only within already-flagged "
    "regions; they are descriptive post-selection statistics, not field-wide trend "
    "or phenological-phase estimates."
)


METHOD_NAMES = (
    "robust_zscore",
    "isolation_forest",
    "local_outlier_factor",
    "robust_mahalanobis",
    "temporal_deviation",
    "spatial_deviation",
)


@dataclass
class PatchFeatures:
    """Patch-level feature matrix for one scene (or one field subset)."""

    date: str
    patch_size: int
    grid_shape: tuple            # (rows, cols) of patches
    feature_names: List[str]
    X: np.ndarray                # (P, F) float, NaN allowed
    patch_rc: np.ndarray         # (P, 2) patch row/col
    valid: np.ndarray            # (P,) bool — enough valid pixels
    field_id: Optional[str] = None

    @property
    def n_patches(self) -> int:
        return int(self.X.shape[0])


@dataclass
class DetectionResult:
    """Per-scene detection output on the patch grid."""

    date: str
    mode: str                    # ensemble | spectral | temporal | spatial
    field_id: Optional[str]
    patch_size: int
    grid_shape: tuple
    feature_names: List[str]
    method_scores: Dict[str, np.ndarray]   # raw per-method scores (P,)
    method_ranks: Dict[str, np.ndarray]    # percentile ranks in [0,1] (P,)
    ensemble: np.ndarray         # (P,) mean rank over all methods
    support: np.ndarray          # (P,) mean rank over agreeing methods (>= floor)
    agreement: np.ndarray        # (P,) #methods with rank >= rank floor
    flag: np.ndarray             # (P,) bool
    valid: np.ndarray            # (P,) bool
    patch_rc: np.ndarray         # (P,2)
    threshold: float
    min_agreement: int
    # Per score channel, record the estimator/fallback that actually produced
    # the values. This is export provenance, not a user-facing method label.
    method_provenance: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def grid_2d(self, values: np.ndarray) -> np.ndarray:
        g = np.zeros(self.grid_shape, dtype=np.float64)
        rows, cols = self.patch_rc[:, 0], self.patch_rc[:, 1]
        g[rows, cols] = values
        return g

    def flag_grid(self) -> np.ndarray:
        return self.grid_2d(self.flag.astype(np.float64)) > 0.5

    def ensemble_grid(self) -> np.ndarray:
        return self.grid_2d(self.ensemble)

    def summary(self) -> Dict[str, Any]:
        n_flag = int(self.flag.sum())
        return {
            "date": self.date,
            "mode": self.mode,
            "field_id": self.field_id,
            "n_patches": int(self.valid.sum()),
            "n_flagged_patches": n_flag,
            "flagged_fraction": round(n_flag / max(1, int(self.valid.sum())), 5),
            "threshold": self.threshold,
            "min_agreement": self.min_agreement,
            "methods": list(self.method_scores.keys()),
            "method_provenance": self.method_provenance,
            "features": list(self.feature_names),
        }


@dataclass
class AnomalyRegion:
    """A spatially connected anomaly region (region aggregation output)."""

    id: str
    date: str
    anomaly_type: str
    score: float
    confidence: float
    geometry: Dict[str, Any]                 # GeoJSON Polygon (EPSG:4326)
    centroid: List[float]                    # [lon, lat]
    area_ha: float
    field_id: Optional[str] = None
    methods: List[str] = field(default_factory=list)
    method_agreement: int = 0
    persistence: float = 0.0
    track_id: Optional[str] = None
    first_seen: Optional[str] = None
    last_seen: Optional[str] = None
    n_dates: int = 1
    stats: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        canonical_type = canonical_anomaly_type(self.anomaly_type)
        return {
            "id": self.id,
            "date": self.date,
            "anomaly_type": canonical_type,
            "deprecated_anomaly_type_aliases": deprecated_aliases_for(canonical_type),
            "score": round(float(self.score), 4),
            "confidence": round(float(self.confidence), 4),
            "geometry": self.geometry,
            "centroid": [round(float(self.centroid[0]), 6), round(float(self.centroid[1]), 6)],
            "area_ha": round(float(self.area_ha), 2),
            "field_id": self.field_id,
            "methods": list(self.methods),
            "method_agreement": int(self.method_agreement),
            "persistence": round(float(self.persistence), 3),
            "track_id": self.track_id,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "n_dates": int(self.n_dates),
            "trend_selection_disclosure": (
                TREND_SELECTION_DISCLOSURE if self.track_id is not None else None
            ),
            "stats": self.stats,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AnomalyRegion":
        return cls(
            id=d["id"],
            date=d["date"],
            anomaly_type=canonical_anomaly_type(d["anomaly_type"]),
            score=float(d["score"]),
            confidence=float(d["confidence"]),
            geometry=d["geometry"],
            centroid=list(d["centroid"]),
            area_ha=float(d["area_ha"]),
            field_id=d.get("field_id"),
            methods=list(d.get("methods", [])),
            method_agreement=int(d.get("method_agreement", 0)),
            persistence=float(d.get("persistence", 0.0)),
            track_id=d.get("track_id"),
            first_seen=d.get("first_seen"),
            last_seen=d.get("last_seen"),
            n_dates=int(d.get("n_dates", 1)),
            stats=dict(d.get("stats", {})),
            notes=d.get("notes", ""),
        )


@dataclass
class Tracklet:
    """A region track across acquisition dates (temporal persistence)."""

    track_id: str
    field_id: Optional[str]
    dates: List[str]
    anomaly_type: str
    best_region: Dict[str, Any]

    @property
    def persistence(self) -> float:
        return 0.0  # filled by the engine (needs total date count)

    def to_dict(self, total_dates: int) -> Dict[str, Any]:
        canonical_type = canonical_anomaly_type(self.anomaly_type)
        return {
            "track_id": self.track_id,
            "field_id": self.field_id,
            "dates": list(self.dates),
            "first_seen": min(self.dates) if self.dates else None,
            "last_seen": max(self.dates) if self.dates else None,
            "n_dates": len(self.dates),
            "persistence": round(len(self.dates) / max(1, total_dates), 3),
            "anomaly_type": canonical_type,
            "deprecated_anomaly_type_aliases": deprecated_aliases_for(canonical_type),
            "trend_selection_disclosure": TREND_SELECTION_DISCLOSURE,
            "best_region": self.best_region,
        }
