"""Unsupervised anomaly detection package (CPU-friendly, deterministic)."""

from .engine import AnomalyEngine
from .models import ANOMALY_TYPES, METHOD_NAMES, AnomalyRegion, DetectionResult, PatchFeatures

__all__ = [
    "AnomalyEngine",
    "AnomalyRegion",
    "DetectionResult",
    "PatchFeatures",
    "ANOMALY_TYPES",
    "METHOD_NAMES",
]
