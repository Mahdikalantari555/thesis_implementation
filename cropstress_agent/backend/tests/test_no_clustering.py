"""Architectural guard: no clustering and no fabricated labels anywhere.

The detection/labeling pipeline must stay clustering-free (source-request
§4.1) and no code path may convert anomaly scores into ground-truth class
labels (§4.2, §9). This test scans the backend sources as a regression
guard so neither can be reintroduced silently.
"""
from __future__ import annotations

import re
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"

SCAN_DIRS = ("detection", "science", "annotations", "weather", "api", "providers")

CLUSTERING_TOKENS = (
    "KMeans",
    "MiniBatchKMeans",
    "DBSCAN",
    "OPTICS",
    "AgglomerativeClustering",
    "GaussianMixture",
    "Birch",
    "MeanShift",
    "SpectralClustering",
    "cluster_labels",
    "cluster_to_class",
)

# Quoted label tokens would indicate a fabricated ground-truth class in code
# (comments/docs mentioning the prohibition are fine).
FABRICATED_LABEL_RE = re.compile(
    r"[\"'](healthy|low_stress|high_stress|water_stress|salinity_stress|nutrient_deficiency)[\"']"
)


def _sources():
    for d in SCAN_DIRS:
        for path in sorted((APP / d).rglob("*.py")):
            yield path


def test_no_clustering_algorithms_in_pipeline_sources():
    offenders = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        for token in CLUSTERING_TOKENS:
            if token in text:
                offenders.append(f"{path.relative_to(APP)}: {token}")
    assert not offenders, "clustering must not be used in detection/labeling: " + "; ".join(offenders)


def test_no_fabricated_ground_truth_label_literals():
    offenders = []
    for path in _sources():
        text = path.read_text(encoding="utf-8")
        for m in FABRICATED_LABEL_RE.finditer(text):
            offenders.append(f"{path.relative_to(APP)}:{text[:m.start()].count(chr(10)) + 1}: {m.group(0)}")
    assert not offenders, "fabricated label literals found: " + "; ".join(offenders)


def test_detection_methods_are_unsupervised_statistics_only():
    from app.detection.models import METHOD_NAMES

    assert set(METHOD_NAMES) == {
        "robust_zscore",
        "isolation_forest",
        "local_outlier_factor",
        "robust_mahalanobis",
        "temporal_deviation",
        "spatial_deviation",
    }


def test_anomaly_types_never_include_causal_diagnoses():
    from app.detection.models import ANOMALY_TYPES

    banned = {"water_stress", "salinity_stress", "nutrient_deficiency", "disease", "pest"}
    assert not (set(ANOMALY_TYPES) & banned)
