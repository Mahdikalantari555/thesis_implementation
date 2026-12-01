"""Minimal visualization helpers (optional)."""
from __future__ import annotations

import numpy as np


def save_score_histogram(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure()
    plt.hist(scores, bins=40)
    plt.xlabel("anomaly score"); plt.ylabel("count")
    plt.tight_layout(); plt.savefig(path); plt.close()