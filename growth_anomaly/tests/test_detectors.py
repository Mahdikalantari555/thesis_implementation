import sys
from pathlib import Path
PKG = Path("/home/mahdi/RS/Thesis/thesis_implementation/growth_anomaly")
sys.path.insert(0, str(PKG))
import numpy as np
import detectors

def test_detectors_fit_score():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200,6))
    for det in detectors.make_detectors(seed=42):
        det.fit(X[:150])
        s = det.score(X[150:])
        assert s.shape == (50,)
        assert np.all(np.isfinite(s))