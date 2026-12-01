"""Detectors: IsolationForest (main) + baselines."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.covariance import MinCovDet


class BaseDetector:
    name = "base"
    def fit(self, X):
        return self
    def score(self, X):
        raise NotImplementedError


class IsolationForestDetector(BaseDetector):
    name = "isolation_forest"
    def __init__(self, seed=42, n_estimators=100, contamination="auto"):
        self.seed = seed
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.model = None
    def fit(self, X):
        self.model = IsolationForest(n_estimators=self.n_estimators, contamination=self.contamination,
                                    random_state=self.seed, n_jobs=1)
        self.model.fit(X)
        return self
    def score(self, X):
        # higher = more anomalous
        return -self.model.score_samples(X)


class B0ZScoreDetector(BaseDetector):
    name = "b0_zscore"
    def __init__(self):
        self.mu = None; self.sd = None
    def fit(self, X):
        self.mu = np.nanmean(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.sd = np.where(self.sd < 1e-8, 1.0, self.sd)
        return self
    def score(self, X):
        z = np.abs((X - self.mu) / self.sd)
        return z.mean(axis=1)


class RobustMahalanobisDetector(BaseDetector):
    name = "robust_mahalanobis"
    def __init__(self, seed=42):
        self.seed = seed
        self.mcd = None
    def fit(self, X):
        self.mcd = MinCovDet(random_state=self.seed, support_fraction=None)
        self.mcd.fit(X)
        return self
    def score(self, X):
        try:
            md = self.mcd.mahalanobis(X)
        except Exception:
            # fallback compute
            cov_inv = np.linalg.pinv(self.mcd.covariance_)
            diff = X - self.mcd.location_
            md = np.sqrt(np.sum((diff @ cov_inv) * diff, axis=1))
        return md


class LOFDetector(BaseDetector):
    name = "lof"
    def __init__(self, n_neighbors=20):
        self.n_neighbors = n_neighbors
        self.model = None
    def fit(self, X):
        self.model = LocalOutlierFactor(n_neighbors=min(self.n_neighbors, len(X)-1),
                                       novelty=True, n_jobs=1)
        self.model.fit(X)
        return self
    def score(self, X):
        return -self.model.score_samples(X)


class OCSVMDetector(BaseDetector):
    name = "ocsvm"
    def __init__(self, seed=42):
        self.seed = seed
        self.model = None
    def fit(self, X):
        self.model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05)
        self.model.fit(X)
        return self
    def score(self, X):
        return -self.model.score_samples(X)


def make_detectors(seed=42):
    return [IsolationForestDetector(seed=seed), B0ZScoreDetector(),
            RobustMahalanobisDetector(seed=seed), LOFDetector(), OCSVMDetector(seed=seed)]