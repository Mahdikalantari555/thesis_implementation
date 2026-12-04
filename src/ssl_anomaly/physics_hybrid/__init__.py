"""Isolated Physics-Guided Hybrid Neural Network study for sugarcane growth anomaly detection.

Combines a process-based daily Radiation Use Efficiency (RUE) canopy growth trajectory
(Branch A: GDD thermal time + fPAR * PAR + cardinal temperature + VPD + thermal senescence)
with a lightweight physics-guided residual GRU (Branch B) under both strictly causal
and retrospective protocols, capped at validation rung L2 without ground-truth stress labels.
"""

from __future__ import annotations

PROTOCOLS = ("causal", "retrospective")
DEFAULT_SEEDS = (13, 42, 2026)

__all__ = ["DEFAULT_SEEDS", "PROTOCOLS"]
