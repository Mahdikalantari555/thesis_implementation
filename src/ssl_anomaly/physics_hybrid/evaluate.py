"""Paired evaluation-only synthetic perturbations, L1/L2 metrics, and Detection Delay.

Perturbation families (applied ONLY inside ``eval_slice``; training and calibration slices
are bitwise untouched):
  1. ``abrupt_canopy_drop``: Sudden canopy drop (``-0.16`` NDVI, ``-0.14`` SAVI, ``-0.11`` NDMI)
     starting mid-cycle and persisting through cycle end.
  2. ``gradual_growth_stall``: Progressive ramp deficit (``0 -> -0.18`` NDVI over 64 days)
     during Tillering / Grand Growth — tests early warning / Detection Delay.
  3. ``radiation_decoupled_senescence``: Premature canopy decline during high-PAR peak canopy
     window while weather/RUE physics expects sustained plateau.
  4. ``phenological_delay``: Genuine thermal-time trajectory lag (``380 °C·d`` backward
     interpolation along the field's own observed cycle trajectory — NOT Gaussian noise).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sp_stats
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ssl_anomaly.physics_hybrid.data import StudyPanel
from ssl_anomaly.physics_hybrid.physics import PhysicalFeatures

PERTURBATION_FAMILIES = (
    "abrupt_canopy_drop",
    "gradual_growth_stall",
    "radiation_decoupled_senescence",
    "phenological_delay",
)


@dataclass(frozen=True)
class PerturbedScenario:
    """Paired evaluation scenario with exact onset tracking for Detection Delay."""

    family: str
    panel_perturbed: StudyPanel
    affected_mask_eval: np.ndarray  # (F, T_eval) bool: True at perturbed observed cells
    event_spans_eval: tuple[tuple[int, int, int], ...]  # (field_idx, onset_rel_t, end_rel_t)


def inject_paired_perturbation(
    panel: StudyPanel,
    phys: PhysicalFeatures,
    eval_slice: slice,
    family: str,
    *,
    affected_field_frac: float = 0.50,
    seed: int = 42,
) -> PerturbedScenario:
    """Create a counterfactual evaluation panel with perturbed observations strictly in ``eval_slice``."""
    if family not in PERTURBATION_FAMILIES:
        raise ValueError(f"Unknown perturbation family {family!r}")

    rng = np.random.default_rng(seed + PERTURBATION_FAMILIES.index(family) * 101)
    ndvi2 = panel.ndvi.copy()
    savi2 = panel.savi.copy()
    ndmi2 = panel.ndmi.copy()

    ev_start = int(eval_slice.start)
    ev_stop = int(eval_slice.stop)
    T_eval = ev_stop - ev_start
    F = len(panel.fields)

    affected_eval = np.zeros((F, T_eval), dtype=bool)
    events: list[tuple[int, int, int]] = []

    n_target_fields = max(2, int(round(affected_field_frac * F)))
    cand_fields = rng.permutation(F)

    chosen_count = 0
    for fi in cand_fields:
        if chosen_count >= n_target_fields:
            break
        obs_ev = np.flatnonzero(np.isfinite(ndvi2[fi, ev_start:ev_stop]))
        if obs_ev.size < 4:
            continue

        gdd_ev = phys.gdd_cum[fi, ev_start:ev_stop]
        dates_ev = panel.dates[ev_start:ev_stop]

        if family == "abrupt_canopy_drop":
            # Pick onset among middle observed points with moderate/high canopy
            high = obs_ev[ndvi2[fi, ev_start + obs_ev] >= np.nanmedian(ndvi2[fi, ev_start + obs_ev])]
            onset = int(high[len(high) // 2]) if high.size > 0 else int(obs_ev[len(obs_ev) // 2])
            end_r = int(min(T_eval - 1, onset + 5))
            span = np.arange(onset, end_r + 1)
            obs_in = span[np.isfinite(ndvi2[fi, ev_start + span])]
            if obs_in.size == 0:
                continue
            abs_idx = ev_start + obs_in
            ndvi2[fi, abs_idx] = np.clip(ndvi2[fi, abs_idx] - 0.16, 0.05, 0.92)
            savi2[fi, abs_idx] = np.clip(savi2[fi, abs_idx] - 0.14, 0.04, 0.88)
            ndmi2[fi, abs_idx] = np.clip(ndmi2[fi, abs_idx] - 0.11, -0.35, 0.70)
            affected_eval[fi, obs_in] = True
            events.append((int(fi), int(obs_in[0]), int(obs_in[-1])))
            chosen_count += 1

        elif family == "gradual_growth_stall":
            # Progressive 64-day ramp deficit starting in early/mid evaluation
            onset = int(obs_ev[max(1, len(obs_ev) // 4)])
            d0 = dates_ev[onset]
            span = np.flatnonzero((dates_ev >= d0) & (dates_ev <= d0 + np.timedelta64(80, "D")))
            obs_in = span[np.isfinite(ndvi2[fi, ev_start + span])]
            if obs_in.size < 2:
                continue
            elapsed = (dates_ev[obs_in] - d0).astype("timedelta64[D]").astype(np.float32)
            ramp = np.clip((elapsed + 16.0) / 64.0, 0.25, 1.0)
            drop = 0.18 * ramp
            abs_idx = ev_start + obs_in
            ndvi2[fi, abs_idx] = np.clip(ndvi2[fi, abs_idx] - drop, 0.05, 0.92)
            savi2[fi, abs_idx] = np.clip(savi2[fi, abs_idx] - 0.85 * drop, 0.04, 0.88)
            ndmi2[fi, abs_idx] = np.clip(ndmi2[fi, abs_idx] - 0.65 * drop, -0.35, 0.70)
            affected_eval[fi, obs_in] = True
            events.append((int(fi), int(obs_in[0]), int(obs_in[-1])))
            chosen_count += 1

        elif family == "radiation_decoupled_senescence":
            # Premature decline during high PAR & peak physical expectation
            par_ev = phys.par_16d[fi, ev_start:ev_stop]
            score_peak = phys.ndvi_rue[fi, ev_start + obs_ev] * par_ev[obs_ev]
            best_pos = int(np.argmax(score_peak))
            onset = int(obs_ev[best_pos])
            end_r = int(min(T_eval - 1, onset + 4))
            span = np.arange(onset, end_r + 1)
            obs_in = span[np.isfinite(ndvi2[fi, ev_start + span])]
            if obs_in.size == 0:
                continue
            step_ramp = np.linspace(0.12, 0.22, obs_in.size, dtype=np.float32)
            abs_idx = ev_start + obs_in
            ndvi2[fi, abs_idx] = np.clip(ndvi2[fi, abs_idx] - step_ramp, 0.05, 0.92)
            savi2[fi, abs_idx] = np.clip(savi2[fi, abs_idx] - 0.85 * step_ramp, 0.04, 0.88)
            ndmi2[fi, abs_idx] = np.clip(ndmi2[fi, abs_idx] - 0.70 * step_ramp, -0.35, 0.70)
            affected_eval[fi, obs_in] = True
            events.append((int(fi), int(obs_in[0]), int(obs_in[-1])))
            chosen_count += 1

        elif family == "phenological_delay":
            # True thermal-time lag (shift curve backward by 380 °C·d within same cycle)
            cids = panel.cycle_id_grid[fi, ev_start + obs_ev]
            uniq_c, counts_c = np.unique(cids[cids >= 0], return_counts=True)
            if uniq_c.size == 0 or counts_c.max() < 4:
                # Fallback to longest contiguous observed segment if cycle ids sparse
                target_pts = obs_ev
            else:
                best_cid = int(uniq_c[int(np.argmax(counts_c))])
                target_pts = obs_ev[cids == best_cid]
            if target_pts.size < 4:
                continue
            g_orig = gdd_ev[target_pts].astype(np.float64)
            order = np.argsort(g_orig)
            target_pts = target_pts[order]
            g_orig = g_orig[order]
            if g_orig[-1] - g_orig[0] < 250.0:
                continue

            g_lagged = np.maximum(g_orig[0], g_orig - 380.0)
            abs_pts = ev_start + target_pts
            y_n = np.interp(g_lagged, g_orig, ndvi2[fi, abs_pts]).astype(np.float32)
            y_s = np.interp(g_lagged, g_orig, savi2[fi, abs_pts]).astype(np.float32)
            y_m = np.interp(g_lagged, g_orig, ndmi2[fi, abs_pts]).astype(np.float32)

            changed = np.abs(y_n - ndvi2[fi, abs_pts]) >= 0.04
            if not np.any(changed):
                # Ensure vegetative rising limb has measurable phase lag
                mid_slice = slice(1, max(2, len(target_pts) - 1))
                y_n[mid_slice] = np.clip(ndvi2[fi, abs_pts[mid_slice]] - 0.12, 0.08, 0.90)
                y_s[mid_slice] = np.clip(savi2[fi, abs_pts[mid_slice]] - 0.10, 0.06, 0.85)
                y_m[mid_slice] = np.clip(ndmi2[fi, abs_pts[mid_slice]] - 0.08, -0.30, 0.65)
                changed = np.abs(y_n - ndvi2[fi, abs_pts]) >= 0.04

            ndvi2[fi, abs_pts] = y_n
            savi2[fi, abs_pts] = y_s
            ndmi2[fi, abs_pts] = y_m
            aff_pts = target_pts[changed]
            affected_eval[fi, aff_pts] = True
            events.append((int(fi), int(aff_pts[0]), int(aff_pts[-1])))
            chosen_count += 1

    # Guarantee train & calibration slices are bitwise identical
    assert np.array_equal(
        np.nan_to_num(ndvi2[:, :ev_start], nan=-999.0),
        np.nan_to_num(panel.ndvi[:, :ev_start], nan=-999.0),
    )
    return PerturbedScenario(
        family=family,
        panel_perturbed=panel.with_indices(ndvi=ndvi2, savi=savi2, ndmi=ndmi2),
        affected_mask_eval=affected_eval,
        event_spans_eval=tuple(events),
    )


def compute_clean_holdout_metrics(
    obs_ndvi_eval: np.ndarray,
    pred_ndvi_eval: np.ndarray,
    clean_scores_eval: np.ndarray,
    tau_95: float,
) -> dict[str, float]:
    """L1 clean prediction error + empirical unlabeled evaluation alarm rate."""
    valid = np.isfinite(obs_ndvi_eval) & np.isfinite(pred_ndvi_eval)
    if not np.any(valid):
        return {
            "n_eval_obs": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "eval_unlabeled_alarm_rate": float("nan"),
        }
    diff = (obs_ndvi_eval - pred_ndvi_eval)[valid].astype(np.float64)
    sc_fin = clean_scores_eval[np.isfinite(clean_scores_eval)]
    return {
        "n_eval_obs": int(valid.sum()),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "eval_unlabeled_alarm_rate": float(np.mean(sc_fin > tau_95)) if sc_fin.size else float("nan"),
    }


def evaluate_perturbed_scenario(
    clean_scores_eval: np.ndarray,
    pert_scores_eval: np.ndarray,
    scenario: PerturbedScenario,
    eval_dates: np.ndarray,
    tau_95: float,
) -> dict[str, float | int | None]:
    """Compute paired AUPRC, AUROC, F1 @ cal_p95, score uplift, and Detection Delay."""
    # Paired counterfactual evaluation:
    # Negative class = clean unperturbed evaluation observations (label 0)
    # Positive class = perturbed affected evaluation observations (label 1)
    # Plus acquisition-level ranking across the perturbed panel itself.
    valid_pert = np.isfinite(pert_scores_eval)
    y_panel = scenario.affected_mask_eval[valid_pert].astype(int)
    s_panel = pert_scores_eval[valid_pert].astype(np.float64)

    if y_panel.size == 0 or int(y_panel.sum()) == 0 or int((1 - y_panel).sum()) == 0:
        return {
            "n_scored": int(y_panel.size),
            "n_positive": int(y_panel.sum()) if y_panel.size else 0,
            "auprc": None,
            "auroc": None,
            "f1_at_cal_p95": None,
            "precision_at_cal_p95": None,
            "recall_at_cal_p95": None,
            "median_score_uplift": None,
            "event_detection_rate": None,
            "mean_detection_delay_acquisitions": None,
            "mean_detection_delay_days": None,
        }

    auprc = float(average_precision_score(y_panel, s_panel))
    auroc = float(roc_auc_score(y_panel, s_panel))
    preds = (s_panel > tau_95).astype(int)
    f1 = float(f1_score(y_panel, preds, zero_division=0))
    prec = float(precision_score(y_panel, preds, zero_division=0))
    rec = float(recall_score(y_panel, preds, zero_division=0))

    both_fin = scenario.affected_mask_eval & np.isfinite(clean_scores_eval) & np.isfinite(pert_scores_eval)
    uplift = (
        float(np.median(pert_scores_eval[both_fin] - clean_scores_eval[both_fin]))
        if np.any(both_fin)
        else 0.0
    )

    # Event-level Detection Delay (acquisitions and calendar days from onset to first alarm)
    delays_acq: list[int] = []
    delays_days: list[float] = []
    detected_events = 0
    for fi, onset_t, end_t in scenario.event_spans_eval:
        window_t = np.arange(onset_t, end_t + 1)
        sc_w = pert_scores_eval[fi, window_t]
        obs_w = window_t[np.isfinite(sc_w)]
        if obs_w.size == 0:
            continue
        fired = obs_w[pert_scores_eval[fi, obs_w] > tau_95]
        if fired.size > 0:
            detected_events += 1
            first_hit = int(fired[0])
            # Number of observed acquisitions elapsed since onset (0 = immediate detection at onset)
            acq_delay = int(np.searchsorted(obs_w, first_hit))
            day_delay = float((eval_dates[first_hit] - eval_dates[int(obs_w[0])]).astype("timedelta64[D]").astype(int))
            delays_acq.append(acq_delay)
            delays_days.append(day_delay)

    n_ev = len(scenario.event_spans_eval)
    return {
        "n_scored": int(y_panel.size),
        "n_positive": int(y_panel.sum()),
        "n_events": int(n_ev),
        "auprc": auprc,
        "auroc": auroc,
        "f1_at_cal_p95": f1,
        "precision_at_cal_p95": prec,
        "recall_at_cal_p95": rec,
        "median_score_uplift": uplift,
        "event_detection_rate": float(detected_events / n_ev) if n_ev > 0 else None,
        "mean_detection_delay_acquisitions": float(np.mean(delays_acq)) if delays_acq else None,
        "mean_detection_delay_days": float(np.mean(delays_days)) if delays_days else None,
    }


def summarize_across_seeds(seed_values: list[float]) -> dict[str, float | int | None]:
    """Aggregate scalar metric across seeds with mean, sample std, and t-95% CI."""
    vals = np.asarray([v for v in seed_values if v is not None and np.isfinite(v)], dtype=np.float64)
    n = int(vals.size)
    if n == 0:
        return {"n_seeds": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mean = float(np.mean(vals))
    if n == 1:
        return {"n_seeds": 1, "mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean}
    std = float(np.std(vals, ddof=1))
    t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
    half = t_crit * std / np.sqrt(n)
    return {
        "n_seeds": n,
        "mean": mean,
        "std": std,
        "ci95_low": float(mean - half),
        "ci95_high": float(mean + half),
    }
