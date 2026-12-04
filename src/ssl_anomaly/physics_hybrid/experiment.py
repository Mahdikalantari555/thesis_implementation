"""Experiment orchestrator for the E1–E5 Physics-Guided Hybrid Growth Anomaly Study."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from tqdm import tqdm

from ssl_anomaly.physics_hybrid.data import ChronologicalSplit, StudyPanel
from ssl_anomaly.physics_hybrid.evaluate import (
    PERTURBATION_FAMILIES,
    PerturbedScenario,
    compute_clean_holdout_metrics,
    evaluate_perturbed_scenario,
    inject_paired_perturbation,
    summarize_across_seeds,
)
from ssl_anomaly.physics_hybrid.models import (
    PhysicsLossWeights,
    fit_feature_norm_stats,
    fit_random_init_control,
    predict_neural_arm,
    predict_random_init_control,
    prepare_sequence_inputs,
    train_neural_arm,
)
from ssl_anomaly.physics_hybrid.physics import (
    PhysicalFeatures,
    PiecewiseGDDParams,
    RUEParams,
    compute_physical_features,
    fit_rue_model,
)
from ssl_anomaly.physics_hybrid.scoring import (
    ClimatologyBaseline,
    GDDPhaseBaseline,
    StageSigmaCalibrator,
    aggregate_field_scores,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True)
            .strip()
        )
    except Exception:
        return "unknown"


def _rss_mib() -> float:
    return float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _config_fingerprint(panel: StudyPanel, split: ChronologicalSplit, settings: dict[str, Any]) -> str:
    core = {
        "data_source": panel.provenance["data_source"],
        "fields": [int(f) for f in panel.fields],
        "dates": [str(d) for d in panel.dates],
        "split": [split.train_end, split.cal_end, split.n_dates],
        "protocols": list(settings["protocols"]),
        "seeds": list(settings["seeds"]),
        "epochs": int(settings["epochs"]),
        "lr": float(settings["lr"]),
    }
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()


class ProgressLogger:
    def __init__(self, jsonl_path: Path) -> None:
        self.path = jsonl_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, **event: Any) -> None:
        rec = {
            "ts_utc": datetime.now(UTC).isoformat(),
            "rss_mib": round(_rss_mib(), 2),
            **event,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _evaluate_deterministic_arm(
    *,
    arm_name: str,
    pred_cal: np.ndarray,
    pred_eval_clean: np.ndarray,
    predict_on_perturbed_fn,
    panel: StudyPanel,
    phys: PhysicalFeatures,
    split: ChronologicalSplit,
    scenarios: dict[str, PerturbedScenario],
) -> tuple[dict[str, Any], StageSigmaCalibrator, np.ndarray]:
    _, cal_sl, eval_sl = split.slices
    t0 = time.perf_counter()
    calibrator = StageSigmaCalibrator.fit(
        panel.ndvi[:, cal_sl],
        pred_cal,
        phys.stage_bin[:, cal_sl],
    )
    clean_scores = calibrator.score(
        panel.ndvi[:, eval_sl],
        pred_eval_clean,
        phys.stage_bin[:, eval_sl],
    )
    clean_m = compute_clean_holdout_metrics(
        panel.ndvi[:, eval_sl],
        pred_eval_clean,
        clean_scores,
        calibrator.tau_95,
    )
    scen_out: dict[str, Any] = {}
    eval_dates = panel.dates[eval_sl]
    for fam, scen in scenarios.items():
        pred_p = predict_on_perturbed_fn(scen.panel_perturbed)
        pert_scores = calibrator.score(
            scen.panel_perturbed.ndvi[:, eval_sl],
            pred_p,
            phys.stage_bin[:, eval_sl],
        )
        scen_out[fam] = evaluate_perturbed_scenario(
            clean_scores,
            pert_scores,
            scen,
            eval_dates,
            calibrator.tau_95,
        )
    infer_s = time.perf_counter() - t0
    pooled_auprc = [
        scen_out[f]["auprc"] for f in PERTURBATION_FAMILIES if scen_out[f]["auprc"] is not None
    ]
    return (
        {
            "arm": arm_name,
            "deterministic": True,
            "calibration": calibrator.to_dict(),
            "clean_holdout": clean_m,
            "perturbations": scen_out,
            "mean_auprc_across_families": float(np.mean(pooled_auprc)) if pooled_auprc else None,
            "inference_seconds": round(infer_s, 4),
        },
        calibrator,
        clean_scores,
    )


def run_study(
    panel: StudyPanel,
    split: ChronologicalSplit,
    *,
    out_dir: Path,
    protocols: tuple[str, ...],
    seeds: tuple[int, ...],
    epochs: int,
    lr: float = 2.5e-3,
    device: str = "cpu",
    resume: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Execute full E1–E5 study across requested protocols and seeds with ``--resume``."""
    t_wall0 = time.perf_counter()
    rss_start = _rss_mib()
    peak_rss = rss_start
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "run_manifest.json"
    progress = ProgressLogger(out_dir / "progress.jsonl")

    settings = {
        "protocols": list(protocols),
        "seeds": list(seeds),
        "epochs": int(epochs),
        "lr": float(lr),
        "device": device,
    }
    fp = _config_fingerprint(panel, split, settings)
    if resume and manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev.get("config_fingerprint") != fp:
            raise ValueError(
                "--resume fingerprint mismatch: output directory belongs to a different split/config"
            )
    elif not resume and manifest_path.is_file() and any((out_dir / "checkpoints").glob("*.pt")):
        # Overwrite cleanly when --resume is not passed
        pass

    git_rev = _git_sha()
    run_manifest = {
        "schema": "physics-hybrid-growth-study/v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_sha": git_rev,
        "config_fingerprint": fp,
        "data_source": panel.provenance["data_source"],
        "validation_ladder_rung": "L2",
        "stress_ground_truth": "absent",
        "provenance": panel.provenance,
        "split": split.describe(panel.dates),
        "settings": settings,
    }
    _atomic_json(manifest_path, run_manifest)
    progress.emit(
        event="study_start",
        data_source=panel.provenance["data_source"],
        n_fields=int(len(panel.fields)),
        n_dates=int(len(panel.dates)),
        protocols=list(protocols),
        seeds=list(seeds),
        epochs=int(epochs),
        resume=bool(resume),
    )

    train_sl, cal_sl, eval_sl = split.slices

    # 1. Fit Branch A (Process-based RUE + Piecewise GDD) on train-only non-censored cycles
    phys_cache_path = out_dir / "branch_a_physics_fit.json"
    t_phys0 = time.perf_counter()
    if resume and phys_cache_path.is_file():
        cached_phys = json.loads(phys_cache_path.read_text(encoding="utf-8"))
        rue_params = RUEParams(**cached_phys["rue_params"])
        gdd_params = PiecewiseGDDParams(**cached_phys["gdd_params"])
        fit_meta = cached_phys["fit_meta"]
    else:
        rue_params, gdd_params, fit_meta = fit_rue_model(
            panel,
            split.train_end,
            max_nfev=35 if panel.provenance["data_source"] == "simulated_smoke" else 80,
        )
        _atomic_json(
            phys_cache_path,
            {
                "rue_params": rue_params.to_dict(),
                "gdd_params": gdd_params.to_dict(),
                "fit_meta": fit_meta,
            },
        )
    phys = compute_physical_features(panel, rue_params, gdd_params)
    phys_fit_s = time.perf_counter() - t_phys0
    peak_rss = max(peak_rss, _rss_mib())
    progress.emit(
        event="branch_a_fitted",
        wall_seconds=round(phys_fit_s, 3),
        rue_params=rue_params.to_dict(),
        fit_meta=fit_meta,
    )

    # 2. Fit train-only feature normalizer & build paired evaluation scenarios
    norm = fit_feature_norm_stats(panel, phys, split.train_end)
    _atomic_json(out_dir / "norm_stats.json", norm.to_dict())

    # Paired synthetic scenarios (fixed across protocols/arms for exact paired comparison)
    scenarios: dict[str, PerturbedScenario] = {
        fam: inject_paired_perturbation(panel, phys, eval_sl, fam, seed=42)
        for fam in PERTURBATION_FAMILIES
    }

    # 3. Deterministic non-neural baselines (E1 & E3 — identical for causal/retrospective since strictly causal)
    clim_bl = ClimatologyBaseline.fit(panel.dates[train_sl], panel.ndvi[:, train_sl])
    gdd_bl = GDDPhaseBaseline.fit(
        phys.gdd_cum[:, train_sl],
        panel.ndvi[:, train_sl],
        panel.censored_grid[:, train_sl],
    )

    e1_clim_res, _, _ = _evaluate_deterministic_arm(
        arm_name="E1_climatology",
        pred_cal=clim_bl.predict(panel.dates[cal_sl], len(panel.fields)),
        pred_eval_clean=clim_bl.predict(panel.dates[eval_sl], len(panel.fields)),
        predict_on_perturbed_fn=lambda _p: clim_bl.predict(panel.dates[eval_sl], len(panel.fields)),
        panel=panel,
        phys=phys,
        split=split,
        scenarios=scenarios,
    )
    e1_gdd_res, _, _ = _evaluate_deterministic_arm(
        arm_name="E1_gdd_phase",
        pred_cal=gdd_bl.predict(phys.gdd_cum[:, cal_sl]),
        pred_eval_clean=gdd_bl.predict(phys.gdd_cum[:, eval_sl]),
        predict_on_perturbed_fn=lambda _p: gdd_bl.predict(phys.gdd_cum[:, eval_sl]),
        panel=panel,
        phys=phys,
        split=split,
        scenarios=scenarios,
    )
    e3_rue_res, e3_calibrator, e3_clean_scores = _evaluate_deterministic_arm(
        arm_name="E3_physical_rue",
        pred_cal=phys.ndvi_rue[:, cal_sl],
        pred_eval_clean=phys.ndvi_rue[:, eval_sl],
        predict_on_perturbed_fn=lambda _p: phys.ndvi_rue[:, eval_sl],
        panel=panel,
        phys=phys,
        split=split,
        scenarios=scenarios,
    )
    e3_gdd_res, _, _ = _evaluate_deterministic_arm(
        arm_name="E3_physical_gdd_curve",
        pred_cal=phys.ndvi_gdd_curve[:, cal_sl],
        pred_eval_clean=phys.ndvi_gdd_curve[:, eval_sl],
        predict_on_perturbed_fn=lambda _p: phys.ndvi_gdd_curve[:, eval_sl],
        panel=panel,
        phys=phys,
        split=split,
        scenarios=scenarios,
    )

    deterministic_baselines = {
        "E1_climatology": e1_clim_res,
        "E1_gdd_phase": e1_gdd_res,
        "E3_physical_rue": e3_rue_res,
        "E3_physical_gdd_curve": e3_gdd_res,
    }
    progress.emit(
        event="deterministic_baselines_done",
        e1_clim_auprc=e1_clim_res["mean_auprc_across_families"],
        e1_gdd_auprc=e1_gdd_res["mean_auprc_across_families"],
        e3_rue_auprc=e3_rue_res["mean_auprc_across_families"],
    )

    # 4. Neural arms per protocol (E2_random_init, E2_gru, E4_hybrid_physics_gru, E5_hybrid_no_phys_loss)
    neural_specs = (
        ("E2_random_init", False, PhysicsLossWeights.zero_physics(), True),
        ("E2_gru", False, PhysicsLossWeights.zero_physics(), False),
        ("E4_hybrid_physics_gru", True, PhysicsLossWeights(), False),
        ("E5_hybrid_no_phys_loss", True, PhysicsLossWeights.zero_physics(), False),
    )

    protocol_reports: dict[str, Any] = {}
    total_units = len(protocols) * len(neural_specs) * len(seeds)
    pbar = tqdm(total=total_units, desc="Physics-Hybrid Arms", disable=quiet)

    for protocol in protocols:
        operational = protocol == "causal"
        proto_arms: dict[str, Any] = {}

        # Precompute partition sequence inputs once per (use_physics_prior)
        seq_cache: dict[bool, tuple[Any, Any, Any]] = {}
        for use_phys in (False, True):
            tr_seq = prepare_sequence_inputs(panel, phys, norm, train_sl, use_physics_prior=use_phys)
            # In causal mode we run the prefix 0..cal_end / 0..n_dates so GRU hidden state warms up
            # across partition boundaries without leaking future tokens; in retrospective mode we
            # slice each partition separately so calibration never sees evaluation tokens!
            if protocol == "causal":
                full_seq = prepare_sequence_inputs(
                    panel, phys, norm, slice(0, split.n_dates), use_physics_prior=use_phys
                )
                seq_cache[use_phys] = (tr_seq, full_seq, None)
            else:
                cal_seq = prepare_sequence_inputs(panel, phys, norm, cal_sl, use_physics_prior=use_phys)
                ev_seq = prepare_sequence_inputs(panel, phys, norm, eval_sl, use_physics_prior=use_phys)
                seq_cache[use_phys] = (tr_seq, cal_seq, ev_seq)

        for arm_name, use_phys, l_weights, is_rand_init in neural_specs:
            tr_seq, seq_a, seq_b = seq_cache[use_phys]
            seed_runs: list[dict[str, Any]] = []
            last_field_rollup: list[dict[str, Any]] = []

            for seed in seeds:
                t_u0 = time.perf_counter()
                if is_rand_init:
                    model_ri, w_ri, b_ri = fit_random_init_control(
                        protocol, seed, tr_seq, device=device
                    )
                    train_meta = {
                        "arm_name": arm_name,
                        "protocol": protocol,
                        "seed": int(seed),
                        "n_parameters": int(len(w_ri) + 1),
                        "completed_epochs": 0,
                    }
                    if protocol == "causal":
                        pred_full = predict_random_init_control(
                            protocol, model_ri, w_ri, b_ri, seq_a, device=device
                        )
                        pred_cal = pred_full[:, cal_sl]
                        pred_eval_clean = pred_full[:, eval_sl]
                    else:
                        pred_cal = predict_random_init_control(
                            protocol, model_ri, w_ri, b_ri, seq_a, device=device
                        )
                        pred_eval_clean = predict_random_init_control(
                            protocol, model_ri, w_ri, b_ri, seq_b, device=device
                        )
                else:
                    ckpt_path = out_dir / "checkpoints" / protocol / f"{arm_name}_seed{seed}.pt"
                    model_tr, train_meta = train_neural_arm(
                        arm_name=arm_name,
                        protocol=protocol,
                        seed=seed,
                        train_seq=tr_seq,
                        loss_weights=l_weights,
                        epochs=epochs,
                        lr=lr,
                        device=device,
                        checkpoint_path=ckpt_path,
                        resume=resume,
                    )
                    if protocol == "causal":
                        pred_full = predict_neural_arm(model_tr, seq_a, device=device)
                        pred_cal = pred_full[:, cal_sl]
                        pred_eval_clean = pred_full[:, eval_sl]
                    else:
                        pred_cal = predict_neural_arm(model_tr, seq_a, device=device)
                        pred_eval_clean = predict_neural_arm(model_tr, seq_b, device=device)

                calibrator = StageSigmaCalibrator.fit(
                    panel.ndvi[:, cal_sl],
                    pred_cal,
                    phys.stage_bin[:, cal_sl],
                )
                clean_scores = calibrator.score(
                    panel.ndvi[:, eval_sl],
                    pred_eval_clean,
                    phys.stage_bin[:, eval_sl],
                )
                clean_m = compute_clean_holdout_metrics(
                    panel.ndvi[:, eval_sl],
                    pred_eval_clean,
                    clean_scores,
                    calibrator.tau_95,
                )

                scen_metrics: dict[str, Any] = {}
                eval_dates = panel.dates[eval_sl]
                for fam, scen in scenarios.items():
                    if protocol == "causal":
                        p_seq = prepare_sequence_inputs(
                            scen.panel_perturbed,
                            phys,
                            norm,
                            slice(0, split.n_dates),
                            use_physics_prior=use_phys,
                        )
                        pred_p = (
                            predict_random_init_control(protocol, model_ri, w_ri, b_ri, p_seq, device=device)[
                                :, eval_sl
                            ]
                            if is_rand_init
                            else predict_neural_arm(model_tr, p_seq, device=device)[:, eval_sl]
                        )
                    else:
                        p_seq = prepare_sequence_inputs(
                            scen.panel_perturbed,
                            phys,
                            norm,
                            eval_sl,
                            use_physics_prior=use_phys,
                        )
                        pred_p = (
                            predict_random_init_control(protocol, model_ri, w_ri, b_ri, p_seq, device=device)
                            if is_rand_init
                            else predict_neural_arm(model_tr, p_seq, device=device)
                        )
                    pert_scores = calibrator.score(
                        scen.panel_perturbed.ndvi[:, eval_sl],
                        pred_p,
                        phys.stage_bin[:, eval_sl],
                    )
                    scen_metrics[fam] = evaluate_perturbed_scenario(
                        clean_scores,
                        pert_scores,
                        scen,
                        eval_dates,
                        calibrator.tau_95,
                    )

                fam_auprcs = [
                    scen_metrics[f]["auprc"]
                    for f in PERTURBATION_FAMILIES
                    if scen_metrics[f]["auprc"] is not None
                ]
                fam_delays = [
                    scen_metrics[f]["mean_detection_delay_acquisitions"]
                    for f in PERTURBATION_FAMILIES
                    if scen_metrics[f]["mean_detection_delay_acquisitions"] is not None
                ]
                unit_wall = time.perf_counter() - t_u0
                peak_rss = max(peak_rss, _rss_mib())

                seed_runs.append(
                    {
                        "seed": int(seed),
                        "train": train_meta,
                        "calibration": calibrator.to_dict(),
                        "clean_holdout": clean_m,
                        "perturbations": scen_metrics,
                        "mean_auprc_across_families": float(np.mean(fam_auprcs))
                        if fam_auprcs
                        else None,
                        "mean_delay_acquisitions_across_families": float(np.mean(fam_delays))
                        if fam_delays
                        else None,
                        "wall_seconds": round(unit_wall, 3),
                    }
                )
                if arm_name == "E4_hybrid_physics_gru" and seed == seeds[0]:
                    last_field_rollup = aggregate_field_scores(
                        clean_scores, panel, eval_sl, calibrator.tau_95
                    )

                pbar.set_postfix(
                    proto=protocol[:4],
                    arm=arm_name[:8],
                    auprc=f"{np.mean(fam_auprcs):.3f}" if fam_auprcs else "na",
                )
                pbar.update(1)
                progress.emit(
                    event="arm_seed_complete",
                    protocol=protocol,
                    arm=arm_name,
                    seed=int(seed),
                    clean_rmse=round(clean_m["rmse"], 5),
                    mean_auprc=round(float(np.mean(fam_auprcs)), 5) if fam_auprcs else None,
                    wall_seconds=round(unit_wall, 3),
                )

            # Aggregate across seeds (mean ± std + t95 CI)
            fam_agg: dict[str, Any] = {}
            for fam in PERTURBATION_FAMILIES:
                fam_agg[fam] = {
                    "auprc": summarize_across_seeds(
                        [r["perturbations"][fam]["auprc"] for r in seed_runs]
                    ),
                    "auroc": summarize_across_seeds(
                        [r["perturbations"][fam]["auroc"] for r in seed_runs]
                    ),
                    "f1_at_cal_p95": summarize_across_seeds(
                        [r["perturbations"][fam]["f1_at_cal_p95"] for r in seed_runs]
                    ),
                    "detection_delay_acquisitions": summarize_across_seeds(
                        [
                            r["perturbations"][fam]["mean_detection_delay_acquisitions"]
                            for r in seed_runs
                        ]
                    ),
                }

            proto_arms[arm_name] = {
                "protocol": protocol,
                "operational": operational,
                "n_parameters": seed_runs[0]["train"]["n_parameters"],
                "clean_rmse": summarize_across_seeds(
                    [r["clean_holdout"]["rmse"] for r in seed_runs]
                ),
                "clean_mae": summarize_across_seeds(
                    [r["clean_holdout"]["mae"] for r in seed_runs]
                ),
                "cal_quantile_ece": summarize_across_seeds(
                    [r["calibration"]["cal_quantile_ece"] for r in seed_runs]
                ),
                "mean_auprc_across_families": summarize_across_seeds(
                    [r["mean_auprc_across_families"] for r in seed_runs]
                ),
                "mean_delay_acquisitions_across_families": summarize_across_seeds(
                    [r["mean_delay_acquisitions_across_families"] for r in seed_runs]
                ),
                "by_perturbation_family": fam_agg,
                "per_seed": seed_runs,
            }
            if last_field_rollup:
                _atomic_json(
                    out_dir / f"field_scores_{protocol}_{arm_name}_seed{seeds[0]}.json",
                    {"protocol": protocol, "arm": arm_name, "seed": int(seeds[0]), "fields": last_field_rollup},
                )

        # Paired scientific hypothesis deltas (E4 - E2_gru, E4 - E5_ablation, E4 - E3_rue)
        e4_auprc_seeds = [
            r["mean_auprc_across_families"]
            for r in proto_arms["E4_hybrid_physics_gru"]["per_seed"]
        ]
        e2_auprc_seeds = [
            r["mean_auprc_across_families"] for r in proto_arms["E2_gru"]["per_seed"]
        ]
        e5_auprc_seeds = [
            r["mean_auprc_across_families"]
            for r in proto_arms["E5_hybrid_no_phys_loss"]["per_seed"]
        ]
        e3_auprc_val = e3_rue_res["mean_auprc_across_families"] or 0.0

        protocol_reports[protocol] = {
            "protocol": protocol,
            "operational": operational,
            "note": (
                "Strictly causal past-only inference (operational candidate)"
                if operational
                else "Offline look-ahead bidirectional comparator; NOT valid for early-warning claims"
            ),
            "arms": proto_arms,
            "hypothesis_contrasts": {
                "H_hybrid_E4_minus_E2_gru_auprc": summarize_across_seeds(
                    [a - b for a, b in zip(e4_auprc_seeds, e2_auprc_seeds) if a is not None and b is not None]
                ),
                "H_loss_E4_minus_E5_no_phys_loss_auprc": summarize_across_seeds(
                    [a - b for a, b in zip(e4_auprc_seeds, e5_auprc_seeds) if a is not None and b is not None]
                ),
                "H_residual_E4_minus_E3_rue_auprc": summarize_across_seeds(
                    [a - e3_auprc_val for a in e4_auprc_seeds if a is not None]
                ),
            },
        }

    pbar.close()

    # Optional causal vs retrospective contrast when both protocols were run
    protocol_comparison = None
    if "causal" in protocol_reports and "retrospective" in protocol_reports:
        c_e4 = [
            r["mean_auprc_across_families"]
            for r in protocol_reports["causal"]["arms"]["E4_hybrid_physics_gru"]["per_seed"]
        ]
        r_e4 = [
            r["mean_auprc_across_families"]
            for r in protocol_reports["retrospective"]["arms"]["E4_hybrid_physics_gru"]["per_seed"]
        ]
        protocol_comparison = {
            "E4_retrospective_minus_causal_auprc": summarize_across_seeds(
                [rv - cv for rv, cv in zip(r_e4, c_e4) if rv is not None and cv is not None]
            ),
            "interpretation": (
                "Positive delta reflects offline post-event context; only causal numbers apply to online monitoring."
            ),
        }

    total_wall = time.perf_counter() - t_wall0
    peak_rss = max(peak_rss, _rss_mib())
    summary = {
        "schema": "physics-hybrid-growth-study-summary/v1",
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "git_sha": git_rev,
        "data_source": panel.provenance["data_source"],
        "validation_ladder_rung": "L2",
        "stress_ground_truth": "absent",
        "causal_attribution_disclaimer": (
            "Scores quantify phenology- and radiation-conditioned canopy growth anomalies only; "
            "they do NOT attribute anomalies to water deficit, salinity, pests, or harvest."
        ),
        "n_fields": int(len(panel.fields)),
        "n_dates": int(len(panel.dates)),
        "n_observed_ndvi_cells": int(np.isfinite(panel.ndvi).sum()),
        "date_range": [str(panel.dates[0]), str(panel.dates[-1])],
        "split": split.describe(panel.dates),
        "seeds": [int(s) for s in seeds],
        "epochs": int(epochs),
        "device": device,
        "wall_time_seconds": round(total_wall, 3),
        "rss_start_mib": round(rss_start, 2),
        "rss_peak_mib": round(peak_rss, 2),
        "provenance": panel.provenance,
        "branch_a_physics": {
            "primary_model": "Option2_RUE_Canopy_ODE",
            "rue_params": rue_params.to_dict(),
            "piecewise_gdd_params": gdd_params.to_dict(),
            "fit_meta": fit_meta,
            "fit_seconds": round(phys_fit_s, 3),
        },
        "deterministic_baselines": deterministic_baselines,
        "protocols": protocol_reports,
        "protocol_comparison": protocol_comparison,
        "e3_calibrator_reference": e3_calibrator.to_dict(),
    }
    _atomic_json(out_dir / "summary.json", summary)
    progress.emit(
        event="study_complete",
        wall_time_seconds=round(total_wall, 3),
        rss_peak_mib=round(peak_rss, 2),
        summary_path=str(out_dir / "summary.json"),
    )
    del e3_clean_scores
    return summary
