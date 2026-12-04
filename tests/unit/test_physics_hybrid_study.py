"""Unit tests for the isolated Physics-Guided Hybrid Growth Anomaly Study (E1–E5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from ssl_anomaly.physics_hybrid.data import (
    build_smoke_panel,
    chronological_split,
    load_real_study_panel,
)
from ssl_anomaly.physics_hybrid.evaluate import (
    PERTURBATION_FAMILIES,
    inject_paired_perturbation,
)
from ssl_anomaly.physics_hybrid.models import (
    CausalResidualGRU,
    PhysicsLossWeights,
    RetrospectiveResidualBiGRU,
    build_model_for_protocol,
    compute_physics_guided_loss,
    count_parameters,
    fit_feature_norm_stats,
    predict_neural_arm,
    prepare_sequence_inputs,
)
from ssl_anomaly.physics_hybrid.physics import (
    RUEParams,
    compute_physical_features,
    fit_rue_model,
    integrate_rue_segment,
)
from ssl_anomaly.physics_hybrid.pixel_map import export_scene_pixel_anomaly_geotiff
from ssl_anomaly.physics_hybrid.scoring import StageSigmaCalibrator


def test_rue_canopy_bounds_and_radiation_monotonicity() -> None:
    """Branch A (Option 2 RUE) respects [V_min, V_max] and responds positively to PAR."""
    params = RUEParams(v_min=0.14, v_max=0.82, eps_rue=0.012, gdd_sen=2600.0)
    days = 120
    gdd_d = np.full(days, 14.0, dtype=np.float64)  # cumulative 1680 < gdd_sen
    ft_d = np.full(days, 0.90, dtype=np.float64)
    vpd_d = np.full(days, 1.5, dtype=np.float64)

    v_dark, g_cum, _ = integrate_rue_segment(
        gdd_d, np.zeros(days, dtype=np.float64), ft_d, vpd_d, params
    )
    v_sunny, _, ap_sunny = integrate_rue_segment(
        gdd_d, np.full(days, 12.0, dtype=np.float64), ft_d, vpd_d, params
    )

    assert np.all(np.isfinite(v_sunny))
    assert np.all((v_sunny >= params.v_min - 1e-9) & (v_sunny <= params.v_max + 1e-9))
    assert np.all(v_sunny >= v_dark - 1e-9)
    assert float(v_sunny[-1]) > float(v_dark[-1]) + 0.30
    assert float(g_cum[-1]) == pytest.approx(14.0 * (days - 1))
    assert float(ap_sunny[-1]) > 0.0


def test_causal_prefix_invariance_zero_future_leakage() -> None:
    """Mutating observations and weather strictly after step t leaves causal prediction at t identical."""
    panel = build_smoke_panel(n_fields=6, seed=101)
    split = chronological_split(panel, "2019-01-01", "2020-01-01")
    rue_p, gdd_p, _ = fit_rue_model(panel, split.train_end, max_nfev=20)
    phys = compute_physical_features(panel, rue_p, gdd_p)
    norm = fit_feature_norm_stats(panel, phys, split.train_end)

    model = build_model_for_protocol("causal", seed=42)
    assert isinstance(model, CausalResidualGRU)
    # Give output head small non-zero weights so residual responds to hidden state changes
    with torch.no_grad():
        model.head[-1].weight.fill_(0.05)
    seq_clean = prepare_sequence_inputs(
        panel, phys, norm, slice(0, split.n_dates), use_physics_prior=True
    )
    pred_clean = predict_neural_arm(model, seq_clean)

    # Corrupt everything strictly AFTER t_pivot
    t_pivot = split.cal_end + 4
    ndvi_mut = panel.ndvi.copy()
    savi_mut = panel.savi.copy()
    ndmi_mut = panel.ndmi.copy()
    ndvi_mut[:, t_pivot + 1 :] = 0.05
    savi_mut[:, t_pivot + 1 :] = 0.04
    ndmi_mut[:, t_pivot + 1 :] = -0.30
    # Even corrupt current step t_pivot's optical value to prove zero current-step self-leakage!
    ndvi_mut[:, t_pivot] = 0.89
    savi_mut[:, t_pivot] = 0.80
    ndmi_mut[:, t_pivot] = 0.60

    panel_mut = panel.with_indices(ndvi=ndvi_mut, savi=savi_mut, ndmi=ndmi_mut)
    phys_mut = compute_physical_features(panel_mut, rue_p, gdd_p)
    seq_mut = prepare_sequence_inputs(
        panel_mut, phys_mut, norm, slice(0, split.n_dates), use_physics_prior=True
    )
    pred_mut = predict_neural_arm(model, seq_mut)

    # Up to AND INCLUDING t_pivot, causal predictions must be bitwise/numerically identical
    np.testing.assert_allclose(pred_clean[:, : t_pivot + 1], pred_mut[:, : t_pivot + 1], atol=1e-6)


def test_retrospective_excludes_current_step_self_shortcut() -> None:
    """Retrospective BiGRU uses t-1 and t+1 optical tokens, never step t's own optical value."""
    panel = build_smoke_panel(n_fields=4, seed=202)
    split = chronological_split(panel, "2019-01-01", "2020-01-01")
    rue_p, gdd_p, _ = fit_rue_model(panel, split.train_end, max_nfev=15)
    phys = compute_physical_features(panel, rue_p, gdd_p)
    norm = fit_feature_norm_stats(panel, phys, split.train_end)

    model = build_model_for_protocol("retrospective", seed=42)
    assert isinstance(model, RetrospectiveResidualBiGRU)
    with torch.no_grad():
        model.head[-1].weight.fill_(0.05)
    # Parameter counts between Causal and Retrospective are closely matched
    c_params = count_parameters(build_model_for_protocol("causal", seed=42))
    r_params = count_parameters(model)
    assert abs(c_params - r_params) < 2000

    seq1 = prepare_sequence_inputs(panel, phys, norm, split.slices[2], use_physics_prior=True)
    pred1 = predict_neural_arm(model, seq1)

    # Change ONLY a single cell's optical observation at (field=0, t_rel=3)
    ev_start = split.slices[2].start
    ndvi2 = panel.ndvi.copy()
    savi2 = panel.savi.copy()
    ndmi2 = panel.ndmi.copy()
    ndvi2[0, ev_start + 3] = 0.02
    savi2[0, ev_start + 3] = 0.02
    ndmi2[0, ev_start + 3] = -0.35
    seq2 = prepare_sequence_inputs(
        panel.with_indices(ndvi=ndvi2, savi=savi2, ndmi=ndmi2),
        phys,
        norm,
        split.slices[2],
        use_physics_prior=True,
    )
    pred2 = predict_neural_arm(model, seq2)

    # Prediction AT position 3 must be unchanged when ONLY position 3's optical token changed!
    assert float(pred1[0, 3]) == pytest.approx(float(pred2[0, 3]), abs=1e-6)


def test_stage_gated_phenology_loss_unpenalized_in_maturation() -> None:
    """Negative NDVI slope incurs L_phen > 0 during Grand Growth, but L_phen == 0 in Maturation/Harvest."""
    weights = PhysicsLossWeights()
    pred = torch.tensor([[0.72, 0.45]], dtype=torch.float32)  # sharp drop
    target = torch.tensor([[0.72, 0.45]], dtype=torch.float32)
    obs = torch.tensor([[True, True]])
    cid = torch.tensor([[1, 1]], dtype=torch.int32)
    dt = torch.tensor([[16.0, 16.0]], dtype=torch.float32)

    # Case A: inside vegetative window (GDD 600 -> 820) -> phenology violation > 0
    gdd_veg = torch.tensor([[600.0, 820.0]], dtype=torch.float32)
    _, parts_veg = compute_physics_guided_loss(pred, target, obs, gdd_veg, cid, dt, weights)
    assert parts_veg["loss_phen"] > 1e-4

    # Case B: inside maturation/harvest window (GDD 2200 -> 2420) -> phenology violation == 0!
    gdd_mat = torch.tensor([[2200.0, 2420.0]], dtype=torch.float32)
    _, parts_mat = compute_physics_guided_loss(pred, target, obs, gdd_mat, cid, dt, weights)
    assert parts_mat["loss_phen"] == 0.0


def test_real_mode_fails_closed_when_archive_missing(tmp_path: Path) -> None:
    """Real loader refuses missing inputs and never falls back to synthetic data."""
    with pytest.raises(FileNotFoundError, match="Refusing fallback"):
        load_real_study_panel(
            stats_zarr=tmp_path / "missing.zarr",
            weather_parquet=tmp_path / "missing_weather.parquet",
            cycles_parquet=tmp_path / "missing_cycles.parquet",
            holdout_manifest_path=tmp_path / "missing_holdout.json",
            splits_path=tmp_path / "missing_splits.json",
        )


def test_paired_perturbations_leave_train_and_cal_untouched() -> None:
    """All four synthetic families modify evaluation slice only."""
    panel = build_smoke_panel(n_fields=8, seed=77)
    split = chronological_split(panel, "2019-01-01", "2020-01-01")
    rue_p, gdd_p, _ = fit_rue_model(panel, split.train_end, max_nfev=15)
    phys = compute_physical_features(panel, rue_p, gdd_p)
    ev_sl = split.slices[2]

    for fam in PERTURBATION_FAMILIES:
        scen = inject_paired_perturbation(panel, phys, ev_sl, fam, seed=42)
        assert int(scen.affected_mask_eval.sum()) > 0
        assert len(scen.event_spans_eval) >= 2
        np.testing.assert_array_equal(
            np.nan_to_num(scen.panel_perturbed.ndvi[:, : ev_sl.start], nan=-9.0),
            np.nan_to_num(panel.ndvi[:, : ev_sl.start], nan=-9.0),
        )


def test_pixel_geotiff_anomaly_export(tmp_path: Path) -> None:
    """Pixel-level GeoTIFF exporter writes valid float32 LZW raster and field CSV."""
    H, W = 12, 14
    transform = from_origin(235000.0, 3435000.0, 30.0, 30.0)
    ndvi_arr = np.full((H, W), 0.72, dtype=np.float32)
    # Inject anomalous intra-field patch in field 1
    ndvi_arr[2:5, 2:5] = 0.35
    mask_arr = np.zeros((H, W), dtype=np.uint32)
    mask_arr[1:6, 1:6] = 1
    mask_arr[7:11, 7:12] = 2

    ndvi_tif = tmp_path / "scene_ndvi.tif"
    mask_tif = tmp_path / "field_mask.tif"
    with rasterio.open(
        ndvi_tif,
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=1,
        dtype="float32",
        crs="EPSG:32639",
        transform=transform,
    ) as dst:
        dst.write(ndvi_arr, 1)
    with rasterio.open(
        mask_tif,
        "w",
        driver="GTiff",
        height=H,
        width=W,
        count=1,
        dtype="uint32",
        crs="EPSG:32639",
        transform=transform,
    ) as dst:
        dst.write(mask_arr, 1)

    cal = StageSigmaCalibrator(
        sigma_by_stage=np.array([0.04, 0.05, 0.05, 0.06], dtype=np.float32),
        tau_95=2.1,
        cal_alarm_rate=0.05,
        cal_quantile_ece=0.02,
        n_cal_obs=100,
    )
    out_tif = tmp_path / "anomaly.tif"
    out_csv = tmp_path / "fields.csv"
    meta = export_scene_pixel_anomaly_geotiff(
        ndvi_tif_path=ndvi_tif,
        field_mask_tif_path=mask_tif,
        field_expected_ndvi={1: 0.71, 2: 0.72},
        field_stage_bin={1: 2, 2: 2},
        calibrator=cal,
        out_tif_path=out_tif,
        out_field_csv_path=out_csv,
    )
    assert out_tif.is_file()
    assert out_csv.is_file()
    assert meta["n_fields_scored"] == 2
    with rasterio.open(out_tif) as src:
        scored = src.read(1)
        assert np.isnan(scored[0, 0])  # outside fields -> NaN
        assert float(np.nanmax(scored[2:5, 2:5])) > 5.0  # anomalous patch flagged strongly
        assert float(np.nanmax(scored[7:11, 7:12])) < 0.5  # healthy field 2 near zero


def test_cli_smoke_and_resume_end_to_end(tmp_path: Path) -> None:
    """Fast in-process equivalent of the CLI smoke + --resume path (E1–E5, both protocols).

    The full subprocess CLI run remains a separate, owner-gated verification step (AGENTS.md §6.1).
    Spawning it from pytest pays a fresh ~22–60 s ``import torch`` per subprocess, so this test
    exercises the same ``run_study`` entry point directly and keeps a subprocess-free CLI contract
    check on ``parse_args``. All E1–E5 arms, both protocols, finite metrics and resume are still
    asserted.
    """
    import sys

    from ssl_anomaly.physics_hybrid.experiment import run_study

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "scripts"))
    from run_physics_hybrid_study import parse_args

    args = parse_args(["--smoke", "--epochs", "1", "--seeds", "13", "--threads", "2", "--quiet"])
    assert args.smoke and args.epochs == 1 and args.seeds == [13]

    panel = build_smoke_panel()
    split = chronological_split(panel, "2019-01-01", "2020-01-01")
    out_dir = tmp_path / "smoke_run"
    settings = dict(
        out_dir=out_dir,
        protocols=("causal", "retrospective"),
        seeds=(13,),
        epochs=1,
        device="cpu",
        quiet=True,
    )
    s1 = run_study(panel, split, **settings)
    summary_path = out_dir / "summary.json"
    assert summary_path.is_file()
    assert json.loads(summary_path.read_text(encoding="utf-8"))["data_source"] == "simulated_smoke"
    assert s1["data_source"] == "simulated_smoke"
    assert s1["validation_ladder_rung"] == "L2"
    assert s1["stress_ground_truth"] == "absent"
    assert set(s1["protocols"].keys()) == {"causal", "retrospective"}
    for proto in ("causal", "retrospective"):
        arms = s1["protocols"][proto]["arms"]
        assert set(arms.keys()) == {
            "E2_random_init",
            "E2_gru",
            "E4_hybrid_physics_gru",
            "E5_hybrid_no_phys_loss",
        }
        assert np.isfinite(arms["E4_hybrid_physics_gru"]["mean_auprc_across_families"]["mean"])

    s2 = run_study(panel, split, resume=True, **settings)
    resumed_ep = s2["protocols"]["causal"]["arms"]["E4_hybrid_physics_gru"]["per_seed"][0]["train"][
        "resumed_from_epoch"
    ]
    assert resumed_ep == 1
