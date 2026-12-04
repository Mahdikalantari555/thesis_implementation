#!/usr/bin/env python3
"""Run the isolated Physics-Guided Hybrid Sugarcane Growth Anomaly Detection study (E1–E5).

Implements Option 2 (Radiation Interception / RUE Canopy Growth ODE) + Lightweight
Residual GRU + Stage-Gated Physics Regularization across both ``causal`` (primary)
and ``retrospective`` (offline comparator) protocols.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from ssl_anomaly.monitor.holdout import HOLDOUT_MANIFEST_PATH  # noqa: E402
from ssl_anomaly.monitor.splits import SPLITS_LOCKED_PATH  # noqa: E402
from ssl_anomaly.physics_hybrid import DEFAULT_SEEDS, PROTOCOLS  # noqa: E402
from ssl_anomaly.physics_hybrid.data import (  # noqa: E402
    build_smoke_panel,
    chronological_split,
    load_real_study_panel,
)
from ssl_anomaly.physics_hybrid.experiment import run_study  # noqa: E402
from ssl_anomaly.physics_hybrid.pixel_map import export_scene_pixel_anomaly_geotiff  # noqa: E402
from ssl_anomaly.physics_hybrid.scoring import StageSigmaCalibrator  # noqa: E402

DEFAULT_STATS_ZARR = REPO.parent / "Data/Processed/satellite/stats.zarr"
DEFAULT_WEATHER_PARQUET = REPO.parent / "Data/Processed/weather/weather_shared.parquet"
DEFAULT_CYCLES_PARQUET = REPO / "growth_anomaly/working/cycles_490_v3.parquet"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run end-to-end on an explicitly labelled synthetic agro-meteorological fixture",
    )
    p.add_argument("--stats-zarr", type=Path, help=f"Polygon zonal store (default: {DEFAULT_STATS_ZARR})")
    p.add_argument(
        "--weather-parquet",
        type=Path,
        help=f"Daily ERA5 parquet (default: {DEFAULT_WEATHER_PARQUET})",
    )
    p.add_argument(
        "--cycles-parquet",
        type=Path,
        help=f"Cycle boundary table (default: {DEFAULT_CYCLES_PARQUET})",
    )
    p.add_argument("--holdout-manifest", type=Path, help="Frozen holdout manifest JSON")
    p.add_argument("--splits-path", type=Path, help="Locked splits manifest JSON")
    p.add_argument("--train-before", help="Exclusive training cutoff ISO date (real default: 2021-01-01)")
    p.add_argument("--evaluate-from", help="Inclusive evaluation start ISO date (real default: 2022-01-01)")
    p.add_argument("--min-valid-frac", type=float, default=0.50)
    p.add_argument(
        "--protocol",
        choices=("both", *PROTOCOLS),
        default="both",
        help="causal (primary), retrospective (comparator), or both (default)",
    )
    p.add_argument(
        "--epochs",
        type=int,
        help="Training epochs per neural arm/seed (default: 20 real, 4 smoke)",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds for neural arms (default: 13 42 2026)",
    )
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--threads", type=int, default=4, help="CPU BLAS/PyTorch thread cap (1..8)")
    p.add_argument("--out", type=Path, help="Isolated output directory")
    p.add_argument("--resume", action="store_true", help="Resume an interrupted run in --out")
    p.add_argument("--quiet", action="store_true", help="Disable tqdm bars while keeping progress.jsonl")
    # Optional pixel-level GeoTIFF scene export after training
    p.add_argument("--scene-ndvi-tif", type=Path, help="Optional single-scene NDVI GeoTIFF for pixel map export")
    p.add_argument("--field-mask-tif", type=Path, help="Optional field_mask_full.tif matching --scene-ndvi-tif")
    p.add_argument("--scene-date", help="ISO date YYYY-MM-DD of --scene-ndvi-tif")

    args = p.parse_args(argv)
    if args.smoke and any(
        (
            args.stats_zarr,
            args.weather_parquet,
            args.cycles_parquet,
            args.holdout_manifest,
            args.splits_path,
            args.scene_ndvi_tif,
        )
    ):
        p.error("--smoke cannot be combined with real archive or scene GeoTIFF arguments")
    if not 1 <= args.threads <= 8:
        p.error("--threads must lie in [1, 8] per AGENTS.md CPU-friendly policy")
    if args.epochs is not None and not 1 <= args.epochs <= 200:
        p.error("--epochs must lie in [1, 200]")
    if bool(args.scene_ndvi_tif) != bool(args.field_mask_tif) or (
        args.scene_ndvi_tif and not args.scene_date
    ):
        p.error("--scene-ndvi-tif, --field-mask-tif, and --scene-date must be passed together")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        torch.set_num_threads(args.threads)
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("--device cuda requested, but torch.cuda.is_available() is False")
            device = "cuda"
        elif args.device == "auto":
            device = "cuda" if (not args.smoke and torch.cuda.is_available()) else "cpu"
        else:
            device = "cpu"

        with threadpool_limits(limits=args.threads):
            if args.smoke:
                panel = build_smoke_panel()
                train_cut = args.train_before or "2019-01-01"
                eval_cut = args.evaluate_from or "2020-01-01"
                default_out = REPO / "data/studies/physics_hybrid_growth/smoke"
                epochs = args.epochs or 4
            else:
                panel = load_real_study_panel(
                    stats_zarr=args.stats_zarr or DEFAULT_STATS_ZARR,
                    weather_parquet=args.weather_parquet or DEFAULT_WEATHER_PARQUET,
                    cycles_parquet=args.cycles_parquet or DEFAULT_CYCLES_PARQUET,
                    holdout_manifest_path=args.holdout_manifest or HOLDOUT_MANIFEST_PATH,
                    splits_path=args.splits_path or SPLITS_LOCKED_PATH,
                    min_valid_frac=args.min_valid_frac,
                )
                train_cut = args.train_before or "2021-01-01"
                eval_cut = args.evaluate_from or "2022-01-01"
                default_out = REPO / "data/studies/physics_hybrid_growth/real_v1"
                epochs = args.epochs or 20

            split = chronological_split(panel, train_cut, eval_cut)
            protocols = PROTOCOLS if args.protocol == "both" else (args.protocol,)
            out_dir = args.out or default_out

            summary = run_study(
                panel,
                split,
                out_dir=out_dir,
                protocols=protocols,
                seeds=tuple(int(s) for s in args.seeds),
                epochs=epochs,
                lr=args.lr,
                device=device,
                resume=args.resume,
                quiet=args.quiet,
            )

            if args.scene_ndvi_tif is not None:
                from ssl_anomaly.physics_hybrid.physics import (
                    PiecewiseGDDParams,
                    RUEParams,
                    compute_physical_features,
                )

                target_d = panel.dates == args.scene_date
                if not target_d.any():
                    raise ValueError(f"--scene-date {args.scene_date} not present in admitted panel dates")
                t_idx = int(target_d.argmax())
                rue_p = RUEParams(**summary["branch_a_physics"]["rue_params"])
                gdd_p = PiecewiseGDDParams(**summary["branch_a_physics"]["piecewise_gdd_params"])
                phys = compute_physical_features(panel, rue_p, gdd_p)
                cal_ref = summary["e3_calibrator_reference"]
                cal = StageSigmaCalibrator(
                    sigma_by_stage=np.asarray(cal_ref["sigma_by_stage"], dtype=np.float32),
                    tau_95=float(cal_ref["tau_95"]),
                    cal_alarm_rate=float(cal_ref["cal_alarm_rate"]),
                    cal_quantile_ece=float(cal_ref["cal_quantile_ece"]),
                    n_cal_obs=int(cal_ref["n_cal_obs"]),
                )
                f_exp = {
                    int(fid): float(phys.ndvi_rue[i, t_idx]) for i, fid in enumerate(panel.fields)
                }
                f_stg = {
                    int(fid): int(phys.stage_bin[i, t_idx]) for i, fid in enumerate(panel.fields)
                }
                px_meta = export_scene_pixel_anomaly_geotiff(
                    ndvi_tif_path=args.scene_ndvi_tif,
                    field_mask_tif_path=args.field_mask_tif,
                    field_expected_ndvi=f_exp,
                    field_stage_bin=f_stg,
                    calibrator=cal,
                    out_tif_path=out_dir / f"pixel_anomaly_{args.scene_date}.tif",
                    out_field_csv_path=out_dir / f"pixel_field_summary_{args.scene_date}.csv",
                )
                print(f"Exported pixel GeoTIFF: {px_meta['out_geotiff']} ({px_meta['n_pixels_scored']} px)")

            c_rep = summary["protocols"].get("causal")
            headline = ""
            if c_rep:
                e4_m = c_rep["arms"]["E4_hybrid_physics_gru"]["mean_auprc_across_families"]
                e2_m = c_rep["arms"]["E2_gru"]["mean_auprc_across_families"]
                e3_m = summary["deterministic_baselines"]["E3_physical_rue"]["mean_auprc_across_families"]
                headline = (
                    f" | causal AUPRC E4={e4_m['mean']:.3f}±{e4_m['std']:.3f}, "
                    f"E2={e2_m['mean']:.3f}±{e2_m['std']:.3f}, E3={e3_m:.3f}"
                )
            print(
                f"[{summary['data_source']}] completed in {summary['wall_time_seconds']:.2f}s "
                f"(peak RSS {summary['rss_peak_mib']:.1f} MiB){headline} -> {out_dir / 'summary.json'}"
            )
    except (FileNotFoundError, OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Physics-Hybrid Study aborted: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
