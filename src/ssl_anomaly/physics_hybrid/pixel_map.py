"""Pixel-level GeoTIFF growth-anomaly map export & field-level zonal aggregation.

Evaluates pixel NDVI observations on a single Landsat scene against each field's
hybrid or physical expected canopy NDVI for that date, normalizes by calibration
``sigma_stage``, writes a compressed float32 GeoTIFF (``nodata=NaN``), and exports
a per-field summary CSV (mean/p90/max pixel score, fraction of pixels exceeding ``tau_95``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from ssl_anomaly.physics_hybrid.scoring import StageSigmaCalibrator


def export_scene_pixel_anomaly_geotiff(
    *,
    ndvi_tif_path: Path,
    field_mask_tif_path: Path,
    field_expected_ndvi: dict[int, float],
    field_stage_bin: dict[int, int],
    calibrator: StageSigmaCalibrator,
    out_tif_path: Path,
    out_field_csv_path: Path | None = None,
) -> dict:
    """Compute pixel-level anomaly scores and write GeoTIFF + optional field CSV."""
    if not ndvi_tif_path.is_file():
        raise FileNotFoundError(f"Scene NDVI GeoTIFF not found: {ndvi_tif_path}")
    if not field_mask_tif_path.is_file():
        raise FileNotFoundError(f"Field mask GeoTIFF not found: {field_mask_tif_path}")

    with rasterio.open(ndvi_tif_path) as src_ndvi, rasterio.open(field_mask_tif_path) as src_mask:
        if src_ndvi.shape != src_mask.shape:
            raise ValueError(
                f"Raster shape mismatch: NDVI {src_ndvi.shape} vs field mask {src_mask.shape}"
            )
        ndvi_img = src_ndvi.read(1).astype(np.float32)
        if src_ndvi.nodata is not None and np.isfinite(src_ndvi.nodata):
            ndvi_img = np.where(np.isclose(ndvi_img, float(src_ndvi.nodata)), np.nan, ndvi_img)
        # Reject out-of-range NDVI values as NaN
        ndvi_img = np.where((ndvi_img >= -1.0) & (ndvi_img <= 1.0), ndvi_img, np.nan)
        fmask = src_mask.read(1).astype(np.int64)
        profile = src_ndvi.profile.copy()

    score_map = np.full(ndvi_img.shape, np.nan, dtype=np.float32)
    field_rows: list[dict] = []

    present_fids = np.unique(fmask[fmask > 0])
    for fid_raw in present_fids:
        fid = int(fid_raw)
        if fid not in field_expected_ndvi or fid not in field_stage_bin:
            continue
        exp_val = float(field_expected_ndvi[fid])
        if not np.isfinite(exp_val):
            continue
        st = int(np.clip(field_stage_bin[fid], 0, 3))
        sigma = float(calibrator.sigma_by_stage[st])

        px_sel = (fmask == fid) & np.isfinite(ndvi_img)
        n_total_px = int(np.sum(fmask == fid))
        n_valid_px = int(np.sum(px_sel))
        if n_valid_px == 0:
            field_rows.append(
                {
                    "field_id": fid,
                    "n_pixels_total": n_total_px,
                    "n_pixels_valid": 0,
                    "expected_ndvi": exp_val,
                    "observed_ndvi_median": None,
                    "score_mean": None,
                    "score_p90": None,
                    "score_max": None,
                    "exceed_frac_tau95": None,
                }
            )
            continue

        px_scores = (np.abs(ndvi_img[px_sel] - exp_val) / (sigma + 1e-6)).astype(np.float32)
        score_map[px_sel] = px_scores
        field_rows.append(
            {
                "field_id": fid,
                "n_pixels_total": n_total_px,
                "n_pixels_valid": n_valid_px,
                "expected_ndvi": exp_val,
                "observed_ndvi_median": float(np.median(ndvi_img[px_sel])),
                "score_mean": float(np.mean(px_scores)),
                "score_p90": float(np.percentile(px_scores, 90.0)),
                "score_max": float(np.max(px_scores)),
                "exceed_frac_tau95": float(np.mean(px_scores > calibrator.tau_95)),
            }
        )

    out_tif_path.parent.mkdir(parents=True, exist_ok=True)
    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=np.nan,
        compress="lzw",
    )
    with rasterio.open(out_tif_path, "w", **profile) as dst:
        dst.write(score_map, 1)

    if out_field_csv_path is not None:
        out_field_csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(field_rows).to_csv(out_field_csv_path, index=False)

    scored_vals = score_map[np.isfinite(score_map)]
    return {
        "out_geotiff": str(out_tif_path),
        "out_field_csv": str(out_field_csv_path) if out_field_csv_path else None,
        "raster_shape": list(score_map.shape),
        "n_fields_scored": int(sum(1 for r in field_rows if r["n_pixels_valid"] > 0)),
        "n_pixels_scored": int(scored_vals.size),
        "pixel_exceed_frac_tau95": float(np.mean(scored_vals > calibrator.tau_95))
        if scored_vals.size > 0
        else None,
    }
