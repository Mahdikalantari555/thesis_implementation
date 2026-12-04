"""Tests for S1 linear power -> dB, L30 lwir11 TOA BT recovery, batch pixel
annotations, and 4-method phenology-aware benchmark + disjoint HITL calibration/eval.
"""

from __future__ import annotations

import json
import numpy as np
import pytest

from app.science.calibration import apply_calibration
from app.detection.benchmark import (
    MultiMethodBenchmarkRunner,
    calibrate_from_pixel_labels,
    evaluate_on_held_out_labels,
    split_fields_disjoint,
)


def test_s1_linear_power_to_db_masks_zero_nodata():
    raw = np.array([[0.0, 0.01], [1.0, 10.0]], dtype=np.float32)
    res = apply_calibration(
        raw,
        nodata=0.0,
        source_dtype="float32",
        unit="gamma0_linear",
        band_name="vv",
    )
    assert res.record["unit"] == "db"
    assert res.record["calibration_method"] == "mtl_radiometry_linear_to_db"
    assert np.isnan(res.array[0, 0])
    assert res.array[0, 1] == pytest.approx(-20.0, abs=1e-4)
    assert res.array[1, 0] == pytest.approx(0.0, abs=1e-4)
    assert res.array[1, 1] == pytest.approx(10.0, abs=1e-4)


def test_hls_l30_lwir11_sr_scale_recovery_and_quarantine():
    # Real sample range: 0.1208..0.1698 with sr_scale=0.0001 -> 12.08..16.98 C -> 285.23..290.13 K
    raw = np.array([[0.1208, 0.1340], [0.1500, 0.1698]], dtype=np.float32)
    res = apply_calibration(
        raw,
        source_dtype="float32",
        unit="kelvin",
        band_name="lwir11",
        product="hls_l30",
        mtl_sr_scale=0.0001,
    )
    assert res.record["quarantined"] is False
    assert res.record["physical_quantity"] == "toa_brightness_temperature"
    assert res.record["calibration_method"] == "hls_l30_b10_sr_scale_recovery"
    assert res.array[0, 0] == pytest.approx(285.23, abs=0.02)
    assert res.array[1, 1] == pytest.approx(290.13, abs=0.02)

    # Unscaled uint16 DN=3000 without float sr_scale anomaly still quarantines <150K
    bad = np.full((4, 4), 3000, dtype=np.uint16)
    q = apply_calibration(bad, scale=0.01, offset=0.0, source_dtype="uint16", unit="kelvin", band_name="lwir11", product="hls_l30")
    assert q.record["quarantined"] is True
    assert np.isnan(q.array).all()


def test_disjoint_hitl_calibration_and_eval_no_field_leakage():
    anns = []
    px_records = []
    fields = ["F1", "F2", "F3", "F4", "F5"]
    for i, fid in enumerate(fields):
        # 2 pixels per field: one stressed, one normal
        for r_idx, (lbl, score) in enumerate([("possible_vegetation_stress", 0.92), ("normal", 0.18)]):
            anns.append({
                "id": f"{fid}-{r_idx}",
                "entity_type": "pixel",
                "field_id": fid,
                "pixel_row": r_idx,
                "pixel_col": i,
                "lon": 48.25 + i * 0.001,
                "lat": 31.00 + r_idx * 0.001,
                "date_start": "2024-06-15",
                "date_end": "2024-06-15",
                "label": lbl,
                "observed_status": "gradual_decline" if lbl != "normal" else "normal_trajectory",
                "blind_review": True,
            })
            px_records.append({
                "date": "2024-06-15__S30",
                "acquisition_date": "2024-06-15",
                "sensor": "S30",
                "field_id": fid,
                "row": r_idx,
                "col": i,
                "lon": 48.25 + i * 0.001,
                "lat": 31.00 + r_idx * 0.001,
                "tau": 0.45,
                "scores": {
                    "phenology_robust_z": score,
                    "isolation_forest": score,
                    "ssl_temporal_ae": score,
                    "olmoearth_phase_if": None,
                },
                "ensemble_score": score,
                "flagged": score >= 0.85,
            })

    cal_set, eval_set = split_fields_disjoint(anns, cal_fraction=0.4)
    assert cal_set.isdisjoint(eval_set)
    assert len(cal_set) >= 2 and len(eval_set) >= 2

    cal = calibrate_from_pixel_labels(anns, px_records, cal_fraction=0.4)
    assert cal["status"] == "calibrated"
    assert set(cal["cal_fields"]).isdisjoint(set(cal["eval_fields"]))

    ev = evaluate_on_held_out_labels(anns, px_records, calibration=cal, blind_only=True)
    assert ev["status"] == "ok"
    assert ev["rung"] == "L4_blind_pilot"
    assert ev["methods"]["phenology_robust_z"]["auc_pr"] == pytest.approx(1.0)
    assert ev["methods"]["olmoearth_phase_if"]["status"] == "absent"
