"""Tests for Causal Within-Cycle Growth Extraction v0.1 (sugarcane, wheat, rice)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List

import numpy as np
import pytest


def _make_series(
    start: date,
    n_days: int,
    step_days: int,
    *,
    cycle_len: int,
    include_sar: bool = True,
    cloud_glitch_at: int | None = None,
) -> List[Dict]:
    rows: List[Dict] = []
    for k in range(0, n_days, step_days):
        dt = start + timedelta(days=k)
        phase = (k % cycle_len) / float(cycle_len)
        # Smooth unimodal canopy trajectory peaking near mid-cycle and dropping to ~0.18 at harvest
        ndvi = 0.18 + 0.60 * float(np.sin(np.pi * phase) ** 1.4)
        ndmi = -0.05 + 0.35 * float(np.sin(np.pi * phase) ** 1.4)
        vh = -19.0 + 6.0 * float(np.sin(np.pi * phase) ** 1.4)
        vv = -12.0 + 3.0 * float(np.sin(np.pi * phase) ** 1.4)

        if cloud_glitch_at is not None and k == cloud_glitch_at:
            ndvi = 0.16
            ndmi = -0.10
            # Real cloud glitch: SAR VH does NOT drop
            vh = -13.5

        row = {"date": dt.isoformat(), "ndvi": round(ndvi, 4), "ndmi": round(ndmi, 4)}
        if include_sar:
            row["vh"] = round(vh, 3)
            row["vv"] = round(vv, 3)
            row["vh_vv"] = round(vh - vv, 3)
        rows.append(row)
    return rows


def test_whittaker_masks_missing_gaps_without_forward_fill():
    from app.science.cycle_extraction import whittaker_smooth_daily

    dates = [
        "2024-01-01", "2024-01-06", "2024-01-11",
        "2024-01-16", "2024-01-21", "2024-01-26",
        "2024-01-31", "2024-02-05", "2024-02-10",
    ]
    # Gap in the middle represented as None/NaN; values increase monotonically 0.2 -> 0.8
    vals = [0.20, 0.28, None, float("nan"), None, 0.58, 0.66, 0.74, 0.80]
    res = whittaker_smooth_daily(dates, vals, lam=8.0, step_days=5)
    assert res["n_valid"] == 6
    sm = res["observed_smoothed"]
    assert len(sm) == len(dates)
    # Missing slots should bridge smoothly (not stay flat/forward-filled at 0.28)
    assert sm[2] > 0.30 and sm[4] > sm[2] and sm[4] < 0.58


@pytest.mark.parametrize(
    ("crop", "cycle_len", "total_days"),
    [
        ("sugarcane", 340, 720),
        ("wheat", 180, 400),
        ("rice", 130, 300),
    ],
)
def test_extract_field_cycles_across_crops(crop, cycle_len, total_days):
    from app.science.cycle_extraction import extract_field_cycles, get_crop_config

    cfg = get_crop_config(crop)
    assert cfg.crop_type == crop
    series = _make_series(date(2023, 1, 1), total_days, step_days=10, cycle_len=cycle_len)
    out = extract_field_cycles("FIELD-TEST", series, crop=crop)
    assert out["crop"] == crop
    assert out["provenance"]["causal_only"] is True
    assert out["provenance"]["no_future_leakage"] is True
    assert len(out["boundaries"]) >= 1
    assert out["boundaries"][0]["status"] == "final"
    assert len(out["cycles"]) >= 2
    for row in out["timeline"]:
        assert 0.0 <= row["tau"] <= 1.0


def test_overlong_cycle_flag_triggers_beyond_expected_max():
    from app.science.cycle_extraction import SUGARCANE_CONFIG, assign_causal_cycles

    start = date(2023, 1, 1)
    dates = [(start + timedelta(days=i * 30)).isoformat() for i in range(17)]  # 0..480 days
    cycles, timeline = assign_causal_cycles(dates, [], config=SUGARCANE_CONFIG)
    assert len(cycles) == 1
    assert cycles[0]["overlong"] is True
    assert timeline[-1]["elapsed_days"] == 480
    assert timeline[-1]["overlong"] is True
    assert timeline[-1]["tau"] == 1.0


def test_causal_prefix_invariance_and_cloud_glitch_rejection():
    from app.science.cycle_extraction import (
        WHEAT_CONFIG,
        assign_causal_cycles,
        detect_causal_boundaries,
    )

    # Full timeline with a real harvest around day 180, plus a single-date cloud glitch at day 120
    # Wait: min_cycle_days for wheat is 100, so day 120 drop crosses min_cycle_days,
    # then day 130/140 snap right back to peak -> must be rejected as a glitch!
    series = _make_series(
        date(2024, 1, 1),
        260,
        step_days=10,
        cycle_len=180,
        cloud_glitch_at=120,
    )
    dates = [r["date"] for r in series]
    ndvi = [r["ndvi"] for r in series]

    bounds_full = detect_causal_boundaries(dates, ndvi, config=WHEAT_CONFIG)
    # Cloud glitch at day 120 (2024-04-30) must NOT survive as a final boundary
    glitch_date = (date(2024, 1, 1) + timedelta(days=120)).isoformat()
    assert all(b["date"] != glitch_date for b in bounds_full)
    assert any(b["status"] == "final" for b in bounds_full)

    # Prefix invariance: comparing prefix up to k=21 (day 210, well past harvest & confirmation)
    # against full series + future spikes must produce identical assignments on dates[:18]
    prefix_dates = dates[:22]
    prefix_ndvi = ndvi[:22]
    b_pref = detect_causal_boundaries(prefix_dates, prefix_ndvi, config=WHEAT_CONFIG)
    _, tl_pref = assign_causal_cycles(prefix_dates, b_pref, config=WHEAT_CONFIG)

    altered_dates = dates + ["2024-10-10", "2024-10-20", "2024-10-30"]
    altered_ndvi = ndvi + [0.95, 0.12, 0.90]
    b_alt = detect_causal_boundaries(altered_dates, altered_ndvi, config=WHEAT_CONFIG)
    _, tl_alt = assign_causal_cycles(altered_dates, b_alt, config=WHEAT_CONFIG)

    for p_row, a_row in zip(tl_pref[:18], tl_alt[:18]):
        assert p_row["cycle_index"] == a_row["cycle_index"]
        assert p_row["tau"] == a_row["tau"]


def test_provisional_boundary_upgrades_to_final_after_k_confirm():
    from app.science.cycle_extraction import RICE_CONFIG, detect_causal_boundaries

    series = _make_series(date(2024, 1, 1), 200, step_days=10, cycle_len=130)
    dates = [r["date"] for r in series]
    ndvi = [r["ndvi"] for r in series]

    # Cut right at the trough (day 130 -> index 13) => provisional
    b_prov = detect_causal_boundaries(dates[:14], ndvi[:14], config=RICE_CONFIG)
    assert len(b_prov) == 1
    assert b_prov[0]["status"] == "provisional"

    # Advance k_confirm + 1 steps => upgraded to final
    b_final = detect_causal_boundaries(dates[:17], ndvi[:17], config=RICE_CONFIG)
    assert len(b_final) == 1
    assert b_final[0]["status"] == "final"
    assert b_final[0]["confirmation_count"] >= RICE_CONFIG.k_confirm


def test_multisensor_disambiguation_harvest_vs_artefact():
    from app.science.cycle_extraction import disambiguate_boundary

    # 1) True harvest: sharp ΔVH <= -1.2 dB AND ΔNDMI <= -0.06
    harvest_rows = [
        {"date": "2024-06-01", "vh": -13.0, "vv": -9.0, "ndmi": 0.25},
        {"date": "2024-06-08", "vh": -13.2, "vv": -9.1, "ndmi": 0.23},
        {"date": "2024-06-15", "vh": -17.5, "vv": -11.5, "ndmi": 0.02},
        {"date": "2024-06-22", "vh": -18.0, "vv": -11.8, "ndmi": 0.01},
    ]
    res_h = disambiguate_boundary("2024-06-15", harvest_rows)
    assert res_h["disambiguation_label"] == "harvest_confirmed_multisensor"
    assert res_h["delta_vh_db"] <= -1.2
    assert res_h["delta_ndmi"] <= -0.06

    # 2) Cloud/moisture artefact: optical NDMI drops, SAR VH does NOT drop
    artefact_rows = [
        {"date": "2024-06-01", "vh": -13.0, "vv": -9.0, "ndmi": 0.25},
        {"date": "2024-06-08", "vh": -13.1, "vv": -9.0, "ndmi": 0.24},
        {"date": "2024-06-15", "vh": -13.0, "vv": -9.1, "ndmi": 0.05},
        {"date": "2024-06-22", "vh": -13.2, "vv": -9.0, "ndmi": 0.22},
    ]
    res_a = disambiguate_boundary("2024-06-15", artefact_rows)
    assert res_a["disambiguation_label"] == "possible_cloud_or_moisture_artefact"


def test_run_qa_ablation_on_demo_provider(provider, engine):
    from app.science.cycle_extraction import run_qa_ablation

    fields = provider.list_fields()
    res = run_qa_ablation(provider, engine, field_ids=[fields[0].id], crop="sugarcane")
    assert res["crop"] == "sugarcane"
    assert set(res["results"]) == {"flags_only", "strict_cloud", "spatial_outlier_cloud"}
    for mode, summary in res["results"].items():
        assert summary["fields_evaluated"] == 1
        assert summary["total_field_dates"] >= 1
        assert 0.0 <= summary["retention_rate"] <= 1.0
