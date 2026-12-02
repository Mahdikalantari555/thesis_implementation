"""Calibration tests: Collection 2 constants, double-scaling guard, NoData-first."""
from __future__ import annotations

import numpy as np
import pytest

from app.science.calibration import (
    LANDSAT_C2_SR_OFFSET,
    LANDSAT_C2_SR_SCALE,
    LANDSAT_C2_ST_OFFSET,
    LANDSAT_C2_ST_SCALE,
    apply_calibration,
    landsat_c2_defaults,
    normalize_unit,
)


def test_collection2_constants():
    assert LANDSAT_C2_SR_SCALE == 0.0000275
    assert LANDSAT_C2_SR_OFFSET == -0.2
    assert LANDSAT_C2_ST_SCALE == 0.00341802
    assert LANDSAT_C2_ST_OFFSET == 149.0


def test_collection2_sr_dn_calibrated():
    # DN 18182 -> 18182*2.75e-5 - 0.2 = 0.30000050 (±1e-5 of 0.3)
    raw = np.array([[18182]], dtype=np.uint16)
    res = apply_calibration(
        raw, scale=LANDSAT_C2_SR_SCALE, offset=LANDSAT_C2_SR_OFFSET,
        nodata=0, source_dtype="uint16", unit="reflectance",
    )
    assert res.array[0, 0] == pytest.approx(0.3, abs=1e-5)
    assert res.record["scale_applied"] is True
    assert res.record["unit"] == "reflectance"
    assert res.record["problems"] == []


def test_collection2_st_dn_to_kelvin():
    # DN 45000 -> 45000*0.00341802 + 149.0 = 302.8109 K
    raw = np.array([[45000]], dtype=np.uint16)
    res = apply_calibration(
        raw, scale=LANDSAT_C2_ST_SCALE, offset=LANDSAT_C2_ST_OFFSET,
        nodata=0, source_dtype="uint16", unit="kelvin",
    )
    assert res.array[0, 0] == pytest.approx(302.8109, abs=1e-3)
    assert 150.0 <= res.array[0, 0] <= 400.0


def test_never_scale_twice_float_source_guard():
    # A float raster carrying a DN-style scale tag must NOT be rescaled.
    raw = np.array([[0.3]], dtype=np.float32)
    res = apply_calibration(
        raw, scale=LANDSAT_C2_SR_SCALE, offset=LANDSAT_C2_SR_OFFSET,
        nodata=None, source_dtype="float32", unit="reflectance",
    )
    assert res.array[0, 0] == pytest.approx(0.3)
    assert res.record["scale_applied"] is False
    assert any("double_scaling_guard" in p for p in res.record["problems"])


def test_calibrated_on_disk_false_forces_application():
    raw = np.array([[18182.0]], dtype=np.float32)
    res = apply_calibration(
        raw, scale=LANDSAT_C2_SR_SCALE, offset=LANDSAT_C2_SR_OFFSET,
        source_dtype="float32", unit="reflectance", calibrated_on_disk=False,
    )
    assert res.array[0, 0] == pytest.approx(0.3, abs=1e-5)
    assert res.record["scale_applied"] is True


def test_calibrated_on_disk_true_blocks_application():
    raw = np.array([[18182]], dtype=np.uint16)
    res = apply_calibration(
        raw, scale=LANDSAT_C2_SR_SCALE, offset=LANDSAT_C2_SR_OFFSET,
        source_dtype="uint16", unit="reflectance", calibrated_on_disk=True,
    )
    assert res.array[0, 0] == pytest.approx(18182.0)
    assert res.record["scale_applied"] is False
    assert any("declared_calibrated" in p for p in res.record["problems"])


def test_nodata_converted_before_scaling():
    # nodata sentinel must become NaN — not be scaled into a fake observation
    raw = np.array([[0, 18182]], dtype=np.uint16)
    res = apply_calibration(
        raw, scale=LANDSAT_C2_SR_SCALE, offset=LANDSAT_C2_SR_OFFSET,
        nodata=0, source_dtype="uint16", unit="reflectance",
    )
    assert np.isnan(res.array[0, 0])          # not -0.2 !
    assert res.array[0, 1] == pytest.approx(0.3, abs=1e-5)
    assert res.record["n_invalid"] == 1


def test_implicit_zero_nodata_for_integer_reflectance():
    raw = np.array([[0, 5000]], dtype=np.uint16)
    res = apply_calibration(raw, scale=1.0, offset=0.0, nodata=None,
                            source_dtype="uint16", unit="reflectance")
    assert np.isnan(res.array[0, 0])
    assert res.record["implicit_zero_nodata"] is True
    assert res.array[0, 1] == pytest.approx(5000.0)


def test_qa_flag_band_never_scaled_no_implicit_nodata():
    raw = np.array([[0, 255, 840]], dtype=np.uint16)
    res = apply_calibration(raw, scale=LANDSAT_C2_SR_SCALE, offset=LANDSAT_C2_SR_OFFSET,
                            nodata=255, source_dtype="uint16", unit="qa_bitmask")
    assert res.array[0, 0] == 0.0 and res.array[0, 2] == 840.0
    assert np.isnan(res.array[0, 1])
    assert res.record["scale_applied"] is False
    assert any("qa_flag" in p for p in res.record["problems"])
    # qa=0 (all bits clear) stays 0 — no implicit zero-nodata for flags
    raw2 = np.array([[0]], dtype=np.uint8)
    res2 = apply_calibration(raw2, nodata=None, source_dtype="uint8", unit="flag")
    assert res2.array[0, 0] == 0.0


def test_range_validation_reports_but_does_not_alter():
    raw = np.array([[0.5, 5.0]], dtype=np.float32)
    res = apply_calibration(raw, source_dtype="float32", unit="reflectance")
    assert res.array[0, 1] == pytest.approx(5.0)  # value untouched
    assert res.record["out_of_range_fraction"] == pytest.approx(0.5)
    assert any(p.startswith("out_of_range_values:reflectance") for p in res.record["problems"])


def test_kelvin_range_validation():
    raw = np.array([[100.0, 300.0]], dtype=np.float32)  # 100 K implausible
    res = apply_calibration(raw, source_dtype="float32", unit="kelvin")
    assert any(p.startswith("out_of_range_values:kelvin") for p in res.record["problems"])


def test_landsat_c2_defaults_lookup():
    assert landsat_c2_defaults("nir") == (LANDSAT_C2_SR_SCALE, LANDSAT_C2_SR_OFFSET)
    assert landsat_c2_defaults("swir2") == (LANDSAT_C2_SR_SCALE, LANDSAT_C2_SR_OFFSET)
    assert landsat_c2_defaults("lst") == (LANDSAT_C2_ST_SCALE, LANDSAT_C2_ST_OFFSET)
    assert landsat_c2_defaults("thermal") == (LANDSAT_C2_ST_SCALE, LANDSAT_C2_ST_OFFSET)
    assert landsat_c2_defaults("qa", unit="flag") is None
    assert landsat_c2_defaults("ndvi", unit="index") is None


def test_unit_normalization():
    assert normalize_unit("Surface_Reflectance") == "reflectance"
    assert normalize_unit("temperature") == "kelvin"
    assert normalize_unit("QA_BITMASK") == "flag"
    assert normalize_unit("index") == "index"
    assert normalize_unit(None) == "unitless"
    assert normalize_unit("weird") == "unitless"
