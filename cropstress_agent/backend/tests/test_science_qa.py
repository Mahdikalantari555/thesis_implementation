"""QA decoding tests: Landsat C2 QA_PIXEL bitwise logic, convention routing.

Reference: Landsat Collection 2 Level-2 QA_PIXEL bit layout
(0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow,
6 clear, 7 water; 2-bit confidence fields: cloud 8-9, shadow 10-11,
snow 12-13, cirrus 14-15).
"""
from __future__ import annotations

import numpy as np
import pytest

from app.science.qa import (
    HLS_FMASK_V2_NODATA,
    QA_CONVENTIONS,
    QA_FILTER_MODES,
    QAMaskConfig,
    decode_hls_fmask_v2,
    decode_qa_pixel,
    default_config,
    resolve_convention,
    summarize_qa,
    valid_mask,
)


def _bits(**flags_and_confs) -> int:
    """Build a QA_PIXEL value from bit names and confidence levels."""
    bit_pos = {
        "fill": 0, "dilated_cloud": 1, "cirrus": 2, "cloud": 3,
        "cloud_shadow": 4, "snow": 5, "clear": 6, "water": 7,
    }
    conf_pos = {"cloud": 8, "cloud_shadow": 10, "snow": 12, "cirrus": 14}
    conf_rank = {"none": 0, "low": 1, "medium": 2, "high": 3}
    v = 0
    for name, value in flags_and_confs.items():
        if name.endswith("_conf"):
            base = name[: -len("_conf")]
            v |= conf_rank[value] << conf_pos[base]
        elif name in bit_pos:
            if value:
                v |= 1 << bit_pos[name]
        else:
            raise AssertionError(f"unknown flag {name}")
    return v


# --------------------------------------------------------------------------- #
# Bitwise decoding
# --------------------------------------------------------------------------- #

def test_decode_known_bitmask():
    # cloud + clear + high cloud confidence
    qa = np.array([_bits(cloud=True, clear=True, cloud_conf="high")], dtype=np.uint16)
    assert qa[0] == 840  # pinned numeric example
    d = decode_qa_pixel(qa)
    assert bool(d["cloud"][0]) and bool(d["clear"][0])
    assert not bool(d["fill"][0]) and not bool(d["cloud_shadow"][0])
    assert int(d["cloud_confidence"][0]) == 3  # high
    assert int(d["cirrus_confidence"][0]) == 0


def test_all_single_bits_decode():
    names = ["fill", "dilated_cloud", "cirrus", "cloud", "cloud_shadow", "snow", "clear", "water"]
    for i, name in enumerate(names):
        d = decode_qa_pixel(np.array([1 << i], dtype=np.uint16))
        for j, other in enumerate(names):
            assert bool(d[other][0]) == (i == j), (name, other)


def test_default_mask_invalidates_cloud_conditions():
    cfg = default_config("landsat_c2_qa_pixel")
    qa = np.array([
        _bits(clear=True),                                   # valid
        _bits(cloud=True),                                   # invalid
        _bits(cloud_shadow=True),                            # invalid
        _bits(fill=True),                                    # invalid
        _bits(dilated_cloud=True),                           # invalid
        _bits(cirrus=True),                                  # invalid
        _bits(snow=True),                                    # invalid
        _bits(water=True),                                   # valid by default
        _bits(clear=True, cloud_conf="high"),                # invalid via confidence
    ], dtype=np.uint16)
    mask = valid_mask(qa, cfg)
    assert mask.tolist() == [True, False, False, False, False, False, False, True, False]


def test_confidence_threshold_configurable():
    qa = np.array([
        _bits(cloud_conf="low"),
        _bits(cloud_conf="medium"),
        _bits(cloud_conf="high"),
    ], dtype=np.uint16)
    # Only confidence-gated invalidation, threshold high
    cfg_high = QAMaskConfig(
        convention="landsat_c2_qa_pixel",
        invalid_bits=(),
        confidence_conditions=("cloud",),
        min_confidence="high",
    )
    assert valid_mask(qa, cfg_high).tolist() == [True, True, False]
    cfg_medium = QAMaskConfig(
        convention="landsat_c2_qa_pixel",
        invalid_bits=(),
        confidence_conditions=("cloud",),
        min_confidence="medium",
    )
    assert valid_mask(qa, cfg_medium).tolist() == [True, False, False]


def test_water_configurable():
    qa = np.array([_bits(water=True)], dtype=np.uint16)
    assert valid_mask(qa, default_config("landsat_c2_qa_pixel"))[0]
    cfg = QAMaskConfig(convention="landsat_c2_qa_pixel", invalidate_water=True)
    assert not valid_mask(qa, cfg)[0]


def test_nodata_qa_is_invalid():
    qa = np.array([np.nan, float(_bits(clear=True))], dtype=np.float64)
    mask = valid_mask(qa, default_config("landsat_c2_qa_pixel"))
    assert mask.tolist() == [False, True]
    d = decode_qa_pixel(qa)
    assert bool(d["nodata"][0]) and not bool(d["nodata"][1])


# --------------------------------------------------------------------------- #
# Categorical conventions — never Landsat bit rules
# --------------------------------------------------------------------------- #

def test_demo_categorical_convention():
    qa = np.array([0, 1, 2, 3], dtype=np.uint8)
    cfg = default_config("demo_categorical")
    assert valid_mask(qa, cfg).tolist() == [True, False, False, False]


def test_sentinel2_scl_convention():
    # 4 vegetation, 5 soil, 6 water valid; 0 nodata, 3 shadow, 9 cloud-high invalid
    qa = np.array([4, 5, 6, 0, 3, 9, 10, 11], dtype=np.uint8)
    cfg = default_config("sentinel2_scl")
    assert valid_mask(qa, cfg).tolist() == [
        True, True, True, False, False, False, False, False,
    ]


def test_scl_value_never_decoded_as_landsat_bits():
    # SCL class 9 (cloud high probability) as a Landsat bitmask would decode
    # to bits 0+3 (fill+cloud). With the SCL convention the class table is
    # used instead — the decoder functions must not be interchangeable.
    qa = np.array([9], dtype=np.uint8)
    mask_scl = valid_mask(qa, default_config("sentinel2_scl"))
    assert not mask_scl[0]
    # class 4 (vegetation) would be 'cloud_shadow' under Landsat bit rules
    qa4 = np.array([4], dtype=np.uint8)
    assert valid_mask(qa4, default_config("sentinel2_scl"))[0]
    assert not valid_mask(qa4, default_config("landsat_c2_qa_pixel"))[0]


def test_convention_none_treats_all_finite_valid():
    qa = np.array([0.0, 1.0, np.nan])
    mask = valid_mask(qa, default_config("none"))
    assert mask.tolist() == [True, True, False]


# --------------------------------------------------------------------------- #
# Convention resolution + provenance summary
# --------------------------------------------------------------------------- #

def test_resolve_convention_precedence():
    assert resolve_convention(explicit="sentinel2_scl", provider_default="demo_categorical") == "sentinel2_scl"
    assert resolve_convention(dataset_metadata={"qa_convention": "landsat_c2_qa_pixel"}) == "landsat_c2_qa_pixel"
    assert resolve_convention(provider_default="demo_categorical") == "demo_categorical"
    # Declared band hints (metadata, not values)
    assert resolve_convention(band_name="QA_PIXEL") == "landsat_c2_qa_pixel"
    assert resolve_convention(band_unit="qa_bitmask") == "landsat_c2_qa_pixel"
    # No hints at all -> none (never guessed from values)
    assert resolve_convention(band_name="qa", band_unit="flag") == "none"
    with pytest.raises(ValueError):
        resolve_convention(explicit="magic")


def test_resolve_convention_rejects_unknown():
    assert set(QA_CONVENTIONS) == {
        "landsat_c2_qa_pixel", "demo_categorical", "sentinel2_scl",
        "hls_fmask", "hls_fmask_v2", "none",
    }
    assert set(QA_FILTER_MODES) == {"flags_only", "strict_cloud", "spatial_outlier_cloud"}


def test_resolve_convention_gde_band_hints():
    # GeoDataEngine band stems as declared evidence (never value-based).
    assert resolve_convention(band_name="qa_pixel") == "landsat_c2_qa_pixel"
    assert resolve_convention(band_name="scl") == "sentinel2_scl"
    assert resolve_convention(band_name="fmask") == "hls_fmask"
    assert resolve_convention(band_unit="fmask_hls") == "hls_fmask"
    assert resolve_convention(band_unit="fmask_hls_v2") == "hls_fmask_v2"
    # qa60 is supplementary cloud-probability bits, not a validity mask.
    assert resolve_convention(band_name="qa60") == "none"


def test_hls_fmask_masking():
    # HLS Fmask 4+: 0 valid, 1 invalid, 2 cloud, 3 cloud shadow, 4 snow,
    # 5 water. Default invalidates 1-4; water stays valid unless requested.
    qa = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    cfg = default_config("hls_fmask")
    assert cfg.invalid_classes == (1, 2, 3, 4)
    assert valid_mask(qa, cfg).tolist() == [True, False, False, False, False, True]
    cfg_water = QAMaskConfig(convention="hls_fmask", invalidate_water=True)
    assert valid_mask(qa, cfg_water).tolist() == [True, False, False, False, False, False]


def test_summarize_qa_record():
    qa = np.array([
        _bits(clear=True),
        _bits(cloud=True, cloud_conf="high"),
        _bits(cloud=True),
        _bits(clear=True, water=True),
    ], dtype=np.uint16)
    cfg = default_config("landsat_c2_qa_pixel")
    rec = summarize_qa(qa, cfg)
    assert rec["convention"] == "landsat_c2_qa_pixel"
    assert rec["config"]["min_confidence"] == "medium"
    assert rec["n_pixels"] == 4
    assert rec["valid_fraction"] == 0.5
    assert rec["cloud_fraction"] == 0.5
    assert rec["cloud_fraction_source"] == "qa_pixel"
    assert rec["condition_fractions"]["cloud"] == 0.5
    assert rec["condition_fractions"]["clear"] == 0.5
    assert rec["condition_fractions"]["cloud_confidence"]["none"] == 0.75
    assert rec["condition_fractions"]["cloud_confidence"]["high"] == 0.25


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        QAMaskConfig(convention="nope")
    with pytest.raises(ValueError):
        QAMaskConfig(invalid_bits=("volcano",))
    with pytest.raises(ValueError):
        QAMaskConfig(min_confidence="extreme")
    with pytest.raises(ValueError):
        QAMaskConfig(convention="hls_fmask_v2", qa_filter_mode="invalid_mode")


# --------------------------------------------------------------------------- #
# HLS v2.0 bitwise Fmask (snow NEVER masked; 3 qa_filter_mode policies)
# --------------------------------------------------------------------------- #


def test_decode_hls_fmask_v2_bits_and_aot_ignored():
    # bit1 cloud (2), bit2 adj (4), bit3 shadow (8), bit4 snow (16), bit5 water (32), bits6-7 AOT (64|128), 255 nodata
    arr = np.array([0, 2, 4, 8, 16, 32, 64 | 128, HLS_FMASK_V2_NODATA], dtype=np.uint8)
    d = decode_hls_fmask_v2(arr)
    assert d["cloud"].tolist() == [False, True, False, False, False, False, False, False]
    assert d["cloud_adjacent"].tolist() == [False, False, True, False, False, False, False, False]
    assert d["cloud_shadow"].tolist() == [False, False, False, True, False, False, False, False]
    assert d["snow"].tolist() == [False, False, False, False, True, False, False, False]
    assert d["water"].tolist() == [False, False, False, False, False, True, False, False]
    assert d["nodata"].tolist() == [False, False, False, False, False, False, False, True]
    # AOT bits (64|128) are clear land
    assert bool(d["clear"][0]) and bool(d["clear"][6]) and not bool(d["clear"][1]) and not bool(d["clear"][7])


def test_hls_fmask_v2_modes_and_snow_never_masked():
    # Pixels: [clear, cloud, adjacent, shadow, snow, water, nodata]
    qa = np.array([0, 2, 4, 8, 16, 32, 255], dtype=np.uint8)

    # flags_only (default): keeps cloud, adjacent, shadow, snow, water valid; masks only 255 nodata
    m_flags = valid_mask(qa, default_config("hls_fmask_v2", qa_filter_mode="flags_only"))
    assert m_flags.tolist() == [True, True, True, True, True, True, False]

    # strict_cloud: masks cloud/adjacent/shadow, NEVER masks snow (bit 4)
    m_strict = valid_mask(qa, default_config("hls_fmask_v2", qa_filter_mode="strict_cloud"))
    assert m_strict.tolist() == [True, False, False, False, True, True, False]

    # water masked only when explicitly requested
    m_water = valid_mask(
        qa,
        QAMaskConfig(convention="hls_fmask_v2", invalid_bits=(), qa_filter_mode="flags_only", invalidate_water=True),
    )
    assert m_water.tolist() == [True, True, True, True, True, False, False]


def test_hls_fmask_v2_spatial_outlier_cloud_mode():
    # 10 pixels: 8 clear neighbors around ~0.05 reflectance,
    # 1 flagged cloud pixel that looks normal (0.055 -> retained),
    # 1 flagged cloud pixel that is a strong bright outlier (0.85 -> masked),
    # 1 snow-flagged bright pixel (0.85 -> NEVER masked even though bright!).
    qa = np.array([0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 16], dtype=np.uint8)
    blue = np.array([0.04, 0.05, 0.06, 0.05, 0.045, 0.055, 0.05, 0.048, 0.055, 0.85, 0.85], dtype=np.float64)
    cfg = default_config("hls_fmask_v2", qa_filter_mode="spatial_outlier_cloud")
    m = valid_mask(qa, cfg, spectral_bands={"blue": blue})
    assert m[:8].all()
    assert bool(m[8]) is True    # benign false-positive cloud retained
    assert bool(m[9]) is False   # true spectral outlier cloud masked
    assert bool(m[10]) is True   # snow bit 4 NEVER masked

    rec = summarize_qa(qa, cfg, spectral_bands={"blue": blue})
    assert rec["convention"] == "hls_fmask_v2"
    assert rec["cloud_fraction_source"] == "fmask_v2"
    assert rec["snow_fraction"] == pytest.approx(1.0 / 11.0, abs=1e-5)
    assert rec["cloud_fraction"] == pytest.approx(2.0 / 11.0, abs=1e-5)
