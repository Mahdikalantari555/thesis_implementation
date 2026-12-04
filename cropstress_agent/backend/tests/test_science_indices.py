"""Index registry tests: pinned numeric examples, NaN semantics, versions."""
from __future__ import annotations

import numpy as np
import pytest

from app.science.indices import (
    REGISTRY,
    REGISTRY_VERSION,
    MissingBandError,
    available_indices,
    compute_index,
    compute_index_unclipped,
    index_definitions,
    indices_computable,
    required_bands,
)


def _bands(**kw) -> dict:
    return {k: np.array([v], dtype=np.float64) for k, v in kw.items()}


# --------------------------------------------------------------------------- #
# Pinned numeric examples (known-value unit tests per source-request §2)
# --------------------------------------------------------------------------- #

def test_ndvi_known_value():
    out = compute_index("ndvi", _bands(nir=0.5, red=0.1))
    assert out[0] == pytest.approx(0.666667, abs=1e-6)


def test_savi_known_values_default_and_custom_L():
    b = _bands(nir=0.5, red=0.1)
    # L = 0.5 (default): 1.5*0.4/(0.6+0.5) = 0.545455
    assert compute_index("savi", b)[0] == pytest.approx(0.545455, abs=1e-6)
    # L = 0.75: 1.75*0.4/(0.6+0.75) = 0.518519
    assert compute_index("savi", b, params={"L": 0.75})[0] == pytest.approx(0.518519, abs=1e-6)


def test_ndmi_known_value():
    out = compute_index("ndmi", _bands(nir=0.5, swir1=0.3))
    assert out[0] == pytest.approx(0.25, abs=1e-9)


def test_ndwi_mcfeeters_known_value():
    out = compute_index("ndwi", _bands(green=0.2, nir=0.5))
    assert out[0] == pytest.approx(-0.428571, abs=1e-6)


def test_ndwi_gao_equals_ndmi():
    b = _bands(nir=0.5, swir1=0.3)
    assert compute_index("ndwi_gao", b)[0] == pytest.approx(compute_index("ndmi", b)[0])


def test_evi_known_value():
    # 2.5*(0.5-0.1)/(0.5 + 6*0.1 - 7.5*0.2 + 1) = 1.0/0.6 = 1.666667
    out = compute_index("evi", _bands(nir=0.5, red=0.1, blue=0.2))
    assert out[0] == pytest.approx(1.666667, abs=1e-6)


def test_msi_known_value():
    out = compute_index("msi", _bands(swir1=0.3, nir=0.5))
    assert out[0] == pytest.approx(0.6, abs=1e-9)


def test_ndre_known_value():
    # (0.5 - 0.3) / (0.5 + 0.3) = 0.25
    out = compute_index("ndre", _bands(nir=0.5, rededge1=0.3))
    assert out[0] == pytest.approx(0.25, abs=1e-9)


def test_vh_vv_sar_difference_known_value_preserves_zero():
    out = compute_index("vh_vv", _bands(vh=-15.5, vv=-9.5))
    assert out[0] == pytest.approx(-6.0, abs=1e-9)
    # 0.0 dB is a valid measurement, never dropped
    out_zero = compute_index("vh_vv", _bands(vh=0.0, vv=-5.0))
    assert out_zero[0] == pytest.approx(5.0, abs=1e-9)


# --------------------------------------------------------------------------- #
# Missing-data behavior: NaN, never fabricated values
# --------------------------------------------------------------------------- #

def test_nan_input_propagates_to_all_dependent_indices():
    b = _bands(nir=np.nan, red=0.1, green=0.2, swir1=0.3, blue=0.2, rededge1=0.2, vv=-10.0, vh=np.nan)
    for name in ("ndvi", "savi", "ndmi", "ndwi", "evi", "msi", "ndre", "vh_vv"):
        out = compute_index(name, b)
        assert np.isnan(out[0]), name


def test_zero_denominator_yields_nan_not_zero():
    out = compute_index("ndvi", _bands(nir=0.0, red=0.0))
    assert np.isnan(out[0])
    out = compute_index("msi", _bands(nir=0.0, swir1=0.3))
    assert np.isnan(out[0])


def test_extreme_values_clipped_to_valid_range_only():
    bands = _bands(nir=10.0, red=-5.0)
    assert compute_index_unclipped("ndvi", bands)[0] == 3.0
    out = compute_index("ndvi", bands)
    assert out[0] == 1.0  # mathematical bound, NaN would survive clipping
    out_nan = compute_index("ndvi", _bands(nir=np.nan, red=-5.0))
    assert np.isnan(out_nan[0])


def test_missing_band_raises_keyerror_subclass():
    with pytest.raises(MissingBandError):
        compute_index("ndmi", _bands(nir=0.5))
    with pytest.raises(KeyError):
        compute_index("evi", _bands(nir=0.5, red=0.1))  # blue missing
    # MissingBandError is a KeyError -> backwards-compatible exception type
    assert issubclass(MissingBandError, KeyError)


def test_unknown_index_raises():
    with pytest.raises(KeyError):
        compute_index("nope", _bands(nir=0.5, red=0.1))


# --------------------------------------------------------------------------- #
# Registry metadata (formula / bands / version / assumptions)
# --------------------------------------------------------------------------- #

def test_registry_metadata_complete():
    expected = {"ndvi", "savi", "ndmi", "ndwi", "ndwi_gao", "evi", "msi"}
    assert expected <= set(available_indices())
    defs = index_definitions()
    for name in expected:
        d = defs[name]
        assert d["version"]
        assert d["formula"]
        assert d["required_bands"]
        assert d["assumptions"]
        assert d["missing_data"] == "nan"
        assert len(d["valid_range"]) == 2
    assert REGISTRY["savi"].to_dict()["params"] == {"L": 0.5}
    assert "McFeeters" in defs["ndwi"]["formula"] + defs["ndwi"]["assumptions"]


def test_required_bands_and_computability():
    assert required_bands("evi") == ("blue", "red", "nir")
    comp = indices_computable(["red", "nir", "green"])
    assert comp["ndvi"] and comp["savi"] and comp["ndwi"]
    assert not comp["evi"] and not comp["ndmi"] and not comp["msi"]


def test_registry_version_bumped():
    assert REGISTRY_VERSION == "2.1.0"
    assert len(REGISTRY) == 9
    assert {"ndre", "vh_vv"} <= set(REGISTRY)


def test_unknown_param_rejected():
    with pytest.raises(ValueError):
        compute_index("ndvi", _bands(nir=0.5, red=0.1), params={"L": 0.5})


def test_array_shapes_preserved():
    nir = np.full((3, 4), 0.5)
    red = np.full((3, 4), 0.1)
    out = compute_index("ndvi", {"nir": nir, "red": red})
    assert out.shape == (3, 4)
