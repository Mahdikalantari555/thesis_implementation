import numpy as np
import pandas as pd

from cropstress_agent.backend.app.detection.phase_index import compute_phase


def _series(ndvi, cwc=None, ndwi=None, lst=35.0):
    n = len(ndvi)
    return pd.DataFrame({
        "farm": 1, "dt": pd.date_range("2020-01-01", periods=n, freq="16D"),
        "ndvi": ndvi, "cwc": cwc if cwc is not None else np.array(ndvi) * 0.8,
        "ndwi": ndwi if ndwi is not None else np.array(ndvi) * 0.5,
        "lst_c": lst})


def test_bare_soil_always_rest():
    out = compute_phase(_series([0.12, 0.15, 0.11, 0.14, 0.12, 0.13] * 4))
    assert (out.phase_state == "rest").all()


def test_full_cycle_states_and_index_range():
    ndvi = [0.15]*4 + [0.3, 0.45, 0.6, 0.75] + [0.8]*6 + [0.6, 0.4, 0.2] + [0.15]*4
    out = compute_phase(_series(ndvi))
    assert out.gpi.between(0, 1).all()
    assert "rising" in set(out.phase_state)
    assert "peak" in set(out.phase_state)
    assert out.phase_state.iloc[-1] == "rest"


def test_cover_formula_weights():
    out = compute_phase(_series([0.2, 0.4, 0.6, 0.8, 0.6, 0.4] * 3))
    expect = 0.5 * out.L_ndvi + 0.3 * out.L_cwc + 0.2 * out.L_ndwi
    assert np.allclose(out.cover, expect)
