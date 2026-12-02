"""Index registry + pixel export endpoint tests (mock provider, CPU-only)."""
from __future__ import annotations

import numpy as np
import pytest


def test_index_registry():
    from app.detection.indices import compute_index, available_indices

    b = {
        "blue": np.array([0.1]),
        "green": np.array([0.2]),
        "red": np.array([0.3]),
        "nir": np.array([0.6]),
        "swir1": np.array([0.4]),
        "swir2": np.array([0.3]),
    }
    for name in ("ndvi", "savi", "ndmi", "ndwi"):
        assert name in available_indices()
        out = compute_index(name, b)
        assert out.shape == (1,)
        assert np.isfinite(out).all()
    with pytest.raises(KeyError):
        compute_index("nope", b)


@pytest.fixture(scope="module")
def client(settings):
    from fastapi.testclient import TestClient
    from app.api import create_app

    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def test_export_pixels_mock(client, settings):
    from app.providers.factory import create_provider

    prov = create_provider(settings)
    dates = [s.date for s in prov.list_scenes()]
    assert dates, "mock provider returned no scenes"
    r = client.get(f"/api/export/pixels?date={dates[0]}&max_pixels=500")
    assert r.status_code == 200
    body = r.json()
    assert body["n_pixels"] > 0
    assert set(body["classes"].keys()) == {"healthy", "low_stress", "high_stress", "uncertain"}
    assert sum(body["classes"].values()) == body["n_pixels"]


def test_export_unknown_scene_404(client):
    assert client.get("/api/export/pixels?date=2031-01-01").status_code == 404
