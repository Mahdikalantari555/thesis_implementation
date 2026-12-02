"""Index registry compat + pixel export endpoint tests (scientific contract).

The export must never manufacture ground-truth labels: `label` is null
unless an expert annotation exists (annotation join is covered in
test_api_annotations.py). Coordinates must come from the true affine
transform; QA is exported decoded; truncation is reported.
"""
from __future__ import annotations

import csv
import io

import numpy as np
import pytest


def test_index_registry_compat_import():
    # Historical import path still works (re-export of app.science.indices).
    from app.detection.indices import compute_index, available_indices, INDEX_REGISTRY

    b = {
        "blue": np.array([0.1]),
        "green": np.array([0.2]),
        "red": np.array([0.3]),
        "nir": np.array([0.6]),
        "swir1": np.array([0.4]),
        "swir2": np.array([0.3]),
    }
    for name in ("ndvi", "savi", "ndmi", "ndwi", "evi", "msi"):
        assert name in available_indices()
        out = compute_index(name, b)
        assert out.shape == (1,)
        assert np.isfinite(out).all()
    assert "ndvi" in INDEX_REGISTRY
    with pytest.raises(KeyError):
        compute_index("nope", b)


@pytest.fixture(scope="module")
def client(settings):
    from fastapi.testclient import TestClient
    from app.api import create_app

    app = create_app(settings)
    with TestClient(app) as c:
        yield c


def _read_csv(client, body):
    r = client.get(body["download_url"])
    assert r.status_code == 200
    return list(csv.DictReader(io.StringIO(r.text)))


def test_export_pixels_null_labels_and_structure(client, settings):
    from app.providers.factory import create_provider
    from app.science.spatial import pixel_to_lonlat

    prov = create_provider(settings)
    dates = [s.date for s in prov.list_scenes()]
    assert dates, "mock provider returned no scenes"
    date = dates[0]

    r = client.get(f"/api/export/pixels?date={date}&max_pixels=500&include_detection=false")
    assert r.status_code == 200
    body = r.json()

    # The fabricated-label contract is gone.
    assert "classes" not in body
    assert "thresholds" not in body
    assert body["n_pixels"] > 0
    assert body["annotated_pixels"] == 0          # no expert annotations exist
    assert body["label_source_counts"] == {"expert_pixel": 0, "expert_field": 0}
    assert "null unless an expert annotation exists" in body["note"]

    rows = _read_csv(client, body)
    assert len(rows) == body["n_pixels"] <= 500

    # Every label cell is null/empty — never an algorithmic class.
    assert all(row["label"] == "" for row in rows)
    assert all(row["label_source"] == "" for row in rows)
    assert all(row["annotation_id"] == "" for row in rows)

    # valid_only default: exported pixels pass the demo QA convention.
    assert all(row["observation_valid"] == "1" for row in rows)
    assert all(row["qa_class"] in ("0", "") for row in rows)

    # Affine-correct coordinates: recompute from the scene transform.
    scene = prov.get_scene(date)
    sample = rows[0]
    lon_exp, lat_exp = pixel_to_lonlat(
        scene.raster.transform, scene.raster.crs, int(sample["row"]), int(sample["col"])
    )
    assert float(sample["lon"]) == pytest.approx(lon_exp, abs=1e-6)
    assert float(sample["lat"]) == pytest.approx(lat_exp, abs=1e-6)

    # Missing bands are absent (empty), never zeros. First demo date has no LST.
    assert all(row["lst"] == "" for row in rows)

    # Explicit column naming covers bands + indices + QA + provenance keys.
    for col in ("field_id", "date", "row", "col", "x", "y", "lon", "lat", "crs",
                "blue", "green", "red", "nir", "swir1", "swir2", "lst",
                "ndvi", "savi", "ndmi", "ndwi", "evi", "msi",
                "qa_raw", "observation_valid", "label", "label_source",
                "label_confidence", "annotation_id"):
        assert col in rows[0], col


def test_export_truncation_reported(client, settings):
    from app.providers.factory import create_provider

    prov = create_provider(settings)
    date = [s.date for s in prov.list_scenes()][0]
    r = client.get(f"/api/export/pixels?date={date}&max_pixels=10&include_detection=false")
    body = r.json()
    assert body["truncated"] is True
    assert body["n_pixels"] == 10
    assert body["n_candidates"] > 10
    assert body["exported_rows"] is not None
    assert body["exported_extent"] is not None
    prov_info = body["provenance"]["export"]
    assert prov_info["truncated"] is True


def test_export_provenance_sidecar(client, settings):
    from app.providers.factory import create_provider

    prov = create_provider(settings)
    date = [s.date for s in prov.list_scenes()][0]
    r = client.get(f"/api/export/pixels?date={date}&max_pixels=50&include_detection=false")
    body = r.json()
    prov_rec = body["provenance"]

    # dataset + calibration + QA + index versions + annotation semantics
    assert prov_rec["dataset"]["synthetic"] is True
    assert prov_rec["qa"]["convention"] == "demo_categorical"
    assert prov_rec["indices"]["ndvi"]["version"] == "1.0.0"
    assert prov_rec["indices"]["savi"]["formula"].count("L") >= 1
    assert prov_rec["annotations"]["label_semantics"].startswith("expert observational")
    assert prov_rec["detection"] is None          # include_detection=false
    blue_rec = prov_rec["calibration"]["blue"]
    assert blue_rec["scale_applied"] is True      # demo stores uint16 DNs
    assert blue_rec["unit"] == "reflectance"
    assert prov_rec["generated_at"]

    # the sidecar file exists and is downloadable
    side = client.get(f"/api/exports/{body['provenance_file']}")
    assert side.status_code == 200
    assert side.json()["dataset"]["synthetic"] is True


def test_export_with_detection_evidence(client, settings):
    from app.providers.factory import create_provider

    prov = create_provider(settings)
    date = [s.date for s in prov.list_scenes()][0]
    r = client.get(f"/api/export/pixels?date={date}&max_pixels=50")
    body = r.json()
    assert body["detection_available"] is True
    det = body["provenance"]["detection"]
    assert det["granularity"] == "patch_8px"
    assert "robust_zscore" in det["score_columns"]
    method_records = {record["score_name"]: record for record in det["methods"]}
    assert method_records["robust_zscore"]["estimator"] == "median_mad"
    assert "NOT verified stress labels" in det["note"]
    rows = _read_csv(client, body)
    assert "anomaly_score" in rows[0]
    assert "rank_robust_zscore" in rows[0]


def test_export_provenance_names_actual_fallback_estimators(settings, tmp_path, monkeypatch):
    from dataclasses import replace

    from fastapi.testclient import TestClient
    from sklearn.covariance import MinCovDet
    from sklearn.neighbors import LocalOutlierFactor

    import app.agent as agent_pkg
    from app.api import create_app
    from app.providers.factory import create_provider

    # create_app uses a process-level service cache. Isolate this forced-fallback
    # app from the module-scoped API client so it cannot reuse precomputed scores.
    monkeypatch.setattr(agent_pkg, "_services", None)

    def fail_lof_scores(self, values):  # noqa: ARG001
        raise RuntimeError("forced LOF scoring failure")

    def fail_mcd_fit(self, values):  # noqa: ARG001
        raise RuntimeError("forced MCD fit failure")

    monkeypatch.setattr(LocalOutlierFactor, "score_samples", fail_lof_scores)
    monkeypatch.setattr(MinCovDet, "fit", fail_mcd_fit)
    isolated = replace(
        settings,
        db_path=tmp_path / "fallbacks.db",
        evidence_dir=tmp_path / "evidence",
        cache_dir=tmp_path / "cache",
    )
    date = create_provider(isolated).scene_dates()[0]

    with TestClient(create_app(isolated)) as fallback_client:
        response = fallback_client.get(
            f"/api/export/pixels?date={date}&max_pixels=25&include_detection=true"
        )
    assert response.status_code == 200
    detection = response.json()["provenance"]["detection"]
    records = {record["score_name"]: record for record in detection["methods"]}

    lof = records["local_outlier_factor"]
    assert lof["method"] == "lof"
    assert lof["estimator"] == "zero_scores"
    assert lof["fallback"] == "zero_scores"
    assert "forced LOF scoring failure" in lof["reason"]

    mahalanobis = records["robust_mahalanobis"]
    assert mahalanobis["method"] == "mahalanobis"
    assert mahalanobis["estimator"] == "empirical_covariance"
    assert mahalanobis["fallback"] == "empirical_covariance"
    assert "forced MCD fit failure" in mahalanobis["reason"]
    assert {record["score_name"] for record in detection["fallbacks"]} >= {
        "local_outlier_factor", "robust_mahalanobis"
    }


def test_export_scene_scope_has_more_candidates(client, settings):
    from app.providers.factory import create_provider

    prov = create_provider(settings)
    date = [s.date for s in prov.list_scenes()][0]
    fields = client.get(f"/api/export/pixels?date={date}&max_pixels=1&include_detection=false").json()
    scene = client.get(
        f"/api/export/pixels?date={date}&max_pixels=1&scope=scene&include_detection=false"
    ).json()
    assert scene["n_candidates"] >= fields["n_candidates"]


def test_export_unknown_scene_404(client):
    assert client.get("/api/export/pixels?date=2031-01-01").status_code == 404


def test_export_unknown_field_404(client, settings):
    from app.providers.factory import create_provider

    prov = create_provider(settings)
    date = [s.date for s in prov.list_scenes()][0]
    r = client.get(f"/api/export/pixels?date={date}&field_id=NOPE&include_detection=false")
    assert r.status_code == 404
