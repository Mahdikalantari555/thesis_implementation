"""Annotation REST API tests: CRUD, revisions, exports, pixel-export join."""
from __future__ import annotations

import csv
import io
import json
from dataclasses import replace

import pytest


@pytest.fixture(scope="module")
def ann_settings(settings, tmp_path_factory):
    var = tmp_path_factory.mktemp("ann_var")
    return replace(settings, db_path=var / "annotations.db")


@pytest.fixture(scope="module")
def client(ann_settings):
    from fastapi.testclient import TestClient
    from app.api import create_app

    app = create_app(ann_settings)
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def demo_scene(ann_settings):
    from app.providers.factory import create_provider

    prov = create_provider(ann_settings)
    dates = [s.date for s in prov.list_scenes()]
    fields = prov.list_fields()
    fld = fields[0]
    return prov, dates[0], fld


def test_taxonomy(client):
    r = client.get("/api/annotations/taxonomy")
    assert r.status_code == 200
    body = r.json()
    from app.annotations.store import DEFAULT_CAUSES, DEFAULT_LABELS

    assert body["labels"] == list(DEFAULT_LABELS)
    assert body["causes"] == list(DEFAULT_CAUSES)
    assert "not causal diagnoses" in body["note"]


def test_create_pixel_annotation_resolves_geometry(client, demo_scene):
    prov, date, fld = demo_scene
    lon, lat = (round(fld.centroid[0], 6), round(fld.centroid[1], 6))
    r = client.post("/api/annotations", json={
        "entity_type": "pixel",
        "label": "possible_vegetation_stress",
        "annotator": "expert-1",
        "field_id": fld.id,
        "lon": lon, "lat": lat,
        "date_start": date, "date_end": date,
        "confidence": 0.7,
        "notes": "NDVI dip vs. neighbours",
    })
    assert r.status_code == 201, r.text
    ann = r.json()
    # exact inverse-affine resolution — matches the provider's own answer
    rc = prov.pixel_from_lonlat(date, lon, lat)
    assert (ann["pixel_row"], ann["pixel_col"]) == rc
    assert ann["cause"] is None                  # never mandatory
    assert ann["dataset_version"]                # auto-captured provenance
    assert ann["feature_version"].startswith("indices-")


def test_create_from_rowcol_fills_lonlat(client, demo_scene):
    prov, date, fld = demo_scene
    r = client.post("/api/annotations", json={
        "entity_type": "pixel", "label": "uncertain", "annotator": "expert-1",
        "field_id": fld.id, "pixel_row": 12, "pixel_col": 34,
    })
    assert r.status_code == 201
    ann = r.json()
    lon_exp, lat_exp = prov.pixel_lonlat(date, 12, 34)
    assert ann["lon"] == pytest.approx(lon_exp, abs=1e-6)
    assert ann["lat"] == pytest.approx(lat_exp, abs=1e-6)


def test_create_validation_errors(client, demo_scene):
    prov, date, fld = demo_scene
    # causal diagnosis as label -> rejected
    r = client.post("/api/annotations", json={
        "entity_type": "pixel", "label": "water_stress", "annotator": "e",
        "pixel_row": 1, "pixel_col": 1,
    })
    assert r.status_code == 400
    # unknown field -> 404
    r = client.post("/api/annotations", json={
        "entity_type": "field", "field_id": "NOPE", "label": "normal", "annotator": "e",
    })
    assert r.status_code == 404
    # pixel without any location -> 400
    r = client.post("/api/annotations", json={
        "entity_type": "pixel", "label": "normal", "annotator": "e",
    })
    assert r.status_code == 400
    # bad date -> 400
    r = client.post("/api/annotations", json={
        "entity_type": "field", "field_id": fld.id, "label": "normal",
        "annotator": "e", "date_start": "05/01/2024",
    })
    assert r.status_code == 400


def test_field_annotation_defaults_centroid(client, demo_scene):
    prov, date, fld = demo_scene
    r = client.post("/api/annotations", json={
        "entity_type": "field", "field_id": fld.id, "label": "growth_anomaly",
        "annotator": "expert-2", "confidence": 0.6,
    })
    assert r.status_code == 201
    ann = r.json()
    assert ann["lon"] == pytest.approx(fld.centroid[0], abs=1e-6)
    assert ann["date_start"] is None and ann["date_end"] is None  # whole history


def test_list_and_filters(client, demo_scene):
    prov, date, fld = demo_scene
    r = client.get("/api/annotations", params={"field_id": fld.id})
    assert r.status_code == 200
    assert r.json()["count"] >= 3
    r = client.get("/api/annotations", params={"annotator": "expert-2"})
    assert all(a["annotator"] == "expert-2" for a in r.json()["annotations"])
    r = client.get("/api/annotations", params={"label": "uncertain"})
    assert all(a["label"] == "uncertain" for a in r.json()["annotations"])


def test_revision_and_review_workflow(client):
    # revise the "uncertain" pixel annotation created above
    created = client.get("/api/annotations", params={"label": "uncertain"}).json()["annotations"][0]
    ann_id = created["id"]

    r = client.put(f"/api/annotations/{ann_id}", json={
        "editor": "expert-3", "comment": "May imagery shows recovery",
        "label": "normal", "confidence": 0.9,
    })
    assert r.status_code == 200
    updated = r.json()
    assert updated["label"] == "normal"
    assert updated["current_revision"] == 2

    full = client.get(f"/api/annotations/{ann_id}", params={"revisions": "true"}).json()
    assert [rev["payload"]["label"] for rev in full["revisions"]] == ["uncertain", "normal"]
    assert full["revisions"][1]["comment"] == "May imagery shows recovery"

    r = client.post(f"/api/annotations/{ann_id}/review", json={
        "editor": "reviewer-1", "status": "reviewed", "comment": "confirmed",
    })
    assert r.status_code == 200
    assert r.json()["status"] == "reviewed"
    assert r.json()["reviewer"] == "reviewer-1"


def test_export_csv_and_geojson(client, demo_scene):
    prov, date, fld = demo_scene
    r = client.get("/api/annotations/export/csv")
    assert r.status_code == 200
    assert "text/csv" in r.headers["content-type"]
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert rows, "expected at least one annotation row"
    row = rows[0]
    for col in ("annotation_id", "entity_type", "scope_start", "scope_end", "field_id",
                "pixel_row", "pixel_col", "lon", "lat", "label", "cause", "confidence",
                "annotator", "status", "dataset_version", "feature_version"):
        assert col in row

    r = client.get("/api/annotations/export/geojson")
    assert r.status_code == 200
    gj = json.loads(r.text)
    assert gj["type"] == "FeatureCollection"
    assert gj["features"]
    pixel_feats = [f for f in gj["features"] if f["properties"]["entity_type"] == "pixel"]
    assert pixel_feats and pixel_feats[0]["geometry"]["type"] == "Point"
    field_feats = [f for f in gj["features"] if f["properties"]["entity_type"] == "field"]
    assert field_feats and field_feats[0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_pixel_export_joins_expert_annotation(client, demo_scene):
    """The redesigned export: label comes ONLY from the annotation store."""
    prov, date, _fld0 = demo_scene
    # use a field that no earlier test annotated -> clean baseline
    fld = prov.list_fields()[1]
    # baseline: unannotated export has null labels
    r = client.get(f"/api/export/pixels?date={date}&field_id={fld.id}"
                   f"&max_pixels=2000&include_detection=false")
    body = r.json()
    csv_rows = list(csv.DictReader(io.StringIO(client.get(body["download_url"]).text)))
    assert all(row["label"] == "" for row in csv_rows)

    # annotate one exact pixel of this field/date
    target = next(row for row in csv_rows if row["field_id"] == fld.id)
    row_i, col_i = int(target["row"]), int(target["col"])
    r = client.post("/api/annotations", json={
        "entity_type": "pixel", "label": "severe_growth_anomaly", "annotator": "expert-9",
        "field_id": fld.id, "pixel_row": row_i, "pixel_col": col_i,
        "date_start": date, "date_end": date, "confidence": 0.95,
        "cause": "water_related",
    })
    assert r.status_code == 201
    ann_id = r.json()["id"]

    # annotated-only export returns exactly that pixel, with provenance
    r = client.get(f"/api/export/pixels?date={date}&field_id={fld.id}"
                   f"&max_pixels=2000&include_detection=false&include_unannotated=false")
    body = r.json()
    assert body["n_pixels"] == 1
    assert body["annotated_pixels"] == 1
    assert body["label_source_counts"]["expert_pixel"] == 1
    rows = list(csv.DictReader(io.StringIO(client.get(body["download_url"]).text)))
    assert rows[0]["label"] == "severe_growth_anomaly"
    assert rows[0]["label_source"] == "expert_pixel"
    assert rows[0]["annotation_id"] == ann_id
    assert rows[0]["label_confidence"] == "0.950"
    # the cause is NOT part of the label column (kept separate in the store)
    assert "cause" not in rows[0] or rows[0].get("cause") in ("", None)

    # full export: the annotated pixel carries the label, all others null
    r = client.get(f"/api/export/pixels?date={date}&field_id={fld.id}"
                   f"&max_pixels=5000&include_detection=false")
    body = r.json()
    assert body["annotated_pixels"] == 1
    rows = list(csv.DictReader(io.StringIO(client.get(body["download_url"]).text)))
    labeled = [row for row in rows if row["label"]]
    assert len(labeled) == 1 and labeled[0]["annotation_id"] == ann_id


def test_annotated_pixel_survives_truncation(client, demo_scene):
    """Regression: truncation must never drop expert-labeled pixels.

    Annotated-only exports resolve the annotation join BEFORE applying
    max_pixels; full exports prioritize annotated candidates so labels
    survive row-major truncation.
    """
    prov, date, _fld0 = demo_scene
    fld = prov.list_fields()[3]
    fm = prov.field_mask(date)
    fields = prov.list_fields()
    num = fields.index(fld) + 1
    import numpy as np

    rc = np.argwhere(fm == num)
    assert len(rc) > 60, "test needs a field with enough pixels"
    # pick a pixel late in row-major order (would be truncated away first)
    row_i, col_i = (int(v) for v in rc[int(len(rc) * 0.9)])
    r = client.post("/api/annotations", json={
        "entity_type": "pixel", "label": "growth_anomaly", "annotator": "expert-trunc",
        "field_id": fld.id, "pixel_row": row_i, "pixel_col": col_i,
        "date_start": date, "date_end": date,
    })
    assert r.status_code == 201
    ann_id = r.json()["id"]

    # annotated-only export with a tiny max_pixels still returns the label
    r = client.get(f"/api/export/pixels?date={date}&field_id={fld.id}"
                   f"&max_pixels=5&include_detection=false&include_unannotated=false")
    body = r.json()
    assert body["n_pixels"] == 1
    assert body["label_source_counts"]["expert_pixel"] == 1
    rows = list(csv.DictReader(io.StringIO(client.get(body["download_url"]).text)))
    assert rows[0]["annotation_id"] == ann_id
    assert (int(rows[0]["row"]), int(rows[0]["col"])) == (row_i, col_i)

    # full export truncated to 5 pixels keeps the annotated one
    r = client.get(f"/api/export/pixels?date={date}&field_id={fld.id}"
                   f"&max_pixels=5&include_detection=false")
    body = r.json()
    assert body["truncated"] is True
    assert body["annotated_pixels"] == 1
    rows = list(csv.DictReader(io.StringIO(client.get(body["download_url"]).text)))
    assert any(row["annotation_id"] == ann_id for row in rows)


def test_field_annotation_appears_with_field_scope_in_export(client, demo_scene):
    prov, date, _fld0 = demo_scene
    fields = prov.list_fields()
    other = fields[2]  # untouched by earlier tests
    r = client.post("/api/annotations", json={
        "entity_type": "field", "field_id": other.id, "label": "not_assessable",
        "annotator": "expert-5", "date_start": date, "date_end": date,
    })
    assert r.status_code == 201
    r = client.get(f"/api/export/pixels?date={date}&field_id={other.id}"
                   f"&max_pixels=500&include_detection=false&include_unannotated=false")
    body = r.json()
    assert body["n_pixels"] > 0
    assert body["label_source_counts"]["expert_field"] == body["n_pixels"]
    rows = list(csv.DictReader(io.StringIO(client.get(body["download_url"]).text)))
    # every row cites the FIELD scope — pixels never pretend to be pixel-labeled
    assert all(row["label_source"] == "expert_field" for row in rows)
    assert all(row["label"] == "not_assessable" for row in rows)
