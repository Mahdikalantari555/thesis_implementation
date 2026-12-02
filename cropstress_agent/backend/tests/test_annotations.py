"""Annotation store tests: CRUD, append-only revisions, scope, exports."""
from __future__ import annotations

import pytest

from app.annotations.store import (
    DEFAULT_CAUSES,
    DEFAULT_LABELS,
    AnnotationStore,
    AnnotationValidationError,
)


@pytest.fixture()
def store(tmp_path):
    s = AnnotationStore(tmp_path / "annotations.db")
    yield s
    s.close()


def _pixel_ann(store, **kw):
    base = dict(
        entity_type="pixel", label="possible_vegetation_stress", annotator="expert-1",
        field_id="F-01", pixel_row=10, pixel_col=20, lon=48.5, lat=31.2,
        date_start="2024-04-01", date_end="2024-06-30", confidence=0.8,
        notes="NDVI dip visible since April", dataset_version="demo-v1",
        feature_version="indices-2.0.0",
    )
    base.update(kw)
    return store.create(**base)


# --------------------------------------------------------------------------- #
# Create + validation
# --------------------------------------------------------------------------- #

def test_create_pixel_annotation(store):
    ann = _pixel_ann(store)
    assert ann["id"].startswith("ANN-")
    assert ann["entity_type"] == "pixel"
    assert ann["current_revision"] == 1
    got = store.get(ann["id"])
    assert got["label"] == "possible_vegetation_stress"
    assert got["pixel_row"] == 10 and got["pixel_col"] == 20


def test_label_without_cause_is_valid(store):
    ann = _pixel_ann(store)
    assert ann["cause"] is None  # cause never mandatory


def test_cause_stays_separate_from_label(store):
    ann = _pixel_ann(store, cause="water_related")
    assert ann["label"] == "possible_vegetation_stress"
    assert ann["cause"] == "water_related"


def test_field_annotation_requires_field_id(store):
    with pytest.raises(AnnotationValidationError):
        store.create(entity_type="field", label="normal", annotator="e")


def test_pixel_annotation_requires_location(store):
    with pytest.raises(AnnotationValidationError):
        store.create(entity_type="pixel", label="normal", annotator="e")


def test_unknown_label_rejected(store):
    with pytest.raises(AnnotationValidationError):
        _pixel_ann(store, label="water_stress_confirmed")  # causal diagnosis -> rejected


def test_unknown_cause_rejected(store):
    with pytest.raises(AnnotationValidationError):
        _pixel_ann(store, cause="aliens")


def test_confidence_bounds(store):
    with pytest.raises(AnnotationValidationError):
        _pixel_ann(store, confidence=1.5)


def test_date_validation(store):
    with pytest.raises(AnnotationValidationError):
        _pixel_ann(store, date_start="2024/04/01")
    with pytest.raises(AnnotationValidationError):
        _pixel_ann(store, date_start="2024-06-30", date_end="2024-06-01")


def test_whole_history_scope_null_dates(store):
    ann = _pixel_ann(store, date_start=None, date_end=None)
    assert ann["date_start"] is None and ann["date_end"] is None


def test_taxonomy_defaults(store):
    tax = store.taxonomy()
    assert tax["labels"] == list(DEFAULT_LABELS)
    assert tax["causes"] == list(DEFAULT_CAUSES)
    assert "not causal diagnoses" in tax["note"]


def test_custom_taxonomy(tmp_path):
    s = AnnotationStore(tmp_path / "a.db", labels=("ok", "not_ok"), causes=("a_cause",))
    ann = s.create(entity_type="field", field_id="F", label="ok", annotator="e", cause="a_cause")
    assert ann["label"] == "ok"
    with pytest.raises(AnnotationValidationError):
        s.create(entity_type="field", field_id="F", label="possible_vegetation_stress", annotator="e")
    s.close()


# --------------------------------------------------------------------------- #
# Revisions — append-only
# --------------------------------------------------------------------------- #

def test_revision_preserves_history(store):
    ann = _pixel_ann(store, label="uncertain")
    updated = store.revise(
        ann["id"], editor="expert-2", comment="re-reviewed with May imagery",
        label="growth_anomaly", confidence=0.9,
    )
    assert updated["label"] == "growth_anomaly"
    assert updated["current_revision"] == 2
    revs = store.revisions(ann["id"])
    assert len(revs) == 2
    assert revs[0]["payload"]["label"] == "uncertain"       # original preserved
    assert revs[1]["payload"]["label"] == "growth_anomaly"
    assert revs[1]["editor"] == "expert-2"
    assert revs[1]["comment"] == "re-reviewed with May imagery"


def test_multiple_revisions_accumulate(store):
    ann = _pixel_ann(store)
    for i, label in enumerate(["uncertain", "normal", "growth_anomaly"]):
        store.revise(ann["id"], editor=f"e{i}", label=label)
    got = store.get(ann["id"], with_revisions=True)
    assert got["current_revision"] == 4  # initial + 3
    assert [r["payload"]["label"] for r in got["revisions"]] == [
        "possible_vegetation_stress", "uncertain", "normal", "growth_anomaly",
    ]


def test_identity_fields_immutable(store):
    ann = _pixel_ann(store)
    with pytest.raises(AnnotationValidationError):
        store.revise(ann["id"], editor="e", pixel_row=99)
    with pytest.raises(AnnotationValidationError):
        store.revise(ann["id"], editor="e", annotator="someone-else")


def test_revise_requires_editor(store):
    ann = _pixel_ann(store)
    with pytest.raises(AnnotationValidationError):
        store.revise(ann["id"], editor="", label="normal")


def test_revise_unknown_id(store):
    with pytest.raises(KeyError):
        store.revise("ANN-NOPE", editor="e", label="normal")


def test_review_workflow(store):
    ann = _pixel_ann(store, status="draft")
    reviewed = store.revise(
        ann["id"], editor="reviewer-1", status="reviewed",
        reviewer="reviewer-1", review_comment="agreed with evidence",
    )
    assert reviewed["status"] == "reviewed"
    assert reviewed["reviewer"] == "reviewer-1"
    revoked = store.revise(ann["id"], editor="reviewer-1", status="revoked",
                           review_comment="superseded by ground visit")
    assert revoked["status"] == "revoked"


# --------------------------------------------------------------------------- #
# Multiple annotations / disagreements
# --------------------------------------------------------------------------- #

def test_two_annotators_disagree_coexist(store):
    a1 = _pixel_ann(store, annotator="expert-1", label="growth_anomaly")
    a2 = _pixel_ann(store, annotator="expert-2", label="normal")
    assert a1["id"] != a2["id"]
    matches = store.matching_for_pixel(field_id="F-01", pixel_row=10, pixel_col=20,
                                       date="2024-05-01")
    labels = {m["label"] for m in matches}
    assert labels == {"growth_anomaly", "normal"}


# --------------------------------------------------------------------------- #
# Scope matching — no cross-propagation
# --------------------------------------------------------------------------- #

def test_field_annotation_visible_but_scoped_field(store):
    store.create(entity_type="field", field_id="F-01", label="severe_growth_anomaly",
                 annotator="expert-1", date_start="2024-04-01", date_end="2024-06-30")
    matches = store.matching_for_pixel(field_id="F-01", pixel_row=5, pixel_col=5,
                                       date="2024-05-01")
    assert len(matches) == 1
    assert matches[0]["scope"] == "field"  # declared, never pixel ground truth


def test_pixel_annotation_never_becomes_field_label(store):
    _pixel_ann(store, label="growth_anomaly")
    field_matches = store.matching_for_field(field_id="F-01", date="2024-05-01")
    scopes = {m["scope"] for m in field_matches}
    assert scopes == {"pixel"}  # present with its true scope, not promoted


def test_temporal_scope_respected(store):
    _pixel_ann(store, date_start="2024-04-01", date_end="2024-06-30")
    assert store.matching_for_pixel(field_id="F-01", pixel_row=10, pixel_col=20,
                                    date="2024-05-01")
    assert not store.matching_for_pixel(field_id="F-01", pixel_row=10, pixel_col=20,
                                        date="2024-08-01")


def test_other_pixel_does_not_match(store):
    _pixel_ann(store)
    assert not store.matching_for_pixel(field_id="F-01", pixel_row=11, pixel_col=20,
                                        date="2024-05-01")


def test_revoked_excluded_by_default(store):
    ann = _pixel_ann(store)
    store.revise(ann["id"], editor="e", status="revoked")
    assert not store.matching_for_pixel(field_id="F-01", pixel_row=10, pixel_col=20,
                                        date="2024-05-01")
    assert store.matching_for_pixel(field_id="F-01", pixel_row=10, pixel_col=20,
                                    date="2024-05-01", include_revoked=True)


# --------------------------------------------------------------------------- #
# Queries + exports
# --------------------------------------------------------------------------- #

def test_filters(store):
    _pixel_ann(store, annotator="expert-1", label="normal")
    store.create(entity_type="field", field_id="F-02", label="uncertain",
                 annotator="expert-2")
    assert len(store.query(annotator="expert-1")) == 1
    assert len(store.query(label="uncertain")) == 1
    assert len(store.query(field_id="F-02")) == 1
    assert len(store.query(entity_type="pixel")) == 1


def test_export_rows_preserve_metadata(store):
    _pixel_ann(store)
    rows = store.export_rows()
    assert len(rows) == 1
    r = rows[0]
    for key in ("annotation_id", "entity_type", "scope_start", "scope_end", "field_id",
                "pixel_row", "pixel_col", "lon", "lat", "label", "cause", "confidence",
                "annotator", "status", "dataset_version", "feature_version",
                "current_revision", "created_at", "updated_at"):
        assert key in r
    assert r["scope_start"] == "2024-04-01" and r["scope_end"] == "2024-06-30"


def test_export_geojson(store):
    _pixel_ann(store)
    store.create(entity_type="field", field_id="F-09", label="normal", annotator="e")
    polygon = {"type": "Polygon", "coordinates": [[[48.0, 31.0], [48.1, 31.0],
                                                   [48.1, 31.1], [48.0, 31.0]]]}
    gj = store.export_geojson(field_geometry_resolver=lambda fid: polygon if fid == "F-09" else None)
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 2
    by_entity = {f["properties"]["entity_type"]: f for f in gj["features"]}
    assert by_entity["pixel"]["geometry"]["type"] == "Point"
    assert by_entity["pixel"]["geometry"]["coordinates"] == [48.5, 31.2]
    assert by_entity["field"]["geometry"] == polygon
    # without a resolver, field geometry is omitted rather than fabricated
    gj2 = store.export_geojson()
    field_feat = [f for f in gj2["features"] if f["properties"]["entity_type"] == "field"][0]
    assert "geometry" not in field_feat
