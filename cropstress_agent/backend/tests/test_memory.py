"""GeoMemory: persistence, field/time/bbox retrieval, comparison, feedback."""

from __future__ import annotations

import json


def _geom():
    return json.dumps({
        "type": "Polygon",
        "coordinates": [[[8.5, 50.95], [8.52, 50.95], [8.52, 50.97], [8.5, 50.97], [8.5, 50.95]]]
    })


def test_investigation_lifecycle(memory):
    inv_id = memory.create_investigation("test request", intent="investigate_field")
    assert inv_id.startswith("INV-")
    memory.update_investigation(inv_id, status="completed", plan_json={"steps": []},
                                report_json={"id": inv_id}, report_md="# hi")
    inv = memory.get_investigation(inv_id)
    assert inv["status"] == "completed"
    assert inv["plan"] == {"steps": []}
    assert inv["report"]["id"] == inv_id
    rows = memory.list_investigations()
    assert any(r["id"] == inv_id for r in rows)


def test_memory_records_and_queries(memory):
    inv = memory.create_investigation("q")
    rid = memory.add_memory_record(
        investigation_id=inv, field_id="R12-06", observation_date="2025-07-19",
        anomaly_type="temporal_growth_anomaly", score=0.98, confidence=0.8,
        geometry_json=_geom(), region_id="AN-TEST-001", persistence=0.5,
        evidence_summary="test", source_refs=[{"tool": "t"}],
    )
    assert rid > 0
    from app.memory import MemoryQuery

    # by field
    rows = memory.query_memory(MemoryQuery(field_id="R12-06"))
    assert len(rows) == 1 and rows[0]["source_refs"] == [{"tool": "t"}]
    assert rows[0]["anomaly_type"] == "ndvi_trend_deviation"
    assert rows[0]["deprecated_anomaly_type_aliases"] == ["temporal_growth_anomaly"]
    # New writes are canonical, while the deprecated filter alias remains readable.
    rows = memory.query_memory(MemoryQuery(anomaly_type="temporal_growth_anomaly"))
    assert len(rows) == 1 and rows[0]["anomaly_type"] == "ndvi_trend_deviation"
    # by type
    rows = memory.query_memory(MemoryQuery(anomaly_type="persistent_anomaly"))
    assert rows == []
    # by time range
    rows = memory.query_memory(MemoryQuery(date_from="2025-07-01", date_to="2025-07-31"))
    assert len(rows) == 1
    rows = memory.query_memory(MemoryQuery(date_from="2025-01-01", date_to="2025-02-01"))
    assert rows == []
    # spatial intersection (bbox overlapping the polygon)
    rows = memory.query_memory(MemoryQuery(intersects=[8.49, 50.94, 8.53, 50.98]))
    assert len(rows) == 1
    # spatial miss
    rows = memory.query_memory(MemoryQuery(intersects=[9.5, 51.5, 9.6, 51.6]))
    assert rows == []


def test_persistence_across_reopen(settings, tmp_path):
    from app.memory import GeoMemory

    db = tmp_path / "persist.db"
    m1 = GeoMemory(db)
    inv = m1.create_investigation("persist me")
    m1.add_memory_record(investigation_id=inv, field_id="R12-09",
                         observation_date="2025-06-21", anomaly_type="persistent_anomaly",
                         score=0.99, confidence=0.9, region_id="AN-X")
    m1.close()
    m2 = GeoMemory(db)
    assert m2.stats()["investigations"] == 1
    assert m2.stats()["memory_records"] == 1
    inv2 = m2.list_investigations()[0]
    assert inv2["request"] == "persist me"
    m2.close()


def test_compare_with_history(memory):
    inv = memory.create_investigation("c")
    for d, t in (("2025-05-10", "persistent_anomaly"), ("2025-06-21", "persistent_anomaly")):
        memory.add_memory_record(investigation_id=inv, field_id="R12-09",
                                 observation_date=d, anomaly_type=t,
                                 score=0.9, confidence=0.8)
    cur = {"observation_date": "2025-07-19", "anomaly_type": "persistent_anomaly", "score": 0.95}
    cmp = memory.compare_with_history("R12-09", cur)
    assert cmp["historical_records"] == 2
    assert cmp["recurring_type"] is True
    assert "matches" in cmp["interpretation"]


def test_feedback_and_delete(memory):
    inv = memory.create_investigation("f")
    rid = memory.add_memory_record(investigation_id=inv, field_id="R12-01",
                                   observation_date="2025-04-12",
                                   anomaly_type="spectral_anomaly", score=0.9, confidence=0.6)
    assert memory.set_feedback(rid, "confirmed by field visit") is True
    rows = memory.query_memory(__import__("app.memory", fromlist=["MemoryQuery"]).MemoryQuery(limit=50))
    assert rows[0]["user_feedback"] == "confirmed by field visit"
    assert memory.delete_investigation(inv) is True
    assert memory.get_investigation(inv) is None
    assert memory.delete_investigation("INV-NOPE") is False
