"""GeoMemory — persistent spatial-temporal memory (SQLite).

Stores investigation runs (request, plan, trace, evidence, report) and
per-anomaly memory records with geometry so they can be retrieved by
field, spatial intersection, or time range, and compared against
historical observations. Modular by design: the store is created through
``open_store`` so a PostGIS/GeoPackage backend can be added later without
touching callers.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from shapely.geometry import box, shape
from shapely import wkt as shapely_wkt

from ..config import load_settings
from ..detection.models import canonical_anomaly_type, deprecated_aliases_for
from ..logging_conf import get_logger

logger = get_logger("memory")

SCHEMA = """
CREATE TABLE IF NOT EXISTS investigations (
    id            TEXT PRIMARY KEY,
    request       TEXT NOT NULL,
    intent        TEXT,
    status        TEXT NOT NULL DEFAULT 'running',
    plan_json     TEXT,
    trace_json    TEXT,
    evidence_json TEXT,
    report_json   TEXT,
    report_md     TEXT,
    provider_used TEXT,
    duration_ms   INTEGER,
    synthetic     INTEGER NOT NULL DEFAULT 1,
    dataset_json  TEXT,
    error         TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_records (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    investigation_id TEXT,
    field_id         TEXT,
    geometry_json    TEXT,
    bbox             TEXT,             -- "minx,miny,maxx,maxy"
    observation_date TEXT,
    anomaly_type     TEXT,
    region_id        TEXT,
    score            REAL,
    confidence       REAL,
    persistence      REAL,
    evidence_summary TEXT,
    agent_notes      TEXT,
    source_refs_json TEXT,
    user_feedback    TEXT,
    created_at       TEXT NOT NULL,
    FOREIGN KEY (investigation_id) REFERENCES investigations(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS kv_settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_field ON memory_records(field_id);
CREATE INDEX IF NOT EXISTS idx_memory_date  ON memory_records(observation_date);
CREATE INDEX IF NOT EXISTS idx_memory_type  ON memory_records(anomaly_type);
CREATE INDEX IF NOT EXISTS idx_inv_created  ON investigations(created_at);
"""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bbox_of(geometry_json: Optional[str]) -> Optional[str]:
    if not geometry_json:
        return None
    try:
        g = shape(json.loads(geometry_json))
        return ",".join(f"{v:.6f}" for v in g.bounds)
    except Exception:  # noqa: BLE001
        return None


@dataclass
class MemoryQuery:
    field_id: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    anomaly_type: Optional[str] = None
    investigation_id: Optional[str] = None
    # Shapely-compatible geometry (geojson dict, WKT, or (minx,miny,maxx,maxy))
    intersects: Any = None
    limit: int = 200


class GeoMemory:
    """SQLite-backed spatial-temporal memory store."""

    def __init__(self, db_path: Optional[Path] = None):
        settings = load_settings()
        self.db_path = Path(db_path) if db_path else settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)
            # Additive migration for pre-existing databases (dataset
            # provenance, openspec change scientific-validation-expert-review).
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(investigations)")}
            if "dataset_json" not in cols:
                self._conn.execute("ALTER TABLE investigations ADD COLUMN dataset_json TEXT")
        logger.info("GeoMemory ready at %s", self.db_path)

    # ------------------------------------------------------------------ #
    # Investigations
    # ------------------------------------------------------------------ #

    def create_investigation(
        self,
        request: str,
        intent: Optional[str] = None,
        synthetic: bool = True,
        dataset: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Create an investigation record.

        ``synthetic`` must reflect the actual data provider (honest
        provenance); ``dataset`` stores the dataset provenance block
        (provider, dataset id, root, scene/field counts) so an investigator
        can later reconstruct which data an annotation or decision was based
        on.
        """
        inv_id = f"INV-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO investigations (id, request, intent, status, synthetic, dataset_json, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (
                    inv_id, request, intent, "running", int(bool(synthetic)),
                    json.dumps(dataset, ensure_ascii=False, default=str) if dataset else None,
                    _now(), _now(),
                ),
            )
        return inv_id

    def update_investigation(self, inv_id: str, **fields: Any) -> None:
        allowed = {
            "intent", "status", "plan_json", "trace_json", "evidence_json",
            "report_json", "report_md", "provider_used", "duration_ms", "error",
        }
        sets, vals = [], []
        for key, val in fields.items():
            if key not in allowed:
                continue
            if isinstance(val, (dict, list)):
                val = json.dumps(val, ensure_ascii=False)
            sets.append(f"{key} = ?")
            vals.append(val)
        if not sets:
            return
        sets.append("updated_at = ?")
        vals.append(_now())
        vals.append(inv_id)
        with self._lock, self._conn:
            self._conn.execute(
                f"UPDATE investigations SET {', '.join(sets)} WHERE id = ?", vals
            )

    def get_investigation(self, inv_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM investigations WHERE id = ?", (inv_id,)
            ).fetchone()
        return self._row_to_inv(row) if row else None

    def list_investigations(
        self, limit: int = 50, status: Optional[str] = None, field_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM investigations"
        conds, vals = [], []
        if status:
            conds.append("status = ?")
            vals.append(status)
        if field_id:
            conds.append(
                "id IN (SELECT DISTINCT investigation_id FROM memory_records WHERE field_id = ?)"
            )
            vals.append(field_id)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY created_at DESC LIMIT ?"
        vals.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, vals).fetchall()
        return [self._row_to_inv(r) for r in rows]

    def delete_investigation(self, inv_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM investigations WHERE id = ?", (inv_id,))
            return cur.rowcount > 0

    @staticmethod
    def _row_to_inv(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        for key in ("plan_json", "trace_json", "evidence_json", "report_json", "dataset_json"):
            if d.get(key):
                try:
                    d[key.replace("_json", "")] = json.loads(d.pop(key))
                except Exception:  # noqa: BLE001
                    d[key.replace("_json", "")] = None
                    d.pop(key, None)
            else:
                d[key.replace("_json", "")] = None
                d.pop(key, None)
        d["synthetic"] = bool(d.get("synthetic"))
        return d

    # ------------------------------------------------------------------ #
    # Memory records
    # ------------------------------------------------------------------ #

    def add_memory_record(
        self,
        investigation_id: Optional[str],
        field_id: Optional[str],
        observation_date: Optional[str],
        anomaly_type: Optional[str],
        score: Optional[float],
        confidence: Optional[float],
        evidence_summary: str = "",
        geometry_json: Optional[str] = None,
        region_id: Optional[str] = None,
        persistence: Optional[float] = None,
        agent_notes: str = "",
        source_refs: Optional[Sequence[Any]] = None,
        user_feedback: Optional[str] = None,
    ) -> int:
        bbox = _bbox_of(geometry_json)
        if anomaly_type:
            anomaly_type = canonical_anomaly_type(anomaly_type)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO memory_records (investigation_id, field_id, geometry_json, bbox, "
                "observation_date, anomaly_type, region_id, score, confidence, persistence, "
                "evidence_summary, agent_notes, source_refs_json, user_feedback, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    investigation_id, field_id, geometry_json, bbox, observation_date,
                    anomaly_type, region_id, score, confidence, persistence,
                    evidence_summary, agent_notes,
                    json.dumps(source_refs or [], ensure_ascii=False),
                    user_feedback, _now(),
                ),
            )
            return int(cur.lastrowid)

    def query_memory(self, q: MemoryQuery) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM memory_records"
        conds, vals = [], []
        if q.field_id:
            conds.append("field_id = ?")
            vals.append(q.field_id)
        if q.date_from:
            conds.append("observation_date >= ?")
            vals.append(q.date_from)
        if q.date_to:
            conds.append("observation_date <= ?")
            vals.append(q.date_to)
        if q.anomaly_type:
            canonical_type = canonical_anomaly_type(q.anomaly_type)
            accepted_types = [canonical_type, *deprecated_aliases_for(canonical_type)]
            placeholders = ",".join("?" for _ in accepted_types)
            conds.append(f"anomaly_type IN ({placeholders})")
            vals.extend(accepted_types)
        if q.investigation_id:
            conds.append("investigation_id = ?")
            vals.append(q.investigation_id)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY observation_date DESC, id DESC LIMIT ?"
        vals.append(q.limit)
        with self._lock:
            rows = [dict(r) for r in self._conn.execute(sql, vals).fetchall()]

        if q.intersects is not None:
            geom = self._as_geom(q.intersects)
            filtered = []
            for r in rows:
                try:
                    g = shape(json.loads(r["geometry_json"])) if r.get("geometry_json") else None
                    if g is not None and geom is not None and g.intersects(geom):
                        filtered.append(r)
                except Exception:  # noqa: BLE001
                    continue
            rows = filtered
        for r in rows:
            r["source_refs"] = json.loads(r.pop("source_refs_json") or "[]")
            if r.get("anomaly_type"):
                r["anomaly_type"] = canonical_anomaly_type(r["anomaly_type"])
                r["deprecated_anomaly_type_aliases"] = deprecated_aliases_for(
                    r["anomaly_type"]
                )
        return rows

    @staticmethod
    def _as_geom(obj: Any):
        try:
            if isinstance(obj, dict):
                return shape(obj)
            if isinstance(obj, str):
                if obj.strip().upper().startswith(("POLYGON", "MULTIPOLYGON", "POINT", "LINESTRING")):
                    return shapely_wkt.loads(obj)
                return shape(json.loads(obj))
            if isinstance(obj, (list, tuple)) and len(obj) == 4:
                return box(*obj)
        except Exception:  # noqa: BLE001
            return None
        return None

    def set_feedback(self, record_id: int, feedback: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE memory_records SET user_feedback = ? WHERE id = ?",
                (feedback, record_id),
            )
            return cur.rowcount > 0

    def history_for_field(self, field_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        return self.query_memory(MemoryQuery(field_id=field_id, limit=limit))

    def compare_with_history(
        self, field_id: str, current: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Compare a current observation against stored history for a field."""
        history = [
            r for r in self.history_for_field(field_id)
            if r.get("observation_date") != current.get("observation_date")
        ]
        types = [r.get("anomaly_type") for r in history if r.get("anomaly_type")]
        scores = [r.get("score") for r in history if r.get("score") is not None]
        current_type = (
            canonical_anomaly_type(current["anomaly_type"])
            if current.get("anomaly_type")
            else None
        )
        recurring = current_type in types if current_type else False
        dates = sorted({r.get("observation_date") for r in history if r.get("observation_date")})
        return {
            "field_id": field_id,
            "historical_records": len(history),
            "historical_dates": dates,
            "historical_types": sorted(set(types)),
            "mean_historical_score": round(sum(scores) / len(scores), 4) if scores else None,
            "current_type": current_type,
            "current_score": current.get("score"),
            "recurring_type": recurring,
            "interpretation": (
                "Current observation matches a previously recorded anomaly type for this field."
                if recurring
                else "No matching historical anomaly type for this field in memory."
            ),
        }

    def set_settings(self, values: Dict[str, Any]) -> None:
        now = _now()
        with self._lock, self._conn:
            for k, v in values.items():
                self._conn.execute(
                    "INSERT INTO kv_settings (key, value, updated_at) VALUES (?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                    (str(k), json.dumps(v), now),
                )

    def get_settings(self) -> Dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM kv_settings").fetchall()
        out: Dict[str, Any] = {}
        for row in rows:
            try:
                out[str(row["key"])] = json.loads(row["value"])
            except Exception:  # noqa: BLE001
                out[str(row["key"])] = row["value"]
        return out

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            n_inv = self._conn.execute("SELECT COUNT(*) c FROM investigations").fetchone()["c"]
            n_mem = self._conn.execute("SELECT COUNT(*) c FROM memory_records").fetchone()["c"]
            n_fb = self._conn.execute(
                "SELECT COUNT(*) c FROM memory_records WHERE user_feedback IS NOT NULL"
            ).fetchone()["c"]
        return {"investigations": n_inv, "memory_records": n_mem, "feedback_records": n_fb}

    def close(self) -> None:
        with self._lock:
            self._conn.close()


# ---------------------------------------------------------------------- #
# Module-level convenience
# ---------------------------------------------------------------------- #

_store: Optional[GeoMemory] = None


def open_store(db_path: Optional[Path] = None) -> GeoMemory:
    global _store
    if _store is None or db_path is not None:
        _store = GeoMemory(db_path)
    return _store


def get_store() -> GeoMemory:
    return open_store()
