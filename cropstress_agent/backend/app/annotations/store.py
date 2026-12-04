"""SQLite annotation store with append-only revision history.

Design rules (source-request §5.3–5.5):

- Labels are observational interpretations from a configurable taxonomy —
  never causal diagnoses; the optional ``cause`` stays a separate column and
  is never mandatory.
- Annotations record an explicit spatial + temporal scope (pixel row/col or
  field id; single date, interval, or NULL dates = whole history).
- Field annotations are never copied to pixels as ground truth and pixel
  annotations never become field labels; resolution helpers return the scope
  alongside every match so consumers can see where a label came from.
- Revisions are append-only: updates snapshot the full payload into
  ``annotation_revisions`` and advance ``current_revision``; historical
  records are never overwritten.
- The store is independent from detection outputs — no table, column, or
  code path links anomaly scores into annotation labels.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..logging_conf import get_logger

logger = get_logger("annotations")

DEFAULT_LABELS: Tuple[str, ...] = (
    "normal",
    "growth_anomaly",
    "low_vegetation_activity",
    "moisture_related_anomaly",
    "uncertain",
    "nodata",
    "possible_vegetation_stress",
    "severe_growth_anomaly",
    "not_assessable",
)

DEFAULT_CAUSES: Tuple[str, ...] = (
    "water_related",
    "salinity_related",
    "nutrient_related",
    "disease_related",
    "pest_related",
    "mechanical_management_related",
    "unknown",
)

DEFAULT_STATUSES: Tuple[str, ...] = ("draft", "submitted", "reviewed", "revoked")

OBSERVED_STATUSES: Tuple[str, ...] = (
    "normal_trajectory",
    "gradual_decline",
    "abrupt_drop",
    "harvest_or_cutoff",
    "delayed_emergence",
    "noisy_or_artefact",
    "not_assessable",
)

AGRONOMIC_INTERPRETATIONS: Tuple[str, ...] = (
    "possible_water_deficit",
    "possible_salinity_effect",
    "lodging_or_canopy_damage",
    "harvest_or_management",
    "soil_or_cloud_artefact",
    "unknown",
)

EVIDENCE_SOURCES: Tuple[str, ...] = (
    "blind_expert_multisensor",
    "field_visit_or_log",
    "expert_with_detector_context",
    "external_agronomy_record",
    "satellite_visual_only",
    "sar_plus_optical",
    "weather_reanalysis",
    "irrigation_or_management_log",
    "lab_soil_or_water_test",
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS annotations (
    id                        TEXT PRIMARY KEY,
    entity_type               TEXT NOT NULL CHECK (entity_type IN ('pixel', 'field')),
    field_id                  TEXT,
    pixel_row                 INTEGER,
    pixel_col                 INTEGER,
    lon                       REAL,
    lat                       REAL,
    date_start                TEXT,
    date_end                  TEXT,
    label                     TEXT NOT NULL,
    cause                     TEXT,
    observed_status           TEXT,
    agronomic_interpretation  TEXT,
    evidence_source           TEXT,
    blind_review              INTEGER NOT NULL DEFAULT 0,
    confidence                REAL,
    notes                     TEXT,
    evidence_refs_json        TEXT,
    annotator                 TEXT NOT NULL,
    status                    TEXT NOT NULL DEFAULT 'submitted',
    reviewer                  TEXT,
    review_comment            TEXT,
    dataset_version           TEXT,
    feature_version           TEXT,
    current_revision          INTEGER NOT NULL DEFAULT 1,
    created_at                TEXT NOT NULL,
    updated_at                TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS annotation_revisions (
    annotation_id TEXT NOT NULL,
    revision_no   INTEGER NOT NULL,
    payload_json  TEXT NOT NULL,
    editor        TEXT NOT NULL,
    comment       TEXT,
    created_at    TEXT NOT NULL,
    PRIMARY KEY (annotation_id, revision_no),
    FOREIGN KEY (annotation_id) REFERENCES annotations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ann_field     ON annotations(field_id);
CREATE INDEX IF NOT EXISTS idx_ann_label     ON annotations(label);
CREATE INDEX IF NOT EXISTS idx_ann_annotator ON annotations(annotator);
CREATE INDEX IF NOT EXISTS idx_ann_status    ON annotations(status);
CREATE INDEX IF NOT EXISTS idx_ann_entity    ON annotations(entity_type);
CREATE INDEX IF NOT EXISTS idx_ann_dates     ON annotations(date_start, date_end);
"""

# Fields an expert revision may change (identity/scope columns are immutable:
# a re-scoped judgment is a new annotation, not a revision).
REVISING_FIELDS: Tuple[str, ...] = (
    "label", "cause", "observed_status", "agronomic_interpretation",
    "evidence_source", "blind_review", "confidence", "notes", "evidence_refs",
    "status", "reviewer", "review_comment", "date_start", "date_end",
)

_COLUMNS = (
    "id", "entity_type", "field_id", "pixel_row", "pixel_col", "lon", "lat",
    "date_start", "date_end", "label", "cause", "observed_status",
    "agronomic_interpretation", "evidence_source", "blind_review",
    "confidence", "notes", "evidence_refs_json", "annotator", "status",
    "reviewer", "review_comment", "dataset_version", "feature_version",
    "current_revision", "created_at", "updated_at",
)


class AnnotationValidationError(ValueError):
    """Invalid annotation payload (with a human-readable message)."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _check_date(value: Optional[str], name: str) -> Optional[str]:
    if value in (None, ""):
        return None
    text = str(value).strip()
    if not _DATE_RE.match(text):
        raise AnnotationValidationError(f"{name} must be YYYY-MM-DD, got '{value}'")
    return text


class AnnotationStore:
    """SQLite-backed expert annotation store."""

    def __init__(
        self,
        db_path: Path | str,
        labels: Optional[Sequence[str]] = None,
        causes: Optional[Sequence[str]] = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.labels: Tuple[str, ...] = tuple(labels) if labels else DEFAULT_LABELS
        self.causes: Tuple[str, ...] = tuple(causes) if causes else DEFAULT_CAUSES
        self.statuses: Tuple[str, ...] = DEFAULT_STATUSES
        self.observed_statuses: Tuple[str, ...] = OBSERVED_STATUSES
        self.agronomic_interpretations: Tuple[str, ...] = AGRONOMIC_INTERPRETATIONS
        self.evidence_sources: Tuple[str, ...] = EVIDENCE_SOURCES
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(annotations)")}
            migrations = {
                "observed_status": "ALTER TABLE annotations ADD COLUMN observed_status TEXT",
                "agronomic_interpretation": "ALTER TABLE annotations ADD COLUMN agronomic_interpretation TEXT",
                "evidence_source": "ALTER TABLE annotations ADD COLUMN evidence_source TEXT",
                "blind_review": "ALTER TABLE annotations ADD COLUMN blind_review INTEGER NOT NULL DEFAULT 0",
            }
            for col_name, ddl in migrations.items():
                if col_name not in cols:
                    self._conn.execute(ddl)
        logger.info("AnnotationStore ready at %s", self.db_path)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ #
    # Taxonomy
    # ------------------------------------------------------------------ #
    def taxonomy(self) -> Dict[str, Any]:
        return {
            "labels": list(self.labels),
            "causes": list(self.causes),
            "statuses": list(self.statuses),
            "observed_statuses": list(self.observed_statuses),
            "agronomic_interpretations": list(self.agronomic_interpretations),
            "evidence_sources": list(self.evidence_sources),
            "note": (
                "Labels are observational interpretations, not causal diagnoses. "
                "The cause field is optional evidence and never mandatory."
            ),
        }

    # ------------------------------------------------------------------ #
    # Create
    # ------------------------------------------------------------------ #
    def create(
        self,
        *,
        entity_type: str,
        label: str,
        annotator: str,
        field_id: Optional[str] = None,
        pixel_row: Optional[int] = None,
        pixel_col: Optional[int] = None,
        lon: Optional[float] = None,
        lat: Optional[float] = None,
        date_start: Optional[str] = None,
        date_end: Optional[str] = None,
        cause: Optional[str] = None,
        observed_status: Optional[str] = None,
        agronomic_interpretation: Optional[str] = None,
        evidence_source: Optional[str] = None,
        blind_review: bool = False,
        confidence: Optional[float] = None,
        notes: Optional[str] = None,
        evidence_refs: Optional[Iterable[Any]] = None,
        status: str = "submitted",
        reviewer: Optional[str] = None,
        review_comment: Optional[str] = None,
        dataset_version: Optional[str] = None,
        feature_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        entity_type = str(entity_type).strip().lower()
        if entity_type not in ("pixel", "field"):
            raise AnnotationValidationError(
                f"entity_type must be 'pixel' or 'field', got '{entity_type}'"
            )
        if not annotator or not str(annotator).strip():
            raise AnnotationValidationError("annotator is required")
        if label not in self.labels:
            raise AnnotationValidationError(
                f"unknown label '{label}'. Allowed: {list(self.labels)}"
            )
        if cause is not None and cause not in self.causes:
            raise AnnotationValidationError(
                f"unknown cause '{cause}'. Allowed: {list(self.causes)} (or omit)"
            )
        if observed_status is not None and observed_status not in self.observed_statuses:
            raise AnnotationValidationError(
                f"unknown observed_status '{observed_status}'. Allowed: {list(self.observed_statuses)}"
            )
        if agronomic_interpretation is not None and agronomic_interpretation not in self.agronomic_interpretations:
            raise AnnotationValidationError(
                f"unknown agronomic_interpretation '{agronomic_interpretation}'. Allowed: {list(self.agronomic_interpretations)}"
            )
        if evidence_source is not None and evidence_source not in self.evidence_sources:
            raise AnnotationValidationError(
                f"unknown evidence_source '{evidence_source}'. Allowed: {list(self.evidence_sources)}"
            )
        if status not in self.statuses:
            raise AnnotationValidationError(
                f"unknown status '{status}'. Allowed: {list(self.statuses)}"
            )
        if confidence is not None and not (0.0 <= float(confidence) <= 1.0):
            raise AnnotationValidationError("confidence must be within [0, 1]")
        date_start = _check_date(date_start, "date_start")
        date_end = _check_date(date_end, "date_end")
        if date_start and date_end and date_end < date_start:
            raise AnnotationValidationError("date_end must be >= date_start")

        if entity_type == "field":
            if not field_id:
                raise AnnotationValidationError("field annotations require field_id")
            pixel_row = pixel_col = None
        else:
            has_rc = pixel_row is not None and pixel_col is not None
            has_lonlat = lon is not None and lat is not None
            if not (has_rc or has_lonlat):
                raise AnnotationValidationError(
                    "pixel annotations require pixel_row+pixel_col or lon+lat "
                    "(the API resolves the missing pair from the scene grid)"
                )
            if pixel_row is not None or pixel_col is not None:
                if pixel_row is None or pixel_col is None:
                    raise AnnotationValidationError(
                        "pixel_row and pixel_col must be provided together"
                    )
                pixel_row, pixel_col = int(pixel_row), int(pixel_col)
                if pixel_row < 0 or pixel_col < 0:
                    raise AnnotationValidationError("pixel_row/pixel_col must be >= 0")

        ann_id = (
            f"ANN-{datetime.now(timezone.utc).strftime('%Y%m%d')}-"
            f"{uuid.uuid4().hex[:6].upper()}"
        )
        now = _now()
        payload = {
            "id": ann_id,
            "entity_type": entity_type,
            "field_id": field_id or None,
            "pixel_row": pixel_row,
            "pixel_col": pixel_col,
            "lon": None if lon is None else float(lon),
            "lat": None if lat is None else float(lat),
            "date_start": date_start,
            "date_end": date_end,
            "label": label,
            "cause": cause,
            "observed_status": observed_status,
            "agronomic_interpretation": agronomic_interpretation,
            "evidence_source": evidence_source,
            "blind_review": int(bool(blind_review)),
            "confidence": None if confidence is None else float(confidence),
            "notes": notes,
            "evidence_refs": list(evidence_refs) if evidence_refs else [],
            "annotator": str(annotator).strip(),
            "status": status,
            "reviewer": reviewer,
            "review_comment": review_comment,
            "dataset_version": dataset_version,
            "feature_version": feature_version,
            "current_revision": 1,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO annotations (" + ", ".join(_row_columns(payload)) + ") "
                "VALUES (" + ", ".join("?" * len(_row_columns(payload))) + ")",
                _row_values(payload),
            )
            self._append_revision(payload, editor=payload["annotator"], comment="initial annotation")
        return self._public(payload)

    # ------------------------------------------------------------------ #
    # Read
    # ------------------------------------------------------------------ #
    def get(self, ann_id: str, with_revisions: bool = False) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM annotations WHERE id = ?", (ann_id,)
            ).fetchone()
        if row is None:
            return None
        out = self._public(self._row_to_payload(row))
        if with_revisions:
            out["revisions"] = self.revisions(ann_id)
        return out

    def revisions(self, ann_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM annotation_revisions WHERE annotation_id = ? "
                "ORDER BY revision_no ASC",
                (ann_id,),
            ).fetchall()
        return [
            {
                "revision_no": int(r["revision_no"]),
                "editor": r["editor"],
                "comment": r["comment"],
                "created_at": r["created_at"],
                "payload": json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    def query(
        self,
        *,
        entity_type: Optional[str] = None,
        field_id: Optional[str] = None,
        label: Optional[str] = None,
        annotator: Optional[str] = None,
        status: Optional[str] = None,
        date: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM annotations"
        conds: List[str] = []
        vals: List[Any] = []
        if entity_type:
            conds.append("entity_type = ?")
            vals.append(entity_type)
        if field_id:
            conds.append("field_id = ?")
            vals.append(field_id)
        if label:
            conds.append("label = ?")
            vals.append(label)
        if annotator:
            conds.append("annotator = ?")
            vals.append(annotator)
        if status:
            conds.append("status = ?")
            vals.append(status)
        if date:
            date = _check_date(date, "date")
            conds.append(
                "(date_start IS NULL OR date_start <= ?) AND (date_end IS NULL OR date_end >= ?)"
            )
            vals.extend([date, date])
        if date_from:
            date_from = _check_date(date_from, "date_from")
            conds.append("(date_end IS NULL OR date_end >= ?)")
            vals.append(date_from)
        if date_to:
            date_to = _check_date(date_to, "date_to")
            conds.append("(date_start IS NULL OR date_start <= ?)")
            vals.append(date_to)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY created_at DESC LIMIT ?"
        vals.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, vals).fetchall()
        return [self._public(self._row_to_payload(r)) for r in rows]

    # ------------------------------------------------------------------ #
    # Scope resolution (no cross-propagation)
    # ------------------------------------------------------------------ #
    def matching_for_pixel(
        self,
        *,
        field_id: Optional[str],
        pixel_row: Optional[int],
        pixel_col: Optional[int],
        date: Optional[str] = None,
        include_revoked: bool = False,
    ) -> List[Dict[str, Any]]:
        """Annotations that *apply* to a pixel — each tagged with its scope.

        Pixel-scope matches require the exact row/col (and field id when the
        annotation carries one). Field-scope matches are included but always
        report ``scope: 'field'`` so consumers can tell that the judgment was
        made about the whole field, not this pixel. Nothing is copied or
        promoted in the store itself.
        """
        out: List[Dict[str, Any]] = []
        for ann in self.query(field_id=field_id, date=date, limit=500):
            if not include_revoked and ann["status"] == "revoked":
                continue
            if ann["entity_type"] == "pixel":
                if pixel_row is None or pixel_col is None:
                    continue
                if ann["pixel_row"] == pixel_row and ann["pixel_col"] == pixel_col:
                    out.append({**ann, "scope": "pixel"})
            elif ann["entity_type"] == "field" and field_id and ann["field_id"] == field_id:
                out.append({**ann, "scope": "field"})
        # pixel-scope without field_id constraint (pixel annotated before a
        # field association existed)
        if field_id:
            for ann in self.query(entity_type="pixel", date=date, limit=500):
                if not include_revoked and ann["status"] == "revoked":
                    continue
                if ann["field_id"] is None and pixel_row is not None and pixel_col is not None:
                    if ann["pixel_row"] == pixel_row and ann["pixel_col"] == pixel_col:
                        out.append({**ann, "scope": "pixel"})
        return out

    def matching_for_field(
        self,
        *,
        field_id: str,
        date: Optional[str] = None,
        include_revoked: bool = False,
    ) -> List[Dict[str, Any]]:
        out = []
        for ann in self.query(field_id=field_id, date=date, limit=500):
            if not include_revoked and ann["status"] == "revoked":
                continue
            out.append({**ann, "scope": ann["entity_type"]})
        return out

    # ------------------------------------------------------------------ #
    # Revise (append-only history)
    # ------------------------------------------------------------------ #
    def revise(
        self,
        ann_id: str,
        *,
        editor: str,
        comment: Optional[str] = None,
        **changes: Any,
    ) -> Dict[str, Any]:
        if not editor or not str(editor).strip():
            raise AnnotationValidationError("editor is required for a revision")
        unknown = set(changes) - set(REVISING_FIELDS)
        if unknown:
            raise AnnotationValidationError(
                f"fields are immutable or unknown: {sorted(unknown)}. "
                f"Revisable: {list(REVISING_FIELDS)}"
            )
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM annotations WHERE id = ?", (ann_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown annotation '{ann_id}'")
            payload = self._row_to_payload(row)

            clearable = (
                "cause", "notes", "reviewer", "review_comment",
                "observed_status", "agronomic_interpretation", "evidence_source",
            )
            for key, value in changes.items():
                if value is None and key not in clearable:
                    continue  # None = "not provided" except for clearable fields
                if key == "label" and value not in self.labels:
                    raise AnnotationValidationError(f"unknown label '{value}'")
                if key == "cause" and value is not None and value not in self.causes:
                    raise AnnotationValidationError(f"unknown cause '{value}'")
                if key == "observed_status" and value is not None and value not in self.observed_statuses:
                    raise AnnotationValidationError(f"unknown observed_status '{value}'")
                if key == "agronomic_interpretation" and value is not None and value not in self.agronomic_interpretations:
                    raise AnnotationValidationError(f"unknown agronomic_interpretation '{value}'")
                if key == "evidence_source" and value is not None and value not in self.evidence_sources:
                    raise AnnotationValidationError(f"unknown evidence_source '{value}'")
                if key == "blind_review" and value is not None:
                    value = int(bool(value))
                if key == "status" and value not in self.statuses:
                    raise AnnotationValidationError(f"unknown status '{value}'")
                if key == "confidence" and value is not None and not (0.0 <= float(value) <= 1.0):
                    raise AnnotationValidationError("confidence must be within [0, 1]")
                if key in ("date_start", "date_end"):
                    value = _check_date(value, key)
                payload[key] = value

            ds, de = payload.get("date_start"), payload.get("date_end")
            if ds and de and de < ds:
                raise AnnotationValidationError("date_end must be >= date_start")

            payload["current_revision"] = int(payload["current_revision"]) + 1
            payload["updated_at"] = _now()
            cols = _row_columns(payload)
            self._conn.execute(
                f"UPDATE annotations SET {', '.join(f'{c} = ?' for c in cols)} WHERE id = ?",
                _row_values(payload) + [ann_id],
            )
            self._append_revision(payload, editor=str(editor).strip(), comment=comment)
        return self._public(payload)

    # ------------------------------------------------------------------ #
    # Export
    # ------------------------------------------------------------------ #
    def export_rows(self, **filters: Any) -> List[Dict[str, Any]]:
        """Flat CSV-friendly rows (spatial + temporal metadata preserved)."""
        rows = self.query(**filters)
        out = []
        for a in rows:
            out.append({
                "annotation_id": a["id"],
                "entity_type": a["entity_type"],
                "scope_start": a["date_start"],
                "scope_end": a["date_end"],
                "field_id": a["field_id"],
                "pixel_row": a["pixel_row"],
                "pixel_col": a["pixel_col"],
                "lon": a["lon"],
                "lat": a["lat"],
                "label": a["label"],
                "cause": a["cause"],
                "observed_status": a.get("observed_status"),
                "agronomic_interpretation": a.get("agronomic_interpretation"),
                "evidence_source": a.get("evidence_source"),
                "blind_review": bool(a.get("blind_review", False)),
                "confidence": a["confidence"],
                "notes": a["notes"],
                "annotator": a["annotator"],
                "status": a["status"],
                "reviewer": a["reviewer"],
                "review_comment": a["review_comment"],
                "dataset_version": a["dataset_version"],
                "feature_version": a["feature_version"],
                "current_revision": a["current_revision"],
                "created_at": a["created_at"],
                "updated_at": a["updated_at"],
                "evidence_refs": json.dumps(a["evidence_refs"], ensure_ascii=False),
            })
        return out

    def export_geojson(
        self,
        field_geometry_resolver: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
        **filters: Any,
    ) -> Dict[str, Any]:
        """GeoJSON FeatureCollection; field features use the resolver's polygon.

        Pixel annotations become Points (stored lon/lat). Field annotations
        use ``field_geometry_resolver(field_id)`` when provided; otherwise the
        feature carries the field's stored point (if any) and the geometry is
        omitted rather than fabricated.
        """
        features = []
        for a in self.query(**filters):
            geometry: Optional[Dict[str, Any]] = None
            if a["entity_type"] == "pixel" and a["lon"] is not None and a["lat"] is not None:
                geometry = {"type": "Point", "coordinates": [a["lon"], a["lat"]]}
            elif a["entity_type"] == "field" and field_geometry_resolver is not None:
                geometry = field_geometry_resolver(a["field_id"])
            props = {k: a.get(k) for k in (
                "id", "entity_type", "field_id", "pixel_row", "pixel_col",
                "date_start", "date_end", "label", "cause",
                "observed_status", "agronomic_interpretation", "evidence_source",
                "blind_review", "confidence",
                "notes", "annotator", "status", "dataset_version",
                "feature_version", "current_revision", "created_at", "updated_at",
            )}
            props["blind_review"] = bool(props.get("blind_review", False))
            feature: Dict[str, Any] = {"type": "Feature", "properties": props}
            if geometry is not None:
                feature["geometry"] = geometry
            features.append(feature)
        return {"type": "FeatureCollection", "features": features}

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _append_revision(self, payload: Dict[str, Any], *, editor: str, comment: Optional[str]) -> None:
        self._conn.execute(
            "INSERT INTO annotation_revisions "
            "(annotation_id, revision_no, payload_json, editor, comment, created_at) "
            "VALUES (?,?,?,?,?,?)",
            (
                payload["id"],
                int(payload["current_revision"]),
                json.dumps(payload, ensure_ascii=False, default=str),
                editor,
                comment,
                _now(),
            ),
        )

    @staticmethod
    def _row_to_payload(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        refs = d.pop("evidence_refs_json", None)
        try:
            d["evidence_refs"] = json.loads(refs) if refs else []
        except (TypeError, json.JSONDecodeError):
            d["evidence_refs"] = []
        return d

    @staticmethod
    def _public(payload: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(payload)
        out.pop("evidence_refs_json", None)
        out["blind_review"] = bool(out.get("blind_review", False))
        return out


def _row_columns(payload: Dict[str, Any]) -> List[str]:
    """Ordered DB columns for a payload dict (evidence_refs → *_json)."""
    return [
        "evidence_refs_json" if c == "evidence_refs" else c
        for c in payload.keys()
    ]


def _row_values(payload: Dict[str, Any]) -> List[Any]:
    vals = []
    for key, value in payload.items():
        if key == "evidence_refs":
            vals.append(json.dumps(value or [], ensure_ascii=False))
        elif isinstance(value, (dict, list)):
            vals.append(json.dumps(value, ensure_ascii=False))
        else:
            vals.append(value)
    return vals
