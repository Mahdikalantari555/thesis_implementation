"""Planner: turns a natural-language request into a step plan.

Offline path (always available): deterministic keyword/regex planner
covering the five example intents. When an LLM is configured it may
propose the tool sequence; its arguments are validated against real
scenes/fields before execution (the LLM cannot invent dates or ids —
invalid ones are dropped and recorded in the trace).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..logging_conf import get_logger

logger = get_logger("agent.planner")

FIELD_RE = re.compile(r"\bR12-\d{2}\b", re.IGNORECASE)
DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

INTENTS = (
    "investigate_field",
    "find_persistent",
    "compare_regions",
    "explain_flagged",
    "review_history",
    "general_survey",
)


@dataclass
class PlanStep:
    tool: str
    args: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""


@dataclass
class Plan:
    intent: str
    request: str
    steps: List[PlanStep] = field(default_factory=list)
    planner: str = "offline_keywords"  # or "llm"
    summary: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent": self.intent,
            "request": self.request,
            "planner": self.planner,
            "summary": self.summary,
            "notes": self.notes,
            "steps": [
                {"tool": s.tool, "args": s.args, "reason": s.reason} for s in self.steps
            ],
        }


class Planner:
    def __init__(self, provider=None, llm=None):
        self.provider = provider
        self.llm = llm

    # ------------------------------------------------------------------ #

    def classify(self, request: str) -> str:
        r = request.lower()
        if re.search(r"\b(review|previous|history|past|earlier)\b", r) and re.search(
            r"\b(anomal|flagg|invest|memory)\b", r
        ):
            return "review_history"
        if re.search(r"\b(persistent|recurring|repeat|all season|persistent anomal)", r):
            return "find_persistent"
        if re.search(r"\b(compare|versus|vs\.?|difference|between|east|west|north|south)\b", r):
            return "compare_regions"
        if re.search(r"\b(explain|why|what caused|interpret|meaning of|flagged region)\b", r):
            return "explain_flagged"
        if FIELD_RE.search(r) or re.search(
            r"\b(investigate|investigation|check|look at|monitor|survey|scan)\b", r
        ):
            return "investigate_field"
        return "general_survey"

    # ------------------------------------------------------------------ #

    def _extract_fields(self, request: str) -> List[str]:
        found = [m.group(0).upper() for m in FIELD_RE.finditer(request)]
        if self.provider is not None:
            try:
                avail = [f.id for f in self.provider.list_fields()]
                req_lower = request.lower()
                for fid in avail:
                    if re.search(rf"\b{re.escape(fid)}\b", request, re.IGNORECASE) and fid not in found:
                        found.append(fid)
                    elif fid.lower() in req_lower and len(fid) >= 3 and fid not in found:
                        found.append(fid)
            except Exception:  # noqa: BLE001
                pass
        return found

    def plan(self, request: str) -> Plan:
        intent = self.classify(request)
        fields = self._extract_fields(request)
        dates = DATE_RE.findall(request)
        plan = self._keyword_plan(request, intent, fields, dates)

        # Optional LLM augmentation: it may reorder/select, args are validated later.
        if self.llm is not None and getattr(self.llm, "configured", False):
            try:
                llm_plan = self._llm_plan(request, intent, fields, dates, plan)
                if llm_plan is not None:
                    return llm_plan
            except Exception as exc:  # noqa: BLE001 — offline fallback
                logger.warning("LLM planning failed, using offline plan: %s", exc)
                plan.notes.append(f"LLM planner unavailable ({exc}); offline plan used.")
        return plan

    # ------------------------------------------------------------------ #

    def _keyword_plan(
        self, request: str, intent: str, fields: List[str], dates: List[str]
    ) -> Plan:
        scenes = self.provider.list_scenes() if self.provider else []
        all_dates = [s.date for s in scenes]
        field_id = fields[0] if fields else None
        date = dates[0] if dates else (all_dates[-1] if all_dates else None)
        steps: List[PlanStep] = []
        notes: List[str] = []

        steps.append(PlanStep("list_available_scenes", {}, "Survey available acquisitions."))
        steps.append(PlanStep("list_field_boundaries", {}, "Confirm known field boundaries."))

        if intent == "investigate_field":
            if not field_id:
                notes.append("No field id in request — using field with most anomaly activity.")
            fid = field_id or self._busiest_field()
            steps.append(
                PlanStep("read_field_timeseries", {"field_id": fid},
                         f"Temporal behaviour of {fid}.")
            )
            steps.append(
                PlanStep("run_anomaly_detection", {"date": date},
                         f"Unsupervised detection on {date}.")
            )
            steps.append(
                PlanStep("extract_anomaly_regions", {"date": date, "field_id": fid},
                         f"Regions inside {fid}.")
            )
            steps.append(
                PlanStep("compare_temporal_patterns", {"field_id": fid},
                         "Recent vs previous acquisition.")
            )
            steps.append(
                PlanStep("generate_visual_evidence", {"date": date, "field_id": fid},
                         "Render visual evidence for the field.")
            )
            if date:
                steps.append(
                    PlanStep("inspect_image_with_vision", {"bundle_id": "$last_bundle"},
                             "Structured visual observations (hypotheses).")
                )
            steps.append(
                PlanStep("generate_investigation_report", {"investigation_id": "$inv"},
                         "Assemble the report.")
            )
        elif intent == "find_persistent":
            steps.append(
                PlanStep("run_anomaly_detection", {"date": all_dates[-1] if all_dates else date},
                         "Detection on latest scene.")
            )
            steps.append(
                PlanStep("extract_anomaly_regions", {"date": all_dates[-1] if all_dates else date},
                         "All regions — persistence comes from tracklets.")
            )
            for d in (all_dates[len(all_dates) // 2], all_dates[-1]) if len(all_dates) >= 2 else []:
                steps.append(
                    PlanStep("extract_anomaly_regions", {"date": d},
                             f"Cross-check persistence on {d}.")
                )
            steps.append(
                PlanStep("generate_visual_evidence",
                         {"date": all_dates[-1] if all_dates else date},
                         "Evidence for persistent candidates.")
            )
            steps.append(
                PlanStep("generate_investigation_report", {"investigation_id": "$inv"},
                         "Assemble the report.")
            )
        elif intent == "compare_regions":
            fid = field_id or self._default_field()
            other = self._opposite_field(fid) if fid else None
            if fid:
                steps.append(
                    PlanStep("read_field_timeseries", {"field_id": fid}, f"Series of {fid}.")
                )
            if other:
                steps.append(
                    PlanStep("read_field_timeseries", {"field_id": other}, f"Series of {other}.")
                )
            if fid:
                steps.append(
                    PlanStep("compare_temporal_patterns", {"field_id": fid},
                             "Primary field comparison across dates.")
                )
            steps.append(
                PlanStep("run_anomaly_detection", {"date": date}, "Detection context.")
            )
            if fid:
                steps.append(
                    PlanStep("extract_anomaly_regions", {"date": date, "field_id": fid},
                             f"Regions in {fid}.")
                )
            if other:
                steps.append(
                    PlanStep("extract_anomaly_regions", {"date": date, "field_id": other},
                             f"Regions in {other}.")
                )
            steps.append(
                PlanStep("generate_visual_evidence", {"date": date, "field_id": fid},
                         f"Visual evidence {fid or 'scene'} vs {other or 'scene'}.")
            )
            steps.append(
                PlanStep("generate_investigation_report", {"investigation_id": "$inv"},
                         "Assemble the report.")
            )
        elif intent == "explain_flagged":
            fid = field_id or self._default_field()
            steps.append(
                PlanStep("extract_anomaly_regions", {"date": date, "field_id": fid},
                         "Identify the flagged region(s).")
            )
            steps.append(
                PlanStep("analyze_spatial_neighbors", {"date": date, "field_id": fid},
                         "Neighbourhood context of the flag.")
            )
            if fid:
                steps.append(
                    PlanStep("read_field_timeseries", {"field_id": fid},
                             "Temporal context.")
                )
            steps.append(
                PlanStep("generate_visual_evidence", {"date": date, "field_id": fid},
                         "Visual evidence around the region.")
            )
            steps.append(
                PlanStep("inspect_image_with_vision", {"bundle_id": "$last_bundle"},
                         "Structured observations (hypotheses only).")
            )
            steps.append(
                PlanStep("generate_investigation_report", {"investigation_id": "$inv"},
                         "Assemble the report.")
            )
        elif intent == "review_history":
            steps.append(
                PlanStep("extract_anomaly_regions", {"date": date},
                         "Current state for comparison with memory.")
            )
            # memory review is handled natively by the runner (step type memory_query)
            steps.append(
                PlanStep("generate_investigation_report", {"investigation_id": "$inv"},
                         "Assemble the report incl. historical comparison.")
            )
            notes.append("Memory retrieval step is added natively by the runner.")
        else:  # general_survey
            fid = field_id or self._default_field()
            steps.append(
                PlanStep("run_anomaly_detection", {"date": date}, "Scene-wide detection.")
            )
            steps.append(
                PlanStep("extract_anomaly_regions", {"date": date}, "All regions.")
            )
            if fid:
                steps.append(
                    PlanStep("get_field_statistics", {"field_id": fid},
                             "Field statistics context.")
                )
            steps.append(
                PlanStep("generate_visual_evidence", {"date": date}, "Scene evidence.")
            )
            steps.append(
                PlanStep("generate_investigation_report", {"investigation_id": "$inv"},
                         "Assemble the report.")
            )

        # Native memory step for history reviews
        if intent == "review_history":
            steps.insert(2, PlanStep("__memory_query", {"field_id": field_id},
                                     "Retrieve historical memory records."))

        summary = (
            f"Intent '{intent}' → {len(steps)} steps"
            + (f" for field {field_id}" if field_id else "")
            + (f" on {date}" if date else "")
            + "."
        )
        return Plan(intent=intent, request=request, steps=steps, summary=summary, notes=notes)

    # ------------------------------------------------------------------ #

    def _default_field(self) -> Optional[str]:
        if not self.provider:
            return None
        try:
            fields = self.provider.list_fields()
            return fields[0].id if fields else None
        except Exception:  # noqa: BLE001
            return None

    def _busiest_field(self) -> Optional[str]:
        if not self.provider:
            return None
        try:
            from ..detection.engine import AnomalyEngine

            engine = AnomalyEngine(self.provider)
            counts: Dict[str, int] = {}
            for regs in engine.regions_all().values():
                for r in regs:
                    if r.field_id:
                        counts[r.field_id] = counts.get(r.field_id, 0) + 1
            if counts:
                return max(counts.items(), key=lambda kv: kv[1])[0]
        except Exception:  # noqa: BLE001
            pass
        return self._default_field()

    def _opposite_field(self, field_id: Optional[str]) -> Optional[str]:
        """Spatial pairing using field centroids (works for Polygon and MultiPolygon)."""
        from shapely.geometry import shape as _shape

        fields = self.provider.list_fields() if self.provider else []
        if not fields:
            return None
        target = next((f for f in fields if f.id == field_id), None)
        if target is None:
            return next((f.id for f in fields if f.id != field_id), fields[0].id)

        def _centroid_xy(fld) -> tuple[float, float]:
            if getattr(fld, "centroid", None) and len(fld.centroid) >= 2:
                return float(fld.centroid[0]), float(fld.centroid[1])
            c = _shape(fld.geometry).centroid
            return float(c.x), float(c.y)

        cx, cy = _centroid_xy(target)
        others = [f for f in fields if f.id != target.id]
        if not others:
            return None
        same_row = [f for f in others if abs(_centroid_xy(f)[1] - cy) < 0.05]
        candidates = same_row if same_row else others
        return max(candidates, key=lambda f: abs(_centroid_xy(f)[0] - cx)).id

    # ------------------------------------------------------------------ #

    def _llm_plan(
        self,
        request: str,
        intent: str,
        fields: List[str],
        dates: List[str],
        fallback: Plan,
    ) -> Optional[Plan]:
        """Ask the LLM for a tool sequence; validate against reality."""
        import json as _json

        tool_names = [
            "list_available_scenes", "get_scene_metadata", "list_field_boundaries",
            "get_field_statistics", "read_field_timeseries", "compute_vegetation_indices",
            "run_anomaly_detection", "extract_anomaly_regions", "compare_temporal_patterns",
            "analyze_spatial_neighbors", "generate_visual_evidence",
            "inspect_image_with_vision", "generate_investigation_report",
        ]
        scenes = self.provider.list_scenes() if self.provider else []
        fields_avail = [f.id for f in (self.provider.list_fields() if self.provider else [])]
        system = (
            "You are the planner of a GeoAI anomaly investigation agent. "
            "Choose up to 10 tool calls in order as JSON: "
            '[{"tool": "...", "args": {...}, "reason": "..."}]. '
            "Only use provided dates and field ids. Never invent results.\n"
            f"Available dates: {[s.date for s in scenes]}\n"
            f"Available fields: {fields_avail}\n"
            f"Tools: {tool_names}"
        )
        resp = self.llm.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Request: {request}\nDetected intent: {intent}"},
            ],
            temperature=0.0,
            max_tokens=1200,
        )
        data = _json.loads(resp.text[resp.text.find("["): resp.text.rfind("]") + 1]) if "[" in resp.text else []
        valid_dates = {s.date for s in scenes}
        valid_fields = set(fields_avail)
        steps: List[PlanStep] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            tool = item.get("tool")
            if tool not in tool_names:
                continue
            args = item.get("args") or {}
            # validate: drop invented dates/fields
            if "date" in args and args["date"] not in valid_dates:
                args.pop("date")
            for fk in ("field_id",):
                if fk in args and args[fk] and str(args[fk]).upper() not in {f.upper() for f in valid_fields}:
                    args.pop(fk)
            if "date_a" in args and args["date_a"] not in valid_dates:
                args.pop("date_a")
            if "date_b" in args and args["date_b"] not in valid_dates:
                args.pop("date_b")
            steps.append(PlanStep(tool, args, str(item.get("reason", ""))[:200]))
        if not steps:
            return None
        # ensure report step exists
        if not any(s.tool == "generate_investigation_report" for s in steps):
            steps.append(
                PlanStep("generate_investigation_report", {"investigation_id": "$inv"}, "Final report.")
            )
        return Plan(
            intent=intent,
            request=request,
            steps=steps,
            planner="llm",
            summary=f"LLM plan: {len(steps)} steps (args validated against real scenes/fields).",
            notes=["LLM-selected steps; all arguments validated locally before execution."],
        )
