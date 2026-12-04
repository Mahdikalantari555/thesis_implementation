"""Agent runner: Planner → Tool selector → Execution controller →
Observation collector → Evidence evaluator → Memory → Report generator.

Explicit control flow, transparent trace, hard limits (max steps, API
call budget). The LLM never fabricates results: every tool result in the
trace comes from local execution, and invalid LLM arguments are dropped
before execution.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from ..config import Settings, load_settings
from ..logging_conf import get_logger
from .planner import Planner, PlanStep

logger = get_logger("agent.runner")

PLACEHOLDER_INV = "$inv"
PLACEHOLDER_BUNDLE = "$last_bundle"


@dataclass
class AgentContext:
    provider: Any
    engine: Any
    memory: Any
    evidence: Any
    vision: Any
    report_generator: Any
    llm: Any
    settings: Settings
    registry: Any = None


@dataclass
class RunResult:
    investigation_id: str
    status: str
    intent: str
    plan: Dict[str, Any]
    trace: List[Dict[str, Any]]
    evidence: Dict[str, Any]
    report: Dict[str, Any]
    provider_used: str
    duration_ms: int
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "investigation_id": self.investigation_id,
            "status": self.status,
            "intent": self.intent,
            "plan": self.plan,
            "trace": self.trace,
            "evidence": self.evidence,
            "report": self.report,
            "provider_used": self.provider_used,
            "duration_ms": self.duration_ms,
            "error": self.error,
        }


class EvidenceEvaluator:
    """Audit workflow completeness without mistaking it for corroboration.

    Successful agent tools establish that the requested trace was executed. They
    do *not* become independent evidence merely because several views of the same
    provider/engine output were read. A corroborated verdict requires an explicit
    source record marked independent of detection (for example an expert field
    annotation or agronomic observation).
    """

    REQUIRED = {
        "investigate_field": ["detection", "regions", "temporal", "visual"],
        "find_persistent": ["detection", "regions", "visual"],
        "compare_regions": ["regions", "temporal", "visual"],
        "explain_flagged": ["regions", "spatial", "visual"],
        "review_history": ["memory", "regions"],
        "general_survey": ["detection", "regions", "visual"],
    }
    DEPENDENT_SOURCE_TYPES = {
        "configured_provider",
        "detection_engine",
        "rendered_engine_output",
        "agent_memory",
    }

    @classmethod
    def _independent_sources(cls, trace: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Return explicit, auditable sources independent of detector output."""
        found: List[Dict[str, str]] = []

        def add(candidate: Any) -> None:
            if not isinstance(candidate, dict):
                return
            source_type = str(candidate.get("type") or candidate.get("source_type") or "").strip()
            name = str(candidate.get("name") or candidate.get("source") or "").strip()
            if (
                candidate.get("independent_of_detection") is not True
                or not name
                or source_type in cls.DEPENDENT_SOURCE_TYPES
            ):
                return
            record = {"name": name, "type": source_type or "independent_observation"}
            if record not in found:
                found.append(record)

        for step in trace:
            add(step.get("evidence_source"))
            for candidate in step.get("independent_evidence_sources") or []:
                add(candidate)
            result = step.get("result")
            if isinstance(result, dict):
                add(result.get("evidence_source"))
                for candidate in result.get("independent_evidence_sources") or []:
                    add(candidate)
        return found

    def evaluate(self, intent: str, trace: List[Dict[str, Any]]) -> Dict[str, Any]:
        kinds = set()
        tool_ok = 0
        tool_fail = 0
        for step in trace:
            if step.get("kind") != "tool":
                if step.get("kind") == "memory" and step.get("ok"):
                    kinds.add("memory")
                    tool_ok += 1
                elif step.get("kind") == "memory":
                    tool_fail += 1
                continue
            if step.get("ok"):
                tool_ok += 1
                tool = step.get("tool")
                if tool == "run_anomaly_detection":
                    kinds.add("detection")
                elif tool == "extract_anomaly_regions":
                    kinds.add("regions")
                elif tool in ("read_field_timeseries", "compare_temporal_patterns"):
                    kinds.add("temporal")
                elif tool == "analyze_spatial_neighbors":
                    kinds.add("spatial")
                elif tool in ("generate_visual_evidence", "inspect_image_with_vision"):
                    kinds.add("visual")
                elif tool == "generate_investigation_report":
                    kinds.add("report")
            else:
                tool_fail += 1

        required = self.REQUIRED.get(intent, self.REQUIRED["general_survey"])
        covered = [item for item in required if item in kinds]
        missing = [item for item in required if item not in kinds]
        trace_completeness = len(covered) / max(1, len(required))
        independent_sources = self._independent_sources(trace)
        has_independent_evidence = bool(independent_sources)
        trace_ready = trace_completeness >= 0.75 and tool_ok >= 3

        if trace_ready and has_independent_evidence:
            verdict = "corroborated_evidence"
        elif tool_ok >= 1:
            verdict = "partial_evidence"
        else:
            verdict = "insufficient_evidence"

        # Confidence describes this workflow verdict only. Without an independent
        # source it is capped below a corroborated level, regardless of tool count.
        confidence_cap = 0.9 if has_independent_evidence else 0.65
        confidence = min(
            confidence_cap,
            0.15 + 0.45 * trace_completeness + (0.2 if has_independent_evidence else 0.0),
        )
        if tool_fail and not tool_ok:
            confidence = 0.1
        confidence = round(confidence, 3)

        independence_gap = None
        if not has_independent_evidence:
            independence_gap = (
                "No independent agronomic evidence was supplied; successful evidence steps "
                "re-read the configured provider, anomaly engine, rendered engine output, or agent memory."
            )

        summary = (
            f"Trace completeness {len(covered)}/{len(required)} "
            f"({trace_completeness:.3f}); verdict {verdict}."
        )
        if independence_gap:
            summary += f" Independence gap: {independence_gap}"
        else:
            summary += " Independent sources: " + ", ".join(
                source["name"] for source in independent_sources
            ) + "."

        return {
            "verdict": verdict,
            "confidence": confidence,
            "confidence_scope": "workflow_evidence_evaluation_not_model_accuracy",
            "trace_completeness": round(trace_completeness, 3),
            "covered": covered,
            "missing": missing,
            "tool_calls_ok": tool_ok,
            "tool_calls_failed": tool_fail,
            "independent_evidence_sources": independent_sources,
            "independence_gap": independence_gap,
            "corroborated": verdict == "corroborated_evidence",
            "l4_validated": False,
            "summary": summary,
        }


class AgentRunner:
    def __init__(self, ctx: AgentContext):
        self.ctx = ctx
        self.planner = Planner(provider=ctx.provider, llm=ctx.llm)
        self.evaluator = EvidenceEvaluator()
        self._bundle_stack: List[str] = []

    # ------------------------------------------------------------------ #

    def run(self, request: str, investigation_id: Optional[str] = None) -> RunResult:
        t0 = time.time()
        settings = self.ctx.settings
        memory = self.ctx.memory
        llm_configured = bool(self.ctx.llm is not None and getattr(self.ctx.llm, "configured", False))
        provider_used = (
            f"llm:{settings.llm_provider}:{settings.llm_model}" if llm_configured else "offline_planner"
        )

        # Honest provenance: the investigation's synthetic flag reflects the
        # actual data provider — real-data investigations are recorded as
        # real, synthetic experiments stay explicitly identified.
        prov_info = self.ctx.provider.provider_info()
        dataset_prov = {
            "provider": prov_info.name,
            "root": prov_info.root,
            "synthetic": bool(prov_info.synthetic),
            "scene_count": prov_info.scene_count,
            "field_count": prov_info.field_count,
            "dataset_id": getattr(self.ctx.provider, "dataset_id", None),
            "seed": getattr(self.ctx.provider, "seed", None),
        }
        inv_id = investigation_id or memory.create_investigation(
            request, intent=None, synthetic=bool(prov_info.synthetic), dataset=dataset_prov
        )
        trace: List[Dict[str, Any]] = []
        self._bundle_stack = []
        error: Optional[str] = None
        report_out: Dict[str, Any] = {}
        evidence_summary: Dict[str, Any] = {}
        intent = "general_survey"
        plan_dict: Dict[str, Any] = {}

        try:
            # 1. Plan
            plan = self.planner.plan(request)
            intent = plan.intent
            plan_dict = plan.to_dict()
            memory.update_investigation(inv_id, intent=intent, plan_json=plan_dict)
            trace.append(
                {
                    "kind": "plan",
                    "reasoning_summary": plan.summary,
                    "planner": plan.planner,
                    "notes": plan.notes,
                    "steps": len(plan.steps),
                    "ts": _now(),
                }
            )

            # 2. Execute steps
            max_steps = max(4, settings.max_agent_steps)
            steps = plan.steps[:max_steps]
            if len(plan.steps) > max_steps:
                trace.append(
                    {
                        "kind": "limit",
                        "reasoning_summary": f"Plan truncated to {max_steps} steps (limit).",
                        "ts": _now(),
                    }
                )
            for idx, step in enumerate(steps, 1):
                if step.tool == "generate_investigation_report":
                    # Report reads the trace from the DB — flush it first.
                    memory.update_investigation(
                        inv_id, trace_json=trace, status="finalizing"
                    )
                obs = self._execute_step(inv_id, step, idx)
                trace.append(obs)
                if obs.get("kind") == "memory":
                    continue
                if not obs.get("ok") and obs.get("fatal"):
                    error = obs.get("error") or f"fatal error in {obs.get('tool')}"
                    break

            # 3. Evaluate evidence
            evaluation = self.evaluator.evaluate(intent, trace)
            if error is None and evaluation.get("tool_calls_ok", 0) == 0 and evaluation.get("tool_calls_failed", 0) > 0:
                error = "All tool calls failed during investigation."
            trace.append(
                {
                    "kind": "evaluation",
                    "reasoning_summary": evaluation["summary"],
                    "evaluation": evaluation,
                    "ts": _now(),
                }
            )
            evidence_summary = evaluation

            # 4. Report (tool 13 may already have run in-plan; ensure it exists)
            has_report = any(
                s.get("tool") == "generate_investigation_report" and s.get("ok") for s in trace
            )
            if not has_report:
                memory.update_investigation(inv_id, trace_json=trace, status="finalizing")
                obs = self._execute_step(
                    inv_id,
                    PlanStep("generate_investigation_report",
                             {"investigation_id": inv_id, "include_llm_polish": llm_configured},
                             "Final report."),
                    len(trace) + 1,
                )
                trace.append(obs)
            report_out = next(
                (
                    (s.get("result") or {}).get("report")
                    for s in reversed(trace)
                    if s.get("tool") == "generate_investigation_report" and s.get("ok")
                ),
                {},
            )

            # 5. Persist evidence + trace + report (final status)
            memory.update_investigation(
                inv_id,
                status="completed" if not error else "failed",
                trace_json=trace,
                evidence_json=evidence_summary,
                report_json=report_out.get("report") if isinstance(report_out, dict) else None,
                report_md=(report_out or {}).get("markdown"),
                provider_used=provider_used,
                duration_ms=int((time.time() - t0) * 1000),
                error=error,
            )
            # 6. Refresh the report against the final trace/status (fast, local).
            if has_report and not error:
                try:
                    old_narrative = (report_out or {}).get("report", {}).get("narrative")
                    refreshed = self.ctx.report_generator.generate(
                        inv_id, llm_polish=False
                    )
                    rep = refreshed["report"]
                    if old_narrative and not rep.get("narrative"):
                        rep["narrative"] = old_narrative
                    memory.update_investigation(
                        inv_id, report_json=rep, report_md=refreshed["markdown"]
                    )
                    report_out = refreshed
                except Exception as exc:  # noqa: BLE001
                    logger.warning("report refresh failed: %s", exc)
        except Exception as exc:  # noqa: BLE001 — top-level guard
            logger.exception("investigation failed")
            error = f"{type(exc).__name__}: {exc}"
            trace.append({"kind": "error", "error": error, "ts": _now()})
            try:
                memory.update_investigation(
                    inv_id,
                    status="failed",
                    trace_json=trace,
                    error=error,
                    provider_used=provider_used,
                    duration_ms=int((time.time() - t0) * 1000),
                )
            except Exception as persist_exc:  # noqa: BLE001
                logger.error("failed to persist error state for %s: %s", inv_id, persist_exc)
                raise

        return RunResult(
            investigation_id=inv_id,
            status="failed" if error else "completed",
            intent=intent,
            plan=plan_dict or (trace[0] if trace else {}),
            trace=trace,
            evidence=evidence_summary,
            report=report_out if isinstance(report_out, dict) else {},
            provider_used=provider_used,
            duration_ms=int((time.time() - t0) * 1000),
            error=error,
        )

    # ------------------------------------------------------------------ #

    def _execute_step(self, inv_id: str, step: PlanStep, idx: int) -> Dict[str, Any]:
        args = dict(step.args)
        # resolve placeholders
        if args.get("investigation_id") == PLACEHOLDER_INV:
            args["investigation_id"] = inv_id
        if args.get("bundle_id") == PLACEHOLDER_BUNDLE:
            if not self._bundle_stack:
                return {
                    "kind": "tool",
                    "step": idx,
                    "tool": step.tool,
                    "args": args,
                    "ok": False,
                    "error": "no evidence bundle available yet (placeholder $last_bundle)",
                    "reasoning_summary": step.reason,
                    "ts": _now(),
                }
            args["bundle_id"] = self._bundle_stack[-1]

        t0 = time.time()
        # native memory step (not an LLM tool)
        if step.tool == "__memory_query":
            try:
                from ..memory import MemoryQuery

                rows = self.ctx.memory.query_memory(
                    MemoryQuery(field_id=args.get("field_id"), limit=50)
                )
                result = {"ok": True, "records": len(rows), "rows": rows[:20]}
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": str(exc)}
            return {
                "kind": "memory",
                "step": idx,
                "tool": "memory_query",
                "args": args,
                "ok": bool(result.get("ok")),
                "result": result,
                "error": result.get("error"),
                "reasoning_summary": step.reason or "Retrieve historical memory records.",
                "duration_ms": int((time.time() - t0) * 1000),
                "ts": _now(),
            }

        result = self.ctx.registry.run(step.tool, args)
        ok = bool(result.get("ok"))
        if ok and step.tool == "generate_visual_evidence":
            bid = ((result.get("bundle") or {}).get("bundle_id"))
            if bid:
                self._bundle_stack.append(bid)
        # memory write for region results
        if ok and step.tool == "extract_anomaly_regions":
            self._persist_regions(inv_id, result)
        # vision observation may exist
        if ok and step.tool == "inspect_image_with_vision":
            self._last_vision = (result.get("observation") or {})

        summary = _digest(step.tool, result, ok)
        return {
            "kind": "tool",
            "step": idx,
            "tool": step.tool,
            "args": _safe_args(args),
            "ok": ok,
            "fatal": bool(result.get("fatal", False)),
            "result": _truncate(result),
            "error": result.get("error"),
            "reasoning_summary": summary,
            "duration_ms": int((time.time() - t0) * 1000),
            "ts": _now(),
        }

    def _persist_regions(self, inv_id: str, result: Dict[str, Any]) -> None:
        for r in result.get("regions") or []:
            try:
                self.ctx.memory.add_memory_record(
                    investigation_id=inv_id,
                    field_id=r.get("field_id"),
                    observation_date=r.get("date"),
                    anomaly_type=r.get("anomaly_type"),
                    score=r.get("score"),
                    confidence=r.get("confidence"),
                    persistence=r.get("persistence"),
                    region_id=r.get("id"),
                    geometry_json=_geom_json(r.get("geometry")),
                    evidence_summary=(
                        f"{r.get('anomaly_type')} score={r.get('score')} "
                        f"conf={r.get('confidence')} area={r.get('area_ha')}ha"
                    ),
                    agent_notes=r.get("notes") or "",
                    source_refs=[{"tool": "extract_anomaly_regions", "region": r.get("id")}],
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("memory write failed for %s: %s", r.get("id"), exc)


# ---------------------------------------------------------------------- #
# Job manager (async investigations with progress)
# ---------------------------------------------------------------------- #


class JobManager:
    """Thread-backed background investigations with progress polling."""

    def __init__(self, runner_factory: Callable[[], AgentRunner], max_jobs: int = 100):
        self._factory = runner_factory
        self._max_jobs = max(10, int(max_jobs))
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def start(self, request: str) -> str:
        job_id = f"JOB-{uuid.uuid4().hex[:10].upper()}"
        with self._lock:
            if len(self._jobs) >= self._max_jobs:
                done = [
                    (jid, j["started_at"])
                    for jid, j in self._jobs.items()
                    if j.get("status") in ("completed", "failed")
                ]
                done.sort(key=lambda pair: pair[1])
                for jid, _ in done[: max(1, len(self._jobs) - self._max_jobs + 1)]:
                    self._jobs.pop(jid, None)
            self._jobs[job_id] = {
                "job_id": job_id,
                "request": request,
                "status": "queued",
                "progress": 0.0,
                "investigation_id": None,
                "error": None,
                "started_at": _now(),
                "updated_at": _now(),
            }
        thread = threading.Thread(target=self._run, args=(job_id, request), daemon=True)
        thread.start()
        return job_id

    def _run(self, job_id: str, request: str) -> None:
        with self._lock:
            self._jobs[job_id].update(status="running", progress=0.05, updated_at=_now())
        try:
            runner = self._factory()
            # progress: estimate from plan length via wrapper
            result = runner.run(request)
            with self._lock:
                self._jobs[job_id].update(
                    status=result.status,
                    progress=1.0,
                    investigation_id=result.investigation_id,
                    error=result.error,
                    updated_at=_now(),
                    duration_ms=result.duration_ms,
                    intent=result.intent,
                )
        except Exception as exc:  # noqa: BLE001
            logger.exception("job %s failed", job_id)
            with self._lock:
                self._jobs[job_id].update(
                    status="failed", error=f"{type(exc).__name__}: {exc}", updated_at=_now()
                )

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j["started_at"], reverse=True)
            return [dict(j) for j in jobs[:limit]]


# ---------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------- #


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _geom_json(geometry: Any) -> Optional[str]:
    import json as _json

    if not geometry:
        return None
    try:
        return _json.dumps(geometry)
    except (TypeError, ValueError):
        return None


def _safe_args(args: Dict[str, Any]) -> Dict[str, Any]:
    """Args are already local (dates/ids) — pass through as-is."""
    return dict(args)


def _truncate(obj: Any, depth: int = 0) -> Any:
    """Keep trace results compact but faithful (no invented values)."""
    import json as _json

    if depth > 6:
        return "…"
    if isinstance(obj, dict):
        out = {}
        for i, (k, v) in enumerate(obj.items()):
            if i > 60:
                out["…"] = f"{len(obj) - 60} more keys"
                break
            out[k] = _truncate(v, depth + 1)
        return out
    if isinstance(obj, list):
        vals = [_truncate(v, depth + 1) for v in obj[:40]]
        if len(obj) > 40:
            vals.append(f"… {len(obj) - 40} more items")
        return vals
    if isinstance(obj, float):
        return round(obj, 5)
    if isinstance(obj, (str, int, bool)) or obj is None:
        if isinstance(obj, str) and len(obj) > 1500:
            return obj[:1500] + "…"
        return obj
    # numpy / unknown types
    try:
        return _json.loads(_json.dumps(obj, default=str))
    except Exception:  # noqa: BLE001
        return str(obj)


def _digest(tool: str, result: Dict[str, Any], ok: bool) -> str:
    if not ok:
        return f"{tool} failed: {str(result.get('error'))[:140]}"
    if tool == "list_available_scenes":
        return f"Found {result.get('count')} scenes from provider {((result.get('provider') or {}).get('name'))}."
    if tool == "list_field_boundaries":
        return f"Loaded {result.get('count')} field boundaries."
    if tool == "run_anomaly_detection":
        s = result.get("summary") or {}
        return (
            f"Detection on {s.get('date')}: {s.get('flagged_patches')}/{s.get('valid_patches')} "
            f"patches flagged (fraction {s.get('flagged_fraction')})."
        )
    if tool == "extract_anomaly_regions":
        regs = result.get("regions") or []
        types = sorted({r.get("anomaly_type") for r in regs})
        return f"Extracted {len(regs)} region(s): {', '.join(types) if types else 'none'}."
    if tool == "read_field_timeseries":
        series = result.get("series") or []
        return f"Read {len(series)}-date series for field {result.get('field_id')}."
    if tool == "compare_temporal_patterns":
        return (
            f"Compared {result.get('date_a')} → {result.get('date_b')}: "
            f"NDVI Δ={result.get('ndvi_delta')}, anomaly regions {result.get('anomaly_regions_a')}→{result.get('anomaly_regions_b')}."
        )
    if tool == "analyze_spatial_neighbors":
        return f"Spatial analysis: {len(result.get('top_patches') or [])} high-deviation patches."
    if tool == "generate_visual_evidence":
        b = result.get("bundle") or {}
        return f"Rendered evidence bundle {b.get('bundle_id')} with {len(b.get('panels') or [])} panels."
    if tool == "inspect_image_with_vision":
        o = result.get("observation") or {}
        return (
            f"Vision observation via {o.get('source')}: {len(o.get('patterns') or [])} patterns, "
            f"confidence {o.get('confidence')} (hypotheses only)."
        )
    if tool == "generate_investigation_report":
        outer = result.get("report") or {}
        r = outer.get("report") or outer
        return f"Report {r.get('id')} assembled with {len(r.get('regions') or [])} regions."
    if tool == "memory_query":
        return f"Memory query returned {result.get('records')} record(s)."
    if tool == "get_field_statistics":
        return f"Field statistics for {len(result.get('statistics') or [])} dates."
    if tool == "get_scene_metadata":
        s = result.get("scene") or {}
        return f"Scene {s.get('date')} metadata: {len(s.get('bands') or [])} bands."
    if tool == "compute_vegetation_indices":
        return f"Index summaries computed for {result.get('date')}."
    return f"{tool} completed."
