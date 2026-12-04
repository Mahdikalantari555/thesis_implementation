"""Report generator: structured investigation report (JSON + Markdown).

Sections follow the spec: id, dataset/scene refs, fields/dates, methods,
regions, statistics, temporal/spatial/visual evidence, uncertainty,
possible explanations (explicitly hypotheses), recommendations.
Optional LLM polish rewrites only the narrative summaries — every number
comes from the local trace (the LLM never invents values).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..detection.models import (
    NDVI_TREND_DEVIATION,
    TREND_SELECTION_DISCLOSURE,
    canonical_anomaly_type,
    deprecated_aliases_for,
)
from ..logging_conf import get_logger

logger = get_logger("agent.report")

DISCLAIMER = (
    "**Synthetic demonstration data.** All anomalies, scores and imagery originate from the "
    "deterministic demo dataset (seeded simulator) — they do not represent real crop stress "
    "observations. Possible explanations below are hypotheses only; no causal attribution is "
    "made without independent evidence."
)

DISCLAIMER_REAL = (
    "**Real observation data.** Anomalies and scores are statistical deviations computed on "
    "real satellite observations — they are not verified crop stress labels and no causal "
    "attribution is made without independent evidence. Possible explanations below are "
    "hypotheses only; scientific interpretation requires expert review."
)


def disclaimer_for(synthetic: bool) -> str:
    """Report disclaimer matching the dataset's actual provenance."""
    return DISCLAIMER if synthetic else DISCLAIMER_REAL


class ReportGenerator:
    def __init__(self, memory, engine=None, llm=None):
        self.memory = memory
        self.engine = engine
        self.llm = llm

    # ------------------------------------------------------------------ #

    def generate(self, investigation_id: str, llm_polish: bool = False) -> Dict[str, Any]:
        inv = self.memory.get_investigation(investigation_id)
        if inv is None:
            raise KeyError(f"investigation not found: {investigation_id}")

        trace = inv.get("trace") or []
        plan = inv.get("plan") or {}
        evidence = inv.get("evidence") or {}
        observations = [s for s in trace if s.get("kind") == "tool" and s.get("ok")]
        errors = [s for s in trace if s.get("kind") == "tool" and not s.get("ok")]

        # ---- dataset / scenes ----
        scenes_used: List[str] = []
        fields_used: set = set()
        tools_used: List[str] = []
        for s in observations:
            tool = s.get("tool")
            if tool and tool not in tools_used:
                tools_used.append(tool)
            args = s.get("args") or {}
            if args.get("date"):
                scenes_used.append(args["date"])
            if args.get("field_id"):
                fields_used.add(args["field_id"])
            for key in ("date_a", "date_b", "date"):
                v = args.get(key)
                if v and v not in scenes_used:
                    scenes_used.append(v)

        # ---- regions from tool results ----
        regions: List[Dict[str, Any]] = []
        # regions also reveal field ids (extraction may be scene-wide)
        statistics: Dict[str, Any] = {}
        temporal_evidence: List[Dict[str, Any]] = []
        spatial_evidence: List[Dict[str, Any]] = []
        visual_evidence: List[Dict[str, Any]] = []
        vision_observations: List[Dict[str, Any]] = []

        for s in observations:
            res = s.get("result") or {}
            tool = s.get("tool")
            if tool == "extract_anomaly_regions":
                for r in res.get("regions") or []:
                    if r.get("field_id"):
                        fields_used.add(r["field_id"])
                    anomaly_type = canonical_anomaly_type(
                        r.get("anomaly_type") or "uncertain_observation"
                    )
                    aliases = r.get("deprecated_anomaly_type_aliases")
                    if aliases is None:
                        aliases = deprecated_aliases_for(anomaly_type)
                    selection_disclosure = r.get("trend_selection_disclosure")
                    stats = r.get("stats") or {}
                    if selection_disclosure is None and (
                        "track_trend_slope_per_day" in stats
                        or anomaly_type == NDVI_TREND_DEVIATION
                    ):
                        selection_disclosure = TREND_SELECTION_DISCLOSURE
                    regions.append(
                        {
                            "id": r.get("id"),
                            "date": r.get("date"),
                            "field_id": r.get("field_id"),
                            "anomaly_type": anomaly_type,
                            "deprecated_anomaly_type_aliases": aliases,
                            "score": r.get("score"),
                            "confidence": r.get("confidence"),
                            "persistence": r.get("persistence"),
                            "area_ha": r.get("area_ha"),
                            "track_id": r.get("track_id"),
                            "trend_selection_disclosure": selection_disclosure,
                            "notes": r.get("notes"),
                        }
                    )
            elif tool == "read_field_timeseries":
                temporal_evidence.append({"field_id": res.get("field_id"), "series": res.get("series")})
            elif tool == "compare_temporal_patterns":
                temporal_evidence.append(res)
            elif tool == "analyze_spatial_neighbors":
                spatial_evidence.append(res)
            elif tool == "generate_visual_evidence":
                b = res.get("bundle") or {}
                visual_evidence.append(
                    {
                        "bundle_id": b.get("bundle_id"),
                        "date": b.get("date"),
                        "field_id": b.get("field_id"),
                        "panels": [p.get("file") for p in b.get("panels") or []],
                        # Missing bundle provenance remains unknown; never
                        # relabel a historical/foreign bundle as synthetic.
                        "synthetic": b.get("synthetic"),
                    }
                )
            elif tool == "inspect_image_with_vision":
                vision_observations.append(res.get("observation") or {})
            elif tool in ("run_anomaly_detection", "get_field_statistics", "compute_vegetation_indices"):
                statistics.setdefault(tool, []).append(res)
            elif tool == "list_available_scenes":
                statistics["dataset"] = {
                    "n_scenes": res.get("count"),
                    "provider": (res.get("provider") or {}).get("name"),
                }

        # ---- memory comparison ----
        memory_rows: List[Dict[str, Any]] = []
        comparisons: List[Dict[str, Any]] = []
        try:
            from ..memory import MemoryQuery

            rows = self.memory.query_memory(
                MemoryQuery(investigation_id=investigation_id, limit=200)
            )
            memory_rows = rows
            for fid in sorted(fields_used):
                cur = next((r for r in rows if r.get("field_id") == fid), None)
                if cur:
                    comparisons.append(self.memory.compare_with_history(fid, cur))
        except Exception as exc:  # noqa: BLE001
            logger.warning("memory comparison failed: %s", exc)

        # ---- uncertainty ----
        confs = [r.get("confidence") for r in regions if r.get("confidence") is not None]
        mean_conf = round(sum(confs) / len(confs), 3) if confs else None
        low_conf = [r for r in regions if (r.get("confidence") or 0) < 0.55]
        uncertainties: List[str] = []
        if not self.llm or not getattr(self.llm, "configured", False):
            uncertainties.append("Planning ran offline (no LLM configured) — deterministic keyword planner used.")
        if vision_observations:
            for obs in vision_observations:
                if obs.get("source") == "local_heuristic":
                    uncertainties.append("Visual inspection used the local heuristic (no vision API).")
                uncertainties.extend(obs.get("limitations") or [])
        else:
            uncertainties.append("No vision inspection was performed.")
        if low_conf:
            uncertainties.append(
                f"{len(low_conf)} region(s) have confidence < 0.55 — treat as tentative."
            )
        if errors:
            uncertainties.append(f"{len(errors)} tool call(s) failed during the run (see trace).")
        if isinstance(evidence, dict) and evidence.get("independence_gap"):
            uncertainties.append(str(evidence["independence_gap"]))
        uncertainties.append(
            "Unsupervised detection finds statistical deviations only — it cannot identify causes."
        )

        # ---- explanations (hypotheses) + recommendations ----
        explanations = self._hypotheses(regions, temporal_evidence, vision_observations)
        recommendations = [
            "Re-observe the flagged area on the next acquisition to confirm persistence.",
            "Cross-check with an independent data source (weather, irrigation logs, field inspection) "
            "before any operational decision.",
            "Review the visual evidence panels manually — the agent's conclusions are hypotheses.",
        ]
        if any(r.get("anomaly_type") == "persistent_anomaly" for r in regions):
            recommendations.insert(
                0,
                "Persistent track detected: schedule an on-field check of the affected polygon, "
                "since a multi-date deviation is less likely to be an imaging artifact.",
            )

        # Honest provenance: the synthetic flag comes from the persisted
        # investigation record (which reflects the provider at run time) —
        # never hardcoded.
        synthetic = bool(inv.get("synthetic", False))
        dataset_prov = inv.get("dataset") or {}
        report: Dict[str, Any] = {
            "id": investigation_id,
            "title": f"Investigation {investigation_id}",
            "generated_at": datetime.now(timezone.utc).isoformat() + "Z",
            "synthetic": synthetic,
            "disclaimer": disclaimer_for(synthetic),
            "request": inv.get("request"),
            "intent": inv.get("intent") or (plan or {}).get("intent"),
            "status": inv.get("status"),
            "planner": (plan or {}).get("planner"),
            "provider_used": inv.get("provider_used"),
            "dataset": {
                "provider": dataset_prov.get("provider")
                or statistics.get("dataset", {}).get("provider"),
                "n_scenes": dataset_prov.get("scene_count")
                or statistics.get("dataset", {}).get("n_scenes"),
                "scenes_referenced": sorted(set(scenes_used)),
                "synthetic": synthetic,
                "dataset_id": dataset_prov.get("dataset_id"),
                "root": dataset_prov.get("root"),
                "field_count": dataset_prov.get("field_count"),
            },
            "fields": sorted(fields_used),
            "dates": sorted(set(scenes_used)),
            "methods": tools_used,
            "detection_methods": [
                "robust_zscore", "isolation_forest", "local_outlier_factor",
                "robust_mahalanobis", "temporal_deviation", "spatial_deviation",
            ],
            "methodology_disclosures": {
                "trend_slope_selection": TREND_SELECTION_DISCLOSURE,
            },
            "regions": regions,
            "statistics": statistics,
            "temporal_evidence": temporal_evidence,
            "spatial_evidence": spatial_evidence,
            "visual_evidence": visual_evidence,
            "vision_observations": vision_observations,
            "memory_comparison": comparisons,
            "memory_records_written": len(memory_rows),
            "evidence_evaluation": evidence if isinstance(evidence, dict) else {},
            "uncertainty": uncertainties,
            "possible_explanations": explanations,
            "recommendations": recommendations,
            "trace_summary": {
                "steps": len(trace),
                "tool_calls": len(observations),
                "failed_calls": len(errors),
                "mean_region_confidence": mean_conf,
            },
        }

        if llm_polish and self.llm is not None and getattr(self.llm, "configured", False):
            try:
                report["narrative"] = self._llm_narrative(report)
            except Exception as exc:  # noqa: BLE001
                report["narrative"] = None
                report["narrative_error"] = str(exc)[:200]
        else:
            report["narrative"] = self._local_narrative(report)

        report_md = self.to_markdown(report)
        return {"report": report, "markdown": report_md}

    # ------------------------------------------------------------------ #

    @staticmethod
    def _hypotheses(
        regions: List[Dict[str, Any]],
        temporal: List[Dict[str, Any]],
        vision: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        by_type: Dict[str, List[Dict[str, Any]]] = {}
        for r in regions:
            by_type.setdefault(r.get("anomaly_type") or "unknown", []).append(r)

        if by_type.get("persistent_anomaly"):
            out.append(
                {
                    "hypothesis": "Persistent spectral deviation across most acquisitions.",
                    "support": "Region tracked on multiple dates with high overlap.",
                    "against": "A static surface feature (soil, structure) would look similar — "
                               "requires field inspection to distinguish.",
                    "confidence": "medium-high",
                }
            )
        if by_type.get(NDVI_TREND_DEVIATION):
            out.append(
                {
                    "hypothesis": "NDVI magnitude/trend deviation relative to the field baseline.",
                    "support": (
                        "A negative NDVI-delta slope was measured within a region already "
                        "selected by anomaly detection; it is not independent evidence."
                    ),
                    "against": (
                        "This post-selection statistic is not a verified phenological-phase "
                        "estimate or crop-stress diagnosis and does not identify a cause."
                    ),
                    "confidence": "medium",
                }
            )
        if by_type.get("spectral_anomaly"):
            out.append(
                {
                    "hypothesis": "Single-date spectral response outside the robust field/scene distribution.",
                    "support": "Multi-method agreement on elevated deviation score.",
                    "against": "May be an imaging artifact (striping, cloud edge) — check panels.",
                    "confidence": "medium",
                }
            )
        if by_type.get("uncertain_observation"):
            out.append(
                {
                    "hypothesis": "Weak or ambiguous deviation.",
                    "support": "Low method agreement.",
                    "against": "Insufficient evidence to classify.",
                    "confidence": "low",
                }
            )
        for v in vision:
            for ev in (v.get("evidence") or [])[:2]:
                out.append(
                    {
                        "hypothesis": f"Visual observation: {ev}",
                        "support": "Rendered evidence panel.",
                        "against": "Vision output is a hypothesis, not ground truth.",
                        "confidence": "low",
                    }
                )
        if not out:
            out.append(
                {
                    "hypothesis": "No robust anomaly hypothesis — evidence is inconclusive.",
                    "support": "-",
                    "against": "-",
                    "confidence": "low",
                }
            )
        return out

    @staticmethod
    def _local_narrative(report: Dict[str, Any]) -> str:
        regions = report.get("regions") or []
        types: Dict[str, int] = {}
        for r in regions:
            types[r.get("anomaly_type", "?")] = types.get(r.get("anomaly_type", "?"), 0) + 1
        type_str = ", ".join(f"{v}× {k}" for k, v in sorted(types.items())) or "none"
        fields = ", ".join(report.get("fields") or []) or "scene-wide"
        data_clause = (
            "on synthetic demo data" if report.get("synthetic", False) else "on the recorded observation data"
        )
        return (
            f"Surveyed {len(report.get('dates') or [])} acquisition(s) over {fields} and "
            f"identified {len(regions)} anomaly region(s) ({type_str}) using the local "
            f"unsupervised ensemble. Visual evidence panels were rendered for review; "
            f"all findings are statistical deviations {data_clause}, not diagnosed causes."
        )

    def _llm_narrative(self, report: Dict[str, Any]) -> Optional[str]:
        slim = {
            "fields": report.get("fields"),
            "dates": report.get("dates"),
            "regions": [
                {k: r.get(k) for k in ("id", "field_id", "anomaly_type", "score", "confidence", "persistence")}
                for r in (report.get("regions") or [])[:20]
            ],
            "uncertainty": (report.get("uncertainty") or [])[:5],
        }
        data_sentence = (
            "This is synthetic demo data."
            if report.get("synthetic", False)
            else "This is real observation data; findings are statistical deviations, not diagnosed causes."
        )
        resp = self.llm.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You write a short, precise investigation narrative (max 120 words) for a "
                        "GeoAI report. Use ONLY the provided facts. Never invent scores, dates or "
                        f"causes. {data_sentence}"
                    ),
                },
                {"role": "user", "content": json.dumps(slim)},
            ],
            temperature=0.2,
            max_tokens=400,
        )
        return resp.text.strip() or None

    # ------------------------------------------------------------------ #

    @staticmethod
    def to_markdown(report: Dict[str, Any]) -> str:
        L: List[str] = []
        A = L.append
        A(f"# {report.get('title', 'Investigation Report')}")
        A("")
        A(f"> {report.get('disclaimer', DISCLAIMER)}")
        A("")
        A(f"- **Investigation ID:** {report.get('id')}")
        A(f"- **Generated:** {report.get('generated_at')}")
        A(f"- **Request:** {report.get('request')}")
        A(f"- **Intent:** {report.get('intent')}  ·  **Planner:** {report.get('planner')}  ·  "
          f"**Status:** {report.get('status')}")
        A(f"- **Provider:** {report.get('provider_used')}")
        A("")
        narrative = report.get("narrative")
        if narrative:
            A("## Summary")
            A("")
            A(str(narrative))
            A("")
        ds = report.get("dataset") or {}
        A("## 1. Dataset & scenes")
        A("")
        A(f"- Provider: `{ds.get('provider')}` · scenes available: {ds.get('n_scenes')} · synthetic: **{ds.get('synthetic')}**")
        A(f"- Scenes referenced: {', '.join(ds.get('scenes_referenced') or []) or '-'}")
        A(f"- Fields: {', '.join(report.get('fields') or []) or '-'}")
        A("")
        A("## 2. Methods")
        A("")
        A(f"- Agent tools executed: {', '.join(report.get('methods') or [])}")
        A(f"- Detection ensemble: {', '.join(report.get('detection_methods') or [])}")
        trend_disclosure = (report.get("methodology_disclosures") or {}).get(
            "trend_slope_selection"
        )
        if trend_disclosure:
            A(f"- Trend-slope selection: {trend_disclosure}")
        evaluation = report.get("evidence_evaluation") or {}
        if evaluation:
            A(f"- Evidence verdict: `{evaluation.get('verdict')}` · trace completeness: "
              f"{evaluation.get('trace_completeness')} · independent sources: "
              f"{len(evaluation.get('independent_evidence_sources') or [])}")
            if evaluation.get("independence_gap"):
                A(f"- Independence gap: {evaluation.get('independence_gap')}")
        A("")
        A("## 3. Anomaly regions")
        A("")
        regions = report.get("regions") or []
        if regions:
            import math as _math

            def _num(v: Any, spec: str) -> str:
                if v is None:
                    return "absent"
                try:
                    fv = float(v)
                    return f"{fv:{spec}}" if _math.isfinite(fv) else "absent"
                except (TypeError, ValueError):
                    return "absent"

            A("| ID | Date | Field | Type | Score | Confidence | Persistence | Area (ha) |")
            A("|---|---|---|---|---|---|---|---|")
            for r in regions:
                A(
                    f"| {r.get('id')} | {r.get('date')} | {r.get('field_id') or '-'} | "
                    f"{r.get('anomaly_type')} | {_num(r.get('score'), '.3f')} | "
                    f"{_num(r.get('confidence'), '.2f')} | {_num(r.get('persistence'), '.2f')} | "
                    f"{_num(r.get('area_ha'), '.1f')} |"
                )
        else:
            A("_No anomaly regions recorded._")
        A("")
        A("## 4. Statistics")
        A("")
        A("```json")
        A(json.dumps(report.get("statistics") or {}, indent=1, default=str)[:4000])
        A("```")
        A("")
        A("## 5. Temporal evidence")
        A("")
        for t in report.get("temporal_evidence") or []:
            A("```json")
            A(json.dumps(t, indent=1, default=str)[:2500])
            A("```")
        if not report.get("temporal_evidence"):
            A("_None._")
        A("")
        A("## 6. Spatial evidence")
        A("")
        for s in report.get("spatial_evidence") or []:
            A(f"- {s.get('date')} top patches: "
              + ", ".join(
                  f"r{p.get('row')}c{p.get('col')}(rank {p.get('spatial_rank')})"
                  for p in (s.get("top_patches") or [])[:5]
              ))
        if not report.get("spatial_evidence"):
            A("_None._")
        A("")
        A("## 7. Visual evidence")
        A("")
        for v in report.get("visual_evidence") or []:
            A(f"- Bundle `{v.get('bundle_id')}` · date {v.get('date')} · field {v.get('field_id') or '-'} "
              f"· panels: {', '.join(v.get('panels') or [])} · synthetic: {v.get('synthetic')}")
        for o in report.get("vision_observations") or []:
            A(f"  - Vision ({o.get('source')}): patterns={len(o.get('patterns') or [])}, "
              f"evidence={len(o.get('evidence') or [])}, confidence={o.get('confidence')}")
            for lim in (o.get("limitations") or [])[:3]:
                A(f"    - limitation: {lim}")
        if not report.get("visual_evidence"):
            A("_None._")
        A("")
        A("## 8. Memory comparison")
        A("")
        for c in report.get("memory_comparison") or []:
            A(f"- **{c.get('field_id')}**: {c.get('historical_records')} historical record(s), "
              f"types={c.get('historical_types')}, recurring={c.get('recurring_type')} — {c.get('interpretation')}")
        if not report.get("memory_comparison"):
            A("_No historical comparison._")
        A("")
        A("## 9. Uncertainty & limitations")
        A("")
        for u in report.get("uncertainty") or []:
            A(f"- {u}")
        A("")
        A("## 10. Possible explanations (hypotheses only)")
        A("")
        for h in report.get("possible_explanations") or []:
            A(f"- **{h.get('hypothesis')}** (confidence: {h.get('confidence')})")
            A(f"  - supporting: {h.get('support')}")
            A(f"  - against: {h.get('against')}")
        A("")
        A("## 11. Recommendations")
        A("")
        for rec in report.get("recommendations") or []:
            A(f"- {rec}")
        A("")
        ts = report.get("trace_summary") or {}
        A("## 12. Trace summary")
        A("")
        A(f"- steps={ts.get('steps')}, tool_calls={ts.get('tool_calls')}, "
          f"failed={ts.get('failed_calls')}, mean_region_confidence={ts.get('mean_region_confidence')}")
        A("")
        return "\n".join(L)
