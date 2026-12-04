"""Agent tool layer: 13 typed, validated tools over the local Geo stack.

Every tool:
- has a pydantic input model (validated before execution),
- returns a plain dict (JSON-serialisable, never fabricated),
- catches its own errors and returns ``{"ok": False, "error": ...}``,
- records duration_ms for the execution trace.

The LLM (when configured) only ever *selects* tools and fills arguments
from this schema — it can never inject results, scores or dates.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Type

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..logging_conf import get_logger

logger = get_logger("agent.tools")


# --------------------------------------------------------------------- #
# Input models
# --------------------------------------------------------------------- #


class EmptyInput(BaseModel):
    """No arguments."""


class SceneDateInput(BaseModel):
    date: str = Field(..., description="Acquisition date YYYY-MM-DD")


class FieldInput(BaseModel):
    field_id: str = Field(..., description="Field identifier, e.g. R12-06")


class FieldDatesInput(FieldInput):
    date_from: Optional[str] = Field(None, description="Start date YYYY-MM-DD")
    date_to: Optional[str] = Field(None, description="End date YYYY-MM-DD")


class DetectionInput(BaseModel):
    date: str = Field(..., description="Acquisition date YYYY-MM-DD")
    field_id: Optional[str] = Field(None, description="Optional field scope")
    mode: str = Field("ensemble", description="ensemble|spectral|temporal|spatial")

    @field_validator("mode")
    @classmethod
    def _mode(cls, v: str) -> str:
        if v not in ("ensemble", "spectral", "temporal", "spatial"):
            raise ValueError("mode must be ensemble|spectral|temporal|spatial")
        return v


class RegionsInput(BaseModel):
    date: str = Field(..., description="Acquisition date YYYY-MM-DD")
    field_id: Optional[str] = None
    min_confidence: float = Field(0.0, ge=0.0, le=1.0)


class CompareInput(BaseModel):
    field_id: str
    date_a: Optional[str] = None
    date_b: Optional[str] = None


class SpatialInput(BaseModel):
    date: str
    field_id: Optional[str] = None


class EvidenceInput(BaseModel):
    date: str
    field_id: Optional[str] = None
    region_id: Optional[str] = Field(None, description="Anomaly region id AN-...")
    compare_date: Optional[str] = None


class VisionInput(BaseModel):
    bundle_id: str = Field(..., description="Evidence bundle id ev_...")
    question: Optional[str] = Field(
        None, description="Optional specific question for the vision model"
    )


class ReportInput(BaseModel):
    investigation_id: str
    include_llm_polish: bool = False


# --------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------- #


class ToolSpec:
    def __init__(
        self,
        name: str,
        description: str,
        input_model: Type[BaseModel],
        handler: Callable[[BaseModel], Dict[str, Any]],
    ):
        self.name = name
        self.description = description
        self.input_model = input_model
        self.handler = handler

    def json_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.input_model.model_json_schema(),
        }

    def run(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.time()
        try:
            args = self.input_model.model_validate(arguments or {})
        except ValidationError as exc:
            return {
                "ok": False,
                "error": f"invalid_arguments: {exc.errors()[0].get('msg')}",
                "tool": self.name,
                "duration_ms": 0,
            }
        try:
            result = self.handler(args)
            if not isinstance(result, dict):
                result = {"value": result}
            result.setdefault("ok", True)
            result["tool"] = self.name
            result["duration_ms"] = int((time.time() - t0) * 1000)
            return result
        except Exception as exc:  # noqa: BLE001 — tool boundary
            logger.exception("tool %s failed", self.name)
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "tool": self.name,
                "duration_ms": int((time.time() - t0) * 1000),
            }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return sorted(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        return [self._tools[n].json_schema() for n in self.names()]

    def run(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"unknown_tool: {name}", "tool": name, "duration_ms": 0}
        return spec.run(arguments)


def build_registry(ctx: Any) -> ToolRegistry:
    """Build the 13-tool registry bound to an AgentContext."""
    from ..detection import methods as M

    reg = ToolRegistry()

    # 1 -------------------------------------------------------------- #
    def _scenes(_a: BaseModel) -> Dict[str, Any]:
        scenes = ctx.provider.list_scenes()
        return {
            "scenes": [s.to_dict() for s in scenes],
            "count": len(scenes),
            "provider": ctx.provider.provider_info().to_dict(),
        }

    reg.register(ToolSpec(
        "list_available_scenes",
        "List all available satellite scenes (dates, quality, band availability) for the configured data provider.",
        EmptyInput, _scenes,
    ))

    # 2 -------------------------------------------------------------- #
    def _scene_meta(a: SceneDateInput) -> Dict[str, Any]:
        scene = ctx.provider.get_scene(a.date)
        return {"scene": scene.to_dict()}

    reg.register(ToolSpec(
        "get_scene_metadata",
        "Get normalized metadata for one scene: bands, CRS, geotransform, resolution, nodata, quality flags.",
        SceneDateInput, _scene_meta,
    ))

    # 3 -------------------------------------------------------------- #
    def _fields(_a: BaseModel) -> Dict[str, Any]:
        fields = ctx.provider.list_fields()
        return {"fields": [f.to_dict() for f in fields], "count": len(fields)}

    reg.register(ToolSpec(
        "list_field_boundaries",
        "List crop field boundaries (id, geometry, area) known to the provider.",
        EmptyInput, _fields,
    ))

    # 4 -------------------------------------------------------------- #
    def _field_stats(a: FieldDatesInput) -> Dict[str, Any]:
        field = ctx.provider.get_field(a.field_id)
        dates = [d for d in ctx.provider.scene_dates()
                 if (a.date_from is None or d >= a.date_from)
                 and (a.date_to is None or d <= a.date_to)]
        rows = []
        n_ok = 0
        for d in dates:
            try:
                if ctx.provider.has_band(d, "ndvi") and ctx.provider.has_band(d, "ndmi"):
                    ndvi = ctx.engine.field_band_stats(d, a.field_id, "ndvi")
                    ndmi = ctx.engine.field_band_stats(d, a.field_id, "ndmi")
                    row = {"date": d}
                    row.update({f"ndvi_{k}": v for k, v in ndvi.items()})
                    row.update({f"ndmi_{k}": v for k, v in ndmi.items()})
                    rows.append(row)
                    n_ok += 1
                elif ctx.provider.has_band(d, "vv"):
                    vv = ctx.engine.field_band_stats(d, a.field_id, "vv")
                    rows.append({"date": d, **{f"vv_{k}": v for k, v in vv.items()}})
                    n_ok += 1
                else:
                    rows.append({"date": d, "error": "neither optical indices nor SAR vv available"})
            except Exception as exc:  # noqa: BLE001
                rows.append({"date": d, "error": str(exc)})
        if dates and n_ok == 0:
            return {
                "ok": False,
                "error": f"all {len(dates)} scene(s) failed statistics lookup for {a.field_id}",
                "field": field.to_dict(),
                "statistics": rows,
            }
        return {"field": field.to_dict(), "statistics": rows}

    reg.register(ToolSpec(
        "get_field_statistics",
        "Robust per-field statistics (median, MAD, quantiles) of NDVI/NDMI or SAR VV for each date in a range.",
        FieldDatesInput, _field_stats,
    ))

    # 5 -------------------------------------------------------------- #
    def _timeseries(a: FieldDatesInput) -> Dict[str, Any]:
        series = ctx.engine.field_timeseries(a.field_id, date_from=a.date_from, date_to=a.date_to)
        return {"field_id": a.field_id, "series": series}

    reg.register(ToolSpec(
        "read_field_timeseries",
        "Read the temporal series of median NDVI/NDMI and anomaly counts for one field.",
        FieldDatesInput, _timeseries,
    ))

    # 6 -------------------------------------------------------------- #
    def _indices(a: SceneDateInput) -> Dict[str, Any]:
        import numpy as np

        out: Dict[str, Any] = {"date": a.date, "indices": {}}
        for name in ("ndvi", "ndmi", "ndre", "vv", "vh", "vh_vv"):
            if not ctx.provider.has_band(a.date, name):
                continue
            arr = ctx.provider.read_band(a.date, name)
            v = arr[np.isfinite(arr)]
            if v.size == 0:
                out["indices"][name] = {"min": None, "median": None, "p90": None, "max": None, "n": 0}
            else:
                out["indices"][name] = {
                    "min": float(np.percentile(v, 1)),
                    "median": float(np.median(v)),
                    "p90": float(np.percentile(v, 90)),
                    "max": float(np.percentile(v, 99)),
                    "n": int(v.size),
                }
        if ctx.provider.has_band(a.date, "lst"):
            rec: Dict[str, Any] = {}
            arr = ctx.provider.read_band(a.date, "lst", record=rec)
            v = arr[np.isfinite(arr)]
            if rec.get("quarantined") or v.size == 0:
                out["indices"]["lst"] = {
                    "min_k": None,
                    "median_k": None,
                    "max_k": None,
                    "quarantined": bool(rec.get("quarantined")),
                    "quarantine_reason": rec.get("quarantine_reason"),
                }
            else:
                out["indices"]["lst"] = {
                    "min_k": float(np.percentile(v, 1)),
                    "median_k": float(np.median(v)),
                    "max_k": float(np.percentile(v, 99)),
                }
        return out

    reg.register(ToolSpec(
        "compute_vegetation_indices",
        "Scene-level robust summaries of vegetation/stress indices (NDVI, NDMI, optional LST/SAR).",
        SceneDateInput, _indices,
    ))

    # 7 -------------------------------------------------------------- #
    def _detect(a: DetectionInput) -> Dict[str, Any]:
        result = ctx.engine.detect(a.date, field_id=a.field_id, mode=a.mode)
        summary = ctx.engine.summary_for(result)
        return {"summary": summary, "mode": a.mode, "date": a.date}

    reg.register(ToolSpec(
        "run_anomaly_detection",
        "Run the local unsupervised anomaly detection ensemble for a date (robust z, isolation forest, LOF, Mahalanobis, temporal, spatial). Returns counts and score statistics only — no cause attribution.",
        DetectionInput, _detect,
    ))

    # 8 -------------------------------------------------------------- #
    def _regions(a: RegionsInput) -> Dict[str, Any]:
        regs = ctx.engine.regions_for_date(a.date, field_id=a.field_id)
        regs = [r for r in regs if r.confidence >= a.min_confidence]
        return {
            "date": a.date,
            "regions": [r.to_dict() for r in regs],
            "count": len(regs),
        }

    reg.register(ToolSpec(
        "extract_anomaly_regions",
        "Extract spatially coherent anomaly regions for a date with type, score, confidence, persistence and geometry.",
        RegionsInput, _regions,
    ))

    # 9 -------------------------------------------------------------- #
    def _compare(a: CompareInput) -> Dict[str, Any]:
        out = ctx.engine.compare_field_dates(a.field_id, a.date_a, a.date_b)
        return out

    reg.register(ToolSpec(
        "compare_temporal_patterns",
        "Compare a field's vegetation statistics and anomaly state between two dates (defaults to consecutive acquisitions).",
        CompareInput, _compare,
    ))

    # 10 ------------------------------------------------------------- #
    def _spatial(a: SpatialInput) -> Dict[str, Any]:
        out = ctx.engine.spatial_analysis(a.date, field_id=a.field_id)
        return out

    reg.register(ToolSpec(
        "analyze_spatial_neighbors",
        "Neighbourhood deviation analysis: which patches stand out from their spatial context on a date.",
        SpatialInput, _spatial,
    ))

    # 11 ------------------------------------------------------------- #
    def _evidence(a: EvidenceInput) -> Dict[str, Any]:
        region = None
        if a.region_id:
            region = ctx.engine.find_region(a.region_id)
            if region is None:
                return {"ok": False, "error": f"region not found: {a.region_id}"}
            a_date = region.date
            a_field = region.field_id
        else:
            a_date, a_field = a.date, a.field_id
        meta = ctx.evidence.render_bundle(
            title=f"Evidence {a_date} {a_field or ''}".strip(),
            date=a_date,
            field_id=a_field,
            regions=[region] if region else None,
            compare_date=a.compare_date,
            # Honest provenance: the bundle's synthetic flag reflects the
            # actual data provider, never a hardcoded default.
            synthetic=bool(ctx.provider.provider_info().synthetic),
        )
        return {"bundle": meta}

    reg.register(ToolSpec(
        "generate_visual_evidence",
        "Render visual evidence (RGB, false colour, NDVI, anomaly overlay, before/after) labelled with the dataset's real synthetic/real provenance, and return a bundle id.",
        EvidenceInput, _evidence,
    ))

    # 12 ------------------------------------------------------------- #
    def _vision(a: VisionInput) -> Dict[str, Any]:
        obs = ctx.vision.inspect_bundle(a.bundle_id, question=a.question)
        if obs.get("source") == "error":
            msg = (obs.get("limitations") or ["inspection failed"])[0]
            return {"ok": False, "error": msg}
        return {"observation": obs}

    reg.register(ToolSpec(
        "inspect_image_with_vision",
        "Inspect a rendered evidence bundle. Returns structured observations (patterns, differences, artifacts, evidence, limitations, confidence) labelled as hypotheses. Uses the local heuristic when no vision API is configured.",
        VisionInput, _vision,
    ))

    # 13 ------------------------------------------------------------- #
    def _report(a: ReportInput) -> Dict[str, Any]:
        rep = ctx.report_generator.generate(a.investigation_id, llm_polish=a.include_llm_polish)
        return {"report": rep}

    reg.register(ToolSpec(
        "generate_investigation_report",
        "Assemble the structured investigation report (JSON + Markdown) from trace, evidence and memory.",
        ReportInput, _report,
    ))

    assert len(reg._tools) == 13, f"expected 13 tools, got {len(reg._tools)}"
    return reg
