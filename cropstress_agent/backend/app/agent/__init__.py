"""Agent package: transparent tool-calling investigation agent.

Components (explicit, no heavy framework):
- Planner            — offline keyword planner + optional LLM tool selection
- Tool selector      — 13 typed tools (app.agent.tools)
- Execution controller — sequential execution with limits (AgentRunner)
- Observation collector— trace entries with reasoning summaries
- Evidence evaluator — trace completeness + independent-source verdict (EvidenceEvaluator)
- Memory interface   — GeoMemory (app.memory)
- Report generator   — structured JSON + Markdown (ReportGenerator)
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional

from ..config import Settings, load_settings
from ..logging_conf import get_logger
from .runner import AgentContext, AgentRunner, EvidenceEvaluator, JobManager, RunResult

logger = get_logger("agent")


class AgentServices:
    """Builds and caches all services an investigation needs."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = replace(settings) if settings is not None else load_settings()
        self._ctx: Optional[AgentContext] = None
        self._jobs: Optional[JobManager] = None

    # ------------------------------------------------------------------ #

    @property
    def ctx(self) -> AgentContext:
        if self._ctx is None:
            from ..providers.factory import create_provider
            from ..detection.engine import AnomalyEngine
            from ..memory import open_store
            from ..perception import EvidenceRenderer
            from ..llm import LLMClient
            from .vision import VisionService
            from .report import ReportGenerator
            from .tools import build_registry

            provider = create_provider(self.settings)
            engine = AnomalyEngine(provider, cache_dir=self.settings.cache_dir)
            memory = open_store(self.settings.db_path)
            evidence = EvidenceRenderer(provider, evidence_dir=self.settings.evidence_dir)
            evidence.engine = engine
            llm = LLMClient(self.settings)
            vision = VisionService(self.settings, evidence_dir=self.settings.evidence_dir)
            report_gen = ReportGenerator(memory, engine=engine, llm=llm)
            ctx = AgentContext(
                provider=provider,
                engine=engine,
                memory=memory,
                evidence=evidence,
                vision=vision,
                report_generator=report_gen,
                llm=llm,
                settings=self.settings,
            )
            ctx.registry = build_registry(ctx)
            self._ctx = ctx
            logger.info(
                "Agent services ready (provider=%s llm=%s vision=%s)",
                provider.provider_info().name, llm.provider if llm.configured else "offline",
                "on" if vision.enabled else "off",
            )
        return self._ctx

    def runner(self) -> AgentRunner:
        return AgentRunner(self.ctx)

    @property
    def jobs(self) -> JobManager:
        if self._jobs is None:
            self._jobs = JobManager(runner_factory=self.runner)
        return self._jobs

    # Convenience for API ------------------------------------------------ #

    def warm(self) -> None:
        """Precompute anomaly regions (blocking, idempotent, cached)."""
        self.ctx.engine.warm()

    def apply_settings(self, new_settings: Settings) -> None:
        """Apply validated runtime settings to the live process."""
        provider_keys = (
            "data_provider",
            "geo_data_engine_root",
            "fields_geojson",
            "qa_filter_mode",
            "qa_convention",
            "data_product",
            "demo_data_root",
            "io_max_workers",
        )
        provider_changed = any(
            getattr(self.settings, k, None) != getattr(new_settings, k, None)
            for k in provider_keys
        )
        for key, value in vars(new_settings).items():
            setattr(self.settings, key, value)
        if self._ctx is None:
            return
        from ..llm import LLMClient
        from .vision import VisionService

        if provider_changed:
            from ..providers.factory import create_provider
            from ..detection.engine import AnomalyEngine
            from ..perception import EvidenceRenderer
            from .tools import build_registry

            self.ctx.provider = create_provider(self.settings)
            self.ctx.engine = AnomalyEngine(self.ctx.provider, cache_dir=self.settings.cache_dir)
            self.ctx.evidence = EvidenceRenderer(self.ctx.provider, evidence_dir=self.settings.evidence_dir)
            self.ctx.evidence.engine = self.ctx.engine
            self.ctx.registry = build_registry(self.ctx)

        self.ctx.llm = LLMClient(self.settings)
        report_gen = getattr(self.ctx, "report_generator", None)
        if report_gen is not None:
            report_gen.llm = self.ctx.llm
            if provider_changed:
                report_gen.engine = self.ctx.engine
        self.ctx.vision = VisionService(
            self.settings, evidence_dir=self.settings.evidence_dir
        )


_services: Optional[AgentServices] = None


def get_services(settings: Optional[Settings] = None) -> AgentServices:
    global _services
    if settings is not None:
        if _services is None or _services.settings != settings:
            _services = AgentServices(settings)
        return _services
    if _services is None:
        _services = AgentServices()
    return _services


def reset_services() -> None:
    """Testing hook."""
    global _services
    _services = None


__all__ = [
    "AgentContext",
    "AgentRunner",
    "EvidenceEvaluator",
    "JobManager",
    "RunResult",
    "AgentServices",
    "get_services",
    "reset_services",
]
