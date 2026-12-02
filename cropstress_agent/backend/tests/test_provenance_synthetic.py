"""GeoMemory / investigation provenance: the synthetic flag reflects reality.

Regression guard for the hardcoded `synthetic=True` behavior fixed by the
openspec change ``scientific-validation-expert-review`` (source-request §8).
"""
from __future__ import annotations

from dataclasses import replace

import pytest


# --------------------------------------------------------------------------- #
# Memory layer
# --------------------------------------------------------------------------- #

def test_investigation_stores_real_synthetic_flag_and_dataset(memory):
    inv_id = memory.create_investigation(
        "check field", intent=None, synthetic=False,
        dataset={"provider": "geodataengine", "root": "/data/gde",
                 "synthetic": False, "scene_count": 30, "dataset_id": "metric-2024"},
    )
    inv = memory.get_investigation(inv_id)
    assert inv["synthetic"] is False
    assert inv["dataset"]["provider"] == "geodataengine"
    assert inv["dataset"]["dataset_id"] == "metric-2024"


def test_investigation_default_synthetic_true(memory):
    inv_id = memory.create_investigation("x" * 5)
    assert memory.get_investigation(inv_id)["synthetic"] is True
    assert memory.get_investigation(inv_id)["dataset"] is None


# --------------------------------------------------------------------------- #
# Report layer
# --------------------------------------------------------------------------- #

def test_report_synthetic_flag_follows_investigation(memory):
    from app.agent.report import ReportGenerator, disclaimer_for

    real_id = memory.create_investigation("survey", synthetic=False,
                                          dataset={"provider": "geodataengine",
                                                   "scene_count": 12})
    memory.update_investigation(real_id, status="completed", trace_json=[])
    gen = ReportGenerator(memory)
    report = gen.generate(real_id)["report"]
    assert report["synthetic"] is False
    assert report["disclaimer"] == disclaimer_for(False)
    assert report["disclaimer"].startswith("**Real observation data.**")
    assert report["dataset"]["synthetic"] is False
    assert report["dataset"]["provider"] == "geodataengine"

    syn_id = memory.create_investigation("survey", synthetic=True)
    memory.update_investigation(syn_id, status="completed", trace_json=[])
    report_s = gen.generate(syn_id)["report"]
    assert report_s["synthetic"] is True
    assert report_s["disclaimer"].startswith("**Synthetic demonstration data.**")


def test_local_narrative_matches_provenance(memory):
    from app.agent.report import ReportGenerator

    inv_id = memory.create_investigation("survey", synthetic=False)
    memory.update_investigation(inv_id, status="completed", trace_json=[])
    report = ReportGenerator(memory).generate(inv_id)["report"]
    assert "synthetic demo data" not in ReportGenerator._local_narrative(report)
    report["synthetic"] = True
    assert "synthetic demo data" in ReportGenerator._local_narrative(report)


# --------------------------------------------------------------------------- #
# Vision prompt wording follows the bundle flag
# --------------------------------------------------------------------------- #

def test_vision_prompt_follows_bundle_flag():
    from app.agent.vision import structured_prompt

    assert "SYNTHETIC" in structured_prompt(True)
    assert "REAL satellite field imagery" in structured_prompt(False)
    assert "SYNTHETIC" not in structured_prompt(False)


# --------------------------------------------------------------------------- #
# Runner end-to-end with a non-synthetic provider view
# --------------------------------------------------------------------------- #

class _RealProviderView:
    """Delegates everything but reports provider_info(synthetic=False)."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def provider_info(self):
        return replace(self._inner.provider_info(), synthetic=False, name="geodataengine")


def test_runner_records_real_investigation_as_real(agent_services):
    from app.agent.runner import AgentContext, AgentRunner

    ctx = agent_services.ctx
    real_ctx = replace(ctx, provider=_RealProviderView(ctx.provider))
    result = AgentRunner(real_ctx).run("survey the fields for anomalies")
    inv = ctx.memory.get_investigation(result.investigation_id)
    assert inv is not None
    assert inv["synthetic"] is False
    assert inv["dataset"]["provider"] == "geodataengine"
    assert inv["dataset"]["synthetic"] is False
    report = inv.get("report") or {}
    assert report.get("synthetic") is False
    assert report.get("disclaimer", "").startswith("**Real observation data.**")


def test_runner_keeps_synthetic_demo_labelled(agent_services):
    result = agent_services.runner().run("survey the fields for anomalies")
    inv = agent_services.ctx.memory.get_investigation(result.investigation_id)
    assert inv["synthetic"] is True
    assert inv["dataset"]["synthetic"] is True
    report = inv.get("report") or {}
    assert report.get("synthetic") is True
    assert report.get("disclaimer", "").startswith("**Synthetic demonstration data.**")
