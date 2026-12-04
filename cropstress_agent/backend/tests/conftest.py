"""Shared fixtures: a small deterministic demo dataset + isolated services."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]  # cropstress-agent/
sys.path.insert(0, str(ROOT / "backend"))


@pytest.fixture(scope="session")
def demo_small(tmp_path_factory) -> Path:
    """256x256 quick synthetic dataset generated once per session."""
    root = tmp_path_factory.mktemp("demo_small")
    from app.demo.generate import main as gen_main

    gen_main(["--root", str(root), "--width", "512", "--height", "512", "--force"])
    return root


@pytest.fixture(scope="session")
def settings(demo_small, tmp_path_factory):
    from app.config import Settings

    var = tmp_path_factory.mktemp("var")
    return Settings(
        data_provider="mock",
        demo_data_root=demo_small,
        db_path=var / "test.db",
        evidence_dir=var / "evidence",
        cache_dir=var / "cache",
        llm_provider="none",
        llm_api_key="",
        llm_model="",
        vision_enabled=False,
        max_agent_steps=14,
        precompute_anomalies=False,
        log_level="WARNING",
        api_token="",
    )


@pytest.fixture(scope="session")
def provider(settings):
    from app.providers.factory import create_provider

    return create_provider(settings)


@pytest.fixture(scope="session")
def engine(provider, settings):
    from app.detection.engine import AnomalyEngine

    eng = AnomalyEngine(provider, cache_dir=settings.cache_dir)
    eng.warm()
    return eng


@pytest.fixture()
def memory(tmp_path):
    """Fresh isolated memory store per test."""
    from app.memory import GeoMemory

    store = GeoMemory(tmp_path / "mem.db")
    yield store
    store.close()


@pytest.fixture()
def agent_services(settings):
    """Fully wired agent services with isolated memory."""
    import app.agent as agent_pkg
    from app.agent import AgentServices

    agent_pkg.reset_services()
    services = AgentServices(settings)
    yield services
    agent_pkg.reset_services()
