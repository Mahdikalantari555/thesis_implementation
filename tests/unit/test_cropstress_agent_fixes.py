"""Regressions for CropStress Agent map/settings fixes.

Tile bounds are checked against Web Mercator math, the runtime settings overlay
against a small SQLite DB, and the LLM provider alias against the config's own
provider list (``openai_compatible``, underscore — not ``openai-compatible``).
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[2] / "cropstress_agent" / "backend"
sys.path.insert(0, str(BACKEND))

from app import config  # noqa: E402
from app.api import _tile_webmercator_bounds  # noqa: E402
from app.llm import LLMClient  # noqa: E402


def test_tile_bounds_match_web_mercator() -> None:
    half = math.pi * 6378137.0
    xmin, ymin, xmax, ymax = _tile_webmercator_bounds(0, 0, 0)
    assert (xmin, ymin, xmax, ymax) == pytest.approx((-half, -half, half, half))

    # z=12 tile covering the scene centre must sit inside the world and have
    # the standard 156543 m / 2^12 per-pixel resolution times 256.
    xmin, ymin, xmax, ymax = _tile_webmercator_bounds(12, 2597, 1676)
    res = 2 * half / (2**12) / 256
    assert (xmax - xmin, ymax - ymin) == pytest.approx((256 * res, 256 * res))
    assert -half <= xmin < xmax <= half
    assert -half <= ymin < ymax <= half


def test_openai_compatible_alias_is_configured() -> None:
    s = config.Settings(
        llm_provider="openai_compatible",
        llm_base_url="http://127.0.0.1:9999/v1/",
        llm_api_key="key",
        llm_model="m",
    )
    assert not s.validate(), s.validate()
    client = LLMClient(s)
    assert client.configured
    # Legacy hyphen alias still works for old .env files.
    assert client._endpoint() == "http://127.0.0.1:9999/v1/chat/completions"


def test_runtime_overlay_is_loaded_on_startup(monkeypatch, tmp_path: Path) -> None:
    db = tmp_path / "settings.db"
    with sqlite3.connect(db) as con:
        con.execute(
            "CREATE TABLE kv_settings (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT)"
        )
        con.execute(
            "INSERT INTO kv_settings VALUES (?,?,?)",
            ("llm_provider", json.dumps("openai_compatible"), "now"),
        )
        con.execute(
            "INSERT INTO kv_settings VALUES (?,?,?)",
            ("llm_model", json.dumps("from-db"), "now"),
        )
        con.execute(
            "INSERT INTO kv_settings VALUES (?,?,?)",
            ("llm_base_url", json.dumps("http://127.0.0.1:9999/v1"), "now"),
        )
    base = config.Settings.from_env()
    monkeypatch.setattr(config.Settings, "from_env", classmethod(lambda cls: base))
    monkeypatch.setattr(base, "db_path", db)  # type: ignore[arg-type]

    loaded = config.load_settings()
    assert loaded.llm_provider == "openai_compatible"
    assert loaded.llm_model == "from-db"
