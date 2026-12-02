"""Central configuration for CropStress Agent.

Precedence (highest first):
1. SQLite settings overlay (runtime edits from the Settings page)
2. Environment variables / ``.env`` file
3. Built-in defaults

No API keys are required to launch the demo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

try:  # pragma: no cover
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

# Repository root: <cropstress-agent>/
ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = ROOT / "backend"
VAR_DIR = ROOT / "var"
DEFAULT_DEMO_ROOT = ROOT / "demo_data"
DEFAULT_DB_PATH = VAR_DIR / "cropstress.db"
DEFAULT_EVIDENCE_DIR = VAR_DIR / "evidence"
DEFAULT_CACHE_DIR = VAR_DIR / "cache"

LLM_PROVIDERS = ("none", "openai", "openrouter", "gemini", "openai_compatible")
VISION_PROVIDERS = ("openai", "gemini", "openai_compatible")
DATA_PROVIDERS = ("mock", "geodataengine")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

_BASE_URL_DEFAULTS = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}


class ConfigError(Exception):
    """Invalid configuration. ``problems`` is a human-readable list."""

    def __init__(self, problems: List[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def _env(key: str, default: str = "") -> str:
    value = os.environ.get(key)
    return default if value is None else value.strip()


def _env_bool(key: str, default: bool) -> bool:
    raw = _env(key, "true" if default else "false").lower()
    return raw in ("1", "true", "yes", "on")


def _env_int(key: str, default: int) -> int:
    raw = _env(key, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    # Data provider
    data_provider: str = "mock"
    geo_data_engine_root: str = ""
    demo_data_root: Path = DEFAULT_DEMO_ROOT
    db_path: Path = DEFAULT_DB_PATH
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR
    cache_dir: Path = DEFAULT_CACHE_DIR

    # LLM
    llm_provider: str = "none"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""

    # Vision
    vision_enabled: bool = False
    vision_provider: str = "openai"
    vision_base_url: str = ""
    vision_api_key: str = ""
    vision_model: str = ""

    # Agent
    max_agent_steps: int = 14
    precompute_anomalies: bool = True

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # ------------------------------------------------------------------ #
    @classmethod
    def from_env(cls) -> "Settings":
        if load_dotenv is not None:
            load_dotenv(ROOT / ".env", override=False)

        provider = _env("LLM_PROVIDER", "none") or "none"
        settings = cls(
            data_provider=(_env("DATA_PROVIDER", "mock") or "mock"),
            geo_data_engine_root=_env("GEO_DATA_ENGINE_ROOT", ""),
            demo_data_root=Path(_env("DEMO_DATA_ROOT", str(DEFAULT_DEMO_ROOT))),
            db_path=Path(_env("DATABASE_PATH", str(DEFAULT_DB_PATH))),
            evidence_dir=Path(_env("EVIDENCE_DIR", str(DEFAULT_EVIDENCE_DIR))),
            cache_dir=Path(_env("CACHE_DIR", str(DEFAULT_CACHE_DIR))),
            llm_provider=provider,
            llm_base_url=_env("LLM_BASE_URL", ""),
            llm_api_key=_env("LLM_API_KEY", ""),
            llm_model=_env("LLM_MODEL", ""),
            vision_enabled=_env_bool("VISION_ENABLED", False),
            vision_provider=(_env("VISION_PROVIDER", provider if provider != "none" else "openai")),
            vision_base_url=_env("VISION_BASE_URL", ""),
            vision_api_key=_env("VISION_API_KEY", _env("LLM_API_KEY", "")),
            vision_model=_env("VISION_MODEL", ""),
            max_agent_steps=_env_int("MAX_AGENT_STEPS", 14),
            precompute_anomalies=_env_bool("PRECOMPUTE_ANOMALIES", True),
            host=_env("HOST", "0.0.0.0"),
            port=_env_int("PORT", 8000),
            log_level=(_env("LOG_LEVEL", "INFO") or "INFO").upper(),
        )
        problems = settings.validate()
        if problems:
            raise ConfigError(problems)
        return settings

    # ------------------------------------------------------------------ #
    def validate(self) -> List[str]:
        problems: List[str] = []

        if self.data_provider not in DATA_PROVIDERS:
            problems.append(
                f"DATA_PROVIDER must be one of {DATA_PROVIDERS}, got '{self.data_provider}'."
            )
        if self.data_provider == "geodataengine" and not self.geo_data_engine_root:
            problems.append(
                "GEO_DATA_ENGINE_ROOT must be set when DATA_PROVIDER=geodataengine."
            )
        if self.geo_data_engine_root and not Path(self.geo_data_engine_root).exists():
            problems.append(
                f"GEO_DATA_ENGINE_ROOT does not exist: {self.geo_data_engine_root}"
            )

        if self.llm_provider not in LLM_PROVIDERS:
            problems.append(f"LLM_PROVIDER must be one of {LLM_PROVIDERS}, got '{self.llm_provider}'.")
        elif self.llm_provider != "none":
            if not self.llm_model:
                problems.append("LLM_MODEL is required when LLM_PROVIDER is set.")
            if not self.llm_base_url and self.llm_provider not in _BASE_URL_DEFAULTS:
                problems.append("LLM_BASE_URL is required for LLM_PROVIDER=openai_compatible.")
            if not self.llm_api_key and self.llm_provider in ("openai", "openrouter", "gemini"):
                problems.append(
                    f"LLM_API_KEY is required for LLM_PROVIDER={self.llm_provider} "
                    "(use LLM_PROVIDER=none to run fully offline)."
                )

        if self.vision_enabled:
            if self.vision_provider not in VISION_PROVIDERS:
                problems.append(
                    f"VISION_PROVIDER must be one of {VISION_PROVIDERS}, got '{self.vision_provider}'."
                )
            else:
                if not self.vision_model:
                    problems.append("VISION_MODEL is required when VISION_ENABLED=true.")
                if (
                    not self.vision_api_key
                    and self.vision_provider in ("openai", "gemini")
                ):
                    problems.append(
                        f"VISION_API_KEY is required for VISION_PROVIDER={self.vision_provider}."
                    )

        if not (1 <= self.max_agent_steps <= 40):
            problems.append("MAX_AGENT_STEPS must be between 1 and 40.")
        if not (1 <= self.port <= 65535):
            problems.append("PORT must be between 1 and 65535.")
        if self.log_level not in LOG_LEVELS:
            problems.append(f"LOG_LEVEL must be one of {LOG_LEVELS}.")

        return problems

    # ------------------------------------------------------------------ #
    @property
    def llm_configured(self) -> bool:
        return self.llm_provider != "none" and bool(self.llm_model)

    @property
    def vision_configured(self) -> bool:
        return (
            self.vision_enabled
            and bool(self.vision_model)
            and (bool(self.vision_api_key) or self.vision_provider == "openai_compatible")
        )

    def effective_base_url(self) -> str:
        if self.llm_base_url:
            return self.llm_base_url.rstrip("/")
        return _BASE_URL_DEFAULTS.get(self.llm_provider, "").rstrip("/")

    def effective_vision_base_url(self) -> str:
        if self.vision_base_url:
            return self.vision_base_url.rstrip("/")
        if self.vision_provider == self.llm_provider and self.llm_base_url:
            return self.llm_base_url.rstrip("/")
        return _BASE_URL_DEFAULTS.get(self.vision_provider, "").rstrip("/")

    def overlay(self, values: Dict[str, Any]) -> "Settings":
        """Return a copy with runtime (SQLite-backed) values applied."""
        allowed = {f.name for f in fields(self)}
        clean = {k: v for k, v in values.items() if k in allowed and v is not None}
        for key in ("demo_data_root", "db_path", "evidence_dir", "cache_dir"):
            if key in clean and not isinstance(clean[key], Path):
                clean[key] = Path(str(clean[key]))
        merged = replace(self, **clean)
        problems = merged.validate()
        if problems:
            raise ConfigError(problems)
        return merged

    def public_dict(self, redact_secrets: bool = True) -> Dict[str, Any]:
        """JSON-safe view of the settings for the UI (secrets redacted)."""
        out: Dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Path):
                value = str(value)
            out[f.name] = value
        out["llm_configured"] = self.llm_configured
        out["vision_configured"] = self.vision_configured
        out["llm_api_key_set"] = bool(self.llm_api_key)
        out["vision_api_key_set"] = bool(self.vision_api_key)
        if redact_secrets:
            out["llm_api_key"] = ""
            out["vision_api_key"] = ""
        return out


# Keys that the Settings page may override at runtime (persisted in SQLite).
RUNTIME_SETTING_KEYS = (
    "data_provider",
    "geo_data_engine_root",
    "llm_provider",
    "llm_base_url",
    "llm_api_key",
    "llm_model",
    "vision_enabled",
    "vision_provider",
    "vision_base_url",
    "vision_api_key",
    "vision_model",
    "max_agent_steps",
    "log_level",
)


def load_settings() -> Settings:
    """Load and validate settings from the environment."""
    return Settings.from_env()
