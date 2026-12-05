"""Central configuration for CropStress Agent.

Precedence (highest first):
1. SQLite settings overlay (runtime edits from the Settings page)
2. Environment variables / ``.env`` file
3. Built-in defaults
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
QA_FILTER_MODES: Tuple[str, ...] = ("flags_only", "strict_cloud", "spatial_outlier_cloud")

DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:8000,http://127.0.0.1:8000"
)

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
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    return default


def _env_int(key: str, default: int) -> int:
    raw = _env(key, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    raw = _env(key, str(default))
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass
class Settings:
    # Data provider (default: geodataengine; never silently serves synthetic UI data)
    data_provider: str = "geodataengine"
    geo_data_engine_root: str = ""
    fields_geojson: str = ""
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

    # Agent & parallel I/O
    max_agent_steps: int = 14
    precompute_anomalies: bool = True
    io_max_workers: int = 0  # 0 = auto CPU-bounded default (2..6 workers)

    # Scientific QA (empty = auto-resolve per dataset; see app.science.qa)
    qa_convention: str = ""
    qa_filter_mode: str = "flags_only"
    # Declared source product for calibration defaults, e.g. "landsat_c2_level2"
    data_product: str = ""

    # Expert annotation taxonomy overrides (comma-separated; empty = defaults
    # from app.annotations.store). Labels are observational interpretations.
    annotation_labels: str = ""
    annotation_causes: str = ""

    # Weather (Open-Meteo; see app.weather)
    weather_enabled: bool = True
    weather_timeout_s: float = 20.0
    weather_max_retries: int = 3
    weather_max_age_days: int = 7
    weather_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    weather_forecast_url: str = "https://api.open-meteo.com/v1/forecast"

    # Server & Security
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    cors_origins: str = DEFAULT_CORS_ORIGINS
    api_token: str = ""

    # ------------------------------------------------------------------ #
    @classmethod
    def from_env(cls) -> "Settings":
        if load_dotenv is not None:
            load_dotenv(ROOT / ".env", override=False)

        provider = _env("LLM_PROVIDER", "none") or "none"
        settings = cls(
            data_provider=(_env("DATA_PROVIDER", "geodataengine") or "geodataengine"),
            geo_data_engine_root=_env("GEO_DATA_ENGINE_ROOT", ""),
            fields_geojson=_env("FIELDS_GEOJSON", ""),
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
            io_max_workers=_env_int("IO_MAX_WORKERS", 0),
            qa_convention=_env("QA_CONVENTION", ""),
            qa_filter_mode=(_env("QA_FILTER_MODE", "flags_only") or "flags_only").lower(),
            data_product=_env("DATA_PRODUCT", ""),
            annotation_labels=_env("ANNOTATION_LABELS", ""),
            annotation_causes=_env("ANNOTATION_CAUSES", ""),
            weather_enabled=_env_bool("WEATHER_ENABLED", True),
            weather_timeout_s=_env_float("WEATHER_TIMEOUT_S", 20.0),
            weather_max_retries=_env_int("WEATHER_MAX_RETRIES", 3),
            weather_max_age_days=_env_int("WEATHER_MAX_RETRIES_AGE", _env_int("WEATHER_MAX_AGE_DAYS", 7)),
            weather_archive_url=_env(
                "WEATHER_ARCHIVE_URL", "https://archive-api.open-meteo.com/v1/archive"
            ),
            weather_forecast_url=_env(
                "WEATHER_FORECAST_URL", "https://api.open-meteo.com/v1/forecast"
            ),
            host=_env("HOST", "0.0.0.0"),
            port=_env_int("PORT", 8000),
            log_level=(_env("LOG_LEVEL", "INFO") or "INFO").upper(),
            cors_origins=_env("CORS_ORIGINS", DEFAULT_CORS_ORIGINS),
            api_token=_env("CROPSTRESS_API_TOKEN", ""),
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
        if self.geo_data_engine_root and not Path(self.geo_data_engine_root).exists():
            problems.append(
                f"GEO_DATA_ENGINE_ROOT does not exist: {self.geo_data_engine_root}"
            )
        if self.fields_geojson and not Path(self.fields_geojson).exists():
            problems.append(
                f"FIELDS_GEOJSON does not exist: {self.fields_geojson}"
            )
        if self.qa_convention:
            from .science.qa import QA_CONVENTIONS

            if self.qa_convention.strip().lower() not in QA_CONVENTIONS:
                problems.append(
                    f"QA_CONVENTION must be one of {QA_CONVENTIONS} (or empty for auto), "
                    f"got '{self.qa_convention}'."
                )
        if self.qa_filter_mode not in QA_FILTER_MODES:
            problems.append(
                f"QA_FILTER_MODE must be one of {QA_FILTER_MODES}, got '{self.qa_filter_mode}'."
            )
        if self.weather_timeout_s <= 0:
            problems.append("WEATHER_TIMEOUT_S must be > 0.")
        if self.weather_max_retries < 0:
            problems.append("WEATHER_MAX_RETRIES must be >= 0.")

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
        if not (0 <= self.io_max_workers <= 16):
            problems.append("IO_MAX_WORKERS must be between 0 (auto) and 16.")
        if not (1 <= self.port <= 65535):
            problems.append("PORT must be between 1 and 65535.")
        if self.log_level not in LOG_LEVELS:
            problems.append(f"LOG_LEVEL must be one of {LOG_LEVELS}.")

        return problems

    # ------------------------------------------------------------------ #
    @property
    def is_data_configured(self) -> bool:
        if self.data_provider == "mock":
            return True
        return bool(self.geo_data_engine_root and Path(self.geo_data_engine_root).exists())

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

    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in (self.cors_origins or "").split(",") if o.strip()]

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
        for key in ("geo_data_engine_root", "fields_geojson"):
            if key in clean:
                clean[key] = str(clean[key])
        if "qa_filter_mode" in clean:
            clean["qa_filter_mode"] = str(clean["qa_filter_mode"]).strip().lower()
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
        out["is_data_configured"] = self.is_data_configured
        out["llm_configured"] = self.llm_configured
        out["vision_configured"] = self.vision_configured
        out["llm_api_key_set"] = bool(self.llm_api_key)
        out["vision_api_key_set"] = bool(self.vision_api_key)
        out["api_token_set"] = bool(self.api_token)
        if redact_secrets:
            out["llm_api_key"] = "***"
            out["vision_api_key"] = "***"
            out["api_token"] = "***"
        return out


# Keys that the Settings page may override at runtime (persisted in SQLite).
RUNTIME_SETTING_KEYS = (
    "data_provider",
    "geo_data_engine_root",
    "fields_geojson",
    "qa_convention",
    "qa_filter_mode",
    "data_product",
    "weather_enabled",
    "weather_timeout_s",
    "weather_max_age_days",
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
    "io_max_workers",
    "log_level",
)


def _runtime_overlay(db_path: Path) -> Dict[str, Any]:
    """Runtime edits persisted by the Settings page (highest precedence).

    Read-only and best-effort: a missing/unreadable DB simply means no overlay,
    so startup never fails because of a settings page write.
    """
    import json as _json
    import sqlite3

    db = Path(db_path)
    if not db.exists():
        return {}
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT key, value FROM kv_settings").fetchall()
        finally:
            con.close()
    except Exception:  # noqa: BLE001 — settings overlay must never block startup
        return {}
    allowed = set(RUNTIME_SETTING_KEYS)
    out: Dict[str, Any] = {}
    for key, value in rows:
        if key not in allowed:
            continue
        try:
            out[key] = _json.loads(value)
        except (TypeError, ValueError):
            out[key] = value
    return out


def load_settings() -> Settings:
    """Load env/.env settings, then apply the persisted runtime overlay."""
    settings = Settings.from_env()
    overlay = _runtime_overlay(settings.db_path)
    if overlay:
        try:
            settings = settings.overlay(overlay)
        except ConfigError:
            # Drop invalid individual overlay entries so stale paths never brick boot.
            valid_overlay: Dict[str, Any] = {}
            for k, v in overlay.items():
                try:
                    settings.overlay({k: v})
                    valid_overlay[k] = v
                except ConfigError:
                    continue
            if valid_overlay:
                settings = settings.overlay(valid_overlay)
    return settings
