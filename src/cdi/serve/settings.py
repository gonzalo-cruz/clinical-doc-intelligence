"""Runtime settings for the serving layer (FO-04).

Every setting is read from the environment once, at app creation, and the
resulting object is explicit in the app state. Nothing in the request path
reads ``os.environ`` again, so a test (or a deployment) can pin the whole
configuration without mutating process-wide state between requests.

The two variables a demo cares about are ``CDI_DEMO_MODE`` and
``CDI_CACHE_DIR``: ``replay`` serves recorded provider responses and never
opens a network connection, which is what keeps a live demo safe from quota
exhaustion.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from cdi.extract.cache import cache_dir_from_env
from cdi.observe.registry import BUNDLE_ALIAS_ENV, PRODUCTION_ALIAS
from cdi.serve.database import DEFAULT_DATABASE_FILE

DEMO_MODE_ENV = "CDI_DEMO_MODE"
REVIEW_DIR_ENV = "CDI_REVIEW_DIR"
STATE_DIR_ENV = "CDI_STATE_DIR"
DATABASE_URL_ENV = "CDI_DATABASE_URL"
DATABASE_URL_ENV_ALIASES = ("CDI_DATABASE_URL", "CDI_STATE_DB_URL")
REQUEST_TIMEOUT_ENV = "CDI_REQUEST_TIMEOUT"
LLM_TIMEOUT_ENV = "CDI_LLM_TIMEOUT"
MAX_DOCUMENT_CHARS_ENV = "CDI_MAX_DOCUMENT_CHARS"
LOG_LEVEL_ENV = "CDI_LOG_LEVEL"
LOG_JSON_ENV = "CDI_LOG_JSON"
POLICIES_PATH_ENV = "CDI_POLICIES_PATH"
REAL_FIXTURE_ENV = "CDI_REAL_FIXTURE"

DEFAULT_REVIEW_DIR = Path("data/reviews")
DEFAULT_STATE_DIR = Path("data/serve")
DEFAULT_REQUEST_TIMEOUT = 90.0
DEFAULT_LLM_TIMEOUT = 45.0
DEFAULT_MAX_DOCUMENT_CHARS = 200_000
DEFAULT_LOG_LEVEL = "INFO"

DemoMode = Literal["live", "replay"]
DEMO_MODES: tuple[DemoMode, ...] = ("live", "replay")


def _path_from_env(name: str, default: Path) -> Path:
    """Return a path from the environment, treating a blank value as unset."""
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else default


def _optional_path_from_env(name: str) -> Path | None:
    """Return an optional path from the environment, or ``None`` if unset."""
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else None


def _optional_url_from_env(names: tuple[str, ...]) -> str | None:
    """Return the first non-blank URL among ``names``."""
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            return raw
    return None


def _float_from_env(name: str, default: float) -> float:
    """Return a positive finite float from the environment.

    Raises:
        ValueError: If the variable is set to anything but a positive number.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    if not value > 0.0 or value == float("inf"):
        raise ValueError(f"{name} must be a positive finite number, got {raw!r}")
    return value


def _int_from_env(name: str, default: int) -> int:
    """Return a positive integer from the environment.

    Raises:
        ValueError: If the variable is set to anything but a positive integer.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _bool_from_env(name: str, default: bool) -> bool:
    """Return a boolean from the environment's usual spellings."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def demo_mode_from_env() -> DemoMode:
    """Return the configured demo mode.

    Raises:
        ValueError: If ``CDI_DEMO_MODE`` is neither ``live`` nor ``replay``.
    """
    raw = os.environ.get(DEMO_MODE_ENV, "").strip().lower() or "live"
    if raw not in DEMO_MODES:
        raise ValueError(
            f"{DEMO_MODE_ENV} must be one of {', '.join(DEMO_MODES)}, got {raw!r}"
        )
    return raw  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class ServiceSettings:
    """Everything the service needs that is not a request argument.

    Attributes:
        demo_mode: ``live`` calls the provider; ``replay`` reads only the
            recording cache and turns a miss into a 503.
        bundle_alias: Registry alias the service serves.
        cache_dir: Replay cache root (``CDI_CACHE_DIR``).
        review_dir: Root where completed review artifacts are written.
        state_dir: Root for the default SQLite state store.
        database_url: SQLAlchemy URL for the shared transactional store
            (``CDI_DATABASE_URL``); ``None`` uses SQLite under ``state_dir``.
        request_timeout: Wall-clock budget of one extraction request.
        llm_timeout: Per-provider-call timeout passed to LiteLLM.
        max_document_chars: Largest document the endpoint accepts.
        log_level: Logger level for the ``cdi.serve`` logger.
        log_json: Emit one JSON object per line instead of free text.
        policies_path: Optional path to ``policies.json`` carrying calibrated
            scorer weights and variant calibrations (``CDI_POLICIES_PATH``).
        real_fixture_path: Optional path to a local gitignored real-data
            (CodiEsp) fixture manifest (``CDI_REAL_FIXTURE``).
    """

    demo_mode: DemoMode = field(default_factory=demo_mode_from_env)
    bundle_alias: str = field(
        default_factory=lambda: os.environ.get(BUNDLE_ALIAS_ENV, PRODUCTION_ALIAS)
    )
    cache_dir: Path = field(default_factory=cache_dir_from_env)
    review_dir: Path = field(
        default_factory=lambda: _path_from_env(REVIEW_DIR_ENV, DEFAULT_REVIEW_DIR)
    )
    state_dir: Path = field(
        default_factory=lambda: _path_from_env(STATE_DIR_ENV, DEFAULT_STATE_DIR)
    )
    database_url: str | None = field(
        default_factory=lambda: _optional_url_from_env(DATABASE_URL_ENV_ALIASES)
    )
    request_timeout: float = field(
        default_factory=lambda: _float_from_env(
            REQUEST_TIMEOUT_ENV, DEFAULT_REQUEST_TIMEOUT
        )
    )
    llm_timeout: float = field(
        default_factory=lambda: _float_from_env(LLM_TIMEOUT_ENV, DEFAULT_LLM_TIMEOUT)
    )
    max_document_chars: int = field(
        default_factory=lambda: _int_from_env(
            MAX_DOCUMENT_CHARS_ENV, DEFAULT_MAX_DOCUMENT_CHARS
        )
    )
    log_level: str = field(
        default_factory=lambda: os.environ.get(LOG_LEVEL_ENV, DEFAULT_LOG_LEVEL).upper()
    )
    log_json: bool = field(
        default_factory=lambda: _bool_from_env(LOG_JSON_ENV, default=True)
    )
    policies_path: Path | None = field(
        default_factory=lambda: _optional_path_from_env(POLICIES_PATH_ENV)
    )
    real_fixture_path: Path | None = field(
        default_factory=lambda: _optional_path_from_env(REAL_FIXTURE_ENV)
    )

    @property
    def replay(self) -> bool:
        """Return whether the service is in offline replay mode."""
        return self.demo_mode == "replay"

    @property
    def state_database_url(self) -> str:
        """Return the configured URL or the default SQLite file."""
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.state_dir / DEFAULT_DATABASE_FILE}"


__all__ = [
    "DEFAULT_LLM_TIMEOUT",
    "DEFAULT_MAX_DOCUMENT_CHARS",
    "DEFAULT_REQUEST_TIMEOUT",
    "DEFAULT_REVIEW_DIR",
    "DEFAULT_STATE_DIR",
    "DATABASE_URL_ENV",
    "DATABASE_URL_ENV_ALIASES",
    "DEMO_MODE_ENV",
    "DEMO_MODES",
    "LLM_TIMEOUT_ENV",
    "LOG_JSON_ENV",
    "LOG_LEVEL_ENV",
    "MAX_DOCUMENT_CHARS_ENV",
    "POLICIES_PATH_ENV",
    "REAL_FIXTURE_ENV",
    "REQUEST_TIMEOUT_ENV",
    "REVIEW_DIR_ENV",
    "STATE_DIR_ENV",
    "DemoMode",
    "ServiceSettings",
    "demo_mode_from_env",
]
