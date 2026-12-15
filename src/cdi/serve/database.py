"""Transactional persistence for review tickets and online ACI state.

SQLite is the zero-configuration default (a WAL file under ``CDI_STATE_DIR``);
Postgres is supported through a ``CDI_DATABASE_URL`` such as
``postgresql+psycopg://user:password@host:5432/cdi``. Both deployments share
one transactional schema, so several uvicorn workers or Kubernetes replicas see
the same pending review queue and the same ``alpha_t`` budget.

The SQLite engine issues ``BEGIN IMMEDIATE`` for every transaction. That trades
some read concurrency for the one guarantee a shared queue needs: a
read-modify-write on ``alpha_t`` or on a ticket status can never interleave
with another writer. On Postgres the same operations use row locks
(``SELECT ... FOR UPDATE``) instead, which scales across replicas.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    Column,
    Float,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import StaticPool

logger = logging.getLogger("cdi.serve.database")

DEFAULT_DATABASE_FILE = "cdi_state.sqlite3"

metadata = MetaData()

review_tickets = Table(
    "review_tickets",
    metadata,
    Column("review_id", String(64), primary_key=True),
    Column("document_id", Text, nullable=False),
    Column("language", String(16), nullable=False),
    Column("text", Text, nullable=False),
    Column("queue_json", Text, nullable=False),
    Column("status", String(16), nullable=False),
    Column("created_at", String(40), nullable=False),
    Column("completed_at", String(40), nullable=True),
    Column("review_json", Text, nullable=True),
)

aci_state = Table(
    "aci_state",
    metadata,
    Column("bundle_version", String(128), primary_key=True),
    Column("target_alpha", Float, nullable=False),
    Column("gamma", Float, nullable=False),
    Column("alpha", Float, nullable=False),
    Column("windows_json", Text, nullable=False),
    Column("updated_at", String(40), nullable=False),
)


def normalize_database_url(url: str) -> str:
    """Return a SQLAlchemy URL with the psycopg3 driver for Postgres.

    Args:
        url: Raw environment or settings value.

    Returns:
        A URL SQLAlchemy can resolve with the installed drivers.
    """
    raw = url.strip()
    if raw.startswith("postgres://"):
        return "postgresql+psycopg://" + raw[len("postgres://") :]
    if raw.startswith("postgresql://"):
        return "postgresql+psycopg://" + raw[len("postgresql://") :]
    return raw


def default_database_url(state_dir: Path) -> str:
    """Return the SQLite URL used when no explicit database is configured."""
    return f"sqlite:///{state_dir / DEFAULT_DATABASE_FILE}"


def encode_datetime(value: datetime) -> str:
    """Store an aware UTC timestamp as a sortable ISO string."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def decode_datetime(value: str) -> datetime:
    """Parse a timestamp written by :func:`encode_datetime`."""
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


class StateDatabase:
    """One transactional database backing tickets and the online ACI budget."""

    def __init__(self, url: str) -> None:
        """Create the engine and ensure the schema exists.

        Args:
            url: SQLAlchemy URL; ``sqlite:///...`` or a Postgres URL with the
                psycopg3 driver.
        """
        self.url = normalize_database_url(url)
        parsed = make_url(self.url)
        kwargs: dict[str, object] = {}
        if parsed.get_backend_name() == "sqlite":
            database = parsed.database
            if database and database != ":memory:":
                Path(database).expanduser().resolve().parent.mkdir(
                    parents=True, exist_ok=True
                )
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30.0}
            if database == ":memory:":
                kwargs["poolclass"] = StaticPool
        elif parsed.get_backend_name() == "postgresql":
            kwargs["pool_pre_ping"] = True
        self.engine: Engine = create_engine(self.url, **kwargs)
        if self.engine.dialect.name == "sqlite":
            self._configure_sqlite()
        self._create_schema()

    def _configure_sqlite(self) -> None:
        """Make SQLite concurrency-safe for multiple workers."""

        @event.listens_for(self.engine, "connect")
        def _connect(dbapi_connection: object, _connection_record: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            dbapi_connection.isolation_level = None  # type: ignore[attr-defined]
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.close()

        @event.listens_for(self.engine, "begin")
        def _begin(connection: object) -> None:
            connection.exec_driver_sql("BEGIN IMMEDIATE")  # type: ignore[attr-defined]

    def _create_schema(self) -> None:
        """Create tables, tolerating two workers initializing at once."""
        for attempt in range(5):
            try:
                metadata.create_all(self.engine)
                return
            except SQLAlchemyError as exc:
                message = str(exc).lower()
                concurrent = any(
                    marker in message
                    for marker in ("already exists", "locked", "duplicate key")
                )
                if attempt < 4 and concurrent:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise

    def dispose(self) -> None:
        """Release pooled connections (used when an app shuts down)."""
        self.engine.dispose()


__all__ = [
    "DEFAULT_DATABASE_FILE",
    "StateDatabase",
    "aci_state",
    "decode_datetime",
    "default_database_url",
    "encode_datetime",
    "metadata",
    "normalize_database_url",
    "review_tickets",
]
