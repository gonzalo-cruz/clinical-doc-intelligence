"""One JSON object per log line for the serving layer (FO-04).

Container logs are read by machines before they are read by people: a log
collector indexes fields, not prose. The formatter keeps the fixed fields
(``timestamp``, ``level``, ``logger``, ``message``) and copies any extra the
caller attached — request id, method, path, status, duration — to the top level
of the same object, so a query like ``status >= 500`` works without parsing a
message string.

Payloads are never logged. A clinical note is the one thing that must not leak
into an access line, so the middleware logs identifiers and timings only.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

SERVE_LOGGER = "cdi.serve"

_RESERVED = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message",
    "asctime",
    "taskName",
}


class JsonFormatter(logging.Formatter):
    """Render a :class:`logging.LogRecord` as a single JSON object."""

    def format(self, record: logging.LogRecord) -> str:
        """Return the record as JSON, including its caller-supplied extras.

        Args:
            record: The record emitted by the service.

        Returns:
            A JSON object on one line. Non-serialisable extra values are
            rendered with ``str`` rather than dropping the whole line.
        """
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in _RESERVED or key.startswith("_"):
                continue
            payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO", *, json_output: bool = True) -> None:
    """Attach one handler to the service logger.

    Only ``cdi.serve`` and its children are configured; the rest of the process
    keeps whatever handler the host installed. ``propagate`` is turned off so a
    record is not also rendered by the root handler in a second format.

    Args:
        level: Logger level name, e.g. ``INFO``.
        json_output: Format as JSON lines; ``False`` is for local debugging and
            for pytest's log capture.
    """
    logger = logging.getLogger(SERVE_LOGGER)
    logger.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if json_output else logging.Formatter())
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
    logger.addHandler(handler)
    logger.propagate = False


__all__ = ["SERVE_LOGGER", "JsonFormatter", "configure_logging"]
