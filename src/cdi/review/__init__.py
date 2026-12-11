"""Human-in-the-loop review queue: accept, edit or reject escalated fields.

The conformal layer decides which fields need a human. This package turns that
decision into an auditable artifact: one queue per document, one verdict per
escalated field, the final values after review, and the correctness labels the
online ACI loop consumes (F3-05). Nothing here calls a model or writes FHIR.

Public surface:

- :func:`load_document`, :func:`load_extraction`, :func:`load_calibration` read
  the three inputs of a standalone review.
- :func:`build_queue` scores the extraction with the F3-01 policy;
  :func:`build_queue_with_signals` also returns the signals it measured, so the
  serving layer can record them without segmenting the note twice.
- :func:`load_decisions`, :func:`apply_decisions` resolve the queue.
- :func:`write_review` persists ``review.json`` and ``review.md``.
"""

from cdi.review.models import (
    DecisionFile,
    DecisionInput,
    ReviewAction,
    ReviewedDocument,
    ReviewedItem,
    ReviewError,
    ReviewItem,
    ReviewLabel,
    ReviewQueue,
    ReviewSummary,
)
from cdi.review.queue import (
    build_queue,
    build_queue_with_signals,
    load_calibration,
    load_document,
    load_extraction,
)
from cdi.review.store import (
    REVIEW_JSON,
    REVIEW_MARKDOWN,
    apply_decisions,
    load_decisions,
    render_markdown,
    write_review,
)

__all__ = [
    "REVIEW_JSON",
    "REVIEW_MARKDOWN",
    "DecisionFile",
    "DecisionInput",
    "ReviewAction",
    "ReviewError",
    "ReviewItem",
    "ReviewLabel",
    "ReviewQueue",
    "ReviewSummary",
    "ReviewedDocument",
    "ReviewedItem",
    "apply_decisions",
    "build_queue",
    "build_queue_with_signals",
    "load_calibration",
    "load_decisions",
    "load_document",
    "load_extraction",
    "render_markdown",
    "write_review",
]
