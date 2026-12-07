"""Apply reviewer verdicts to a queue and write the auditable artifact.

A completed review is one JSON file plus one Markdown summary. The JSON carries
the queue, the verdicts, the final field values and the labels ACI reads; the
Markdown is the human-readable record of what was escalated and what the
reviewer decided. Nothing here calls a model or touches the network.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from cdi.extract import EvidenceSpan, ExtractedField, Presence
from cdi.review.models import (
    DecisionFile,
    DecisionInput,
    ReviewAction,
    ReviewedDocument,
    ReviewedItem,
    ReviewError,
    ReviewLabel,
    ReviewQueue,
    ReviewSummary,
)

REVIEW_JSON = "review.json"
REVIEW_MARKDOWN = "review.md"


def load_decisions(path: Path) -> tuple[DecisionInput, ...]:
    """Read a decisions file.

    Both a bare JSON list and an object with a ``decisions`` list are accepted.

    Args:
        path: Path to the decisions JSON.

    Returns:
        The parsed decisions in file order.

    Raises:
        ReviewError: If the file is missing, malformed or not a valid list of
            decisions.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ReviewError(f"decisions file not found: {path}") from exc
    except UnicodeDecodeError as exc:
        raise ReviewError(f"{path} is not UTF-8 text: {exc}") from exc
    except OSError as exc:
        raise ReviewError(f"could not read {path}: {exc}") from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ReviewError(f"{path} is not valid JSON: {exc}") from exc

    try:
        if isinstance(payload, list):
            return tuple(DecisionInput.model_validate(item) for item in payload)
        return DecisionFile.model_validate(payload).decisions
    except ValidationError as exc:
        raise ReviewError(f"{path} is not a valid decisions file: {exc}") from exc


def apply_decisions(
    queue: ReviewQueue,
    decisions: tuple[DecisionInput, ...],
    text: str,
    *,
    reviewer: str,
    review_id: str,
    now: datetime | None = None,
) -> ReviewedDocument:
    """Resolve every escalated field with exactly one verdict.

    Args:
        queue: The escalated fields of one document.
        decisions: Reviewer verdicts. Each escalated instance needs one and no
            other instance may appear.
        text: The note, used to place corrected evidence quotes.
        reviewer: Name or handle recorded on every verdict.
        review_id: Stable id of the review artifact.
        now: Completion timestamp; defaults to the current UTC time.

    Returns:
        The completed review artifact.

    Raises:
        ReviewError: If a decision is missing, duplicated or names a field that
            was not escalated, if ``text`` is not the document the queue was
            built from, or if a correction is not grounded in the note.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != queue.document_sha256:
        raise ReviewError(
            "the supplied text does not match the document the queue was built "
            f"from (sha256 {digest[:16]}… != {queue.document_sha256[:16]}…)"
        )
    completed_at = now if now is not None else datetime.now(UTC)
    by_instance: dict[tuple, DecisionInput] = {}
    for decision in decisions:
        if decision.instance in by_instance:
            raise ReviewError(
                f"duplicate decision for {decision.instance[0].value} "
                f"{decision.instance[1]}[{decision.instance[2]}]"
            )
        by_instance[decision.instance] = decision

    escalated_instances = {item.instance for item in queue.escalated}
    unknown = set(by_instance) - escalated_instances
    if unknown:
        names = ", ".join(
            f"{resource.value} {path}[{index}]"
            for resource, path, index in sorted(unknown, key=_instance_sort)
        )
        raise ReviewError(f"decision for a field that was not escalated: {names}")
    missing = escalated_instances - set(by_instance)
    if missing:
        names = ", ".join(
            f"{resource.value} {path}[{index}]"
            for resource, path, index in sorted(missing, key=_instance_sort)
        )
        raise ReviewError(f"no decision for escalated field(s): {names}")

    reviewed: list[ReviewedItem] = []
    for item in queue.escalated:
        decision = by_instance[item.instance]
        reviewed.append(
            ReviewedItem(
                **item.model_dump(),
                action=decision.action,
                reviewer=reviewer,
                decided_at=completed_at,
                note=decision.note,
                corrected=_corrected_field(item.claim, decision, text),
            )
        )

    summary = ReviewSummary(
        fields=queue.fields,
        escalated=len(queue.escalated),
        auto_accepted=len(queue.auto_accepted),
        accepted=sum(1 for item in reviewed if item.action is ReviewAction.ACCEPT),
        edited=sum(1 for item in reviewed if item.action is ReviewAction.EDIT),
        rejected=sum(1 for item in reviewed if item.action is ReviewAction.REJECT),
        critical_escalated=sum(
            1 for item in reviewed if item.criticality.value == "critical"
        ),
        review_volume=queue.review_volume,
    )
    labels = tuple(
        ReviewLabel(
            resource_type=item.claim.resource_type,
            field_path=item.claim.field_path,
            occurrence_index=item.claim.occurrence_index,
            correct=item.correct,
        )
        for item in reviewed
    )
    final_fields = tuple(
        sorted(
            [item.claim for item in queue.auto_accepted]
            + [item.final_field for item in reviewed if item.final_field is not None],
            key=_field_order,
        )
    )
    try:
        return ReviewedDocument(
            review_id=review_id,
            reviewer=reviewer,
            completed_at=completed_at,
            document_id=queue.document_id,
            language=queue.language,
            document_sha256=queue.document_sha256,
            document_characters=queue.document_characters,
            quality_score=queue.quality_score,
            quality_bucket=queue.quality_bucket,
            calibration=queue.calibration,
            escalated=tuple(reviewed),
            auto_accepted=queue.auto_accepted,
            final_fields=final_fields,
            summary=summary,
            labels=labels,
        )
    except ValidationError as exc:
        raise ReviewError(f"could not build the review artifact: {exc}") from exc


def _corrected_field(
    claim: ExtractedField,
    decision: DecisionInput,
    text: str,
) -> ExtractedField | None:
    """Build the replacement field of an edit and ground its evidence."""
    if decision.action is not ReviewAction.EDIT:
        return None
    if decision.presence is None:  # guarded by DecisionInput, kept explicit
        raise ReviewError("an edit requires a presence")

    value = decision.value.strip() if decision.value is not None else None
    if value == "":
        raise ReviewError(f"{_instance_name(claim)}: an edited value cannot be empty")

    if decision.presence is Presence.ABSENT:
        return ExtractedField(
            resource_type=claim.resource_type,
            field_path=claim.field_path,
            occurrence_index=claim.occurrence_index,
            presence=Presence.ABSENT,
        )

    evidence = _resolve_evidence(decision.evidence, value, text, claim)
    return ExtractedField(
        resource_type=claim.resource_type,
        field_path=claim.field_path,
        occurrence_index=claim.occurrence_index,
        presence=decision.presence,
        value=value,
        evidence=evidence,
    )


def _resolve_evidence(
    evidence: EvidenceSpan | str | None,
    value: str | None,
    text: str,
    claim: ExtractedField,
) -> EvidenceSpan:
    """Return the corrected field's grounded evidence span."""
    if isinstance(evidence, EvidenceSpan):
        if (
            evidence.end > len(text)
            or text[evidence.start : evidence.end] != evidence.text
        ):
            raise ReviewError(
                f"{_instance_name(claim)}: the supplied evidence does not sit at "
                "its offsets in the document"
            )
        return evidence

    quote = evidence if isinstance(evidence, str) else value
    if quote is None:
        raise ReviewError(
            f"{_instance_name(claim)}: a stated correction needs a value or an "
            "evidence quote"
        )
    quote = quote.strip()
    if not quote:
        raise ReviewError(f"{_instance_name(claim)}: the evidence quote is empty")

    occurrences = text.count(quote)
    if occurrences > 1:
        raise ReviewError(
            f"{_instance_name(claim)}: evidence quote {quote!r} appears "
            f"{occurrences} times; supply explicit offsets or a longer quote"
        )
    start = text.find(quote)
    if start < 0:
        raise ReviewError(
            f"{_instance_name(claim)}: correction {quote!r} is not in the "
            "document; supply the printed evidence quote with --decisions"
        )
    return EvidenceSpan(text=quote, start=start, end=start + len(quote))


def write_review(
    review: ReviewedDocument,
    out_dir: Path,
    *,
    force: bool = False,
) -> tuple[Path, Path]:
    """Write ``review.json`` and ``review.md``.

    Args:
        review: The completed artifact.
        out_dir: Destination directory.
        force: Replace an existing review instead of refusing.

    Returns:
        The two written paths, JSON first.

    Raises:
        ReviewError: If a review already exists and ``force`` is false, or the
            files cannot be written.
    """
    json_path = out_dir / REVIEW_JSON
    markdown_path = out_dir / REVIEW_MARKDOWN
    if json_path.exists() and not force:
        raise ReviewError(
            f"{json_path} already exists; choose another --out or pass --force"
        )

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path.write_text(review.model_dump_json(indent=2) + "\n", encoding="utf-8")
        markdown_path.write_text(render_markdown(review), encoding="utf-8")
    except OSError as exc:
        raise ReviewError(f"could not write the review to {out_dir}: {exc}") from exc
    return json_path, markdown_path


def render_markdown(review: ReviewedDocument) -> str:
    """Render the human-readable review record.

    Args:
        review: The completed artifact.

    Returns:
        Markdown ending in a newline.
    """
    summary = review.summary
    volume = "n/a" if summary.review_volume is None else f"{summary.review_volume:.1%}"
    lines = [
        f"# Review {review.review_id}",
        "",
        f"- Document: `{review.document_id}` ({review.document_characters} chars, "
        f"sha256 `{review.document_sha256[:16]}…`)",
        f"- Reviewer: {review.reviewer}",
        f"- Completed: {review.completed_at.isoformat()}",
        f"- Quality: {review.quality_score:.3f} ({review.quality_bucket.value})",
        f"- Calibration: alpha {review.calibration.alpha:.2f}, score "
        f"`{review.calibration.score_version}`, proxy "
        f"`{review.calibration.quality_proxy}`",
        f"- Review volume: {summary.escalated}/{summary.fields} fields ({volume}), "
        f"{summary.critical_escalated} critical",
        f"- Verdicts: {summary.accepted} accepted, {summary.edited} edited, "
        f"{summary.rejected} rejected",
        "",
        "## Escalated fields",
        "",
        "| Field | Claim | Score | Threshold | Verdict | Final |",
        "|---|---|---:|---:|---|---|",
    ]
    for item in review.escalated:
        lines.append(
            f"| {_instance_name(item.claim)} | {_field_text(item.claim)} | {item.score:.3f} | {_threshold_text(item.threshold)} | {item.action.value} | "
            f"{_final_text(item)} |"
        )
    if not review.escalated:
        lines.append("| — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## Auto-accepted fields",
            "",
            f"{len(review.auto_accepted)} field(s) passed the calibrated "
            "threshold without human review.",
            "",
        ]
    )
    if review.auto_accepted:
        lines.extend(["| Field | Claim | Score |", "|---|---|---:|"])
        for item in review.auto_accepted:
            lines.append(
                f"| {_instance_name(item.claim)} | {_field_text(item.claim)} | "
                f"{item.score:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def _instance_name(field: ExtractedField) -> str:
    """Return ``Resource.path[index]`` for one field."""
    return f"{field.resource_type.value}.{field.field_path}[{field.occurrence_index}]"


def _field_text(field: ExtractedField) -> str:
    """Render a field's presence and value for a Markdown cell."""
    value = "" if field.value is None else f": {field.value}"
    return _escape(f"{field.presence.value}{value}")


def _final_text(item: ReviewedItem) -> str:
    """Render what the review leaves for one field."""
    if item.action is ReviewAction.ACCEPT:
        return _field_text(item.claim)
    if item.action is ReviewAction.EDIT and item.corrected is not None:
        return _field_text(item.corrected)
    return "rejected"


def _threshold_text(threshold: float | None) -> str:
    """Render a calibrated threshold, with ``none`` for an uncalibrated stratum."""
    return "none" if threshold is None else f"{threshold:.3f}"


def _escape(value: str) -> str:
    """Escape a Markdown table cell."""
    return value.replace("|", "\\|").replace("\n", " ")


def _instance_sort(
    instance: tuple,
) -> tuple[str, str, int]:
    """Sort field identities for an error message."""
    resource, path, index = instance
    return (resource.value, path, index)


def _field_order(field: ExtractedField) -> tuple[str, str, int]:
    """Sort final fields by identity, independent of queue order."""
    return (field.resource_type.value, field.field_path, field.occurrence_index)
