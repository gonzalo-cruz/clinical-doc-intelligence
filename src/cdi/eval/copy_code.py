"""The copy-the-code shortcut check that B0 reports (D27, D28).

The notes print a diagnosis label, never the SNOMED code, so coding a
condition cannot be done by copying a string out of the text. This check makes
that claim measurable instead of assumed:

- how many ground-truth condition codes appear verbatim in the notes;
- how many of B0's *correct* code claims are strings that appear verbatim.

A correct code claim whose value occurs in the note is a copy. If no code is
printed and no correct claim is a copy, the condition-code score is coding, not
copying — which for B0 means it is zero by construction, the honest floor the
coding step (FE-06/FE-07) has to beat.

The check counts document variants, not documents: a clean note and its
degraded twin are scored separately.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

from cdi.eval.predictions import Variant
from cdi.eval.scoring import normalise_value
from cdi.extract import DocumentExtraction, Presence, ResourceType
from cdi.ingest import GroundTruthDocument

FIELD = "Condition.code"
_MAX_EXAMPLES = 5


class CopyCodeCheck(BaseModel):
    """Counts and verdict of the copy-the-code shortcut check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str = Field(default=FIELD, min_length=1)
    documents: int = Field(ge=0, description="Document variants examined.")
    instances: int = Field(ge=0, description="Condition codes the records state.")
    codes_in_text: int = Field(
        ge=0, description="Ground-truth codes printed verbatim in the notes."
    )
    correct: int = Field(ge=0, description="Correct code claims in the run.")
    copied_correct: int = Field(
        ge=0, description="Correct claims whose value is printed in the note."
    )
    copy_share: float | None = Field(
        default=None,
        description="copied_correct / correct; None when there is no correct claim.",
    )
    examples: list[str] = Field(
        default_factory=list,
        description="Up to five document variants that print a code.",
    )
    passed: bool = Field(
        description="True when no code is printed and no correct claim is a copy."
    )


def _appears_verbatim(value: str, text: str) -> bool:
    """Return whether ``value`` occurs in ``text`` as a standalone token."""
    pattern = rf"(?<![0-9A-Za-z]){re.escape(value)}(?![0-9A-Za-z])"
    return re.search(pattern, text) is not None


def check_copy_code(
    documents: Mapping[str, GroundTruthDocument],
    texts: Mapping[str, Mapping[Variant, str]],
    predictions: Mapping[Variant, Mapping[str, DocumentExtraction]],
) -> CopyCodeCheck:
    """Count how much of the condition-code score comes from copying.

    Args:
        documents: Ground-truth rows keyed by document id.
        texts: Clean and degraded note text per document id.
        predictions: B0's extraction per variant and document id.

    Returns:
        The counts, the copied share of correct code claims and the verdict.
    """
    instances = 0
    codes_in_text = 0
    correct = 0
    copied_correct = 0
    document_variants = 0
    examples: list[str] = []

    for document_id in sorted(documents):
        document = documents[document_id]
        expected = {
            row.occurrence_index: row.value
            for row in document.fields
            if row.resource_type is ResourceType.CONDITION
            and row.field_path == "code"
            and row.presence is Presence.PRESENT
            and row.value is not None
        }
        for variant in Variant:
            text = texts[document_id][variant]
            extraction = predictions.get(variant, {}).get(document_id)
            claims = {
                field.occurrence_index: field.value
                for field in (extraction.fields if extraction else [])
                if field.resource_type is ResourceType.CONDITION
                and field.field_path == "code"
            }
            document_variants += 1
            printed = 0
            for index, code in expected.items():
                instances += 1
                if _appears_verbatim(code, text):
                    codes_in_text += 1
                    printed += 1
                claimed = claims.get(index)
                if claimed is None or normalise_value(claimed) != normalise_value(code):
                    continue
                correct += 1
                if _appears_verbatim(claimed, text):
                    copied_correct += 1
            if printed and len(examples) < _MAX_EXAMPLES:
                examples.append(f"{document_id} ({variant.value})")

    copy_share = copied_correct / correct if correct else None
    return CopyCodeCheck(
        documents=document_variants,
        instances=instances,
        codes_in_text=codes_in_text,
        correct=correct,
        copied_correct=copied_correct,
        copy_share=copy_share,
        examples=examples,
        passed=codes_in_text == 0 and copied_correct == 0,
    )


__all__ = ["FIELD", "CopyCodeCheck", "check_copy_code"]
