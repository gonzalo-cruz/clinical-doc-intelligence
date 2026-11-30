"""Segment a rendered discharge summary into its sections.

The extractor reads one section at a time, so the document has to be cut into
spans that a later evidence check can point back into. This module owns that
cut. It knows the renderer's ES/EN scaffolding -- title, patient labels and the
three clinical headings, abbreviations included -- and returns a section list
whose spans **tile the document exactly**: ``"".join(span.text) == text``. That
invariant is the round-trip: a span re-slices to the text it claims, and no
character is left unclaimed.

Two concessions keep the segmenter useful after degradation:

- A clinical heading may be followed by content on the same line. Table-flow
  degradation collapses the first bullet into its heading (``Diagnósticos:
  hipertensión ...``), so the heading is matched as a prefix, not a whole line.
- Duplicate clinical sections are kept, not rejected. Redundancy degradation
  appends a verbatim copy of a section; the copy is still a section, and the
  extractor decides which occurrence is authoritative.

Everything else is strict. A document whose first non-empty line is not a
recognised title, whose header carries an unknown line, whose heading-like line
is not one of the known headings, or that carries no clinical section raises
:class:`SegmentationError` instead of being mis-sectioned. A silent cut is
worse than a failed one: every downstream evidence span would inherit it.

The vocabulary is deliberately duplicated from :mod:`cdi.render.templates`,
the same way B0 duplicates it, because ``render`` imports ``ingest`` and the
reverse would be a cycle. ``tests/test_segment.py`` pins the copies to the
renderer so they cannot drift.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cdi.extract import EvidenceSpan, Language


class SegmentationError(RuntimeError):
    """A document does not follow the discharge-summary section schema."""


class SectionKind(StrEnum):
    """What one stretch of the note is."""

    TITLE = "title"
    PATIENT = "patient"
    CONDITIONS = "conditions"
    ALLERGIES = "allergies"
    MEDICATIONS = "medications"


CLINICAL_SECTION_KINDS: frozenset[SectionKind] = frozenset(
    {SectionKind.CONDITIONS, SectionKind.ALLERGIES, SectionKind.MEDICATIONS}
)

# Headings per language, as the renderer's wording variants spell them.
_CLINICAL_HEADINGS: Mapping[SectionKind, Mapping[Language, tuple[str, ...]]] = {
    SectionKind.CONDITIONS: {
        Language.ES: ("Diagnósticos", "Diagnósticos principales", "Dx"),
        Language.EN: ("Diagnoses", "Principal diagnoses", "Dx"),
    },
    SectionKind.ALLERGIES: {
        Language.ES: ("Alergias", "Alergias conocidas"),
        Language.EN: ("Allergies", "Known allergies"),
    },
    SectionKind.MEDICATIONS: {
        Language.ES: (
            "Tratamiento al alta",
            "Tto. al alta",
            "Tratamiento al alta hospitalaria",
        ),
        Language.EN: (
            "Treatment at discharge",
            "Discharge treatment",
            "Rx at discharge",
        ),
    },
}

_TITLES: Mapping[Language, tuple[str, ...]] = {
    Language.ES: (
        "Informe de alta hospitalaria",
        "Informe de alta",
        "Epicrisis de alta",
    ),
    Language.EN: (
        "Discharge Summary",
        "Discharge Report",
        "Hospital Discharge Summary",
    ),
}

_PATIENT_LABELS: Mapping[str, Mapping[Language, tuple[str, ...]]] = {
    "name": {Language.ES: ("Paciente",), Language.EN: ("Patient",)},
    "sex": {Language.ES: ("Sexo",), Language.EN: ("Sex",)},
    "birth_date": {
        Language.ES: ("Fecha de nacimiento", "Fecha nac.", "F. nacimiento"),
        Language.EN: ("Date of birth", "DOB", "Date of birth (DOB)"),
    },
}


def _fold(text: str) -> str:
    """Casefold and strip accents, so damage to an accent cannot hide a heading."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(stripped.casefold().split())


def _lookup() -> tuple[
    Mapping[tuple[Language, str], SectionKind],
    Mapping[tuple[Language, str], Language],
    Mapping[tuple[Language, str], str],
]:
    """Index the duplicated vocabulary by language and folded wording."""
    headings = {
        (language, _fold(name)): kind
        for kind, names in _CLINICAL_HEADINGS.items()
        for language, variants in names.items()
        for name in variants
    }
    titles = {
        (language, _fold(title)): language
        for language, variants in _TITLES.items()
        for title in variants
    }
    labels = {
        (language, _fold(label)): field
        for field, names in _PATIENT_LABELS.items()
        for language, variants in names.items()
        for label in variants
    }
    return headings, titles, labels


_HEADING_LOOKUP, _TITLE_LOOKUP, _LABEL_LOOKUP = _lookup()


def _line_offsets(text: str) -> list[tuple[int, str]]:
    r"""Split into ``(offset, line)`` pairs, keeping offsets absolute.

    Only ``\\n`` starts a new line: a clinical note is plain text, and the
    renderer writes ``\\n``. A trailing ``\\r`` is kept out of the analysed body
    but stays inside the line's character range, so spans still tile ``text``.
    """
    pairs: list[tuple[int, str]] = []
    start = 0
    while start < len(text):
        newline = text.find("\n", start)
        end = len(text) if newline == -1 else newline + 1
        body = text[start:end]
        if body.endswith("\n"):
            body = body[:-1]
        if body.endswith("\r"):
            body = body[:-1]
        pairs.append((start, body))
        start = end
    return pairs


def _leading(text: str) -> int:
    """Return the number of leading whitespace characters."""
    return len(text) - len(text.lstrip())


def _detect_language(title: str, language: Language | None) -> Language:
    """Return the declared language, or the one the title unambiguously names."""
    folded = _fold(title)
    matches = {
        found for (_, wording), found in _TITLE_LOOKUP.items() if wording == folded
    }
    if language is not None:
        if language not in matches:
            raise SegmentationError(
                f"first non-empty line is not a {language.value} title: {title!r}"
            )
        return language
    if not matches:
        raise SegmentationError(
            f"first non-empty line is not a recognised title: {title!r}"
        )
    if len(matches) > 1:  # pragma: no cover - no title is shared today
        raise SegmentationError(f"title is ambiguous between languages: {title!r}")
    return matches.pop()


def _line_marker(
    line_start: int, body: str, language: Language
) -> tuple[SectionKind, int] | str | None:
    """Classify one non-blank line of the body.

    Returns:
        ``(kind, heading_end)`` for a clinical heading, ``"patient"`` for a
        patient label line, ``None`` for ordinary section content.

    Raises:
        SegmentationError: If the line is heading-like but unknown, or is an
            unlabelled line in the header.
    """
    stripped = body.strip()
    line_start += _leading(body)
    if stripped.startswith("- "):
        return None

    colon = stripped.find(":")
    label = stripped[:colon].strip() if colon >= 0 else stripped
    folded = _fold(label)

    heading = _HEADING_LOOKUP.get((language, folded))
    if heading is not None:
        heading_end = (
            line_start + colon + 1 if colon >= 0 else line_start + len(stripped)
        )
        return heading, heading_end

    if (language, folded) in _LABEL_LOOKUP:
        return "patient"

    if colon >= 0:
        raise SegmentationError(
            f"unknown heading at character {line_start}: {stripped!r}"
        )
    raise SegmentationError(
        f"unrecognised header line at character {line_start}: {stripped!r}"
    )


class Section(BaseModel):
    """One section of a segmented note.

    ``span`` runs from the start of the section's heading (or header line) to
    the start of the next section, so consecutive spans tile the document.
    ``heading`` covers the heading wording and its colon for a clinical
    section, and is ``None`` for the title and patient header.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: SectionKind
    span: EvidenceSpan
    heading: EvidenceSpan | None = None

    @model_validator(mode="after")
    def _check_heading(self) -> Section:
        """Require a heading exactly for clinical sections, inside its span."""
        if self.kind in CLINICAL_SECTION_KINDS:
            if self.heading is None:
                raise ValueError(f"{self.kind.value} section requires a heading")
        elif self.heading is not None:
            raise ValueError(f"{self.kind.value} section has no heading")
        if self.heading is not None and not (
            self.span.start <= self.heading.start and self.heading.end <= self.span.end
        ):
            raise ValueError("heading must sit inside its section span")
        return self


class SegmentedDocument(BaseModel):
    """A note cut into tiling sections, with its language."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    language: Language
    sections: tuple[Section, ...]

    @model_validator(mode="after")
    def _check_spans(self) -> SegmentedDocument:
        """Prove the spans tile the text, re-slice exactly, and are well formed."""
        if not self.sections:
            raise ValueError("a segmented document needs at least one section")
        if self.sections[0].kind is not SectionKind.TITLE:
            raise ValueError("the first section must be the title")
        if sum(section.kind is SectionKind.TITLE for section in self.sections) != 1:
            raise ValueError("a segmented document has exactly one title")
        if sum(section.kind is SectionKind.PATIENT for section in self.sections) > 1:
            raise ValueError("a segmented document has at most one patient header")
        if not any(section.kind in CLINICAL_SECTION_KINDS for section in self.sections):
            raise ValueError("a segmented document needs a clinical section")

        cursor = 0
        for section in self.sections:
            if section.span.start != cursor:
                raise ValueError("section spans must tile the document")
            if section.span.end <= section.span.start:
                raise ValueError("section spans must be non-empty")
            if self.text[section.span.start : section.span.end] != section.span.text:
                raise ValueError("section span text does not match the document")
            if section.heading is not None:
                heading = section.heading
                if self.text[heading.start : heading.end] != heading.text:
                    raise ValueError("heading span text does not match the document")
            cursor = section.span.end
        if cursor != len(self.text):
            raise ValueError("section spans must cover the whole document")
        return self

    def first(self, kind: SectionKind) -> Section | None:
        """Return the first section of a kind, or ``None``."""
        return next(
            (section for section in self.sections if section.kind is kind), None
        )

    def all(self, kind: SectionKind) -> tuple[Section, ...]:
        """Return every section of a kind, in document order."""
        return tuple(section for section in self.sections if section.kind is kind)

    def round_trip(self) -> str:
        """Reassemble the document from its section spans."""
        return "".join(section.span.text for section in self.sections)


def segment_document(text: str, language: Language | None = None) -> SegmentedDocument:
    """Cut a rendered discharge summary into title, header and clinical sections.

    Args:
        text: The note as extracted from the document. Character offsets, not
            bytes.
        language: Expected language. When omitted, the title decides it; a
            title shared by both languages would raise.

    Returns:
        The language and the sections in document order. Spans tile ``text``,
        so ``round_trip()`` gives back the input exactly. Duplicate clinical
        sections are preserved.

    Raises:
        SegmentationError: If the text is empty, the title is not recognised,
            the header contains an unknown line, a heading-like line is not a
            known heading, the patient header follows a clinical section, or
            no clinical section is present.
    """
    if not isinstance(text, str):
        raise SegmentationError("document text must be a string")
    if not text.strip():
        raise SegmentationError("document text is empty")

    lines = _line_offsets(text)
    title_index = next(index for index, (_, body) in enumerate(lines) if body.strip())
    title = lines[title_index][1].strip()
    detected = _detect_language(title, language)

    patient_start: int | None = None
    clinical: list[tuple[SectionKind, int, int]] = []
    seen_clinical = False

    for offset, body in lines[title_index + 1 :]:
        if not body.strip():
            continue
        marker = _line_marker(offset, body, detected)
        if marker is None:
            if not seen_clinical:
                raise SegmentationError(
                    f"unrecognised header line at character {offset}: {body.strip()!r}"
                )
            continue
        if marker == "patient":
            if seen_clinical:
                raise SegmentationError(
                    f"patient header after a clinical section at character {offset}"
                )
            if patient_start is None:
                patient_start = offset + _leading(body)
            continue
        kind, heading_end = marker
        seen_clinical = True
        clinical.append((kind, offset + _leading(body), heading_end))

    if not clinical:
        raise SegmentationError("no clinical section found")

    starts: list[tuple[SectionKind, int, int | None]] = [(SectionKind.TITLE, 0, None)]
    if patient_start is not None:
        starts.append((SectionKind.PATIENT, patient_start, None))
    starts.extend((kind, start, end) for kind, start, end in clinical)

    sections: list[Section] = []
    for index, (kind, start, heading_end) in enumerate(starts):
        end = starts[index + 1][1] if index + 1 < len(starts) else len(text)
        heading = (
            EvidenceSpan(text=text[start:heading_end], start=start, end=heading_end)
            if heading_end is not None
            else None
        )
        sections.append(
            Section(
                kind=kind,
                span=EvidenceSpan(text=text[start:end], start=start, end=end),
                heading=heading,
            )
        )

    try:
        return SegmentedDocument(text=text, language=detected, sections=tuple(sections))
    except ValueError as exc:  # pragma: no cover - parser builds valid spans
        raise SegmentationError(str(exc)) from exc
