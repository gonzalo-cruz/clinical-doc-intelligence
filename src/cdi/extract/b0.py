"""B0: the deterministic regex/template extractor, the naive floor.

B0 exists to make every later number interpretable: it is the score a system
gets from the note's own surface, with no model, no validation and no coding.
It reads the rendered template's vocabulary (headings, patient labels) and
writes back the canonical value the ground truth uses, inverting the
renderer's language-specific forms:

- ``22/05/1972`` → ``1972-05-22`` (English notes print ISO already);
- ``mujer`` → ``female`` and ``activo`` → ``active``;
- ``cada 24 h`` / ``cada 3 días`` / ``BID`` → ``1/1 d`` / ``1/3 d`` / ``2/1 d``.

**A condition code is never recovered.** The note prints a display term, never
the SNOMED code (D27), so B0 copies the mention into ``Condition.code`` and that
copy is wrong by construction. The explicit copy-the-code check in
``cdi.eval.copy_code`` quantifies the shortcut instead of assuming it: it counts
codes printed verbatim in the notes and correct code claims copied from them.

The vocabulary here is deliberately duplicated from ``cdi.render`` and
``cdi.degrade`` rather than imported, to keep this module free of a dependency
cycle; ``tests/test_b0.py`` pins the copies to their sources so they cannot
drift silently.

The extractor is defensive because the harness rejects an instance the ground
truth does not contain. It reads only the **first usable block** of each section
(degradation may duplicate one), skips the orphaned stale-copy lines that
conflict degradation appends, and drops column-bleed fragments that are not
field mentions. A miss is scored as a miss; an invented field is not allowed.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence

from cdi.extract.criticality import ResourceType
from cdi.extract.fields import (
    DocumentExtraction,
    EvidenceSpan,
    ExtractedField,
    Language,
    Presence,
)

# Section headings per language, as the renderer's wording variants spell them.
_SECTION_HEADINGS: Mapping[str, Mapping[Language, tuple[str, ...]]] = {
    "conditions": {
        Language.ES: ("Diagnósticos", "Diagnósticos principales", "Dx"),
        Language.EN: ("Diagnoses", "Principal diagnoses", "Dx"),
    },
    "allergies": {
        Language.ES: ("Alergias", "Alergias conocidas"),
        Language.EN: ("Allergies", "Known allergies"),
    },
    "medications": {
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
    "gender": {Language.ES: ("Sexo",), Language.EN: ("Sex",)},
    "birthDate": {
        Language.ES: ("Fecha de nacimiento", "Fecha nac.", "F. nacimiento"),
        Language.EN: ("Date of birth", "DOB", "Date of birth (DOB)"),
    },
}

# Negation and uncertainty cues the degradation engine inserts before a value.
# Kept in sync with cdi.degrade.tables by a test, not by an import: extract
# must not depend on degrade.
_NEGATION_CUES: tuple[tuple[str, Language], ...] = (
    ("no evidence of", Language.EN),
    ("cannot confirm", Language.EN),
    ("no constatar", Language.ES),
    ("no presenta", Language.ES),
    ("denies", Language.EN),
    ("without", Language.EN),
    ("niega", Language.ES),
    ("sin", Language.ES),
)
_UNCERTAINTY_CUES: tuple[tuple[str, Language], ...] = (
    ("no descartado", Language.ES),
    ("not excluded", Language.EN),
    ("descartar", Language.ES),
    ("possible", Language.EN),
    ("probable", Language.EN),
    ("posible", Language.ES),
    ("probable", Language.ES),
    ("rule out", Language.EN),
)

_CLINICAL_STATUS: Mapping[Language, Mapping[str, str]] = {
    Language.ES: {
        "activo": "active",
        "recurrencia": "recurrence",
        "recaída": "relapse",
        "recaida": "relapse",
        "inactivo": "inactive",
        "remisión": "remission",
        "remision": "remission",
        "resuelto": "resolved",
    },
    Language.EN: {
        "active": "active",
        "recurrence": "recurrence",
        "relapse": "relapse",
        "inactive": "inactive",
        "remission": "remission",
        "resolved": "resolved",
    },
}

_GENDERS: Mapping[str, str] = {
    "hombre": "male",
    "mujer": "female",
    "otro": "other",
    "desconocido": "unknown",
    "male": "male",
    "female": "female",
    "other": "other",
    "unknown": "unknown",
}

_PLACEHOLDERS: Mapping[Language, tuple[str, ...]] = {
    Language.ES: (
        "diagnóstico no codificado",
        "dx no codificado",
        "medicamento no especificado",
        "medicamento no espec.",
        "sustancia no especificada",
        "sustancia no espec.",
    ),
    Language.EN: (
        "uncoded diagnosis",
        "diagnosis uncoded",
        "unspecified medication",
        "medication unspecified",
        "unspecified substance",
        "substance unspecified",
    ),
}

# Period units of the renderer's prose back to UCUM codes.
_UNITS: Mapping[str, str] = {
    "s": "s",
    "segundo": "s",
    "segundos": "s",
    "second": "s",
    "seconds": "s",
    "min": "min",
    "minuto": "min",
    "minutos": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hora": "h",
    "horas": "h",
    "hour": "h",
    "hours": "h",
    "d": "d",
    "día": "d",
    "días": "d",
    "dia": "d",
    "dias": "d",
    "day": "d",
    "days": "d",
    "wk": "wk",
    "semana": "wk",
    "semanas": "wk",
    "week": "wk",
    "weeks": "wk",
    "mo": "mo",
    "mes": "mo",
    "meses": "mo",
    "month": "mo",
    "months": "mo",
    "a": "a",
    "año": "a",
    "años": "a",
    "ano": "a",
    "anos": "a",
    "year": "a",
    "years": "a",
}

_NUMBER_WORDS: Mapping[str, int] = {
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "twice": 2,
    "three": 3,
    "four": 4,
}

_ISO_DATE = re.compile(r"^(?P<day>\d{1,2})/(?P<month>\d{1,2})/(?P<year>\d{4})$")

_TRAILING_PAREN = re.compile(r"^(?P<mention>.+?)\s*\((?P<extras>[^()]*)\)\s*$")

_ONSET = re.compile(r"^(?:desde|since)\s+(?P<date>\S+)\s*$", re.IGNORECASE)

_LABEL_LINE = re.compile(r"^\s*(?P<label>[^:]{1,40}):\s*(?P<value>.*)$")

# Any short, non-bullet line with a colon starts a template part. This catches
# a heading that encoding damage made unrecognisable (``DiagnÃ³sticos:``), so
# its content cannot leak into the previous section, without mistaking an
# allergy line (``- Latex (substance): rash``) for a heading.
_HEADING_LINE = re.compile(r"^\s*(?!-)[^:]{1,40}:")

_SECTION_KINDS: tuple[str, ...] = ("conditions", "allergies", "medications")

_ALLERGY_LINE = re.compile(r"^(?P<substance>[^:]+):\s*(?P<reaction>.+)$")

_DOSE_TAIL = re.compile(r"(?<![\w.])(?P<number>\d+(?:[.,]\d+)?)(?:\s+(?P<unit>\S+))?$")

_TIMING_PATTERNS: Mapping[Language, tuple[tuple[re.Pattern[str], str], ...]] = {
    Language.ES: (
        (re.compile(r"c/(?P<period>\d+)h$", re.IGNORECASE), "hourly"),
        (re.compile(r"(?P<frequency>\d+)\s+v/d$", re.IGNORECASE), "frequency"),
        (
            re.compile(
                r"(?P<frequency>dos|tres|cuatro)\s+veces\s+al\s+d[ií]a$",
                re.IGNORECASE,
            ),
            "frequency",
        ),
        (
            re.compile(
                r"(?P<frequency>\d+)\s+veces\s+cada\s+(?P<period>\d+)\s+"
                r"(?P<unit>\S+)$",
                re.IGNORECASE,
            ),
            "period",
        ),
        (
            re.compile(r"cada\s+(?P<period>\d+)\s+(?P<unit>\S+)$", re.IGNORECASE),
            "period",
        ),
    ),
    Language.EN: (
        (re.compile(r"q(?P<period>\d+)h$", re.IGNORECASE), "hourly"),
        (re.compile(r"(?P<fixed>BID|TID|QID)$"), "fixed"),
        (
            re.compile(
                r"(?P<frequency>\d+|twice|three|four)(?:\s+times?)?\s+daily$",
                re.IGNORECASE,
            ),
            "frequency",
        ),
        (
            re.compile(
                r"(?P<frequency>\w+)\s+times\s+every\s+(?P<period>\d+)\s+"
                r"(?P<unit>\S+)$",
                re.IGNORECASE,
            ),
            "period",
        ),
        (
            re.compile(r"every\s+(?P<period>\d+)\s+(?P<unit>\S+)$", re.IGNORECASE),
            "period",
        ),
    ),
}

_FIXED_TIMINGS: Mapping[str, str] = {
    # "cada 24 h" and "every 24 hours" are the renderer's spelling of a daily
    # dose (frequency 1, period 1, unit d). The same surface could mean 1/24 h,
    # which the corpus does not contain. The other hour counts keep their hour
    # unit: "c/6h" abbreviates "cada 6 h", i.e. 1/6 h, not a daily dose.
    "c/24h": "1/1 d",
    "c/12h": "1/12 h",
    "c/8h": "1/8 h",
    "c/6h": "1/6 h",
    "q24h": "1/1 d",
    "q12h": "1/12 h",
    "q8h": "1/8 h",
    "q6h": "1/6 h",
    "bid": "2/1 d",
    "tid": "3/1 d",
    "qid": "4/1 d",
}


def _fold(value: str) -> str:
    """Return the comparison form of a template word.

    Accent loss and case changes are exactly what encoding degradation does to
    a heading, so headings and status words are matched after NFKD folding with
    combining marks dropped and whitespace collapsed.
    """
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    stripped = "".join(item for item in decomposed if not unicodedata.combining(item))
    return " ".join(stripped.split())


def _heading_lookup(language: Language) -> dict[str, str]:
    """Return the fold → section-kind mapping of one language."""
    return {
        _fold(name): kind
        for kind, names in _SECTION_HEADINGS.items()
        for name in names[language]
    }


def _non_mention(language: Language) -> frozenset[str]:
    """Return folded template lines that are never a field mention."""
    words: set[str] = set(_TITLES[language])
    for names in _SECTION_HEADINGS.values():
        words.update(names[language])
    for names in _PATIENT_LABELS.values():
        words.update(names[language])
    folded = {_fold(word) for word in words}
    folded.update(f"{word}:" for word in tuple(folded))
    return frozenset(folded)


def _cue_lexicon(language: Language) -> tuple[tuple[str, bool], ...]:
    """Return one language's cues, longest first, with their uncertainty flag."""
    cues = [
        *(
            (cue, False)
            for cue, cue_language in _NEGATION_CUES
            if cue_language is language
        ),
        *(
            (cue, True)
            for cue, cue_language in _UNCERTAINTY_CUES
            if cue_language is language
        ),
    ]
    return tuple(sorted(cues, key=lambda item: len(item[0]), reverse=True))


_HEADING_LOOKUP: Mapping[Language, Mapping[str, str]] = {
    language: _heading_lookup(language) for language in Language
}
_NON_MENTION: Mapping[Language, frozenset[str]] = {
    language: _non_mention(language) for language in Language
}
_CUES: Mapping[Language, tuple[tuple[str, bool], ...]] = {
    language: _cue_lexicon(language) for language in Language
}
_CUE_WORDS: Mapping[Language, frozenset[str]] = {
    language: frozenset(_fold(cue) for cue, _ in cues)
    for language, cues in _CUES.items()
}
_PLACEHOLDER_WORDS: Mapping[Language, frozenset[str]] = {
    language: frozenset(_fold(item) for item in items)
    for language, items in _PLACEHOLDERS.items()
}


def _lines(text: str) -> list[tuple[int, str]]:
    """Split a note into ``(offset, line)`` pairs."""
    pairs: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        pairs.append((offset, line.rstrip("\r\n")))
        offset += len(line)
    return pairs


def _blocks(lines: Sequence[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    """Group lines into blank-line separated blocks."""
    blocks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    for start, line in lines:
        if line.strip():
            current.append((start, line))
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _segments(content: Iterable[tuple[int, str]]) -> list[tuple[int, str]]:
    """Return the bullet segments of one block with absolute start offsets.

    Table-flow degradation collapses bullets into one pipe-separated line, so a
    line is split on ``|``; the first bullet then loses its ``- `` marker. Only
    the heading's own tail may lack the marker: a later line without it is not
    a section item (a table-flowed stale copy lands like that) and is skipped
    rather than read as an extra field.
    """
    result: list[tuple[int, str]] = []
    for position, (start, text) in enumerate(content):
        offset = start
        for piece in text.split("|"):
            piece_start = offset
            offset += len(piece) + 1
            lead = len(piece) - len(piece.lstrip())
            body = piece.strip()
            body_start = piece_start + lead
            if position > 0 and not body.startswith("- "):
                continue
            if body.startswith("- "):
                body = body[2:].lstrip()
                body_start += 2
            if body:
                result.append((body_start, body))
    return result


def _strip_cue(text: str, base: int, language: Language) -> tuple[str, int, Presence]:
    """Strip a leading negation or uncertainty cue from one segment.

    Returns:
        The value text, its start offset and the presence it implies. An
        uncertainty cue leaves the field present: the schema has no flag for
        it, and the harness reports it as an integrity count.
    """
    for cue, uncertain in _CUES[language]:
        if len(text) <= len(cue) or not text[len(cue)].isspace():
            continue
        if text[: len(cue)].casefold() != cue:
            continue
        rest = text[len(cue) :].lstrip()
        return (
            rest,
            base + len(text) - len(rest),
            (Presence.PRESENT if uncertain else Presence.NEGATED),
        )
    return text, base, Presence.PRESENT


def _span(text: str, start: int, end: int) -> EvidenceSpan:
    """Build an evidence span from an absolute range."""
    return EvidenceSpan(text=text[start:end], start=start, end=end)


def _field(
    resource_type: ResourceType,
    field_path: str,
    occurrence_index: int,
    presence: Presence,
    value: str,
    text: str,
    start: int,
    end: int,
) -> ExtractedField:
    """Build one extracted field with its evidence span."""
    return ExtractedField(
        resource_type=resource_type,
        field_path=field_path,
        occurrence_index=occurrence_index,
        presence=presence,
        value=value,
        evidence=_span(text, start, end),
    )


def _iso_date(value: str) -> str:
    """Invert the Spanish date form; ISO and partial dates pass through."""
    match = _ISO_DATE.match(value)
    if match is None:
        return value
    return f"{match['year']}-{int(match['month']):02d}-{int(match['day']):02d}"


def _patient_fields(
    text: str, lines: Sequence[tuple[int, str]], language: Language
) -> list[ExtractedField]:
    """Read the patient header lines the note states."""
    wanted: dict[str, str] = {
        _fold(name): field_path
        for field_path, names in _PATIENT_LABELS.items()
        for name in names[language]
    }
    found: dict[str, ExtractedField] = {}
    for line_start, line in lines:
        match = _LABEL_LINE.match(line)
        if match is None:
            continue
        field_path = wanted.get(_fold(match["label"]))
        if field_path is None or field_path in found:
            continue
        value = match["value"].strip()
        if not value:
            continue
        start = line_start + match.start("value")
        end = start + len(value)
        if field_path == "gender":
            canonical = _GENDERS.get(_fold(value))
            if canonical is None:
                continue
            value = canonical
        elif field_path == "birthDate":
            value = _iso_date(value)
        found[field_path] = _field(
            ResourceType.PATIENT,
            field_path,
            0,
            Presence.PRESENT,
            value,
            text,
            start,
            end,
        )
    return [found[path] for path in _PATIENT_LABELS if path in found]


def _condition_extras(
    segment: str, base: int, language: Language
) -> tuple[
    str,
    int,
    tuple[str, int, int] | None,
    tuple[str, int, int] | None,
]:
    """Split a condition line into mention, status and onset.

    The trailing parenthetical is the rendered extras — ``(activo, desde
    01/04/1990)`` — but a display term may itself end in parentheses
    (``Pulmonary emphysema (disorder)``), so the group only counts as extras
    when it names a clinical status or an onset.

    Returns:
        ``(mention, mention_start, status, onset)`` where each range is
        ``(value, start, end)`` with absolute offsets.
    """
    match = _TRAILING_PAREN.match(segment)
    if match is None:
        return segment.strip(), base, None, None

    extras = match["extras"]
    extras_start = base + match.start("extras")
    status: tuple[str, int, int] | None = None
    onset: tuple[str, int, int] | None = None
    cursor = 0
    for raw in extras.split(","):
        # Advance a cursor instead of extras.find(part): a repeated part string
        # would otherwise resolve to its first occurrence and mis-place spans.
        part = raw.strip()
        part_start = extras_start + cursor + len(raw) - len(raw.lstrip())
        cursor += len(raw) + 1
        if not part:
            continue
        canonical = _CLINICAL_STATUS[language].get(_fold(part))
        if canonical is not None:
            status = (canonical, part_start, part_start + len(part))
            continue
        onset_match = _ONSET.match(part)
        if onset_match is not None:
            date = onset_match["date"]
            date_start = part_start + onset_match.start("date")
            onset = (_iso_date(date), date_start, date_start + len(date))

    if status is None and onset is None:
        return segment.strip(), base, None, None

    mention = match["mention"].rstrip()
    return mention, base, status, onset


def _condition_fields(
    text: str,
    segments: Sequence[tuple[int, str]],
    language: Language,
) -> list[ExtractedField]:
    """Read one diagnosis line per condition mention."""
    fields: list[ExtractedField] = []
    placeholders = _PLACEHOLDER_WORDS[language]
    for index, (start, segment) in enumerate(segments):
        body, body_start, presence = _strip_cue(segment, start, language)
        mention, mention_start, status, onset = _condition_extras(
            body, body_start, language
        )
        if not mention or _fold(mention) in placeholders:
            continue
        fields.append(
            _field(
                ResourceType.CONDITION,
                "code",
                index,
                presence,
                mention,
                text,
                mention_start,
                mention_start + len(mention),
            )
        )
        if status is not None:
            value, start_offset, end_offset = status
            fields.append(
                _field(
                    ResourceType.CONDITION,
                    "clinicalStatus",
                    index,
                    Presence.PRESENT,
                    value,
                    text,
                    start_offset,
                    end_offset,
                )
            )
        if onset is not None:
            value, start_offset, end_offset = onset
            fields.append(
                _field(
                    ResourceType.CONDITION,
                    "onsetDateTime",
                    index,
                    Presence.PRESENT,
                    value,
                    text,
                    start_offset,
                    end_offset,
                )
            )
    return fields


def _allergy_fields(
    text: str,
    segments: Sequence[tuple[int, str]],
    language: Language,
) -> list[ExtractedField]:
    """Read one allergy line per intolerance mention."""
    fields: list[ExtractedField] = []
    placeholders = _PLACEHOLDER_WORDS[language]
    for index, (start, segment) in enumerate(segments):
        body, body_start, presence = _strip_cue(segment, start, language)
        match = _ALLERGY_LINE.match(body)
        if match is not None:
            substance = match["substance"].strip()
            substance_start = body_start + match.start("substance")
            reaction = match["reaction"].strip()
            reaction_start = body_start + match.start("reaction")
        else:
            substance = body.strip()
            substance_start = body_start
            reaction = ""
            reaction_start = body_start
        if not substance or _fold(substance) in placeholders:
            continue
        fields.append(
            _field(
                ResourceType.ALLERGY_INTOLERANCE,
                "code",
                index,
                presence,
                substance,
                text,
                substance_start,
                substance_start + len(substance),
            )
        )
        if reaction:
            fields.append(
                _field(
                    ResourceType.ALLERGY_INTOLERANCE,
                    "reaction.manifestation",
                    index,
                    Presence.PRESENT,
                    reaction,
                    text,
                    reaction_start,
                    reaction_start + len(reaction),
                )
            )
    return fields


def _canonical_timing(match: re.Match[str], kind: str) -> str | None:
    """Build the canonical timing for one matched prose surface."""
    if kind == "hourly":
        period = int(match["period"])
        # "cada 24 h" / "every 24 hours" is the renderer's spelling of a daily
        # dose; the same surface could mean 1/24 h, which the corpus has none of.
        return "1/1 d" if period == 24 else f"1/{period} h"
    if kind == "fixed":
        return _FIXED_TIMINGS.get(match["fixed"].casefold())

    raw_frequency = match.groupdict().get("frequency")
    if raw_frequency is None:
        frequency = 1
    else:
        token = raw_frequency.casefold()
        frequency = _NUMBER_WORDS.get(token)
        if frequency is None:
            try:
                frequency = int(token)
            except ValueError:
                return None

    period_text = match.groupdict().get("period")
    period = 1
    if period_text is not None:
        try:
            period = int(period_text)
        except ValueError:
            return None
    unit = _UNITS.get(_fold(match.groupdict().get("unit") or "d").rstrip("."))
    if unit is None:
        return None
    if frequency == 1 and period == 24 and unit == "h":
        # "every 24 hours" / "cada 24 h" is the renderer's spelling of a daily
        # dose; the same surface could mean 1/24 h, which the corpus has none of.
        return "1/1 d"
    return f"{frequency}/{period} {unit}"


def _split_timing(segment: str, language: Language) -> tuple[str, str, int] | None:
    """Split a rendered timing off the end of a medication line.

    Returns:
        ``(canonical, surface, start)`` or ``None`` when the line does not end
        in a timing this baseline knows. An unknown surface is not guessed: the
        whole line then stays a medication name.
    """
    folded = _fold(segment)
    tail = folded.rsplit(" ", 1)[-1]
    if tail in _FIXED_TIMINGS:
        surface = segment.rsplit(" ", 1)[-1]
        return _FIXED_TIMINGS[tail], surface, len(segment) - len(surface)

    for pattern, kind in _TIMING_PATTERNS[language]:
        match = pattern.search(segment)
        if match is None or match.end() != len(segment):
            continue
        canonical = _canonical_timing(match, kind)
        if canonical is None:
            return None
        return canonical, match.group(0), match.start()
    return None


def _medication_fields(
    text: str,
    segments: Sequence[tuple[int, str]],
    language: Language,
) -> list[ExtractedField]:
    """Read one treatment line per medication request."""
    fields: list[ExtractedField] = []
    placeholders = _PLACEHOLDER_WORDS[language]
    for index, (start, segment) in enumerate(segments):
        if _fold(segment) in placeholders:
            continue

        name_end = len(segment)
        timing = _split_timing(segment, language)
        if timing is not None:
            timing_value, timing_surface, timing_start = timing
            name_end = timing_start
            prefix = segment[:timing_start].rstrip()
            dose_match = _DOSE_TAIL.search(prefix)
            if dose_match is not None:
                dose = dose_match.group(0).strip()
                dose_start = start + dose_match.start()
                name_end = dose_match.start()
                fields.append(
                    _field(
                        ResourceType.MEDICATION_REQUEST,
                        "dosageInstruction.doseAndRate.doseQuantity",
                        index,
                        Presence.PRESENT,
                        dose,
                        text,
                        dose_start,
                        dose_start + len(dose),
                    )
                )
            fields.append(
                _field(
                    ResourceType.MEDICATION_REQUEST,
                    "dosageInstruction.timing",
                    index,
                    Presence.PRESENT,
                    timing_value,
                    text,
                    start + timing_start,
                    start + timing_start + len(timing_surface),
                )
            )

        name = segment[:name_end].rstrip()
        if not name or _fold(name) in placeholders:
            continue
        fields.append(
            _field(
                ResourceType.MEDICATION_REQUEST,
                "medicationCodeableConcept",
                index,
                Presence.PRESENT,
                name,
                text,
                start,
                start + len(name),
            )
        )
    return fields


def _is_template_line(line: str, language: Language) -> bool:
    """Return whether a line starts a new template part, not section content."""
    if _HEADING_LINE.match(line) is not None:
        return True
    return _fold(line) in _NON_MENTION[language]


def _has_condition_extras(segment: str, language: Language) -> bool:
    """Return whether a segment ends in the condition template's extras.

    The renderer prints ``<label> (<status>, desde <date>)`` for every
    condition this corpus states, so the extras are the template's grammar. An
    item without them is not a condition: it is an allergy or medication line
    that leaked across a damaged section boundary.
    """
    _, _, status, onset = _condition_extras(segment, 0, language)
    return status is not None or onset is not None


def _usable(kind: str, segment: str, language: Language) -> bool:
    """Return whether one segment can be a mention of the given section."""
    if _fold(segment) in _NON_MENTION[language]:
        return False
    if _fold(segment) in _CUE_WORDS[language]:
        return False
    if _fold(segment) in _PLACEHOLDER_WORDS[language]:
        return False
    # A condition line must carry the template's extras. No other section may
    # claim one: that is how a condition block whose heading is damaged is kept
    # out of the allergies and medications it leaked into.
    return _has_condition_extras(segment, language) == (kind == "conditions")


def _section_candidates(
    lines: Sequence[tuple[int, str]], language: Language
) -> dict[str, list[list[tuple[int, str]]]]:
    """Collect every occurrence of every section heading and its segments.

    A section can appear more than once (degradation duplicates one) or be
    split by a move, so all occurrences are kept: the caller takes the first
    one that yields a usable mention.
    """
    lookup = _HEADING_LOOKUP[language]
    candidates: dict[str, list[list[tuple[int, str]]]] = {
        kind: [] for kind in _SECTION_KINDS
    }
    for block in _blocks(lines):
        position = 0
        while position < len(block):
            start, line = block[position]
            match = _LABEL_LINE.match(line)
            kind = lookup.get(_fold(match["label"])) if match is not None else None
            if kind is None:
                position += 1
                continue
            end = position + 1
            while end < len(block) and not _is_template_line(block[end][1], language):
                end += 1
            content = [(start + match.start("value"), match["value"])]
            content += block[position + 1 : end]
            segments = _segments(content)
            if end < len(block):
                next_match = _LABEL_LINE.match(block[end][1])
                next_kind = (
                    lookup.get(_fold(next_match["label"]))
                    if next_match is not None
                    else None
                )
                if next_kind is not None and next_kind != kind and segments:
                    # Footnote reorder can leave the next section's last line
                    # above its heading, at the end of this section's content,
                    # and block moves can make two sections adjacent. The
                    # boundary is ambiguous, so the last segment is dropped
                    # rather than guessed: a miss is scored as a miss, an
                    # invented field is not allowed.
                    segments = segments[:-1]
            candidates[kind].append(segments)
            position = end
    return candidates


def _section_fields(
    text: str, lines: Sequence[tuple[int, str]], language: Language
) -> list[ExtractedField]:
    """Read every resource from the first usable block of each section."""
    candidates = _section_candidates(lines, language)
    fields: list[ExtractedField] = []
    for kind in _SECTION_KINDS:
        segments: list[tuple[int, str]] = []
        for candidate in candidates[kind]:
            usable = [
                (start, segment)
                for start, segment in candidate
                if _usable(kind, segment, language)
            ]
            if usable:
                segments = usable
                break
        if kind == "conditions":
            fields += _condition_fields(text, segments, language)
        elif kind == "allergies":
            fields += _allergy_fields(text, segments, language)
        else:
            fields += _medication_fields(text, segments, language)
    return fields


def extract_document(
    document_id: str, language: Language, text: str
) -> DocumentExtraction:
    """Extract one document the way a deterministic regex baseline would.

    Args:
        document_id: Document id the extraction is for.
        language: Language of the note, which selects the template vocabulary.
        text: Clean or degraded note text.

    Returns:
        The extraction. Only fields the note states are returned; an absent
        field is left out, which the harness scores as a report of absence.
    """
    lines = _lines(text)
    fields = _patient_fields(text, lines, language)
    fields += _section_fields(text, lines, language)
    return DocumentExtraction(
        document_id=document_id,
        language=language,
        fields=fields,
    )
