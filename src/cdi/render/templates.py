"""Seeded ES/EN discharge-summary templates.

The renderer reads only the flattened ground truth, never the FHIR resources,
so the note and its labels cannot drift apart. The structure is fixed: patient
header, then the clinical sections. Seeded variation samples the **scaffolding**
-- title, section order and heading wording, abbreviations included -- while
every field value keeps its one canonical form. That split is what lets a
varied corpus stay checkable: FC-05's critical-form guarantee holds for every
seed, and corrupting values is the degradation engine's job (FC-07), not the
renderer's.

Every present field is written through ``_Builder.field``, which records the
exact span it occupies. The renderer then checks its own output: present rows
have a span, absent rows do not, and every present critical field reads the
language's expected form. ``expected_form`` is public so the acceptance tests
and the renderer share one definition of "the expected form".
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

from cdi.extract import (
    EvidenceSpan,
    FieldKey,
    HarmTier,
    Language,
    Presence,
    ResourceType,
)
from cdi.ingest import GroundTruthDocument, GroundTruthField
from cdi.render.medications import medication_display
from cdi.render.model import (
    FieldInstance,
    RenderedField,
    RenderedNote,
    RenderError,
    verify_render,
)
from cdi.render.terms import condition_display


class RenderStyle(StrEnum):
    """How a note lays out its clinical sections."""

    TEMPLATE = "template"
    PROSE = "prose"


@dataclass(frozen=True, slots=True)
class _Lexicon:
    """One language's template wording, canonical by default."""

    title: str
    patient: str
    sex: str
    birth_date: str
    diagnoses: str
    allergies: str
    treatment: str
    since: str
    uncoded_condition: str
    unspecified_medication: str
    unspecified_substance: str


_LEXICONS: dict[Language, _Lexicon] = {
    Language.ES: _Lexicon(
        title="Informe de alta hospitalaria",
        patient="Paciente",
        sex="Sexo",
        birth_date="Fecha de nacimiento",
        diagnoses="Diagnósticos",
        allergies="Alergias",
        treatment="Tratamiento al alta",
        since="desde",
        uncoded_condition="diagnóstico no codificado",
        unspecified_medication="medicamento no especificado",
        unspecified_substance="sustancia no especificada",
    ),
    Language.EN: _Lexicon(
        title="Discharge Summary",
        patient="Patient",
        sex="Sex",
        birth_date="Date of birth",
        diagnoses="Diagnoses",
        allergies="Allergies",
        treatment="Treatment at discharge",
        since="since",
        uncoded_condition="uncoded diagnosis",
        unspecified_medication="unspecified medication",
        unspecified_substance="unspecified substance",
    ),
}

# Wording variants per language. The first option is the canonical form; the
# rest are abbreviations or short headings met in real notes. Sampling touches
# only this scaffolding, never a field value (D26).
_WORDING_VARIANTS: dict[Language, dict[str, tuple[str, ...]]] = {
    Language.ES: {
        "title": (
            "Informe de alta hospitalaria",
            "Informe de alta",
            "Epicrisis de alta",
        ),
        "birth_date": ("Fecha de nacimiento", "Fecha nac.", "F. nacimiento"),
        "diagnoses": ("Diagnósticos", "Diagnósticos principales", "Dx"),
        "allergies": ("Alergias", "Alergias conocidas"),
        "treatment": (
            "Tratamiento al alta",
            "Tto. al alta",
            "Tratamiento al alta hospitalaria",
        ),
        "uncoded_condition": ("diagnóstico no codificado", "dx no codificado"),
        "unspecified_medication": (
            "medicamento no especificado",
            "medicamento no espec.",
        ),
        "unspecified_substance": ("sustancia no especificada", "sustancia no espec."),
    },
    Language.EN: {
        "title": (
            "Discharge Summary",
            "Discharge Report",
            "Hospital Discharge Summary",
        ),
        "birth_date": ("Date of birth", "DOB", "Date of birth (DOB)"),
        "diagnoses": ("Diagnoses", "Principal diagnoses", "Dx"),
        "allergies": ("Allergies", "Known allergies"),
        "treatment": (
            "Treatment at discharge",
            "Discharge treatment",
            "Rx at discharge",
        ),
        "uncoded_condition": ("uncoded diagnosis", "diagnosis uncoded"),
        "unspecified_medication": ("unspecified medication", "medication unspecified"),
        "unspecified_substance": ("unspecified substance", "substance unspecified"),
    },
}

# Probability that a sampled heading uses an abbreviation instead of its
# canonical wording. Most notes keep the full heading; a minority abbreviate.
_ABBREVIATION_RATE = 0.4

# Opening phrases for the free-prose paragraph style. The first option is the
# canonical wording; a seed samples the others. They are scaffolding only: a
# field value keeps the same expected form in every style and seed.
_PROSE_LEADS: dict[Language, dict[str, tuple[str, ...]]] = {
    Language.ES: {
        "conditions": (
            "el paciente presenta",
            "en el informe constan",
            "se identifican",
        ),
        "allergies": (
            "consta alergia a",
            "se registran alergias a",
            "el paciente refiere alergia a",
        ),
        "medications": (
            "se mantiene tratamiento con",
            "el tratamiento al alta incluye",
            "se prescribe",
        ),
    },
    Language.EN: {
        "conditions": (
            "the patient presents",
            "the record lists",
            "the patient has",
        ),
        "allergies": (
            "the record lists allergy to",
            "the patient reports allergy to",
            "allergies include",
        ),
        "medications": (
            "treatment at discharge includes",
            "the patient continues",
            "the patient is prescribed",
        ),
    },
}

# Allowed orders of the three clinical sections. Varying the order stops a
# model from learning "the third block is the treatment list" as a shortcut.
_SECTION_ORDERS: tuple[tuple[str, ...], ...] = (
    ("conditions", "allergies", "medications"),
    ("allergies", "conditions", "medications"),
    ("conditions", "medications", "allergies"),
    ("allergies", "medications", "conditions"),
)


@dataclass(frozen=True, slots=True)
class _Variation:
    """One note's sampled scaffolding: wording, section order and prose leads."""

    lexicon: _Lexicon
    section_order: tuple[str, ...]
    prose_leads: Mapping[str, str]


def _canonical_prose_leads(language: Language) -> dict[str, str]:
    """Return the prose openings used when no seed is given."""
    return {name: options[0] for name, options in _PROSE_LEADS[language].items()}


def _canonical_variation(language: Language) -> _Variation:
    """Return the unsampled template used when no seed is given."""
    return _Variation(
        lexicon=_LEXICONS[language],
        section_order=_SECTION_ORDERS[0],
        prose_leads=_canonical_prose_leads(language),
    )


def _stable_rng(seed: int, document_id: str, language: Language) -> random.Random:
    """Return a generator fixed by seed, record and language.

    Hashing the document id matters: one draw per corpus seed would give every
    document the same template, which is the uniformity this variation exists
    to remove. SHA-256 rather than ``hash()`` because the builtin is salted per
    process and the corpus must not depend on the run.
    """
    digest = hashlib.sha256(f"{seed}:{document_id}:{language.value}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _choose(rng: random.Random, options: tuple[str, ...]) -> str:
    """Return the canonical option, or an abbreviation at the sampling rate."""
    if len(options) == 1 or rng.random() >= _ABBREVIATION_RATE:
        return options[0]
    return options[1 + int(rng.random() * (len(options) - 1))]


def _sample_variation(document_id: str, language: Language, seed: int) -> _Variation:
    """Sample one record's scaffolding from its seed."""
    rng = _stable_rng(seed, document_id, language)
    choices = {
        name: _choose(rng, options)
        for name, options in _WORDING_VARIANTS[language].items()
    }
    order = _SECTION_ORDERS[int(rng.random() * len(_SECTION_ORDERS))]
    leads = {
        name: options[int(rng.random() * len(options))]
        for name, options in _PROSE_LEADS[language].items()
    }
    return _Variation(
        lexicon=replace(_LEXICONS[language], **choices),
        section_order=order,
        prose_leads=leads,
    )


_GENDERS: dict[Language, dict[str, str]] = {
    Language.ES: {
        "male": "hombre",
        "female": "mujer",
        "other": "otro",
        "unknown": "desconocido",
    },
    Language.EN: {
        "male": "male",
        "female": "female",
        "other": "other",
        "unknown": "unknown",
    },
}

_CLINICAL_STATUS: dict[Language, dict[str, str]] = {
    Language.ES: {
        "active": "activo",
        "recurrence": "recurrencia",
        "relapse": "recaída",
        "inactive": "inactivo",
        "remission": "remisión",
        "resolved": "resuelto",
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

_ISO_DATE = re.compile(r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})$")


@dataclass(frozen=True, slots=True)
class _Unit:
    """One UCUM period unit in both languages."""

    es_singular: str
    es_plural: str
    en_singular: str
    en_plural: str


_UNITS: dict[str, _Unit] = {
    "s": _Unit("s", "s", "second", "seconds"),
    "min": _Unit("min", "min", "minute", "minutes"),
    "h": _Unit("h", "h", "hour", "hours"),
    "d": _Unit("día", "días", "day", "days"),
    "wk": _Unit("semana", "semanas", "week", "weeks"),
    "mo": _Unit("mes", "meses", "month", "months"),
    "a": _Unit("año", "años", "year", "years"),
}

_TIMING = re.compile(
    r"^(?P<frequency>\d+)/(?P<period>\d+) (?P<unit>s|min|h|d|wk|mo|a)$"
)

_ES_TIMES_DAILY: dict[int, str] = {
    2: "dos veces al día",
    3: "tres veces al día",
    4: "cuatro veces al día",
}
_EN_TIMES_DAILY: dict[int, str] = {
    2: "twice daily",
    3: "three times daily",
    4: "four times daily",
}


def _verbatim(value: str, language: Language) -> str:
    """Return a value the note states as it stands."""
    return value


def _date(value: str, language: Language) -> str:
    """Render a full date as day/month/year in ES and ISO-8601 in EN."""
    if language is Language.EN:
        return value
    match = _ISO_DATE.fullmatch(value)
    if match is None:
        return value
    return f"{match['day']}/{match['month']}/{match['year']}"


def _gender(value: str, language: Language) -> str:
    """Render the administrative sex as a word."""
    return _GENDERS[language].get(value, value)


def _status(value: str, language: Language) -> str:
    """Render a FHIR clinical status as a word."""
    return _CLINICAL_STATUS[language].get(value, value)


def _every(period: int, unit_code: str, language: Language) -> str:
    """Render "once every period" in the language's prose."""
    unit = _UNITS[unit_code]
    if language is Language.ES:
        word = unit.es_singular if period == 1 else unit.es_plural
        return f"cada {period} {word}"
    word = unit.en_singular if period == 1 else unit.en_plural
    return f"every {period} {word}"


def _times_daily(frequency: int, language: Language) -> str:
    """Render a daily frequency, spelling out the common counts."""
    if language is Language.ES:
        return _ES_TIMES_DAILY.get(frequency, f"{frequency} veces al día")
    return _EN_TIMES_DAILY.get(frequency, f"{frequency} times daily")


def _repeated(frequency: int, period: int, unit_code: str, language: Language) -> str:
    """Render "frequency times every period" for the remaining cases."""
    unit = _UNITS[unit_code]
    if language is Language.ES:
        word = unit.es_singular if period == 1 else unit.es_plural
        return f"{frequency} veces cada {period} {word}"
    word = unit.en_singular if period == 1 else unit.en_plural
    return f"{frequency} times every {period} {word}"


def _timing(value: str, language: Language) -> str:
    """Render canonical timing as language prose, or keep it as stated.

    The canonical form is ``<frequency>/<period> <periodUnit>``. A named
    timing such as ``QD`` has no frequency/period and is left untouched.
    """
    match = _TIMING.fullmatch(value)
    if match is None:
        return value

    frequency = int(match["frequency"])
    period = int(match["period"])
    unit_code = match["unit"]

    if frequency == 1:
        if unit_code == "d" and period == 1:
            return "cada 24 h" if language is Language.ES else "every 24 hours"
        return _every(period, unit_code, language)
    if unit_code == "d" and period == 1:
        return _times_daily(frequency, language)
    return _repeated(frequency, period, unit_code, language)


_Formatter = Callable[[str, Language], str]


def _medication_name(value: str, language: Language) -> str:
    """Render a medication as its Spanish generic name when available."""
    return medication_display(value, language)


_FORMATTERS: dict[FieldKey, _Formatter] = {
    FieldKey(ResourceType.PATIENT, "name"): _verbatim,
    FieldKey(ResourceType.PATIENT, "birthDate"): _date,
    FieldKey(ResourceType.PATIENT, "gender"): _gender,
    FieldKey(ResourceType.CONDITION, "clinicalStatus"): _status,
    FieldKey(ResourceType.CONDITION, "onsetDateTime"): _date,
    FieldKey(
        ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept"
    ): _medication_name,
    FieldKey(
        ResourceType.MEDICATION_REQUEST,
        "dosageInstruction.doseAndRate.doseQuantity",
    ): _verbatim,
    FieldKey(ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing"): _timing,
    FieldKey(ResourceType.ALLERGY_INTOLERANCE, "code"): _verbatim,
    FieldKey(
        ResourceType.ALLERGY_INTOLERANCE,
        "reaction.manifestation",
    ): _verbatim,
}


def _diagnosis(field: GroundTruthField, language: Language) -> str:
    """Render a diagnosis as a label, never as its code (D27)."""
    if field.value is None:
        raise RenderError(f"{field.key} is absent and has no expected form")
    return condition_display(field.value, field.display, language)


def expected_form(field: GroundTruthField, language: Language) -> str:
    """Return the exact text a note uses to state a present field.

    The mapping is language-specific for dates, sex, clinical status and
    timing, and verbatim for names, doses and allergy values. A diagnosis
    code renders as a display term: the code stays metadata, because a code
    printed in the note would be extractable by copying, not by coding (D27).

    Args:
        field: A flattened row.
        language: Language of the note.

    Returns:
        The substring the renderer must write for this field.

    Raises:
        RenderError: If the row is absent, its path has no formatter, or a
            diagnosis has neither a curated nor a stated label.
    """
    if field.presence is not Presence.PRESENT or field.value is None:
        raise RenderError(f"{field.key} is absent and has no expected form")

    if field.key == FieldKey(ResourceType.CONDITION, "code"):
        return _diagnosis(field, language)

    formatter = _FORMATTERS.get(FieldKey(field.resource_type, field.field_path))
    if formatter is None:
        raise RenderError(f"{field.key} has no renderer")
    return formatter(field.value, language)


class _Builder:
    """Accumulate note text while recording one span per stated field."""

    def __init__(self) -> None:
        self._chunks: list[str] = []
        self._length = 0
        self.fields: list[RenderedField] = []

    def write(self, text: str) -> None:
        """Append literal template text."""
        self._chunks.append(text)
        self._length += len(text)

    def line(self, text: str) -> None:
        """Append a line of literal template text."""
        self.write(text)
        self.write("\n")

    def field(self, row: GroundTruthField, text: str) -> None:
        """Append a field value and record the span it occupies."""
        start = self._length
        self.write(text)
        self.fields.append(
            RenderedField(
                resource_type=row.resource_type,
                field_path=row.field_path,
                occurrence_index=row.occurrence_index,
                span=EvidenceSpan(text=text, start=start, end=self._length),
            )
        )

    def text(self) -> str:
        """Return the accumulated note text."""
        return "".join(self._chunks)


def _index(fields: Iterable[GroundTruthField]) -> dict[FieldInstance, GroundTruthField]:
    """Index rows by their identity."""
    return {
        (field.resource_type, field.field_path, field.occurrence_index): field
        for field in fields
    }


def _present(
    rows: dict[FieldInstance, GroundTruthField],
    resource_type: ResourceType,
    field_path: str,
    occurrence_index: int,
) -> GroundTruthField | None:
    """Return a row when it is present, otherwise ``None``."""
    row = rows.get((resource_type, field_path, occurrence_index))
    if row is None or row.presence is not Presence.PRESENT:
        return None
    return row


def _occurrences(
    rows: dict[FieldInstance, GroundTruthField], resource_type: ResourceType
) -> list[int]:
    """Return the resource instance indices, in document order."""
    return sorted({index for (row_type, _, index) in rows if row_type is resource_type})


def _write_value(builder: _Builder, row: GroundTruthField, language: Language) -> None:
    """Write one field value in its expected form."""
    builder.field(row, expected_form(row, language))


def _render_patient(
    builder: _Builder,
    rows: dict[FieldInstance, GroundTruthField],
    lexicon: _Lexicon,
    language: Language,
) -> None:
    """Render the patient header lines that the record states."""
    lines = (
        (lexicon.patient, _present(rows, ResourceType.PATIENT, "name", 0)),
        (lexicon.sex, _present(rows, ResourceType.PATIENT, "gender", 0)),
        (
            lexicon.birth_date,
            _present(rows, ResourceType.PATIENT, "birthDate", 0),
        ),
    )
    wrote = False
    for label, row in lines:
        if row is None:
            continue
        builder.write(f"{label}: ")
        _write_value(builder, row, language)
        builder.write("\n")
        wrote = True
    if wrote:
        builder.line("")


def _render_conditions(
    builder: _Builder,
    rows: dict[FieldInstance, GroundTruthField],
    lexicon: _Lexicon,
    language: Language,
) -> None:
    """Render one diagnosis line per condition that states something."""
    entries: list[
        tuple[
            GroundTruthField | None,
            GroundTruthField | None,
            GroundTruthField | None,
        ]
    ] = []
    for index in _occurrences(rows, ResourceType.CONDITION):
        entry = (
            _present(rows, ResourceType.CONDITION, "code", index),
            _present(rows, ResourceType.CONDITION, "clinicalStatus", index),
            _present(rows, ResourceType.CONDITION, "onsetDateTime", index),
        )
        if any(part is not None for part in entry):
            entries.append(entry)
    if not entries:
        return

    builder.line(f"{lexicon.diagnoses}:")
    for code, status, onset in entries:
        builder.write("- ")
        if code is None:
            builder.write(lexicon.uncoded_condition)
        else:
            _write_value(builder, code, language)

        extras: list[tuple[GroundTruthField, str | None]] = []
        if status is not None:
            extras.append((status, None))
        if onset is not None:
            extras.append((onset, lexicon.since))
        if extras:
            builder.write(" (")
            for position, (row, prefix) in enumerate(extras):
                if position:
                    builder.write(", ")
                if prefix is not None:
                    builder.write(f"{prefix} ")
                _write_value(builder, row, language)
            builder.write(")")
        builder.write("\n")
    builder.line("")


def _render_allergies(
    builder: _Builder,
    rows: dict[FieldInstance, GroundTruthField],
    lexicon: _Lexicon,
    language: Language,
) -> None:
    """Render one allergy line per intolerance that states something."""
    entries: list[tuple[GroundTruthField | None, GroundTruthField | None]] = []
    for index in _occurrences(rows, ResourceType.ALLERGY_INTOLERANCE):
        entry = (
            _present(rows, ResourceType.ALLERGY_INTOLERANCE, "code", index),
            _present(
                rows, ResourceType.ALLERGY_INTOLERANCE, "reaction.manifestation", index
            ),
        )
        if any(part is not None for part in entry):
            entries.append(entry)
    if not entries:
        return

    builder.line(f"{lexicon.allergies}:")
    for code, reaction in entries:
        builder.write("- ")
        if code is None:
            builder.write(lexicon.unspecified_substance)
        else:
            _write_value(builder, code, language)
        if reaction is not None:
            builder.write(": ")
            _write_value(builder, reaction, language)
        builder.write("\n")
    builder.line("")


def _render_medications(
    builder: _Builder,
    rows: dict[FieldInstance, GroundTruthField],
    lexicon: _Lexicon,
    language: Language,
) -> None:
    """Render one treatment line per request that states something."""
    entries: list[
        tuple[
            GroundTruthField | None,
            GroundTruthField | None,
            GroundTruthField | None,
        ]
    ] = []
    for index in _occurrences(rows, ResourceType.MEDICATION_REQUEST):
        entry = (
            _present(
                rows,
                ResourceType.MEDICATION_REQUEST,
                "medicationCodeableConcept",
                index,
            ),
            _present(
                rows,
                ResourceType.MEDICATION_REQUEST,
                "dosageInstruction.doseAndRate.doseQuantity",
                index,
            ),
            _present(
                rows,
                ResourceType.MEDICATION_REQUEST,
                "dosageInstruction.timing",
                index,
            ),
        )
        if any(part is not None for part in entry):
            entries.append(entry)
    if not entries:
        return

    builder.line(f"{lexicon.treatment}:")
    for name, dose, timing in entries:
        builder.write("- ")
        if name is None:
            builder.write(lexicon.unspecified_medication)
        else:
            _write_value(builder, name, language)
        for row in (dose, timing):
            if row is None:
                continue
            builder.write(" ")
            _write_value(builder, row, language)
        builder.write("\n")
    builder.line("")


def _write_condition_prose(
    builder: _Builder,
    code: GroundTruthField | None,
    status: GroundTruthField | None,
    onset: GroundTruthField | None,
    lexicon: _Lexicon,
    language: Language,
) -> None:
    """Write one diagnosis entry inside a prose paragraph."""
    if code is None:
        builder.write(lexicon.uncoded_condition)
    else:
        _write_value(builder, code, language)
    extras: list[tuple[GroundTruthField, str | None]] = []
    if status is not None:
        extras.append((status, None))
    if onset is not None:
        extras.append((onset, lexicon.since))
    if not extras:
        return
    builder.write(" (")
    for position, (row, prefix) in enumerate(extras):
        if position:
            builder.write(", ")
        if prefix is not None:
            builder.write(f"{prefix} ")
        _write_value(builder, row, language)
    builder.write(")")


def _prose_separator(
    builder: _Builder, position: int, total: int, language: Language
) -> None:
    """Write the joining punctuation between two prose list items."""
    if position == 0:
        return
    if position == total - 1:
        builder.write(" y " if language is Language.ES else " and ")
    else:
        builder.write(", ")


def _render_patient_prose(
    builder: _Builder,
    rows: dict[FieldInstance, GroundTruthField],
    lexicon: _Lexicon,
    language: Language,
) -> None:
    """Render the patient header as one paragraph of short sentences."""
    entries = [
        (label, row)
        for label, row in (
            (lexicon.patient, _present(rows, ResourceType.PATIENT, "name", 0)),
            (lexicon.sex, _present(rows, ResourceType.PATIENT, "gender", 0)),
            (
                lexicon.birth_date,
                _present(rows, ResourceType.PATIENT, "birthDate", 0),
            ),
        )
        if row is not None
    ]
    if not entries:
        return
    for position, (label, row) in enumerate(entries):
        builder.write(f"{label}: ")
        _write_value(builder, row, language)
        builder.write(". " if position < len(entries) - 1 else ".\n")
    builder.line("")


def _render_conditions_prose(
    builder: _Builder,
    rows: dict[FieldInstance, GroundTruthField],
    lexicon: _Lexicon,
    language: Language,
    lead: str,
) -> None:
    """Render the diagnoses as one prose paragraph, never bullets."""
    entries: list[
        tuple[
            GroundTruthField | None,
            GroundTruthField | None,
            GroundTruthField | None,
        ]
    ] = []
    for index in _occurrences(rows, ResourceType.CONDITION):
        entry = (
            _present(rows, ResourceType.CONDITION, "code", index),
            _present(rows, ResourceType.CONDITION, "clinicalStatus", index),
            _present(rows, ResourceType.CONDITION, "onsetDateTime", index),
        )
        if any(part is not None for part in entry):
            entries.append(entry)
    if not entries:
        return

    builder.write(f"{lexicon.diagnoses}: {lead} ")
    for position, (code, status, onset) in enumerate(entries):
        _prose_separator(builder, position, len(entries), language)
        _write_condition_prose(builder, code, status, onset, lexicon, language)
    builder.write(".\n")
    builder.line("")


def _render_allergies_prose(
    builder: _Builder,
    rows: dict[FieldInstance, GroundTruthField],
    lexicon: _Lexicon,
    language: Language,
    lead: str,
) -> None:
    """Render allergies as one prose paragraph."""
    entries: list[tuple[GroundTruthField | None, GroundTruthField | None]] = []
    for index in _occurrences(rows, ResourceType.ALLERGY_INTOLERANCE):
        entry = (
            _present(rows, ResourceType.ALLERGY_INTOLERANCE, "code", index),
            _present(
                rows, ResourceType.ALLERGY_INTOLERANCE, "reaction.manifestation", index
            ),
        )
        if any(part is not None for part in entry):
            entries.append(entry)
    if not entries:
        return

    builder.write(f"{lexicon.allergies}: {lead} ")
    for position, (code, reaction) in enumerate(entries):
        _prose_separator(builder, position, len(entries), language)
        if code is None:
            builder.write(lexicon.unspecified_substance)
        else:
            _write_value(builder, code, language)
        if reaction is not None:
            builder.write(": ")
            _write_value(builder, reaction, language)
    builder.write(".\n")
    builder.line("")


def _render_medications_prose(
    builder: _Builder,
    rows: dict[FieldInstance, GroundTruthField],
    lexicon: _Lexicon,
    language: Language,
    lead: str,
) -> None:
    """Render the discharge treatment as one prose paragraph."""
    entries: list[
        tuple[
            GroundTruthField | None,
            GroundTruthField | None,
            GroundTruthField | None,
        ]
    ] = []
    for index in _occurrences(rows, ResourceType.MEDICATION_REQUEST):
        entry = (
            _present(
                rows,
                ResourceType.MEDICATION_REQUEST,
                "medicationCodeableConcept",
                index,
            ),
            _present(
                rows,
                ResourceType.MEDICATION_REQUEST,
                "dosageInstruction.doseAndRate.doseQuantity",
                index,
            ),
            _present(
                rows,
                ResourceType.MEDICATION_REQUEST,
                "dosageInstruction.timing",
                index,
            ),
        )
        if any(part is not None for part in entry):
            entries.append(entry)
    if not entries:
        return

    builder.write(f"{lexicon.treatment}: {lead} ")
    for position, (name, dose, timing) in enumerate(entries):
        if position:
            builder.write("; ")
        if name is None:
            builder.write(lexicon.unspecified_medication)
        else:
            _write_value(builder, name, language)
        for row in (dose, timing):
            if row is None:
                continue
            builder.write(" ")
            _write_value(builder, row, language)
    builder.write(".\n")
    builder.line("")


_ProseSectionRenderer = Callable[
    [_Builder, dict[FieldInstance, GroundTruthField], _Lexicon, Language, str], None
]

_PROSE_SECTION_RENDERERS: dict[str, _ProseSectionRenderer] = {
    "conditions": _render_conditions_prose,
    "allergies": _render_allergies_prose,
    "medications": _render_medications_prose,
}

_SectionRenderer = Callable[
    [_Builder, dict[FieldInstance, GroundTruthField], _Lexicon, Language], None
]

_SECTION_RENDERERS: dict[str, _SectionRenderer] = {
    "conditions": _render_conditions,
    "allergies": _render_allergies,
    "medications": _render_medications,
}


def render_document(
    document: GroundTruthDocument,
    language: Language,
    seed: int | None = None,
    *,
    style: RenderStyle | str = RenderStyle.TEMPLATE,
) -> RenderedNote:
    """Render one flattened record into a discharge summary.

    Args:
        document: Ground-truth rows of one record.
        language: Template language, Spanish or English.
        seed: Variation seed. An integer samples the scaffolding (title,
            heading wording and abbreviations, section order, prose openings)
            deterministically for this record; ``None`` renders the canonical
            template. Field values never depend on the seed, so the ground
            truth is identical across seeds and styles.
        style: ``template`` writes the original bullet-line sections;
            ``prose`` writes free-prose paragraphs with sentence punctuation.

    Returns:
        The note text plus one span per present field.

    Raises:
        RenderError: If the output does not carry a present field exactly, or
            a present critical field is not in its expected form.
        ValueError: If ``style`` is not a supported render style.
    """
    try:
        render_style = RenderStyle(style)
    except ValueError as exc:
        raise ValueError(f"unknown render style: {style!r}") from exc
    variation = (
        _canonical_variation(language)
        if seed is None
        else _sample_variation(document.document_id, language, seed)
    )
    lexicon = variation.lexicon
    rows = _index(document.fields)
    builder = _Builder()

    builder.line(lexicon.title)
    builder.line("")
    if render_style is RenderStyle.PROSE:
        _render_patient_prose(builder, rows, lexicon, language)
        for section in variation.section_order:
            _PROSE_SECTION_RENDERERS[section](
                builder,
                rows,
                lexicon,
                language,
                variation.prose_leads[section],
            )
    else:
        _render_patient(builder, rows, lexicon, language)
        for section in variation.section_order:
            _SECTION_RENDERERS[section](builder, rows, lexicon, language)

    note = RenderedNote(
        document_id=document.document_id,
        language=language,
        seed=seed,
        text=builder.text(),
        fields=builder.fields,
    )
    verify_render(note, document)
    verify_critical_fields(note, document, language)
    return note


def verify_critical_fields(
    note: RenderedNote,
    document: GroundTruthDocument,
    language: Language,
) -> None:
    """Prove every present critical field appears in its expected form.

    This is the FC-05 acceptance check: for every present critical row, the
    note must carry a span whose text is exactly ``expected_form``, the span
    must sit at its recorded offsets, and the text must contain it.

    Args:
        note: The rendered note to check.
        document: The flattened rows the note was rendered from.
        language: Language the note was rendered in.

    Raises:
        RenderError: If a critical field is missing or reads differently.
    """
    rendered = note.field_index()
    for row in document.fields:
        if row.presence is not Presence.PRESENT:
            continue
        if row.tier is not HarmTier.CRITICAL:
            continue

        key = (row.resource_type, row.field_path, row.occurrence_index)
        entry = rendered.get(key)
        if entry is None:
            raise RenderError(f"critical field {key} is missing from the note")

        expected = expected_form(row, language)
        if entry.span.text != expected:
            raise RenderError(
                f"critical field {key} reads {entry.span.text!r}, expected {expected!r}"
            )
        if note.text[entry.span.start : entry.span.end] != expected:
            raise RenderError(f"critical field {key} is not at its recorded span")
        if expected not in note.text:
            raise RenderError(f"critical field {key} does not appear in the note")
