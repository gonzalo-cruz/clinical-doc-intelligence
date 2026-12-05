"""Word lists, cue families and decoy values for the degradation engine.

The tables are code, like the renderer's variants: changing them changes what a
fixed seed produces, so it is a corpus-version bump (D26). They are deliberately
small and auditable. Abbreviations and shorthand are the ones a Spanish or
English discharge summary plausibly uses; code-switch pairs are the same term in
the other language; decoys are clinically different values used to build a
stale-copy contradiction.

Matching is case-insensitive and operates inside one rendered field span, so a
label such as ``hipertensión arterial esencial`` can become ``HTA`` without
touching the rest of the note.
"""

from __future__ import annotations

import random
import re
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Final

from clinical_degradations.model import TransformKind
from clinical_degradations.types import FieldKey, Language, ResourceType

Path = FieldKey

CONDITION_CODE: Final[Path] = Path(ResourceType.CONDITION, "code")
CONDITION_STATUS: Final[Path] = Path(ResourceType.CONDITION, "clinicalStatus")
ALLERGY_CODE: Final[Path] = Path(ResourceType.ALLERGY_INTOLERANCE, "code")
MEDICATION_NAME: Final[Path] = Path(
    ResourceType.MEDICATION_REQUEST, "medicationCodeableConcept"
)
MEDICATION_DOSE: Final[Path] = Path(
    ResourceType.MEDICATION_REQUEST, "dosageInstruction.doseAndRate.doseQuantity"
)
MEDICATION_TIMING: Final[Path] = Path(
    ResourceType.MEDICATION_REQUEST, "dosageInstruction.timing"
)

LEXICAL_PATHS: Final[frozenset[Path]] = frozenset(
    {CONDITION_CODE, ALLERGY_CODE, MEDICATION_TIMING}
)
NEGATION_PATHS: Final[frozenset[Path]] = frozenset({CONDITION_CODE, ALLERGY_CODE})
CONFLICT_PATHS: Final[frozenset[Path]] = frozenset(
    {
        CONDITION_CODE,
        CONDITION_STATUS,
        ALLERGY_CODE,
        MEDICATION_NAME,
        MEDICATION_DOSE,
        MEDICATION_TIMING,
    }
)

ABBREVIATIONS: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "hipertensión arterial esencial": "HTA",
        "essential (primary) hypertension": "HTA",
        "essential hypertension": "HTA",
        "diabetes mellitus tipo 2": "DM2",
        "type 2 diabetes mellitus": "DM2",
        "insuficiencia cardíaca": "IC",
        "heart failure": "IC",
        "enfermedad pulmonar obstructiva crónica": "EPOC",
        "chronic obstructive pulmonary disease": "EPOC",
        "fibrilación auricular": "FA",
        "atrial fibrillation": "FA",
        "enfermedad renal crónica": "ERC",
        "chronic kidney disease": "ERC",
        "accidente cerebrovascular": "ACV",
        "cerebrovascular accident": "ACV",
        "amoxicilina": "amox.",
        "amoxicillin": "amox.",
        "penicilina": "penic.",
        "penicillin": "penic.",
    }
)

SHORTHAND: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "cada 24 h": "c/24h",
        "cada 12 h": "c/12h",
        "cada 8 h": "c/8h",
        "cada 6 h": "c/6h",
        "dos veces al día": "2 v/d",
        "tres veces al día": "3 v/d",
        "cuatro veces al día": "4 v/d",
        "every 24 hours": "q24h",
        "every 12 hours": "q12h",
        "every 8 hours": "q8h",
        "every 6 hours": "q6h",
        "twice daily": "BID",
        "three times daily": "TID",
        "four times daily": "QID",
    }
)

_CODE_SWITCH: Final[MappingProxyType[Language, MappingProxyType[str, str]]] = (
    MappingProxyType(
        {
            Language.ES: MappingProxyType(
                {
                    "hipertensión arterial esencial": "essential hypertension",
                    "diabetes mellitus tipo 2": "type 2 diabetes mellitus",
                    "insuficiencia cardíaca": "heart failure",
                    "enfermedad pulmonar obstructiva crónica": (
                        "chronic obstructive pulmonary disease"
                    ),
                    "fibrilación auricular": "atrial fibrillation",
                    "enfermedad renal crónica": "chronic kidney disease",
                    "asma": "asthma",
                    "amoxicilina": "amoxicillin",
                    "penicilina": "penicillin",
                }
            ),
            Language.EN: MappingProxyType(
                {
                    "essential (primary) hypertension": (
                        "hipertensión arterial esencial"
                    ),
                    "essential hypertension": "hipertensión arterial esencial",
                    "type 2 diabetes mellitus": "diabetes mellitus tipo 2",
                    "heart failure": "insuficiencia cardíaca",
                    "chronic obstructive pulmonary disease": (
                        "enfermedad pulmonar obstructiva crónica"
                    ),
                    "atrial fibrillation": "fibrilación auricular",
                    "chronic kidney disease": "enfermedad renal crónica",
                    "asthma": "asma",
                    "amoxicillin": "amoxicilina",
                    "penicillin": "penicilina",
                }
            ),
        }
    )
)

NEGATION_CUES: Final[MappingProxyType[Language, tuple[str, ...]]] = MappingProxyType(
    {
        Language.ES: ("niega", "no presenta", "sin", "no constatar"),
        Language.EN: ("denies", "no evidence of", "without", "cannot confirm"),
    }
)

UNCERTAINTY_CUES: Final[MappingProxyType[Language, tuple[str, ...]]] = MappingProxyType(
    {
        Language.ES: ("posible", "probable", "descartar", "no descartado"),
        Language.EN: ("possible", "probable", "rule out", "not excluded"),
    }
)

_DECOYS: Final[MappingProxyType[Language, MappingProxyType[Path, tuple[str, ...]]]] = (
    MappingProxyType(
        {
            Language.ES: MappingProxyType(
                {
                    CONDITION_CODE: (
                        "asma",
                        "hipertensión arterial esencial",
                        "diabetes mellitus tipo 2",
                        "insuficiencia cardíaca",
                    ),
                    ALLERGY_CODE: ("penicilina", "latex", "sulfamidas"),
                    MEDICATION_NAME: ("paracetamol", "ibuprofeno", "omeprazol"),
                }
            ),
            Language.EN: MappingProxyType(
                {
                    CONDITION_CODE: (
                        "asthma",
                        "essential hypertension",
                        "type 2 diabetes mellitus",
                        "heart failure",
                    ),
                    ALLERGY_CODE: ("penicillin", "latex", "sulfonamides"),
                    MEDICATION_NAME: ("paracetamol", "ibuprofen", "omeprazole"),
                }
            ),
        }
    )
)

_TIMING_CONFLICTS: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "cada 24 h": "cada 12 h",
        "cada 12 h": "cada 8 h",
        "cada 8 h": "cada 6 h",
        "c/24h": "c/12h",
        "c/12h": "c/8h",
        "c/8h": "c/6h",
        "dos veces al día": "tres veces al día",
        "tres veces al día": "cuatro veces al día",
        "2 v/d": "3 v/d",
        "3 v/d": "4 v/d",
        "every 24 hours": "every 12 hours",
        "every 12 hours": "every 8 hours",
        "every 8 hours": "every 6 hours",
        "q24h": "q12h",
        "q12h": "q8h",
        "q8h": "q6h",
        "twice daily": "three times daily",
        "three times daily": "four times daily",
        "BID": "TID",
        "TID": "QID",
    }
)

_STATUS_CONFLICTS: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "activo": "resuelto",
        "resuelto": "activo",
        "active": "resolved",
        "resolved": "active",
    }
)

# Surfaces that name the same clinical concept. A contradictory copy must not
# be a translation or an abbreviation of the value it is supposed to contradict
# (D32): "asthma" and "asma" are the same diagnosis, not a conflict.
_CONCEPT_ALIASES: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "hipertensión arterial esencial": "hypertension",
        "essential hypertension": "hypertension",
        "essential (primary) hypertension": "hypertension",
        "hypertension": "hypertension",
        "hipertensión": "hypertension",
        "hta": "hypertension",
        "diabetes mellitus tipo 2": "type_2_diabetes",
        "type 2 diabetes mellitus": "type_2_diabetes",
        "dm2": "type_2_diabetes",
        "asma": "asthma",
        "asthma": "asthma",
        "insuficiencia cardíaca": "heart_failure",
        "heart failure": "heart_failure",
        "ic": "heart_failure",
        "enfermedad pulmonar obstructiva crónica": "copd",
        "chronic obstructive pulmonary disease": "copd",
        "epoc": "copd",
        "fibrilación auricular": "atrial_fibrillation",
        "atrial fibrillation": "atrial_fibrillation",
        "fa": "atrial_fibrillation",
        "enfermedad renal crónica": "chronic_kidney_disease",
        "chronic kidney disease": "chronic_kidney_disease",
        "erc": "chronic_kidney_disease",
        "amoxicilina": "amoxicillin",
        "amoxicillin": "amoxicillin",
        "amox.": "amoxicillin",
        "penicilina": "penicillin",
        "penicillin": "penicillin",
        "penic.": "penicillin",
        "latex": "latex",
        "sulfamidas": "sulfonamides",
        "sulfametoxazol": "sulfonamides",
        "sulfamethoxazole": "sulfonamides",
        "co-trimoxazole": "sulfonamides",
        "cotrimoxazole": "sulfonamides",
        "sulfonamide": "sulfonamides",
        "sulfonamides": "sulfonamides",
        "paracetamol": "paracetamol",
        "acetaminophen": "paracetamol",
        "ibuprofeno": "ibuprofen",
        "ibuprofen": "ibuprofen",
        "omeprazol": "omeprazole",
        "omeprazole": "omeprazole",
    }
)

_ALIASES_LONGEST_FIRST: Final[tuple[str, ...]] = tuple(
    sorted(_CONCEPT_ALIASES, key=len, reverse=True)
)

# One-to-one character confusions a low-contrast, slightly skewed scan
# produces. They target the fields the evaluation design says capture bites:
# codes, doses and dates. Every confusion keeps the string length, so a field
# span never has to be recomputed for a different character count.
OCR_CONFUSIONS: Final[MappingProxyType[str, tuple[str, ...]]] = MappingProxyType(
    {
        "0": ("O", "Q", "6"),
        "1": ("l", "I", "7"),
        "2": ("Z",),
        "3": ("B", "8"),
        "4": ("A",),
        "5": ("S", "6"),
        "6": ("G", "5"),
        "7": ("T", "1"),
        "8": ("B", "3"),
        "9": ("g", "4"),
        "O": ("0",),
        "S": ("5",),
        "B": ("8",),
        "Z": ("2",),
        "l": ("1",),
        "I": ("1",),
        "g": ("9",),
    }
)


def _concepts(surface: str) -> frozenset[str]:
    """Return every clinical concept the surface names.

    Surfaces in the corpus are often qualified or combined — ``Asthma
    (disorder)``, ``Penicillin V``, ``Acetaminophen 325 MG Oral Tablet``,
    ``Asthma with essential hypertension`` — so every alias that appears as a
    token counts, not only the longest one. A decoy is a real contradiction
    only when it shares no concept with the authoritative value.
    """
    normalised = " ".join(surface.strip().casefold().split())
    concepts = {normalised}
    for alias in _ALIASES_LONGEST_FIRST:
        if _contains_token(normalised, alias):
            concepts.add(_CONCEPT_ALIASES[alias])
    return frozenset(concepts)


def _contains_token(haystack: str, needle: str) -> bool:
    """Return whether ``needle`` occurs in ``haystack`` between token boundaries."""
    position = haystack.find(needle)
    while position != -1:
        end = position + len(needle)
        before = haystack[position - 1] if position else ""
        after = haystack[end] if end < len(haystack) else ""
        if not before.isalnum() and not after.isalnum():
            return True
        position = haystack.find(needle, position + 1)
    return False


def lexical_choice(
    surface: str, language: Language, rng: random.Random
) -> tuple[TransformKind, int, int, str] | None:
    """Pick one lexical rewrite that applies inside a field's surface text.

    Args:
        surface: The field's span text.
        language: Note language. It decides which direction a code-switch
            takes: a Spanish note borrows the English term and vice versa.
        rng: Generator for choosing among applicable rewrites.

    Returns:
        ``(kind, start, end, replacement)`` with offsets relative to
        ``surface``, or ``None`` when no table entry matches.
    """
    matches: list[tuple[TransformKind, int, int, str]] = []

    def add(kind: TransformKind, table: MappingProxyType[str, str]) -> None:
        for source, target in table.items():
            # Search the original string: casefold() can change length
            # ("Straße" -> "strasse") and would shift the offsets.
            match = re.search(re.escape(source), surface, flags=re.IGNORECASE)
            if match is not None:
                matches.append((kind, match.start(), match.end(), target))

    add(TransformKind.ABBREVIATION, ABBREVIATIONS)
    add(TransformKind.SHORTHAND, SHORTHAND)
    add(TransformKind.CODE_SWITCH, _CODE_SWITCH[language])
    if not matches:
        return None

    # Prefer the longest match so "essential (primary) hypertension" is not
    # rewritten through its shorter substring. Ties are broken by the draw.
    longest = max(item[2] - item[1] for item in matches)
    candidates = [item for item in matches if item[2] - item[1] == longest]
    return rng.choice(candidates)


def conflict_value(key: Path, current: str, language: Language) -> str | None:
    """Return a clinically different value for a stale-copy contradiction.

    Args:
        key: Catalogue identity of the field.
        current: The authoritative value as the note states it.
        language: Note language, used for decoys.

    Returns:
        A value naming a different concept, or ``None`` when no real
        contradiction can be produced. A translation, abbreviation or
        annotation of the same value is never returned: it would set
        ``conflict_present`` without contradicting anything.
    """
    if key in {CONDITION_CODE, ALLERGY_CODE, MEDICATION_NAME}:
        decoys = _DECOYS[language].get(key, ())
        current_concepts = _concepts(current)
        for decoy in decoys:
            if _concepts(decoy).isdisjoint(current_concepts):
                return decoy
        return None

    if key == MEDICATION_TIMING:
        mapped = _TIMING_CONFLICTS.get(current)
        return mapped if mapped != current else None

    if key == MEDICATION_DOSE:
        return _double_dose(current)

    if key == CONDITION_STATUS:
        mapped = _STATUS_CONFLICTS.get(current.casefold())
        return mapped if mapped != current else None

    return None


def _double_dose(current: str) -> str | None:
    """Return a dose with twice the stated amount, or ``None`` if impossible."""
    number, _, rest = current.partition(" ")
    if not rest:
        return None
    try:
        doubled = Decimal(number.replace(",", ".")) * 2
    except InvalidOperation:
        return None
    if not doubled.is_finite() or doubled <= 0:
        return None
    text = (
        str(int(doubled))
        if doubled == doubled.to_integral()
        else format(doubled.normalize(), "f")
    )
    candidate = f"{text} {rest}"
    return candidate if candidate != current else None
