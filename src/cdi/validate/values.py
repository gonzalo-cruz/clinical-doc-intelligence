"""Parse canonical field values into the types the FHIR resources need.

The extraction schema holds every value as a canonical string (D23, D24).
That shape is right for a model to produce and for the evaluator to compare,
but a FHIR resource cannot carry ``"5 mg"`` as a quantity or ``"2015-03"`` as a
``date`` element without help. This module is the single translation point and
the single place that decides a string does not meet the contract.

Failures are :class:`FieldValueError` messages written for the model, not for
a developer: self-correction (FE-05) feeds them back, so each one names the
expected form and an example instead of restating a regular expression.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

CLINICAL_STATUSES: tuple[str, ...] = (
    "active",
    "recurrence",
    "relapse",
    "inactive",
    "remission",
    "resolved",
)
ADMINISTRATIVE_SEXES: tuple[str, ...] = ("female", "male", "other", "unknown")
PERIOD_UNITS: tuple[str, ...] = ("s", "min", "h", "d", "wk", "mo", "a")

# Named timings a record (or the benchmark's flattening) may state instead of a
# frequency/period. Rendered prose ("cada 24 h") is not one of them: the
# extractor is prompted for the canonical form, and accepting any text would
# make the timing check toothless.
NAMED_TIMING_CODES: frozenset[str] = frozenset(
    {
        "AM",
        "BID",
        "EVE",
        "MORN",
        "NIGHT",
        "PM",
        "PRN",
        "QAM",
        "QD",
        "QHS",
        "QID",
        "QPM",
        "STAT",
        "TID",
    }
)

UCUM_SYSTEM = "http://unitsofmeasure.org"
CONDITION_CLINICAL_SYSTEM = "http://terminology.hl7.org/CodeSystem/condition-clinical"

_ISO_DATE = re.compile(r"^(?P<year>\d{4})(?:-(?P<month>\d{2})(?:-(?P<day>\d{2}))?)?$")
# The unit is a free-text token: flattening falls back to the UCUM code, which
# can be "[IU]" or "10^9/L", so only whitespace separates it from the amount.
_DOSE = re.compile(r"^(?P<value>\d+(?:\.\d+)?)(?: (?P<unit>\S+))?$")
_TIMING = re.compile(r"^(?P<frequency>\d+)(?:/(?P<period>\d+))? (?P<unit>[a-z]+)$")
_NAMED_TIMING = re.compile(r"^Q(?P<hours>[1-9]\d?)H$", re.IGNORECASE)

# Units whose canonical spelling differs from their UCUM code. A unit outside
# this table is left as free text on the Quantity, which FHIR allows, instead
# of guessing a code for it.
_UCUM_CODES: dict[str, str] = {
    "mg": "mg",
    "g": "g",
    "mcg": "ug",
    # Both micro signs casefold to U+03BC, so that is the dictionary key.
    "μg": "ug",
    "ug": "ug",
    "[iu]": "[IU]",
    "ml": "mL",
    "l": "L",
    "ui": "[IU]",
    "iu": "[IU]",
    "mmol": "mmol",
    "meq": "meq",
    "%": "%",
}


class FieldValueError(ValueError):
    """A canonical value does not meet its field's contract."""


def parse_date(value: str) -> date | str:
    """Parse a canonical ISO 8601 date, keeping the stated precision.

    Full dates become ``date`` objects; partial dates (``2015``, ``2015-03``)
    stay strings because FHIR ``date`` allows them and ``date`` cannot carry a
    partial value.

    Args:
        value: Canonical date: ``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``.

    Returns:
        A ``date`` for full precision, otherwise the validated string.

    Raises:
        FieldValueError: If the value is not ISO 8601 or not a real date.
    """
    match = _ISO_DATE.fullmatch(value)
    if match is None:
        raise FieldValueError(
            f"'{value}' is not an ISO 8601 date; expected YYYY, YYYY-MM or "
            "YYYY-MM-DD (for example 1962-03-14)"
        )
    year = int(match["year"])
    if year < 1:
        raise FieldValueError(f"'{value}' is not a calendar date; years start at 1")
    month = match["month"]
    if month is None:
        return value
    month_number = int(month)
    if not 1 <= month_number <= 12:
        raise FieldValueError(f"'{value}' has month {month_number}; months run 1-12")
    day = match["day"]
    if day is None:
        return value
    try:
        return date(year, month_number, int(day))
    except ValueError:
        raise FieldValueError(f"'{value}' is not a calendar date") from None


def parse_gender(value: str) -> str:
    """Validate a FHIR administrative sex.

    Args:
        value: Canonical gender code.

    Returns:
        The code unchanged.

    Raises:
        FieldValueError: If the value is not one of the allowed codes.
    """
    if value not in ADMINISTRATIVE_SEXES:
        allowed = ", ".join(ADMINISTRATIVE_SEXES)
        raise FieldValueError(
            f"'{value}' is not a FHIR administrative sex; expected one of {allowed}"
        )
    return value


def parse_clinical_status(value: str) -> str:
    """Validate a Condition clinical status code.

    Args:
        value: Canonical ``condition-clinical`` code.

    Returns:
        The code unchanged.

    Raises:
        FieldValueError: If the value is not one of the allowed codes.
    """
    if value not in CLINICAL_STATUSES:
        allowed = ", ".join(CLINICAL_STATUSES)
        raise FieldValueError(
            f"'{value}' is not a FHIR clinical status; expected one of {allowed}"
        )
    return value


def parse_dose(value: str) -> tuple[Decimal, str | None]:
    """Parse a canonical dose into an amount and an optional unit.

    Args:
        value: Canonical dose: a positive number and an optional unit, such as
            ``5 mg`` or a bare ``1`` when the note gives no unit.

    Returns:
        The amount and the unit as stated, or ``None`` when the dose has none.

    Raises:
        FieldValueError: If the value is not in the canonical dose form or the
            amount is not positive.
    """
    match = _DOSE.fullmatch(value)
    if match is None:
        raise FieldValueError(
            f"'{value}' is not a dose; expected '<number> <unit>' such as "
            "'5 mg', or a bare number"
        )
    amount = Decimal(match["value"])
    if amount <= 0:
        raise FieldValueError(f"'{value}' is not a dose; the amount must be positive")
    return amount, match["unit"]


def parse_timing(value: str) -> tuple[int, int | None, str] | str:
    """Parse canonical timing into a repeat, or recognise a named timing.

    Args:
        value: Canonical timing, ``<frequency>/<period> <periodUnit>`` such as
            ``1/1 d``. A missing period is allowed, matching the flattening
            canonicaliser that omits it when the record has none. A named
            timing such as ``QD`` or ``Q8H`` is also canonical: flattening
            keeps a stated timing code as it is (D25).

    Returns:
        Frequency, period (``None`` when absent) and the FHIR period unit; or
        the named timing exactly as stated.

    Raises:
        FieldValueError: If the value is neither a canonical repeat nor a named
            timing this project recognises.
    """
    match = _TIMING.fullmatch(value)
    if match is None:
        if _is_named_timing(value):
            return value
        allowed = ", ".join(PERIOD_UNITS)
        raise FieldValueError(
            f"'{value}' is not canonical timing; expected "
            f"'<frequency>/<period> <periodUnit>' such as '1/1 d', with a unit "
            f"from {allowed}"
        )
    frequency = int(match["frequency"])
    period = int(match["period"]) if match["period"] is not None else None
    unit = match["unit"]
    if unit not in PERIOD_UNITS:
        allowed = ", ".join(PERIOD_UNITS)
        raise FieldValueError(
            f"'{value}' uses period unit '{unit}'; expected one of {allowed}"
        )
    if frequency < 1:
        raise FieldValueError(
            f"'{value}' is not canonical timing; frequency must be at least 1"
        )
    if period is not None and period < 1:
        raise FieldValueError(
            f"'{value}' is not canonical timing; period must be at least 1"
        )
    return frequency, period, unit


def _is_named_timing(value: str) -> bool:
    """Return whether a value is a timing abbreviation this project accepts."""
    if value.upper() in NAMED_TIMING_CODES:
        return True
    return _NAMED_TIMING.fullmatch(value) is not None


def ucum_code(unit: str) -> str | None:
    """Return the UCUM code for a stated unit, when the unit is known.

    Args:
        unit: Unit exactly as the canonical dose states it, e.g. ``mg``.

    Returns:
        The UCUM code, or ``None`` for a unit this project does not map. FHIR
        permits a free-text unit, so an unknown unit is not an error.
    """
    return _UCUM_CODES.get(unit.casefold())
