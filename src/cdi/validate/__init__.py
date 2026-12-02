"""Validation: a field extraction becomes a checked FHIR record (FE-04/05).

Public surface of ``cdi.validate``. Call :func:`validate_extraction` on a
:class:`~cdi.extract.fields.DocumentExtraction`; it raises
:class:`ClinicalValidationError` naming every offending field and the reason,
or returns a validated :class:`~cdi.extract.resources.ClinicalRecord`. Call
:func:`extract_with_correction` to run extraction, validation and the bounded
retry loop in one step.
"""

from cdi.validate.record import (
    ClinicalValidationError,
    FieldIssue,
    validate_extraction,
)
from cdi.validate.repair import (
    DEFAULT_MAX_RETRIES,
    MAX_RETRIES,
    Attempt,
    CorrectionOutcome,
    extract_with_correction,
)
from cdi.validate.values import (
    ADMINISTRATIVE_SEXES,
    CLINICAL_STATUSES,
    PERIOD_UNITS,
    FieldValueError,
)

__all__ = [
    "ADMINISTRATIVE_SEXES",
    "CLINICAL_STATUSES",
    "DEFAULT_MAX_RETRIES",
    "MAX_RETRIES",
    "PERIOD_UNITS",
    "Attempt",
    "ClinicalValidationError",
    "CorrectionOutcome",
    "FieldIssue",
    "FieldValueError",
    "extract_with_correction",
    "validate_extraction",
]
