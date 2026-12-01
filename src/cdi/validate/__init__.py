"""Validation: a field extraction becomes a checked FHIR record (FE-04).

Public surface of ``cdi.validate``. Call :func:`validate_extraction` on a
:class:`~cdi.extract.fields.DocumentExtraction`; it raises
:class:`ClinicalValidationError` naming every offending field and the reason,
or returns a validated :class:`~cdi.extract.resources.ClinicalRecord`.
"""

from cdi.validate.record import (
    ClinicalValidationError,
    FieldIssue,
    validate_extraction,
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
    "PERIOD_UNITS",
    "ClinicalValidationError",
    "FieldIssue",
    "FieldValueError",
    "validate_extraction",
]
