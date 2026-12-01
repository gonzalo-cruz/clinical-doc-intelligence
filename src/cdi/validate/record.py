"""Turn a field-level extraction into a checked FHIR record (FE-04).

Extraction v0 produces :class:`~cdi.extract.fields.DocumentExtraction`, a flat
set of canonical strings. That is not a FHIR record: the strings must be parsed
(:mod:`cdi.validate.values`), grouped by owning resource and completed with the
reference and status plumbing a FHIR resource requires. This module owns that
assembly and the two validation gates around it:

1. every present value must meet its field's canonical contract, and
2. the assembled record must validate as ``fhir.resources`` R4B plus the
   project rule that a patient is identifiable.

A failure names the field and the reason (``Condition[0].clinicalStatus``,
not a Pydantic location) and the validator collects every value issue of a
document before raising, so self-correction (FE-05) can show them all in one
retry.

Absent and negated rows are deliberately not materialised. A negated allergy is
a documented denial, not an allergy: writing it as an ``AllergyIntolerance``
would assert a finding the note denies, and v1 has no refuted-status review
path to carry the denial. A negated identifying field (a condition's code, a
drug's name, a substance) suppresses the whole instance, so its stated status
or onset cannot become a resource with no identifying value. The rows stay in
the extraction, where the evaluator and the review queue read them. Every
non-absent value is checked against the canonical contract, negated values and
the siblings of a suppressed instance included, because scoring reads them even
though FHIR does not.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import ValidationError

from cdi.extract import (
    ClinicalRecord,
    DocumentExtraction,
    Presence,
    ResourceType,
)
from cdi.validate.values import (
    CONDITION_CLINICAL_SYSTEM,
    UCUM_SYSTEM,
    FieldValueError,
    parse_clinical_status,
    parse_date,
    parse_dose,
    parse_gender,
    parse_timing,
    ucum_code,
)

DOSE_PATH = "dosageInstruction.doseAndRate.doseQuantity"
TIMING_PATH = "dosageInstruction.timing"
REACTION_PATH = "reaction.manifestation"

# A discharge summary lists current treatment without stating the order's
# lifecycle or its status; "unknown" and "order" are the honest FHIR defaults
# rather than guessing "active". Neither is a scored field.
MEDICATION_STATUS = "unknown"
MEDICATION_INTENT = "order"

_T = TypeVar("_T")

_RECORD_LISTS: Mapping[str, ResourceType] = {
    "patient": ResourceType.PATIENT,
    "conditions": ResourceType.CONDITION,
    "medication_requests": ResourceType.MEDICATION_REQUEST,
    "allergy_intolerances": ResourceType.ALLERGY_INTOLERANCE,
}

_Grouped = dict[tuple[ResourceType, int], dict[str, str]]

# The field whose negation denies the whole finding. A negated code, drug name
# or substance is a documented "not present"; its present sibling fields must
# not become an unattributed resource.
_DENYING_FIELDS: Mapping[ResourceType, str] = {
    ResourceType.CONDITION: "code",
    ResourceType.MEDICATION_REQUEST: "medicationCodeableConcept",
    ResourceType.ALLERGY_INTOLERANCE: "code",
}

# Parsers for the fields that are not a printed surface. Negated values do not
# reach a resource, but they are extraction output too and must meet the same
# canonical contract.
_VALUE_PARSERS: Mapping[str, Callable[[str], object]] = {
    "birthDate": parse_date,
    "onsetDateTime": parse_date,
    "gender": parse_gender,
    "clinicalStatus": parse_clinical_status,
    DOSE_PATH: parse_dose,
    TIMING_PATH: parse_timing,
}

_FHIR_ID = re.compile(r"^[A-Za-z0-9\-.]{1,64}$")


@dataclass(frozen=True, slots=True)
class FieldIssue:
    """One validation failure, named by field and explained.

    Attributes:
        field: The offending field, e.g. ``Condition[0].onsetDateTime``.
        reason: Why it fails, in a sentence written for the model.
    """

    field: str
    reason: str

    def __str__(self) -> str:
        """Render ``field: reason``, the form a retry prompt reads."""
        return f"{self.field}: {self.reason}"


class ClinicalValidationError(RuntimeError):
    """A document's extraction cannot become a valid FHIR record.

    Attributes:
        document_id: The document that failed.
        issues: Every field-level failure found, in report order.
    """

    def __init__(self, document_id: str, issues: tuple[FieldIssue, ...]) -> None:
        """Build the error with its document id and named issues.

        Args:
            document_id: The document that failed.
            issues: Every field-level failure found, in report order.
        """
        self.document_id = document_id
        self.issues = issues
        detail = "; ".join(str(issue) for issue in issues)
        super().__init__(f"document {document_id} failed validation: {detail}")

    @property
    def fields(self) -> tuple[str, ...]:
        """Return the named fields, in report order."""
        return tuple(issue.field for issue in self.issues)


def validate_extraction(extraction: DocumentExtraction) -> ClinicalRecord:
    """Assemble and validate the FHIR record of one document extraction.

    Args:
        extraction: Validated field-level extraction for one document.

    Returns:
        The four-resource record, validated by ``fhir.resources`` R4B and the
        project's patient-identifiability rule.

    Raises:
        ClinicalValidationError: If any field value fails its canonical
            contract or the assembled record fails FHIR validation. Every
            value issue is collected before raising; the FHIR gate reports its
            own issues once the values parse.
    """
    issues: list[FieldIssue] = []
    _check_document_id(extraction, issues)
    grouped, denied = _group_fields(extraction)
    _check_unmaterialised_values(extraction, denied, issues)
    patient_reference = f"Patient/{extraction.document_id}"
    payload: dict[str, Any] = {
        "patient": _patient(grouped, issues, extraction.document_id),
        "conditions": _conditions(grouped, issues, patient_reference),
        "medication_requests": _medications(grouped, issues, patient_reference),
        "allergy_intolerances": _allergies(grouped, issues, patient_reference),
    }
    if issues:
        raise ClinicalValidationError(extraction.document_id, tuple(issues))
    indices = {
        resource_type: _instance_indices(grouped, resource_type)
        for resource_type in (
            ResourceType.CONDITION,
            ResourceType.MEDICATION_REQUEST,
            ResourceType.ALLERGY_INTOLERANCE,
        )
    }
    try:
        return ClinicalRecord.model_validate(payload)
    except ValidationError as exc:
        raise ClinicalValidationError(
            extraction.document_id, _issues_from_pydantic(exc, indices)
        ) from exc


def _check_document_id(
    extraction: DocumentExtraction, issues: list[FieldIssue]
) -> None:
    """Record an unusable document id before it reaches the Patient."""
    if _FHIR_ID.fullmatch(extraction.document_id):
        return
    issues.append(
        FieldIssue(
            _field_name(ResourceType.PATIENT, 0, "id"),
            f"'{extraction.document_id}' is not a valid FHIR id; expected 1-64 "
            "characters from A-Z, a-z, 0-9, '-' and '.'",
        )
    )


def _check_unmaterialised_values(
    extraction: DocumentExtraction,
    denied: set[tuple[ResourceType, int]],
    issues: list[FieldIssue],
) -> None:
    """Check the values no builder will parse.

    Builders parse the present values of every materialised instance. Negated
    values, and the present values of an instance whose identifying field is
    negated, never reach a builder — but they are extraction output that
    scoring reads, so they get the same contract here.
    """
    for field in extraction.fields:
        if field.presence is Presence.ABSENT or field.value is None:
            continue
        if (
            field.presence is Presence.PRESENT
            and (field.resource_type, field.occurrence_index) not in denied
        ):
            continue
        if not field.value.strip():
            issues.append(
                FieldIssue(
                    _field_name(
                        field.resource_type,
                        field.occurrence_index,
                        field.field_path,
                    ),
                    "value is blank; a stated value must carry text",
                )
            )
            continue
        parser = _VALUE_PARSERS.get(field.field_path)
        if parser is None:
            continue
        _parse(
            field.value,
            parser,
            issues,
            field.resource_type,
            field.occurrence_index,
            field.field_path,
        )


def _group_fields(
    extraction: DocumentExtraction,
) -> tuple[_Grouped, set[tuple[ResourceType, int]]]:
    """Group present values and find the instances whose finding is denied.

    A negated identifying field means the note denies the finding (its code,
    substance or drug). Its present siblings — a status, an onset, a dose —
    would otherwise become a resource with no identifying value, so the whole
    instance is left out of the record. The rows remain in the extraction,
    where scoring and review read them.
    """
    grouped: _Grouped = {}
    denied: set[tuple[ResourceType, int]] = set()
    for field in extraction.fields:
        if field.presence is not Presence.PRESENT or field.value is None:
            if (
                field.presence is Presence.NEGATED
                and _DENYING_FIELDS.get(field.resource_type) == field.field_path
            ):
                denied.add((field.resource_type, field.occurrence_index))
            continue
        instance = grouped.setdefault((field.resource_type, field.occurrence_index), {})
        instance[field.field_path] = field.value
    materialised = {key: values for key, values in grouped.items() if key not in denied}
    return materialised, denied


def _instances(
    grouped: _Grouped, resource_type: ResourceType
) -> Iterator[tuple[int, dict[str, str]]]:
    """Yield the present instances of one resource type in document order."""
    for (kind, occurrence_index), values in sorted(
        grouped.items(), key=lambda item: item[0][1]
    ):
        if kind is resource_type:
            yield occurrence_index, values


def _instance_indices(grouped: _Grouped, resource_type: ResourceType) -> dict[int, int]:
    """Map record-list positions to the document's occurrence indices.

    Instances with no stated field are omitted from the record, so the list
    position can differ from the occurrence index the extraction used. The
    mapping keeps a late FHIR error pointing at the right field.
    """
    return {
        position: occurrence_index
        for position, (occurrence_index, _) in enumerate(
            _instances(grouped, resource_type)
        )
    }


def _field_name(
    resource_type: ResourceType, occurrence_index: int, field_path: str
) -> str:
    """Name a field as ``Resource[index].path``, omitting an empty path."""
    head = f"{resource_type.value}[{occurrence_index}]"
    return f"{head}.{field_path}" if field_path else head


def _parse(
    value: str,
    parser: Callable[[str], _T],
    issues: list[FieldIssue],
    resource_type: ResourceType,
    occurrence_index: int,
    field_path: str,
) -> _T | None:
    """Parse one value, recording a named issue instead of raising."""
    try:
        return parser(value)
    except FieldValueError as exc:
        issues.append(
            FieldIssue(
                _field_name(resource_type, occurrence_index, field_path), str(exc)
            )
        )
        return None


def _surface(
    value: str | None,
    issues: list[FieldIssue],
    resource_type: ResourceType,
    occurrence_index: int,
    field_path: str,
) -> str | None:
    """Return a printed surface when it carries text, recording a blank value."""
    if value is None:
        return None
    if not value.strip():
        issues.append(
            FieldIssue(
                _field_name(resource_type, occurrence_index, field_path),
                "value is blank; a printed field must carry the note's text",
            )
        )
        return None
    return value


def _patient(
    grouped: _Grouped, issues: list[FieldIssue], document_id: str
) -> dict[str, Any]:
    """Build the Patient from its present fields."""
    values = grouped.get((ResourceType.PATIENT, 0), {})
    patient: dict[str, Any] = {
        "resourceType": ResourceType.PATIENT.value,
        "id": document_id,
    }
    name = values.get("name")
    if name is None:
        issues.append(
            FieldIssue(
                _field_name(ResourceType.PATIENT, 0, "name"),
                "a clinical record must identify the patient; no name was extracted",
            )
        )
    else:
        checked = _surface(name, issues, ResourceType.PATIENT, 0, "name")
        if checked is not None:
            patient["name"] = [{"text": checked}]

    birth_date = values.get("birthDate")
    if birth_date is not None:
        parsed = _parse(
            birth_date,
            parse_date,
            issues,
            ResourceType.PATIENT,
            0,
            "birthDate",
        )
        if parsed is not None:
            patient["birthDate"] = parsed

    gender = values.get("gender")
    if gender is not None:
        parsed = _parse(gender, parse_gender, issues, ResourceType.PATIENT, 0, "gender")
        if parsed is not None:
            patient["gender"] = parsed
    return patient


def _conditions(
    grouped: _Grouped,
    issues: list[FieldIssue],
    patient_reference: str,
) -> list[dict[str, Any]]:
    """Build one Condition per present condition instance."""
    conditions: list[dict[str, Any]] = []
    for occurrence_index, values in _instances(grouped, ResourceType.CONDITION):
        condition: dict[str, Any] = {
            "resourceType": ResourceType.CONDITION.value,
            "subject": {"reference": patient_reference},
        }
        code = _surface(
            values.get("code"),
            issues,
            ResourceType.CONDITION,
            occurrence_index,
            "code",
        )
        if code is not None:
            condition["code"] = {"text": code}

        status = values.get("clinicalStatus")
        if status is not None:
            parsed = _parse(
                status,
                parse_clinical_status,
                issues,
                ResourceType.CONDITION,
                occurrence_index,
                "clinicalStatus",
            )
            if parsed is not None:
                condition["clinicalStatus"] = {
                    "coding": [{"system": CONDITION_CLINICAL_SYSTEM, "code": parsed}]
                }

        onset = values.get("onsetDateTime")
        if onset is not None:
            parsed = _parse(
                onset,
                parse_date,
                issues,
                ResourceType.CONDITION,
                occurrence_index,
                "onsetDateTime",
            )
            if parsed is not None:
                condition["onsetDateTime"] = parsed
        conditions.append(condition)
    return conditions


def _medications(
    grouped: _Grouped,
    issues: list[FieldIssue],
    patient_reference: str,
) -> list[dict[str, Any]]:
    """Build one MedicationRequest per present medication instance."""
    medications: list[dict[str, Any]] = []
    for occurrence_index, values in _instances(
        grouped, ResourceType.MEDICATION_REQUEST
    ):
        medication: dict[str, Any] = {
            "resourceType": ResourceType.MEDICATION_REQUEST.value,
            "status": MEDICATION_STATUS,
            "intent": MEDICATION_INTENT,
            "subject": {"reference": patient_reference},
        }
        name = _surface(
            values.get("medicationCodeableConcept"),
            issues,
            ResourceType.MEDICATION_REQUEST,
            occurrence_index,
            "medicationCodeableConcept",
        )
        if name is not None:
            medication["medicationCodeableConcept"] = {"text": name}

        dosage: dict[str, Any] = {}
        dose_value = values.get(DOSE_PATH)
        if dose_value is not None:
            parsed_dose = _parse(
                dose_value,
                parse_dose,
                issues,
                ResourceType.MEDICATION_REQUEST,
                occurrence_index,
                DOSE_PATH,
            )
            if parsed_dose is not None:
                amount, unit = parsed_dose
                quantity: dict[str, Any] = {"value": amount}
                if unit is not None:
                    quantity["unit"] = unit
                    quantity["system"] = UCUM_SYSTEM
                    code = ucum_code(unit)
                    if code is not None:
                        quantity["code"] = code
                dosage["doseAndRate"] = [{"doseQuantity": quantity}]

        timing_value = values.get(TIMING_PATH)
        if timing_value is not None:
            parsed_timing = _parse(
                timing_value,
                parse_timing,
                issues,
                ResourceType.MEDICATION_REQUEST,
                occurrence_index,
                TIMING_PATH,
            )
            if isinstance(parsed_timing, str):
                dosage["timing"] = {"code": {"text": parsed_timing}}
            elif parsed_timing is not None:
                frequency, period, unit = parsed_timing
                repeat: dict[str, Any] = {
                    "frequency": frequency,
                    "periodUnit": unit,
                }
                if period is not None:
                    repeat["period"] = period
                dosage["timing"] = {"repeat": repeat}

        if dosage:
            medication["dosageInstruction"] = [dosage]
        medications.append(medication)
    return medications


def _allergies(
    grouped: _Grouped,
    issues: list[FieldIssue],
    patient_reference: str,
) -> list[dict[str, Any]]:
    """Build one AllergyIntolerance per present allergy instance."""
    allergies: list[dict[str, Any]] = []
    for occurrence_index, values in _instances(
        grouped, ResourceType.ALLERGY_INTOLERANCE
    ):
        allergy: dict[str, Any] = {
            "resourceType": ResourceType.ALLERGY_INTOLERANCE.value,
            "patient": {"reference": patient_reference},
        }
        code = _surface(
            values.get("code"),
            issues,
            ResourceType.ALLERGY_INTOLERANCE,
            occurrence_index,
            "code",
        )
        if code is not None:
            allergy["code"] = {"text": code}

        reaction = _surface(
            values.get(REACTION_PATH),
            issues,
            ResourceType.ALLERGY_INTOLERANCE,
            occurrence_index,
            REACTION_PATH,
        )
        if reaction is not None:
            allergy["reaction"] = [{"manifestation": [{"text": reaction}]}]
        allergies.append(allergy)
    return allergies


def _issues_from_pydantic(
    exc: ValidationError,
    indices: Mapping[ResourceType, Mapping[int, int]],
) -> tuple[FieldIssue, ...]:
    """Translate ``fhir.resources`` errors into named field issues.

    This is the safety net behind the value gate: structural FHIR errors and
    the project's patient rule. The location is rewritten in the same
    ``Resource[index].path`` vocabulary the value parser uses, with the list
    position translated back to the extraction's occurrence index.
    """
    issues: list[FieldIssue] = []
    for error in exc.errors():
        location = [str(part) for part in error["loc"]]
        reason = str(error["msg"]).removeprefix("Value error, ")
        if not location:
            issues.append(FieldIssue("ClinicalRecord", reason))
            continue
        resource_type = _RECORD_LISTS.get(location[0])
        if resource_type is None:
            issues.append(FieldIssue(location[0], reason))
            continue
        occurrence_index = 0
        if (
            resource_type is not ResourceType.PATIENT
            and len(location) > 1
            and location[1].isdigit()
        ):
            position = int(location.pop(1))
            occurrence_index = indices.get(resource_type, {}).get(position, position)
        issues.append(
            FieldIssue(
                _field_name(resource_type, occurrence_index, ".".join(location[1:])),
                reason,
            )
        )
    return tuple(issues)
