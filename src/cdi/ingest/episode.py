"""Select one discharge episode from a generated FHIR bundle (D28, D29).

``tietai-synthea`` writes one bundle per patient with the patient's whole
lifetime: a median of 103 ``Condition`` resources, most of them historical, and
20 medication requests. A discharge summary states the problem list and the
medication at discharge, so record construction first narrows the bundle to one
episode:

- **Discharge encounter**: the most recent inpatient (``IMP``) stay, or the
  most recent encounter of any class when the patient was never admitted (about
  half the corpus). A discharge summary belongs to a hospital stay; the
  fallback keeps the pipeline total for ambulatory-only patients.
- **Problem list**: conditions active at that point, plus conditions recorded
  at the discharge encounter, collapsed to one row per distinct code. An active
  row wins over a resolved row for the same code, and the earliest onset
  describes when the problem began. Synthea re-emits a condition at every
  follow-up, so the raw bundle carries the same problem many times.
- **Medications**: requests still active at discharge, plus those authored at
  the discharge encounter, one per distinct drug with the latest prescription.
- **Allergies**: all of them. Synthea never scopes an allergy to an encounter
  and every generated allergy is active; dropping them would erase the
  critical allergy fields.

The filter runs upstream of :func:`cdi.ingest.flatten.flatten_record`, which
keeps reading only the four resource objects it is given and never follows a
reference (D24). Selection is a pure function of the bundle: the encounter is
chosen by period with ties broken on resource id, and every output list is
sorted, so bundle entry order cannot move an occurrence index or a label.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from cdi.extract.resources import ClinicalRecord

ACTIVE_CONDITION_STATUSES = frozenset({"active", "recurrence", "relapse"})
USABLE_ENCOUNTER_STATUSES = frozenset(
    {"arrived", "triaged", "in-progress", "onleave", "finished", "unknown"}
)
UNUSABLE_MEDICATION_STATUSES = frozenset({"cancelled", "entered-in-error", "draft"})

Resource = dict[str, Any]
ConceptKey = tuple[str, str]


class EpisodeError(RuntimeError):
    """A bundle cannot be reduced to one discharge episode."""


@dataclass(frozen=True, slots=True)
class DischargeEpisode:
    """The resources of one discharge episode, still as FHIR JSON.

    ``encounter_id`` is ``None`` when the bundle carries no usable encounter;
    the problem list and medication filters then rely on their status alone.
    """

    encounter_id: str | None
    patient: Resource
    conditions: tuple[Resource, ...] = ()
    medication_requests: tuple[Resource, ...] = ()
    allergy_intolerances: tuple[Resource, ...] = ()


def _resources(bundle: Mapping[str, Any], resource_type: str) -> Iterable[Resource]:
    """Yield the resources of one type from a bundle, in entry order."""
    for entry in bundle.get("entry") or []:
        resource = entry.get("resource")
        if isinstance(resource, dict) and resource.get("resourceType") == resource_type:
            yield resource


def _resource_id(resource: Mapping[str, Any]) -> str:
    """Return a resource id, empty when the generator omitted one."""
    value = resource.get("id")
    return str(value) if value else ""


def _reference_id(resource: Mapping[str, Any]) -> str | None:
    """Return the id a resource references, stripping a URN or type prefix."""
    reference = resource.get("reference")
    if not reference:
        return None
    tail = str(reference).rsplit("/", 1)[-1]
    return tail.removeprefix("urn:uuid:")


def _concept_key(concept: Mapping[str, Any] | None) -> ConceptKey | None:
    """Return the first coding's system and code, falling back to the text."""
    if not concept:
        return None
    codings = concept.get("coding") or []
    if codings:
        coding = codings[0]
        code = coding.get("code")
        if code:
            return (str(coding.get("system") or ""), str(code))
    text = concept.get("text")
    return ("text", str(text)) if text else None


def _identity(concept: Mapping[str, Any] | None, resource: Mapping[str, Any]) -> tuple:
    """Return the identity used to collapse repeated instances of one problem.

    A repeated condition or medication shares its code; resources without a
    code fall back to their id, then to their serialised content, so two
    anonymous resources never collapse by accident.
    """
    key = _concept_key(concept)
    if key is not None:
        return ("concept", *key)
    if _resource_id(resource):
        return ("id", _resource_id(resource))
    return ("json", json.dumps(resource, sort_keys=True, ensure_ascii=False))


def _status_code(resource: Mapping[str, Any], field_name: str) -> str | None:
    """Return the first coding's code of a status field."""
    concept = resource.get(field_name) or {}
    codings = concept.get("coding") or []
    if not codings:
        return None
    code = codings[0].get("code")
    return str(code) if code else None


def _encounter_start(encounter: Mapping[str, Any]) -> str:
    """Return an encounter's start, empty when it carries no period."""
    return str((encounter.get("period") or {}).get("start") or "")


def _latest_encounter(
    encounters: Iterable[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Return the latest usable encounter, ties broken on resource id."""
    usable = [
        encounter
        for encounter in encounters
        if encounter.get("status") in USABLE_ENCOUNTER_STATUSES
    ]
    if not usable:
        return None
    return max(
        usable,
        key=lambda encounter: (_encounter_start(encounter), _resource_id(encounter)),
    )


def _select_encounter(
    encounters: Iterable[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Return the discharge encounter.

    An inpatient stay is what a discharge summary describes, so the latest
    ``IMP`` encounter wins. Patients who were never admitted (about half the
    corpus) fall back to their latest encounter of any class.
    """
    usable = list(encounters)
    admitted = [
        encounter
        for encounter in usable
        if (encounter.get("class") or {}).get("code") == "IMP"
    ]
    return _latest_encounter(admitted) or _latest_encounter(usable)


def _onset(condition: Mapping[str, Any]) -> str | None:
    """Return a condition's onset date, if stated."""
    value = condition.get("onsetDateTime")
    return str(value) if value else None


def _authored_on(medication: Mapping[str, Any]) -> str | None:
    """Return a medication request's authored date, if stated."""
    value = medication.get("authoredOn")
    return str(value) if value else None


def _condition_order(condition: Mapping[str, Any]) -> tuple:
    """Sort key that puts a known, earliest onset first."""
    onset = _onset(condition)
    return (
        onset is None,
        onset or "",
        _identity(condition.get("code"), condition),
        _resource_id(condition),
    )


def _condition_rank(condition: Mapping[str, Any]) -> tuple:
    """Rank duplicate instances: an active row beats a discharge-only one.

    Synthea re-emits a problem at every follow-up, so the same code may have an
    ``active`` row and a ``resolved`` row that the discharge encounter happens
    to reference. The active row carries the problem's current state and must
    win; within the same state the earliest onset describes when it began.
    """
    onset = _onset(condition)
    active = _status_code(condition, "clinicalStatus") in ACTIVE_CONDITION_STATUSES
    return (not active, onset is None, onset or "", _resource_id(condition))


def _medication_order(medication: Mapping[str, Any]) -> tuple:
    """Sort key for the latest prescription of a drug, ascending by date."""
    authored = _authored_on(medication)
    return (
        authored is None,
        authored or "",
        _identity(medication.get("medicationCodeableConcept"), medication),
        _resource_id(medication),
    )


def _collapse(
    resources: Iterable[Resource],
    identity: Callable[[Resource], tuple],
    order: Callable[[Resource], tuple],
    *,
    keep_latest: bool,
) -> list[Resource]:
    """Keep one instance per identity, the earliest or the latest by ``order``."""
    chosen: dict[tuple, Resource] = {}
    for resource in resources:
        key = identity(resource)
        current = chosen.get(key)
        if current is None or (order(resource) > order(current)) == keep_latest:
            chosen[key] = resource
    return list(chosen.values())


def _select_conditions(
    bundle: Mapping[str, Any], encounter_id: str | None
) -> list[Resource]:
    """Return the discharge problem list, one row per distinct code."""
    selected = [
        condition
        for condition in _resources(bundle, "Condition")
        if _status_code(condition, "clinicalStatus") in ACTIVE_CONDITION_STATUSES
        or (
            encounter_id is not None
            and _reference_id(condition.get("encounter") or {}) == encounter_id
        )
    ]
    collapsed = _collapse(
        selected,
        identity=lambda condition: _identity(condition.get("code"), condition),
        order=_condition_rank,
        keep_latest=False,
    )
    return sorted(collapsed, key=_condition_order)


def _select_medications(
    bundle: Mapping[str, Any], encounter_id: str | None
) -> list[Resource]:
    """Return the medication at discharge, one row per distinct drug."""
    selected = [
        medication
        for medication in _resources(bundle, "MedicationRequest")
        if medication.get("status") not in UNUSABLE_MEDICATION_STATUSES
        and (
            medication.get("status") == "active"
            or (
                encounter_id is not None
                and _reference_id(medication.get("encounter") or {}) == encounter_id
            )
        )
    ]
    collapsed = _collapse(
        selected,
        identity=lambda medication: _identity(
            medication.get("medicationCodeableConcept"), medication
        ),
        order=_medication_order,
        keep_latest=True,
    )
    return sorted(collapsed, key=_medication_order)


def _select_allergies(bundle: Mapping[str, Any]) -> list[Resource]:
    """Return every allergy, which Synthea never scopes to an encounter."""
    allergies = list(_resources(bundle, "AllergyIntolerance"))
    return sorted(
        allergies,
        key=lambda allergy: (
            _identity(allergy.get("code"), allergy),
            _resource_id(allergy),
        ),
    )


def _select_patient(bundle: Mapping[str, Any]) -> Resource:
    """Return the bundle's single Patient.

    Raises:
        EpisodeError: If the bundle carries zero or several Patient resources.
    """
    patients = list(_resources(bundle, "Patient"))
    if len(patients) != 1:
        raise EpisodeError(
            f"expected exactly one Patient in the bundle, found {len(patients)}"
        )
    return patients[0]


def select_episode(bundle: Mapping[str, Any]) -> DischargeEpisode:
    """Reduce a lifetime bundle to the resources of one discharge episode.

    Args:
        bundle: Parsed FHIR Bundle from the seeded generator.

    Returns:
        The patient plus the problem list, discharge medication and allergies,
        each sorted so the result does not depend on bundle entry order.

    Raises:
        EpisodeError: If the bundle does not carry exactly one Patient.
    """
    patient = _select_patient(bundle)
    encounter = _select_encounter(_resources(bundle, "Encounter"))
    encounter_id: str | None = None
    if encounter is not None:
        encounter_id = _resource_id(encounter) or None
    return DischargeEpisode(
        encounter_id=encounter_id,
        patient=patient,
        conditions=tuple(_select_conditions(bundle, encounter_id)),
        medication_requests=tuple(_select_medications(bundle, encounter_id)),
        allergy_intolerances=tuple(_select_allergies(bundle)),
    )


def record_from_bundle(bundle: Mapping[str, Any]) -> ClinicalRecord:
    """Build the validated four-resource record of one discharge episode.

    Args:
        bundle: Parsed FHIR Bundle from the seeded generator.

    Returns:
        The episode's patient, conditions, medication requests and allergies,
        validated by :class:`~cdi.extract.resources.ClinicalRecord`.

    Raises:
        EpisodeError: If the bundle does not carry exactly one Patient.
        pydantic.ValidationError: If a selected resource is not valid FHIR.
    """
    episode = select_episode(bundle)
    return ClinicalRecord(
        patient=episode.patient,
        conditions=list(episode.conditions),
        medication_requests=list(episode.medication_requests),
        allergy_intolerances=list(episode.allergy_intolerances),
    )
