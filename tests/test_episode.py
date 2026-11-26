"""Tests for selecting one discharge episode from a lifetime FHIR bundle."""

from __future__ import annotations

from typing import Any

import pytest

from cdi.extract import Presence, ResourceType
from cdi.ingest import (
    EpisodeError,
    flatten_record,
    record_from_bundle,
    select_episode,
)

SNOMED = "http://snomed.info/sct"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
ACT_CODE = "http://terminology.hl7.org/CodeSystem/v3-ActCode"


def _coding(system: str, code: str, display: str | None = None) -> dict[str, Any]:
    """Build a Coding with an optional display."""
    value: dict[str, Any] = {"system": system, "code": code}
    if display is not None:
        value["display"] = display
    return value


def _concept(system: str, code: str) -> dict[str, Any]:
    """Build a one-coding CodeableConcept."""
    return {"coding": [_coding(system, code)]}


def _status(code: str) -> dict[str, Any]:
    """Build a clinicalStatus concept."""
    return {
        "coding": [
            _coding("http://terminology.hl7.org/CodeSystem/condition-clinical", code)
        ]
    }


def _encounter(
    encounter_id: str,
    start: str,
    *,
    encounter_class: str = "AMB",
    status: str = "finished",
) -> dict[str, Any]:
    """Build an Encounter with a period and class."""
    return {
        "resourceType": "Encounter",
        "id": encounter_id,
        "status": status,
        "class": {"system": ACT_CODE, "code": encounter_class},
        "subject": {"reference": "urn:uuid:pat-1"},
        "period": {"start": start, "end": start},
    }


def _condition(
    condition_id: str,
    code: str,
    *,
    status: str = "active",
    onset: str | None = None,
    encounter: str | None = None,
) -> dict[str, Any]:
    """Build a Condition linked to an encounter when one is given."""
    resource: dict[str, Any] = {
        "resourceType": "Condition",
        "id": condition_id,
        "subject": {"reference": "urn:uuid:pat-1"},
        "clinicalStatus": _status(status),
        "code": _concept(SNOMED, code),
    }
    if onset is not None:
        resource["onsetDateTime"] = onset
    if encounter is not None:
        resource["encounter"] = {"reference": f"urn:uuid:{encounter}"}
    return resource


def _medication(
    medication_id: str,
    code: str,
    *,
    status: str = "active",
    authored: str | None = None,
    encounter: str | None = None,
) -> dict[str, Any]:
    """Build a MedicationRequest linked to an encounter when one is given."""
    resource: dict[str, Any] = {
        "resourceType": "MedicationRequest",
        "id": medication_id,
        "status": status,
        "intent": "order",
        "subject": {"reference": "urn:uuid:pat-1"},
        "medicationCodeableConcept": _concept(RXNORM, code),
    }
    if authored is not None:
        resource["authoredOn"] = authored
    if encounter is not None:
        resource["encounter"] = {"reference": f"urn:uuid:{encounter}"}
    return resource


def _allergy(allergy_id: str, code: str) -> dict[str, Any]:
    """Build an AllergyIntolerance; Synthea never links one to an encounter."""
    return {
        "resourceType": "AllergyIntolerance",
        "id": allergy_id,
        "patient": {"reference": "urn:uuid:pat-1"},
        "clinicalStatus": {
            "coding": [
                _coding(
                    "http://terminology.hl7.org/CodeSystem/allergyintolerance-clinical",
                    "active",
                )
            ]
        },
        "code": _concept(SNOMED, code),
    }


def _patient() -> dict[str, Any]:
    """Build the bundle's single Patient."""
    return {
        "resourceType": "Patient",
        "id": "pat-1",
        "name": [{"family": "García"}],
    }


def _bundle(*resources: dict[str, Any]) -> dict[str, Any]:
    """Wrap resources in a FHIR Bundle in the given order."""
    return {
        "resourceType": "Bundle",
        "entry": [{"resource": resource} for resource in resources],
    }


def _ids(resources: tuple[dict[str, Any], ...]) -> list[str]:
    """Return the ids of selected resources, in selection order."""
    return [str(resource.get("id")) for resource in resources]


def test_selects_the_latest_inpatient_encounter() -> None:
    """A discharge summary belongs to the most recent hospital stay."""
    bundle = _bundle(
        _patient(),
        _encounter("amb-late", "2025-01-01"),
        _encounter("imp-early", "2020-01-01", encounter_class="IMP"),
        _encounter("imp-late", "2021-01-01", encounter_class="IMP"),
    )

    episode = select_episode(bundle)

    assert episode.encounter_id == "imp-late"


def test_falls_back_to_the_latest_encounter_without_admission() -> None:
    """Patients who were never admitted still get one deterministic encounter."""
    bundle = _bundle(
        _patient(),
        _encounter("amb-early", "2020-01-01"),
        _encounter("amb-late", "2025-01-01"),
    )

    episode = select_episode(bundle)

    assert episode.encounter_id == "amb-late"


def test_unusable_encounters_are_skipped() -> None:
    """A cancelled visit is never the visit the note describes."""
    bundle = _bundle(
        _patient(),
        _encounter("amb", "2020-01-01"),
        _encounter("cancelled", "2025-01-01", status="cancelled"),
    )

    episode = select_episode(bundle)

    assert episode.encounter_id == "amb"


def test_problem_list_keeps_active_and_discharge_conditions_once() -> None:
    """Duplicates collapse to the earliest active row, not the whole history."""
    bundle = _bundle(
        _patient(),
        _encounter("discharge", "2025-01-01", encounter_class="IMP"),
        _condition("a-old", "A", onset="2000-01-01"),
        _condition("a-new", "A", onset="2010-01-01"),
        _condition(
            "b", "B", status="resolved", onset="2018-01-01", encounter="discharge"
        ),
        _condition("c", "C", status="resolved", onset="2019-01-01"),
        _condition("d", "D"),
    )

    episode = select_episode(bundle)

    assert _ids(episode.conditions) == ["a-old", "b", "d"]


def test_active_row_wins_over_a_discharge_row_for_the_same_code() -> None:
    """A resolved encounter row must not hide the problem's active state."""
    bundle = _bundle(
        _patient(),
        _encounter("discharge", "2025-01-01", encounter_class="IMP"),
        _condition(
            "resolved-old",
            "A",
            status="resolved",
            onset="1990-01-01",
            encounter="discharge",
        ),
        _condition("active-new", "A", onset="2000-01-01"),
    )

    episode = select_episode(bundle)

    assert _ids(episode.conditions) == ["active-new"]
    assert episode.conditions[0]["clinicalStatus"]["coding"][0]["code"] == "active"


def test_medication_keeps_active_and_discharge_requests_once() -> None:
    """The discharge list carries current and newly ordered drugs, latest dose."""
    bundle = _bundle(
        _patient(),
        _encounter("discharge", "2025-01-01", encounter_class="IMP"),
        _medication("m1-old", "M1", authored="2010-01-01"),
        _medication("m1-new", "M1", authored="2024-01-01"),
        _medication(
            "m2", "M2", status="stopped", authored="2020-01-01", encounter="discharge"
        ),
        _medication("m3", "M3", status="stopped", authored="2015-01-01"),
        _medication("m4", "M4", status="cancelled", authored="2024-01-01"),
    )

    episode = select_episode(bundle)

    assert _ids(episode.medication_requests) == ["m2", "m1-new"]


def test_allergies_are_patient_level_and_always_kept() -> None:
    """Synthea never scopes an allergy to an encounter; dropping them loses data."""
    bundle = _bundle(_patient(), _allergy("allergy-1", "J01CA04"))

    episode = select_episode(bundle)

    assert _ids(episode.allergy_intolerances) == ["allergy-1"]


def test_entry_order_does_not_change_the_episode() -> None:
    """Two equivalent bundles select the same episode in the same order."""
    resources = [
        _patient(),
        _encounter("amb", "2024-01-01"),
        _encounter("imp", "2025-01-01", encounter_class="IMP"),
        _condition("cond-b", "B", onset="2001-01-01"),
        _condition("cond-a", "A", onset="2000-01-01"),
        _medication("med-b", "M2"),
        _medication("med-a", "M1"),
        _allergy("allergy-b", "B"),
        _allergy("allergy-a", "A"),
    ]

    forward = select_episode(_bundle(*resources))
    backward = select_episode(_bundle(*reversed(resources)))

    assert forward == backward


def test_record_from_bundle_validates_the_selected_episode() -> None:
    """The record has the episode's rows and flattens without following refs."""
    bundle = _bundle(
        _patient(),
        _encounter("imp", "2025-01-01", encounter_class="IMP"),
        _condition("active", "A", onset="2000-01-01"),
        _condition("history", "H", status="resolved", onset="1990-01-01"),
        _medication("med", "M1"),
    )

    record = record_from_bundle(bundle)
    document = flatten_record(record, "doc-1")

    codes = [
        field.value
        for field in document.fields
        if field.resource_type is ResourceType.CONDITION and field.field_path == "code"
    ]
    assert codes == ["A"]
    assert record.conditions[0].code.coding[0].code == "A"
    assert all(
        field.presence is Presence.ABSENT or "urn:uuid" not in (field.value or "")
        for field in document.fields
    )


def test_record_construction_is_repeatable() -> None:
    """The same bundle yields the same validated record on every call."""
    bundle = _bundle(
        _patient(),
        _encounter("imp", "2025-01-01", encounter_class="IMP"),
        _condition("active", "A"),
        _medication("med", "M1"),
        _allergy("allergy", "J01CA04"),
    )

    first = record_from_bundle(bundle)
    second = record_from_bundle(bundle)

    assert first.model_dump(mode="json") == second.model_dump(mode="json")


@pytest.mark.parametrize(
    "bundle",
    [
        _bundle(_encounter("amb", "2025-01-01")),
        _bundle(_patient(), _patient()),
    ],
    ids=["no-patient", "two-patients"],
)
def test_a_bundle_must_carry_exactly_one_patient(bundle: dict[str, Any]) -> None:
    """A record without one identifiable patient cannot be built."""
    with pytest.raises(EpisodeError):
        select_episode(bundle)
