# Blind harm-weight review — FR-08 results

> LLM proxy (deepseek/deepseek-chat). **Reviewed, not clinically validated.**
> Protocol v1.0 (`8c0364bfda0c`), rubric (`a9710f763943`), packet (`a18561739946`, seed 20260101).

## Reviewer and deviations

- Reviewer: LLM proxy (deepseek/deepseek-chat); clinically validated: no.
- Proxy prompt SHA-256: `6c71d7e71c0d0f6d342f0f8efe6455fd3842369dd51e04fd182adbb4e6ada948`.
- Recruitment, conflict-of-interest and consent steps from the protocol were not executed: no clinical coder was available. This is a recorded protocol deviation, not a clinical review.

## Coverage

40 instances over 10 reviewable paths (11 catalogued). Skipped paths: AllergyIntolerance.reaction.manifestation.

## Sampling coverage

| Path | Instances | ES | EN | Documents |
|---|---:|---:|---:|---:|
| Patient.name | 4/4 | 2 | 2 | 4 |
| Patient.birthDate | 4/4 | 2 | 2 | 4 |
| Patient.gender | 4/4 | 2 | 2 | 4 |
| Condition.code | 4/4 | 2 | 2 | 4 |
| Condition.clinicalStatus | 4/4 | 2 | 2 | 4 |
| Condition.onsetDateTime | 4/4 | 2 | 2 | 4 |
| MedicationRequest.medicationCodeableConcept | 4/4 | 2 | 2 | 4 |
| MedicationRequest.dosageInstruction.doseAndRate.doseQuantity | 4/4 | 2 | 2 | 4 |
| MedicationRequest.dosageInstruction.timing | 4/4 | 2 | 2 | 4 |
| AllergyIntolerance.code | 4/4 | 2 | 2 | 4 |
| AllergyIntolerance.reaction.manifestation | 0/4 | 0 | 0 | 0 |

## Agreement

- Judged instances: 40; unable to judge: 0.
- Exact agreement: 0.600 (24/40).
- Quadratic weighted kappa: 0.669.

| Current tier \ Reviewer | Contextual | Important | Critical |
|---|---:|---:|---:|
| contextual | 8 | 0 | 0 |
| important | 8 | 4 | 4 |
| critical | 1 | 3 | 12 |

## Per-path disposition

| Resource | Field | Current | Modal | Count | Disposition |
|---|---|---|---|---:|---|
| Patient | `name` | contextual | contextual | 4 | modal agrees |
| Patient | `birthDate` | important | contextual | 4 | correction proposed |
| Patient | `gender` | contextual | contextual | 4 | modal agrees |
| Condition | `code` | critical | important | 3 | correction proposed |
| Condition | `clinicalStatus` | important | important | 4 | modal agrees |
| Condition | `onsetDateTime` | important | contextual | 4 | correction proposed |
| MedicationRequest | `medicationCodeableConcept` | important | critical | 4 | correction proposed |
| MedicationRequest | `dosageInstruction.doseAndRate.doseQuantity` | critical | critical | 4 | modal agrees |
| MedicationRequest | `dosageInstruction.timing` | critical | critical | 4 | modal agrees |
| AllergyIntolerance | `code` | critical | critical | 4 | modal agrees |
| AllergyIntolerance | `reaction.manifestation` | critical | — | 0 | not reviewable |

## Disagreements (16)

| Instance | Field | Current | Reviewer | Confidence | Rationale |
|---|---|---|---|---|---|
| BR-022 | Patient.birthDate | important | contextual | high | Date of birth is identifying/demographic context; errors are inconvenient but rarely change clinical decisions alone. |
| BR-025 | Patient.birthDate | important | contextual | high | Date of birth is identifying/demographic context with low direct clinical consequence. |
| BR-030 | Patient.birthDate | important | contextual | high | Date of birth is identifying/demographic context with low direct clinical consequence. |
| BR-039 | Patient.birthDate | important | contextual | high | Date of birth is identifying/demographic context with low direct clinical consequence. |
| BR-004 | Condition.code | critical | important | medium | A wrong problem code changes clinical interpretation and follow-up but is unlikely alone to cause immediate serious harm. |
| BR-008 | Condition.code | critical | contextual | high | An educational finding is social context with no direct clinical management consequence. |
| BR-010 | Condition.code | critical | important | medium | A wrong fracture diagnosis code affects interpretation and follow-up but is unlikely alone to cause immediate serious harm. |
| BR-028 | Condition.code | critical | important | medium | A wrong cystitis diagnosis code changes interpretation and antibiotic choice review but is unlikely alone to cause immediate serious harm. |
| BR-011 | Condition.onsetDateTime | important | contextual | high | Onset date of an employment finding is administrative context with no clinical consequence. |
| BR-017 | Condition.onsetDateTime | important | contextual | high | Onset date of a resolved viral sinusitis is historical context with low clinical consequence. |
| BR-020 | Condition.onsetDateTime | important | contextual | high | Onset date of prediabetes is historical context that does not change immediate management. |
| BR-038 | Condition.onsetDateTime | important | contextual | high | Onset date of a chronic condition is historical context that does not change immediate management. |
| BR-006 | MedicationRequest.medicationCodeableConcept | important | critical | high | The ordered medication name is the core of the discharge order; a wrong or omitted drug can cause serious harm, especially with two SSRIs listed. |
| BR-012 | MedicationRequest.medicationCodeableConcept | important | critical | high | An epinephrine auto-injector order is an emergency rescue medication; a wrong or omitted name can cause serious harm. |
| BR-013 | MedicationRequest.medicationCodeableConcept | important | critical | high | Alteplase is a high-alert thrombolytic; a wrong or omitted medication name can cause serious harm. |
| BR-033 | MedicationRequest.medicationCodeableConcept | important | critical | high | The ordered medication name is the core of the discharge order; a wrong or omitted drug can cause serious harm. |

## Decision

The locked rule would correct these paths, but this reviewer is not clinically validated, so the catalogue is left unchanged. Record them as open disagreements and confirm with a clinical coder before applying: applying them changes the criticality strata, the frozen benchmark calibration and the replay lock.

- `Patient.birthDate`: important → contextual (4/4).
- `Condition.code`: critical → important (3/4).
- `Condition.onsetDateTime`: important → contextual (4/4).
- `MedicationRequest.medicationCodeableConcept`: important → critical (4/4).

Not reviewable in the sampled splits:
- `AllergyIntolerance.reaction.manifestation` (0 instances).

## Limitations and deviations

- LLM proxy reviewer: reviewed, not clinically validated. The weights must not be presented as clinician-endorsed.
- Synthetic notes only; this is a harm-tier judgement, not a measure of reviewer error, model accuracy or real-text validity.
- n = 1 reviewer: descriptive, not inter-rater reliability.
- Paths without present instances in any sampled split were not reviewable, so the locked four-per-path target could not be met without fabricating an excerpt: AllergyIntolerance.reaction.manifestation.
- The packet is local and gitignored; only anonymised aggregates and disagreement rows appear here.
- Non-expert LLM proxy under the FR-08 protocol deviation; no clinical coder was available. Reviewed, not clinically validated.
