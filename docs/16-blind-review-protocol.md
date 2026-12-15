# Blind expert review — protocol

> **Version:** 1.0. **Locked:** 2026-12-15T08:36:57Z.
> **Status:** pre-registered before any field is shown to a reviewer.
> **Related:** [17-harm-weight-rubric.md](17-harm-weight-rubric.md),
> `docs/blind-review-lock.json`, decision D82, task `FR-07` (this protocol) and
> `FR-08` (the 30–50 field review).

## 1. Purpose and scope

An independent clinical coder reviews field instances from the closed field
catalogue and assigns each one a harm tier. The review **validates or corrects**
the headline harm weights in `cdi.extract.criticality` (`critical = 5`,
`important = 3`, `contextual = 1`) and records every disagreement.

The review covers **harm weights only**. It does not measure reviewer error
rate (`R-01` / `L-03`), model accuracy, or real-text validity. Those need a
separate protocol and separate data.

## 2. Pre-registration and blinding

**No field is shown to a reviewer until both the protocol and the rubric are
locked.** The lock is `docs/blind-review-lock.json`: it records the timestamp,
version, `fields_shown: false`, and the SHA-256 of this protocol and the rubric.
The field packet is generated only after the lock exists. A test re-hashes both
documents against the lock.

The reviewer must **not** see, before submitting all ratings:

- the current tier or weight of any field (neither `FIELD_SPECS` nor the spec's
  harm-weight table);
- model predictions, extraction outputs, confidence scores, or review-policy
  decisions;
- ground-truth labels, error analyses, metrics, scores, or the model card and
  risk register;
- another reviewer's responses or the coordinator's expectations.

The reviewer **does** see only the rubric, the response form, the neutral
instructions, and the field packets: a field definition, a short synthetic note
excerpt containing the field, and the synthetic value shown in context. No
proposed tier, prediction, or correctness label is attached.

**Amendments.** Any change to this protocol or the rubric after the lock is a
protocol deviation. Before the packet is released, an amendment bumps the
version, records the reason and timestamp, and re-locks the files. After the
packet is released or the first response is received, the locked version stays
untouched and the deviation is reported with the results. It is never edited
silently.

**Data protection.** Synthetic data only (Synthea/Spanish locale); no real
patient data, PHI, `.env` files, or real clinical documents. `golden` is never
sampled or shown. Raw responses live locally under `data/blind-review/`
(gitignored); only pseudonymous aggregates and anonymised disagreement records
are committed.

## 3. Recruitment

### 3.1 Reviewer profile

Required:

- clinical coder with at least two years' experience coding Spanish hospital
  discharge summaries with CIE-10-ES (or an equivalent ICD-10 coding
  credential/experience);
- comfortable reading Spanish and English clinical text;
- independent of the project: not a contributor, not compensated contingent on
  the result, and no prior access to model outputs or the current field tiers.

A conflict-of-interest check is mandatory (employer, relationship to the
project, prior collaboration); disclosed conflicts are recorded and resolved
before the reviewer is accepted.

### 3.2 Sample size

One independent coder for `FR-08` (`n = 1`) is the minimum for a descriptive
review; this is recorded as a limitation, not presented as inter-rater
reliability. If more coders are recruited, each is booked and rated
independently under this same locked protocol; results are reported per coder
and agreement is reported separately, never pooled into one hidden score.

### 3.3 Recruitment sequence

1. **Outreach.** Send the short recruitment brief: task purpose, eligibility,
   expected effort (60–90 minutes, asynchronous), data handling (synthetic
   only), and that the reviewer will not see proposed weights or model outputs.
   The first message does **not** list the sampled fields or the current tiers.
2. **Screening.** Collect a short self-attestation of coding experience and the
   conflict declaration under a pseudonymous reviewer ID (`R-01`, `R-02`, …).
   Do not commit CVs, contact details, or names.
3. **Information and consent.** Give the information sheet (voluntary
   participation, withdrawal before submission, synthetic data, pseudonymous
   reporting, compensation terms if any and not tied to the result) and record
   consent.
4. **Lock check.** Confirm the protocol/rubric lock exists and hashes match;
   confirm the field packet was not generated before the lock.
5. **Rubric hand-off.** Send the rubric and response form. Confirm the reviewer
   understands the tiers and the "Unable to judge" option before seeing fields.
6. **Packet release.** Send the seeded, blinded field packet only after the
   previous steps are recorded. Clarifications are allowed about format or
   rubric wording; any clarification answer is logged and sent consistently.

## 4. Field packet (`FR-08`)

- **Size and coverage:** 44 field instances, within the 30–50 budget: four
  instances for each of the 11 catalogue `(resource_type, field_path)` pairs, so
  every catalogue path is represented and no weighting conclusion rests on a
  single document.
- **Source:** frozen `dev` split clean rendered notes only. `golden` is
  excluded. If a path lacks four present instances in a language, the packet
  fills from the same `dev` split first and then from the `pool` split, never
  `golden`, and records the fallback. Sample with a recorded deterministic seed
  (`20260101`, derived independently of the reviewer) and distinct documents
  where the split allows. Aim for two Spanish and two English instances per
  path; record the realised language and document IDs in the coordinator log
  (not committed raw).
- **Presentation:** instances are neutral IDs (`BR-001`…), shuffled with the
  same seed, and shown with the field definition, enough synthetic note context
  to understand the field, and the value in context. The packet hides resource
  occurrence labels that reveal tier order, model outputs, correctness, and all
  current weights/tiers.
- **Reviewer task:** rate each instance on the rubric; record confidence and a
  short rationale where required; submit once. There is no time limit and no
  obligation to rate ambiguous items — use "Unable to judge". Expected effort
  is 60–90 minutes.

## 5. Analysis and decision rules

These rules are fixed before any field is shown.

**Mapping.** Reviewer tiers map to the headline clinical weights:
`critical → 5`, `important → 3`, `contextual → 1`. The flat and 10/3/1
sensitivity schemes remain derived from the same tiers and are still reported.

**Per-instance comparison.** Compare each reviewer tier with the current
catalogue tier for that `(resource_type, field_path)` in `FIELD_SPECS`.
Report the 44-row confusion matrix, exact agreement, and quadratic weighted
kappa over the ordinal tiers contextual < important < critical. Every
disagreement is recorded with its instance ID, current tier, reviewer tier,
confidence, and anonymised rationale. "Unable to judge" is reported separately
and never treated as agreement.

**Per-path disposition.** For each of the 11 paths, take the modal reviewer tier
across its four instances:

- **Validated:** modal tier reaches at least 3 of 4 instances and equals the
  current tier. The existing weight stays.
- **Corrected:** modal tier reaches at least 3 of 4 and differs from the current
  tier. The catalogue tier is corrected to the modal tier.
- **Unresolved split:** no tier reaches 3 of 4 (for example 2–2 or 2–1–1). Keep
  the current tier, mark the path `unvalidated split`, and either route it to a
  second independent coder under this locked protocol or record the split as an
  open disagreement. Do not choose a winner after seeing the result.

**Corrections.** A correction updates the closed catalogue and its weights in
`docs/03-decisions.md`; because weighted-miss numbers change, re-run the dev
evaluation and CI gate before shipping and report the before/after values. The
original tier and the reviewer's rationale stay in the review report.

**Report.** Write `FR-08` results in a committed report (pseudonymous): protocol
lock hash, packet seed and realised coverage, recruitment/consent/conflict
status, per-path disposition table, disagreement log, agreement statistics, the
decision and re-run result, deviations/amendments, and limitations (`n = 1`
descriptive; synthetic notes; harm weights only). Do not present the result as
a compliance or reviewer-error-rate claim.

## 6. Acceptance check for `FR-07`

- Protocol and rubric exist and are locked (hash manifest) **before** the field
  packet exists; the lock records `fields_shown: false`.
- Recruitment profile, conflict/consent handling, and outreach sequence are
  written down without listing any fields.
- Rubric defines three tiers with anchors, confidence, "Unable to judge", and
  the response form; it does not reveal current field tiers.
- Analysis and decision rules are fixed before fields: 44 instances / 4 per
  path, seeded sampling, modal 3-of-4 validated/corrected rule, disagreement
  log, agreement statistics.
