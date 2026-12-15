# Harm-weight rubric — blind expert review

> **Version:** 1.0. **Locked:** 2026-12-15T08:36:57Z, before any field is shown.
> **Reviewer-facing rubric** for `FR-08`; see
> [16-blind-review-protocol.md](16-blind-review-protocol.md) for recruitment,
> blinding, sampling, and the locked decision rules.

## 1. What you are rating

For each field instance, rate **how serious the plausible harm is if that field
were wrong or omitted from the structured output and a clinician or coder
relied on it without noticing**.

Judge the field's intrinsic role in the document and structured record:

- Consider both **a wrong value** and **an omission**, and rate the more harmful
  plausible consequence.
- Assume the error is not caught by a downstream check. Do **not** credit
  review queues, audits, alerts, or other safeguards that are not part of the
  field itself.
- Rate the plausible consequence in ordinary use, not a speculative worst-case
  chain of failures.
- Do not guess how an AI system performs on the field. You are not shown model
  outputs, predictions, or current weights, and the rating is about the field,
  not the system.

## 2. The three tiers

Use the tier whose consequence anchor best fits the instance. The tiers are
ordered: **Critical > Important > Contextual**.

| Tier | Weight in the headline scheme | Anchor: plausible harm if wrong or omitted |
|---|---:|---|
| **Critical** | 5 | A wrong or omitted value can plausibly cause **serious patient harm or unsafe care** if relied on without correction. It directly changes immediate clinical management, a safety check (for example a contraindication or treatment-limiting fact), a dose or frequency, or another high-stakes clinical decision. A single error can injure; it must be corrected before use. |
| **Important** | 3 | A wrong or omitted value can cause **moderate harm or a meaningful clinical/administrative error**, but is unlikely by itself to cause immediate serious harm. It changes interpretation, monitoring, risk assessment, a clinically relevant date/status, or a detail needed to use another field correctly. It needs correction but usually has a safety margin or is caught in review. |
| **Contextual** | 1 | A wrong or omitted value has **low direct clinical consequence**. It is mainly administrative, demographic, or identifying context; an error is inconvenient or lowers record quality but is unlikely to change clinical decisions on its own. Correct it when noticed; low harm. |

The weights shown in the table describe the scale's order; you are **not** shown
which tier any particular field currently has.

## 3. Rating rules and tie-breakers

1. **Omission vs wrong value:** if one is clearly more harmful, rate the more
   harmful plausible consequence.
2. **Two tiers look plausible:** choose the **higher-harm** tier when a
   plausible serious consequence cannot be ruled out, and record your
   uncertainty with a lower confidence rating and a one-line rationale. Do not
   choose the lower tier merely to be conservative about the study.
3. **Administrative vs clinical:** billing or administrative impact alone can
   support Important when it is material, but direct patient safety dominates.
   A field that is only identifying/administrative context without a direct
   clinical pathway is Contextual.
4. **Context matters only for the shown instance:** rate the field as it
   appears in the excerpt; do not generalise to other fields or other resources
   that are not shown.
5. **Unable to judge:** if the excerpt or definition is genuinely insufficient
   (or outside your expertise), select **Unable to judge**, give a short reason,
   and do not guess. This is recorded separately, never as agreement.

## 4. Confidence and rationale

For every instance record:

- **Tier:** Critical, Important, Contextual, or Unable to judge (required).
- **Confidence:** High, Medium, or Low (required).
- **Rationale:** one short sentence (required for Critical, Unable to judge,
  and any Low-confidence rating; optional elsewhere).
- **Comment:** optional clarification or suggested wording correction.

Do not look up current weights, model outputs, other reviewers' responses, or
the project's field catalogue while rating. If you need a break, stop and
resume; there is no time limit.

## 5. Response form

One row per packet instance (neutral ID, field definition, synthetic context):

| Instance | Field definition | Synthetic excerpt | Tier | Confidence | Rationale | Comment |
|---|---|---|---|---|---|---|
| `BR-001` | *(shown in packet)* | *(shown in packet)* | Critical / Important / Contextual / Unable to judge | High / Medium / Low | one sentence | optional |

At the end of the form, attest:

- reviewer pseudonymous ID and date;
- protocol/rubric version shown (`1.0`, lock hash from the coordinator);
- confirmation that no current tiers/weights, model outputs, ground-truth
  labels, metrics, or other reviewer responses were consulted before
  submitting;
- any clarification received from the coordinator.

Submit the form once. Only the coordinator's locked analysis rules decide how
the tiers are compared with the current catalogue.
