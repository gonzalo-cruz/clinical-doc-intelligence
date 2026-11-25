# Narrative — why this exists, and how to say it

> The interview layer. Two audiences, one story: a **portfolio recruiter** (problem → stack → outcome) and an **ML reviewer** (methodology → controls → eval). Depth comes *after* the hook.
>
> Rule: lead with the question, never the stack. One number beats three adjectives.

## The story spine

**Problem → Insight → Solution → Proof → Impact**

## Why this exists

**The problem.** Enterprises are wiring LLMs into document workflows where a wrong field is expensive — a missed allergy, a wrong code on a claim, a stale medication. The industry's answer is a **confidence score** plus an **accuracy number from a curated test set**. Neither survives contact with a real document.

**The second problem — and the reason v2 exists.** Those workflows are increasingly built as **multi-agent systems**, and almost none of them can answer the only question that matters operationally: *which agent broke this field?* Multi-agent architectures are usually sold on capability and never on attribution.

**The insight.** The bottleneck isn't extraction quality. It's that **nobody can falsify the reliability claim** — and in an orchestrated system, nobody can even locate the failure.

> So the interesting problem isn't "extract better". It's **"make the reliability claim falsifiable."**

**The solution.** I built the test *and* the contract. A clinical extraction benchmark with **deliberately degraded** documents and labels derived from the generator's source — so ground truth is exact and the evaluation is trustworthy. Plus a **conformal layer** that converts confidence into a review policy with a distribution-free error budget.

**One sentence:** *an extraction pipeline whose reliability claim is falsifiable — a benchmark that bites, and a review policy that holds a stated error budget with a proved guarantee.*

## What it is (the four pillars, one line each)

1. **A hard benchmark** — degradation engine, labels-from-source, a failure taxonomy of *where* extraction breaks.
2. **Abstention as a statistical contract** — per-field conformal prediction, and a review-volume vs error Pareto curve instead of a hand-picked threshold.
3. **Grounding and safety** — mandatory evidence spans, document-borne prompt injection, PHI re-identification, an EU AI Act model card.
4. **The Spanish axis** — CIE-10-ES coding via retrieval, hierarchy-aware metrics, and the first *LLM-era, degradation-conditioned* evaluation on ES/EN code-switched notes. **Not "the first"**: CodiEsp (CLEF eHealth 2020) already covers Spanish clinical coding — cite it, don't claim novelty over it.

## Proof (what the demo must show)

The two numbers the whole project is built to produce:

| Claim | Measured as |
|---|---|
| **"X% of critical-field errors caught at Y% review volume"** | critical-field weighted miss rate vs review volume |
| **"…with a proved guarantee"** | empirical coverage within ±2 pp of the conformal target, per field |

Plus: the **Pareto curve** (three lines: heuristic, calibrated, conformal), the **failure taxonomy** table, and the **ES vs EN** comparison.

## 30-second version

> "Companies are putting LLMs into document pipelines where one wrong field is expensive — a missed allergy, a wrong billing code. Everyone answers with a confidence score and an accuracy number from a clean test set. Neither survives a real document, because neither is falsifiable. So I built the test and the contract: a clinical extraction benchmark on deliberately degraded documents with exact labels, and a conformal review policy that holds a 2% error budget — so I can say 'we catch X% of critical errors at Y% review cost', and *prove* the coverage. The same framing transfers to banking, insurance, energy — anywhere unstructured documents become validated structured data."

## 2-minute script

**0:00** — "When an LLM reads a discharge summary and gets the allergy wrong, who catches it? Today: a confidence score nobody can validate, and an accuracy number from a clean test set."

**0:20** — "The problem isn't extraction quality. It's that the reliability claim isn't falsifiable. So I stopped trying to extract better and built the test instead."

**0:35** — "Two things. One: a benchmark that bites — synthetic patients from a generator, rendered into Spanish and English notes, then deliberately degraded seven ways, with ground truth taken from the source record so labels are exact. Two: a conformal layer that turns per-field uncertainty into a review policy with a distribution-free guarantee."

**1:05** — *[Demo: upload a degraded note → show extracted FHIR with evidence spans → show the field flagged for review → show the Pareto curve]*

**1:30** — "The headline: X% of critical-field errors caught at Y% review volume, with coverage validated within two points of target. And here's the failure taxonomy — which corruption breaks which field, measured, not asserted."

**1:50** — "It matters because this framing is the universal enterprise document problem, and because nobody has published this in Spanish. Happy to take questions."

## Demo beats (what a reviewer must see)

1. A **degraded** document going in — visibly messy, and *not* cherry-picked clean.
2. The extracted resources with the **evidence span highlighted** for one field.
3. One field **deliberately flagged for review**, so the policy is visible, not theoretical.
4. The **Pareto curve**, and the coverage line sitting on target.

## Judging / criteria mapping

| Criterion | Evidence |
|---|---|
| Innovation | the falsifiability framing; the benchmark; the Spanish axis |
| Technical depth | conformal coverage, harm-weighted metrics, degradation ablation, injection + re-ID evals |
| Rigour | baselines B0–B3, N=3 with CIs, sensitivity tests, no cherry-picked seeds |
| Impact | transfers to banking/insurance/energy; EU AI Act framing |
| Polish | deployed demo, eval gate green in CI, README with the metric table |

## Likely questions, with honest answers

**Q: Why synthetic data and not MIMIC or i2b2?**
A: MIMIC is DUA-gated, so a reviewer can't rerun my numbers — that kills the point. And I need to *vary* degradation to attribute failures, which curated data doesn't allow. I measured the realism gap against public non-PHI text and report it. Limitation: synthetic won't match the messiest real inputs.

**Q: Isn't this just prompt engineering plus a schema validator?**
A: The extractor is the least interesting part, deliberately — it's boring so the measurement isn't confounded. The contributions are the benchmark and the guarantee.

**Q: Why conformal rather than a calibrated threshold?**
A: Coverage is distribution-free and finite-sample valid. But I don't assert that — I report all three (heuristic, calibrated, conformal) on the same Pareto curve.

**Q: Does a missed field actually hurt a downstream task?**
A: I didn't measure it, and that's the honest answer. It's why my headline is harm-weighted miss rather than F1 — and why downstream impact is the obvious next step.

**Q: Why FHIR and CIE-10-ES?**
A: FHIR because it's the interoperability standard, which makes validation meaningful rather than decorative. CIE-10-ES because that's the gap — there's no public evaluation of clinical extraction on Spanish and code-switched notes.

**Q: Why PySynthea over upstream Synthea?**
A: Python-native (no JVM in the repro path), seeded and therefore reproducible, resources bundled, FHIR-native output. It has no CSV export, so I own the flattening layer — which is better anyway, since it keeps the ground truth independent of the generator's schema choices.

**Q: Why orchestrate at all? Isn't a single agent simpler?**
A: It is, and that's why v1 shipped as a single agent first. v2 is measured against it on the same benchmark: accuracy, € per run, latency, and whether I can attribute a wrong field to one agent. If the delta doesn't justify the architecture, I report that — the negative result is the deliverable.

**Q: What's the weakest part?**
A: Synthetic data, and the absence of a downstream-task evaluation. Both are documented in the design, and both are the first things I'd fix with more time.

**Q: What would you do with another three months?**
A: Real-data validation under a data-use agreement, a downstream retrieval/coding task to translate "missed field" into "harm", and two more document types.

## Limitations (state them before you're asked — it scores higher)

- Synthetic only; the realism gap is measured but not eliminated.
- Absence and negation are modelled, but temporal reasoning across encounters is not.
- The harm weights are a documented judgment with a sensitivity test, not clinical ground truth.
- Review *volume* is modelled; review *time* is not.
- Single language pair (ES/EN); no Catalan.

## CV bullets

- `Built a clinical document-extraction benchmark (degraded synthetic corpus, labels derived from source) and a conformal review policy holding a 2% critical-field error budget at Y% review volume, with validated distribution-free coverage and a published failure taxonomy.`
- `Measured where LLM extraction breaks: per-degradation ablation over 7 corruption classes with harm-weighted field metrics, four baselines, N=3 runs and bootstrap CIs.`
- `Shipped a Spanish / CIE-10-ES coding path with hierarchy-aware metrics, evaluated on ES/EN code-switched notes against the CodiEsp baseline.`

## README hero block

```markdown
# Clinical Document Intelligence

> Can you trust an LLM to turn a discharge summary into validated FHIR?
> Here's the benchmark that answers it — and the review policy that proves its error budget.

**Live demo:** [url] · **Benchmark:** [Zenodo DOI]

## Why this exists

Everyone reports an accuracy number from a clean test set. Nobody measures where
extraction *breaks*, and confidence scores are unfalsifiable. This project builds the
test: degraded documents with exact labels, and a conformal review policy with a
distribution-free coverage guarantee.

## Key result

| Metric | Value |
|---|---|
| Critical-field errors caught @ Y% review | X% |
| Empirical coverage (target 1−α) | X% ± 2 pp |
| vs zero-shot LLM baseline | +X F1, −Y% review volume |
```

## Anti-patterns to avoid

- Opening with "so basically we used AI to…" or naming the stack first.
- Showing a clean document in the demo — it undercuts the whole point.
- Claiming "novel" without naming the gap.
- Hiding the negative result if coverage fails — *reporting* it is the stronger move.
- Two main messages in one pitch. There is one: **falsifiability**.
