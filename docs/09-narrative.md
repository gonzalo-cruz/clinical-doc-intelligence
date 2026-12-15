# Narrative — why this exists, and how to say it

> The interview layer. Two audiences, one story: a **portfolio recruiter** (problem → stack → outcome) and an **ML reviewer** (methodology → controls → eval). Depth comes *after* the hook.
>
> Rule: lead with the question, never the stack. One number beats three adjectives.

## The story spine

**Problem → Insight → Solution → Proof → Impact**

## Why this exists

**The problem.** Enterprises are wiring LLMs into document workflows where a wrong field is expensive — a missed allergy, a wrong code on a claim, a stale medication. The industry's answer is a **confidence score** plus an **accuracy number from a curated test set**. Neither survives contact with a real document.

**The second problem — and the reason v3 exists.** When a reliability number is reported at all, it's reported as a single average. Coverage collapses exactly where it matters — scanned pages, broken tables, abbreviated Spanish — and a marginal number hides that completely.

**The insight.** The bottleneck isn't extraction quality. It's that **nobody can falsify the reliability claim**, and nobody reports it *per condition*.

> So the interesting problem isn't "extract better". It's **"make the reliability claim falsifiable."**

**The solution.** I built the test *and* the contract. A **controlled synthetic** clinical extraction benchmark with **deliberately degraded** documents, labels derived from the generator's source, and a measured realism gap against public Spanish text (`10-realism-gap.md`) — paired with coding-only OOD validation on CodiEsp and a **conformal layer** that converts confidence into a review policy with a distribution-free error budget.

**One sentence:** *an extraction pipeline whose reliability claim is falsifiable — a benchmark that bites, and a review policy that holds a stated error budget with a proved guarantee.*

## What it is (the four pillars, one line each)

1. **A hard benchmark** — degradation engine, labels-from-source, a failure taxonomy of *where* extraction breaks.
2. **Abstention as a statistical contract** — per-field conformal prediction, and a review-volume vs error Pareto curve instead of a hand-picked threshold.
3. **Grounding and documentation** — mandatory evidence spans, unsupported-claim rate, strict schema validation, and an EU AI Act–shaped model card.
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
5. One **Langfuse trace + Grafana coverage/drift panel** showing exact €/doc, rolling per-stratum coverage after a review action updates ACI `α_t`, and the MLflow bundle version serving the request.

## Judging / criteria mapping

| Criterion | Evidence |
|---|---|
| Innovation | the falsifiability framing; the benchmark; the Spanish axis |
| Technical depth | per-stratum conformal coverage, harm-weighted metrics, degradation ablation, OOD + local-vs-frontier comparison |
| Rigour | baselines B0–B3, N=3 with CIs, sensitivity tests, no cherry-picked seeds |
| Impact | transfers to banking/insurance/energy; EU AI Act framing |
| Polish | deployed demo, eval gate green in CI, README with the metric table |

## Likely questions, with honest answers

**Q: Why synthetic data and not MIMIC or i2b2?**
A: MIMIC is DUA-gated, so a reviewer can't rerun my numbers — that kills the point. And I need to *vary* degradation to attribute failures, which curated data doesn't allow. I measured the realism gap against 200 unannotated CodiEsp cases (`10-realism-gap.md`), caught two validity bugs in my own renderer (101-condition lifetime dumps and bare SNOMED codes printed verbatim), fixed both before running any LLM, and report the remaining gap as a declared limitation. CodiEsp stays the coding-only real-text check; the synthetic side is a controlled schema and degradation benchmark, not real Spanish clinical prose.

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

**Q: Why compare a local model to a frontier one?**
A: Because in European healthcare, "can it run inside our infrastructure" is a procurement question, not a preference. So I report both on the same error-budget curve: how much more review the self-hosted model costs, and at what €/document. The gap is the answer — not a competition.

**Q: How do you know coverage hasn't drifted after you deploy?**
A: Two signals at different speeds. Before human labels arrive, Prometheus tracks KS/PSI covariate drift on the observable quality proxy (OCR/character-noise/perplexity proxy, token length, ES/EN mix) against the calibration split. Once reviewers accept, edit, or reject items in the queue, those verdicts feed ACI `α_t` online and update rolling empirical coverage per Mondrian stratum. Both `QualityProxyDrift` and `CoverageBreach` alert rules are tested by injecting synthetic degraded traffic and proving they reach `FIRING` — and the whole serving bundle (prompts, schema, Mondrian quantiles) is versioned in MLflow Registry for zero-code rollback.

**Q: What's the weakest part?**
A: Synthetic data, and the absence of a downstream-task evaluation. Both are documented in the design, and both are the first things I'd fix with more time.

**Q: What would you do with another three months?**
A: Real-data validation under a data-use agreement, a downstream retrieval/coding task to translate "missed field" into "harm", and two more document types.

## Limitations (state them before you're asked — it scores higher)

- Controlled synthetic corpus for extraction/degradation mechanics; the realism gap against CodiEsp is measured (`10-realism-gap.md`, D27) and reported, not hidden. Real-text validation (CodiEsp) covers coding only over case reports, not discharge summaries.
- Absence and negation are modelled, but temporal reasoning across encounters is not.
- The harm weights are a documented judgment with a sensitivity test, not clinical ground truth.
- Review *volume* is modelled; review *time* is not.
- Single language pair (ES/EN); no Catalan.

## CV bullets

- `Built a controlled synthetic clinical extraction benchmark (degraded ES/EN corpus, labels derived from source, measured realism gap against CodiEsp) and a conformal review policy holding a 2% critical-field error budget at Y% review volume, with validated distribution-free coverage and a published failure taxonomy.`
- `Measured where LLM extraction breaks: per-degradation ablation over 7 corruption classes with harm-weighted field metrics, four baselines (incl. copy-code shortcut check), N=3 runs and bootstrap CIs.`
- `Shipped a Spanish / CIE-10-ES coding path with hierarchy-aware metrics, evaluated on ES/EN synthetic notes and out-of-distribution on CodiEsp.`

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
