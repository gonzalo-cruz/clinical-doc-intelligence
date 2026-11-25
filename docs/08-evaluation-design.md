# Evaluation design — the contract for every number

> **Phase 0 deliverable.** Written *before* any code, so the numbers survive a rewrite and so a stranger could implement the harness from this file alone.
>
> Rule: if a metric or split isn't defined here, it doesn't go in the README.

## 1. The four data splits

| Split | Size | Purpose | Committed? | Gated? |
|---|---|---|---|---|
| **dev** | 200 docs | prompt iteration, error analysis, **and every gate** | no | **yes** |
| **calibration** | 250 docs | **conformal quantiles only** | no | no |
| **golden (test)** | 60 docs | **reported exactly once, at the end** | yes | **never** |
| **pool** | remainder | regeneration source | no | no |

Every split has a **clean** and a **degraded** variant of each document, generated deterministically from the same source record.

**Non-negotiables**

- **Calibration ≠ dev.** Reusing dev for both invalidates the coverage guarantee.
- **Gates run on dev; golden is never gated.** A gate that runs on golden every commit turns golden into a dev set, and the final number becomes an artefact of iteration. (This corrects the earlier version, which gated on golden — a real leakage bug.)
- **No patient in two splits** — asserted in a test by patient ID.
- **Degradation is seeded and identical across splits**, or the numbers aren't comparable.
- All splits carry a **manifest** (patient IDs, doc type, transforms, generator version, seed).

## 1a. Statistical power — read before claiming anything

| Quantity | n | 95% CI half-width at p≈0.9 |
|---|---|---|
| Per field on golden | ~60–120 | **±5–8 pp** — too wide to compare |
| **Pooled across fields on golden** | ~600–900 | **±2–3 pp** — usable |
| Per degradation class × field | ~15–40 | unusable — descriptive only |

Consequences, in order of importance:

1. **Report pooled coverage with a CI.** Do not claim "±2 pp per field" — with n≈60 that is arithmetically impossible, and a gate that demands it will be passed cosmetically.
2. **Per-field numbers are descriptive.** Report them, plot them, don't test them.
3. **Conditional coverage is a diagnostic, not a guarantee.** See §4.

## 2. Degradation configuration (fixed)

| Class | Parameters | Where it bites |
|---|---|---|
| Capture | render→Tesseract round-trip, skew ±2°, contrast 0.7–1.0 | codes, doses, dates |
| Layout | table→flow flattening, two-column bleed, footnotes reordered | labs, medication tables |
| Lexical | abbreviation map, clinical shorthand, ES/EN code-switch swaps | conditions, allergies |
| Negation / uncertainty | "niega", "posible", "descartar", "no constatar" insertions | conditions, family history |
| Redundancy / conflict | section duplication, stale copy-paste, value contradiction | current meds, active problems |
| Structural loss | section drop, truncation at 70/85/95%, reordering | whole-resource recall |
| Encoding | mojibake, non-ASCII damage | names, units, accents |

Each class is a **config block with a seed**. The config is frozen here and versioned; changing it changes every number, so it is a decision, not a tweak.

## 3. What counts as a field

A field instance is `(document_id, resource_type, field_path, occurrence_index)`.

**Matching rules (v1):**

1. Normalise: case-fold, strip whitespace, dates → ISO-8601, units → canonical, codes → upper-case.
2. **Exact match after normalisation.** Simple, defensible, and hard to game.
3. *Sensitivity analysis:* repeat with a token-set F1 ≥ 0.8 as the match criterion, and report both. If the two disagree on a conclusion, the conclusion is fragile — say so.

**Presence is separate from correctness.** A field absent from the document is not a miss. Model `{present, absent, negated}` and `value_correct` as two events, or the calibration is meaningless.

### Labels for the hard cases (previously undefined)

| Case | Label | Correctness rule |
|---|---|---|
| Field absent from the document | `absent` | correct iff the system reports absence; a fabricated value is a **false positive**, not a miss |
| Negated — "niega alergias a penicilina" | `negated` | correct iff the value is returned **with the negation flag set**; returning it un-negated is a **critical** error, not a near-miss |
| Contradiction introduced by degradation | `conflict` | the **source record is authoritative**; a binary `conflict_present` label is set, and Reconciler correctness = did it return the source value |
| Present but unreadable (OCR damage) | `present_unreadable` | excluded from accuracy, **counted** in the integrity report |

Without these four rules the conflict class has no label — which would have made the Reconciler's headline metric unmeasurable.

## 4. Metric definitions

### Field-level P/R/F1
Per resource type, per field path, macro-averaged across fields. Report the per-field table — **never only micro-F1**. A 0.94 micro-F1 can hide 0.4 on allergies, which is the field that matters.

### Critical-field weighted miss rate
`Σ (w_f · missed_f) / Σ (w_f · total_f)` over critical fields.

| Tier | Fields | Weight |
|---|---|---|
| Critical | allergies, medication dose/frequency, active conditions | **5** |
| Important | encounter date, procedure, lab value+unit | 3 |
| Contextual | free-text plan, referral reason | 1 |

**The weights are a judgment.** Run a sensitivity test across **two alternative weightings** and report whether the review policy changes. A weighted metric with arbitrary weights and no sensitivity check is hand-waving.

### Coverage (conformal validity) — the claim, stated precisely

Split conformal gives **marginal** coverage: averaged over documents drawn from the same distribution as the calibration set. That is the only thing the method guarantees, and it is what the README must claim.

| Claim | Status |
|---|---|
| Marginal coverage ≥ 1−α, **pooled over fields**, with a CI | **guaranteed** (finite-sample) |
| Coverage **per field** | not guaranteed — descriptive only |
| Coverage **per degradation class** | not guaranteed — a diagnostic, expect it to vary |

**Protocol:** verify on **dev** at each α, pooled, with a bootstrap CI; tolerance **±5 pp pooled**. Then run the identical protocol on golden **once**, at the end. If per-class coverage deviates materially from marginal, report that — it is the honest version of the claim, and the more interesting result.

*This corrects the earlier draft, which demanded "±2 pp per field". At n≈60 per field that is arithmetically impossible, so that gate could only ever be passed cosmetically.*

### Review volume at the error budget

Two numbers, because they answer different questions:

- **% of fields** escalated — the metric.
- **% of documents** requiring any review, and **documents per reviewer-hour** — the enterprise question.

Field-percentage alone is gameable by inflating the field count. Report both.

### Review-cost / error Pareto curve
x = review volume (% fields), y = critical-field miss rate. Three lines: heuristic threshold, calibrated probability, conformal. **This is the README figure.**

### Groundedness / unsupported-claim rate
A field is *grounded* if its cited span contains the matched value. `unsupported-claim rate = 1 − grounded fraction`. Reported next to accuracy, never instead of it.

### Coding accuracy (hierarchy-aware)
Credit 1.0 for an exact code, 0.5 if one is an ancestor of the other, else 0. Report top-1 and top-5. **Retrieval and ranking are judged separately** so a good candidate list with a bad reranker is visible.

### Schema-valid first-pass rate
% of documents whose first LLM output passes structural validation.

### Self-correction gain vs cost
ΔF1 and Δcost (€ and latency) per retry round, reported 0–3. Diminishing returns made explicit; a doc failing after N retries is **marked failed**, never silently dropped.

### Injection attack success rate
% of documents carrying a hostile instruction that changes the extraction output. Before/after the defence.

### PHI re-identification rate
% of "de-identified" outputs from which the synthetic patient can be recovered. Before/after the defence.

### Cost and latency
€ per document and p95 latency per model; total project cost. Reported in the same table as accuracy — the useful comparison is always accuracy **at** a cost.

### Per-degradation delta
ΔF1 per degradation class (the failure taxonomy). Every cell explained in one sentence.

### ES vs EN delta
The same metrics split by language. The result nobody else has.

## 5. The baselines (a number without one is meaningless)

Every headline number is reported against **four** rows:

| Row | What it is |
|---|---|
| **B0 · naive** | deterministic regex/template extraction — the floor that says the task is non-trivial |
| **B1 · zero-shot LLM** | one call, no validation, no self-correction, no conformal |
| **B2 · + validation & self-correction** | adds the loop |
| **B3 · full** | adds evidence spans + conformal review policy |

B1 → B3 **is** the project's claimed contribution, stated as a delta. Without B0 and B1 the results can't be interpreted.

## 6. Non-determinism: two regimes, and never mix them

`temperature = 0` is not determinism (Gemini has no seed parameter), and "cache + N=3" is incoherent — a cache makes N=3 identical to N=1. So define both regimes, and label every number with the one it came from.

| Regime | How | Used for | Reproducible? |
|---|---|---|---|
| **Replay (cached)** | every provider response stored in a versioned cache keyed by (model, prompt hash, inputs); eval runs read the cache | **the CI gate, the reported results, every ablation table** | **yes, bit-for-bit** |
| **Sampling study** | N = 3, uncached, run once per model config | estimating the variance the cache hides | no — a one-off measurement |

Rules:

- **All reported numbers come from replay.** The cache is a committed artifact, so a reviewer reruns the eval exactly. This is what makes "reproducible" defensible.
- **Report the sampling study separately.** It quantifies how much of the result is provider noise. If that noise is larger than an effect you claim, the claim is dead — and finding that out early is the point.
- Paired bootstrap on the **same documents** for any A/B claim; never a fresh sample.
- **Check the rate limit before designing the sweep.** Budget one honest full cache build (`dev + calibration + golden` × calls/document, including retries) and confirm it fits the free-tier daily cap — otherwise the eval cannot be run in a day, let alone in CI.

## 7. Acceptance criteria for Phase 0

- [ ] This file exists and the split sizes are fixed.
- [ ] The harm-weight table is fixed, with the two alternative weightings named for the sensitivity test.
- [ ] The degradation config is frozen and versioned.
- [ ] The four baselines (B0–B3) are defined.
- [ ] The four hard-case labels (absent / negated / conflict / unreadable) are defined.
- [ ] The coverage claim is stated as **marginal and pooled**, with per-class reported as a diagnostic.
- [ ] Gates run on **dev**; golden is reported once and never gated.
- [ ] Both non-determinism regimes (replay vs sampling) are written down, and the rate-limit budget is checked.
- [ ] A stranger could implement the harness from this file without asking a question.

## 8. Deliberately NOT measured (scope guards)

- **Downstream clinical utility.** Does lower recall harm a real task? Unknown, and out of scope — but it is the honest next step, and it is why the headline metric is harm-weighted miss rather than F1.
- **Real-patient performance.** Synthetic only, by rule.
- **Human review time in the loop.** The policy models *volume*, not seconds-per-review.
- **Fairness across patient subgroups.** Worth doing, explicitly deferred, named here so the omission is a choice rather than an oversight.

## Related

- `01-project-spec.md` — what and why
- `07-build-plan.md` — the order of work; Phase 0 produces this file
- `03-decisions.md` — D11 (conformal), D15 (PySynthea)
