# Evaluation design — the contract for every number

> **Phase 0 deliverable.** Written *before* any code, so the numbers survive a rewrite and so a stranger could implement the harness from this file alone.
>
> Rule: if a metric or split isn't defined here, it doesn't go in the README.

## 1. The four data splits

| Split | Size | Purpose | Committed? | Gated? |
|---|---|---|---|---|
| **dev** | 200 patients (400 ES/EN docs) | prompt iteration, error analysis, **and every gate** | no | **yes** |
| **calibration** | 300 patients (600 ES/EN docs) | **conformal thresholds only** | no | no |
| **golden (test)** | 60 patients (120 ES/EN docs) | **reported exactly once, at the end** | yes | **never** |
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

**Per-stratum power — the deployed claim.** The guarantee is per stratum, so the relevant n is
fields per stratum, not documents overall. Calibration is 600 documents from 300 patients (ES/EN,
about 300 documents per quality bucket); golden is 120 documents from 60 patients (~30 documents
per quality bucket). Pooled fields per stratum on golden land at roughly 150–225. Report per-stratum coverage with a **cluster
bootstrap CI** that resamples documents, not fields — fields inside one document are correlated. A
per-stratum CI wider than ±10 pp is descriptive; do not sell it as a guarantee.

## 2. Degradation configuration (fixed)

| Class | Parameters | Where it bites |
|---|---|---|
| Capture | seeded character-confusion OCR: 1-char confusions stay legible and scored, 15% of multi-char damage is unreadable; skew ±2°, contrast 0.7–1.0 (D38) | codes, doses, dates |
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

**Coded condition fields are scored in two steps.** `Condition.code` has a
mention and a code (D28/D30):

1. **Mention.** The system returns the diagnosis surface text and an evidence
   span. The span must contain the expected surface form, which is
   `expected_form(row, language)` — the Spanish label in the curated table, or
   the declared English `coding.display` fallback. It must **not** be required
   to contain the code: FC-14 removed bare codes from the text so coding cannot
   be solved by copying.
2. **Coding.** The mention is mapped to a canonical code and scored by the
   hierarchy-aware coding metric in §4, against the code, not the span.

The same split applies wherever a field is coded rather than stated: span
containment proves the mention, the value metric proves the code.

### Labels for the hard cases (previously undefined)

| Case | Label | Correctness rule |
|---|---|---|
| Field absent from the document | `absent` | correct iff the system reports absence; a fabricated value is a **false positive**, not a miss |
| Negated — "niega alergias a penicilina" | `negated` | correct iff the value is returned **with the negation flag set**; returning it un-negated is a **critical** error, not a near-miss |
| Contradiction introduced by degradation | `conflict` | the **source record is authoritative**; a binary `conflict_present` label is set, and system correctness = did it return the source value |
| Present but unreadable (OCR damage) | `present_unreadable` | excluded from accuracy, **counted** in the integrity report |

Without these four rules the conflict class has no label — which would have made the conflict metric unmeasurable.

## 4. Metric definitions

### Field-level P/R/F1
Per resource type, per field path, macro-averaged across fields. Report the per-field table — **never only micro-F1**. A 0.94 micro-F1 can hide 0.4 on allergies, which is the field that matters.

**The labels define the instance population.** A claimed instance the variant's label log does not contain is fabricated: it costs precision and earns no recall. Claiming absence for an unlabelled instance is not an error. (D44 — the first live LLM run made this measurable.)

**A coded condition enters every aggregate once.** `Condition.code` is one field
instance — critical, weight 5 — not a mention field plus a code field.

- **F1 and miss counts:** correct only when the coding step returns the
  canonical code after normalisation. A correct mention with a wrong code is a
  coding miss.
- **Weighted miss, flat/clinical-ten sensitivity, conformal strata:** use the
  same single instance. Adding the mention separately would double-weight
  conditions and make the review-volume and coverage numbers depend on an
  implementation detail.
- **Coding accuracy:** hierarchy-aware credit (exact 1.0, parent 0.5) is
  reported only here, never folded into F1.
- **Groundedness:** the only metric that consumes the mention span; it does not
  change the field count.

### Critical-field weighted miss rate
`Σ (w_f · missed_f) / Σ (w_f · total_f)` over critical fields.

| Tier | Fields (v3: the four resources) | Weight |
|---|---|---|
| Critical | allergy substance/reaction, medication dose/frequency, active condition code | **5** |
| Important | medication drug name, condition onset date, patient date of birth | 3 |
| Contextual | patient sex, patient name | 1 |

**The weights are a judgment.** Run a sensitivity test across **two alternative weightings** — **flat** (every field weight 1) and **clinically weighted** (10 / 3 / 1) — and report whether the review policy changes. A weighted metric with arbitrary weights and no sensitivity check is hand-waving.

### Coverage (conformal validity) — v3: Mondrian over observable strata

Split conformal alone gives **marginal** coverage, which hides exactly the failure this project is about: coverage
collapses under degradation. So the design changed.

**Deployed guarantee — Mondrian CP over 4 observable strata**

`stratum = quality bucket (2) × criticality (critical / non-critical)`, fields pooled within stratum.

- The quality bucket comes from a **cheap, observable proxy** at inference (parse confidence / OCR-quality score) —
  **never** from the degradation class, which is unknown in production.
- Thresholds fitted per stratum on the calibration split (600 documents, 300 patients × ES/EN).
- Claim: coverage ≥ 1−α **within each stratum**, pooled over fields, reported with a cluster bootstrap CI. A per-stratum CI wider than ±10 pp is descriptive, not a guarantee (see §1a).
- **Accounting (F3-01/D55).** Calibration is **conformal risk control**, not a score quantile. The loss of a threshold is the accepted-error indicator `1[score ≤ threshold and wrong]`, and the policy takes the largest threshold whose finite-sample bound `(accepted errors + 1) / (n + 1) ≤ α`. That bounds the expected accepted-error loss (accepted-and-wrong fields over all fields) by α, so expected coverage is ≥ 1−α per stratum under exchangeability. `coverage` is measured after the policy: accepted-and-correct plus every escalated field the reviewer resolves, over all fields. `auto_acceptance` (the share not escalated) is chosen endogenously by the budget and is **not** pinned near 1−α; `risk` is the conditional accepted-error rate among accepted fields, which risk control does **not** bound. Never read `auto_acceptance` as coverage.

**Why 4 and not 28.** 4 resources × 7 classes ≈ 10 docs per group → unstable thresholds and vacuous prediction sets
(everything flagged for review). Four strata keep ~75 docs each.

**Diagnostic — coverage by degradation class.** A separate table reports coverage per class. It is **not** a guarantee
(the class is unobservable at inference) but it shows *where* the marginal claim breaks — and that is a result, not a
footnote. A class that names a field target (capture, encoding, lexical, negation, conflict) is scored on the instances
it edited; a structural class (layout, section duplication/drop, truncation) is scored on every field of the document
it rewrote; a target-less leaf edit that changed no scored field enters no row (D56). The rows therefore overlap — a
field can be both OCR-damaged and negated — and never sum to the pooled total. Both `target` (1−α) and `floor`
(1−α−0.05) are reported, so a class that clears the Gate 3 tolerance while missing the deployed claim is visible.
Measured on dev (D56): every class misses 90 %; capture, encoding, lexical and negation also miss the 85 % floor on the
point estimate, while the four observable strata pass it (D55). OCR confusions and lost accents evade the structural
quality proxy (partially addressed by the template-free `ocr-noise-perplexity-v2` proxy in V2-02) (mojibake
is only partly visible), which is the mechanism behind the break; the table reports unreadable exclusions per class so
the row is read as conditioned on surviving damage.

**ACI (adaptive conformal inference).** The review queue produces labels, so α can be updated online: if coverage drops
below target, α tightens. Reported as long-run coverage over the review stream. This is the only mechanism that handles
*unobserved* shift.

**Accounting (F3-05/D59).** The loop updates `alpha_t + gamma * (alpha_target - loss_t)`, clipped to `(0, 1)`, and
refits every stratum's risk-controlled threshold at the new budget. An escalated field is resolved by review and
contributes no loss; an auto-accepted field needs a **sampled audit** (`audit_rate`, default 10 %) because the reviewed
set is not a random sample of the accepted tail (D57). The window loss reweights the audited share by the accepted count
(`accepted * wrong / audited / fields`). The signal is the **worst stratum** with at least five audited fields, not the
pooled average: one deployed `alpha_t` must react when one stratum slips while the others hide it. A window with no audit
holds `alpha_t` unchanged. The report tracks latent post-review coverage over the whole stream and over its second half;
the second half plus every populated stratum is the verdict. The first half is adaptation, so cumulative coverage can
sit below target while the loop recovers. On the degraded dev stream (calibration on clean+degraded, 5 replays of 400
notes, `gamma=0.02`, 10 % audit) the loop tightens from `alpha=0.1` to 0.030, holds 94.9 % long-run coverage with all
four strata at target, and costs 55.3 % review volume. The cost is the price of one global budget reacting to a
stratum-specific shift; a per-stratum `alpha_t` is the natural follow-up.

### Review volume at the error budget

Two numbers, because they answer different questions:

- **% of fields** escalated — the metric.
- **% of documents** requiring any review, and **documents per reviewer-hour** — the enterprise question.

Field-percentage alone is gameable by inflating the field count. Report both.

**Accounting (F3-04/D58).** The split-driven policy is the F3-01 accept/review
decision applied to a held-out split, and `conformal.json` now carries both
workloads (escalated fields / evaluable fields, and note variants with any
escalation / scored note variants) plus the pooled held-out accepted-error loss. The
denominator is note **variants**, not source documents: clean and degraded text
of one document are different notes a reviewer opens, and unioning them by
source id would measure "either variant needed review". Risk control takes the
largest certified threshold per stratum, so within observed-score thresholds
this is the least review that stays within the budget on the calibration split;
it is not a label-aware oracle minimum (F3-08) and not a held-out guarantee. The
certified bound is the calibration's per-stratum
`(accepted errors + 1) / (n + 1) <= alpha`; the reported loss is a measured
pooled rate, so a finite split can land on either side of alpha and a stratum
can be above alpha while the pool is below it. This summary does not
establish the `<= 2 %` critical-miss product target; that is Gate 3 and the
F3-07 Pareto curve.

### Review-cost / error Pareto curve
x = review volume (% fields reviewed over evaluable fields), y = critical-field miss rate. The miss is **stated** critical fields still wrong after review over stated critical fields; an escalated wrong field is resolved because review is modelled as perfect, and an absent critical label is not a miss. Three lines: heuristic threshold, calibrated probability, conformal. **This is the README figure.**

- **Heuristic threshold** sweeps one global cutoff on the label-free `heuristic-v1` score (`score <= threshold` accepts). It makes no coverage claim and is the naive reference.
- **Mondrian (conformal) CRC** refits the F3-01 per-stratum risk-controlled thresholds at each swept α on the calibration split. The evaluated split never touches a threshold, and this is the only curve with a finite-sample coverage claim.
- **Calibrated probability** is F3-08's out-of-fold score: a patient-grouped logistic probability of error from one-hot observable field, presence, evidence, document-quality and cue features. Its Mondrian thresholds are refitted from the out-of-fold calibration scores at each α; dev labels never fit a feature weight or a threshold.
- **Decoupled calibrated probability** keeps the F3-08 score but splits the budget: `alpha_critical` sweeps while `alpha_non_critical` stays fixed at 0.10. A uniform α over-covers non-critical fields, so tightening critical safety to the 2 % miss target spends reviewer capacity the critical target never asked for.

The sweep runs at several α (tight near the 2 % target) and at a 0.01 threshold grid. A point is dominated when another needs no more review and misses less; only non-dominated points are plotted, while the JSON keeps the full sweep (consecutive duplicate outcomes collapsed) and a `frontier` flag. The headline reading is the least-review point at or below the critical-miss target, reported with the grid it came from — not as an interpolation. The endpoint at full review is a zero miss by construction; the trade between the endpoints is the measurement.

`uv run eval pareto` writes `pareto.{json,md}` (gitignored) and, with `--figure`, the committed `docs/figures/pareto.svg`. `--non-critical-alpha` sets the fixed non-critical budget on the decoupled line (default 0.10). The default variant is **degraded**: the clean curve sits near the origin. This is a single-split measurement and does not replace Gate 3.

**F3-08 result.** The calibrated score is fitted on the calibration split only (5 patient-grouped folds, 60,478 fields, 300 patients; out-of-fold AUC 0.921, log loss 0.168, Brier 0.044). On the same degraded fields it moves the 2 %-target workload from 71.8 % (heuristic) / 75.9 % (heuristic-Mondrian) to **68.1 %** at 1.46 % miss, and the α = 0.10 operating point from 22.4 % to 10.4 % review at a comparable 21.7 % critical miss. This is the lever F3-07 identified: the observable score closes almost all of the label-aware ranking gap.

**F3-14 result.** The uniform calibrated row still spends the critical 0.0075 budget on non-critical fields. Holding `alpha_non_critical = 0.10` and sweeping only the critical budget reaches the same 1.46 % critical miss (70 / 4,800) at **37.1 %** degraded review (7,028 / 18,918), down from 68.1 % uniform and 75.9 % heuristic-Mondrian: 31.0 pp of degraded review is capacity the non-critical strata did not need. Combined clean + degraded the decoupled point is 26.8 % review (10,128 / 37,724); pooled non-critical coverage stays above 90 % (92.4 %), with high/non at 93.9 % and low/non at 88.7 % under its own 90 % target on this finite split. The calibration artifact records both budgets (`alpha`, `non_critical_alpha`), and omitting `--non-critical-alpha` keeps the uniform deployed default.

### Three-policy ablation at the error budget
`uv run eval ablation` scores the same dev fields (clean and degraded, 37,724) three ways at α = 0.10:

| Policy | low/critical review | low/non review | pooled review | h/c cov. | h/n cov. | l/c cov. | l/n cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| heuristic-v1 + Mondrian CRC | 63.5 % | 23.4 % | 11.2 % | 93.2 % | 93.9 % | 89.7 % | 88.7 % |
| calibrated score + one global threshold | 0.0 % | 12.0 % | 2.3 % | 93.2 % | 94.9 % | **67.8 %** | **84.7 %** |
| calibrated score + Mondrian CRC | **21.4 %** | **16.7 %** | **5.2 %** | 93.2 % | 93.9 % | 89.0 % | 88.7 % |

The **global** row is the ablation's control: pooling the strata before risk control looks cheap (2.3 % review) and destroys the per-stratum claim in the low-quality stratum (0.0 % review and 67.8 % coverage in low/critical). Its degraded at-target reading is 59.3 % review / 1.94 % miss, cheaper than either Mondrian line only because it accepts the low/critical errors. The Mondrian row keeps the guarantee and cuts low/critical review from 63.5 % to 21.4 % and low/non from 23.4 % to 16.7 %, for 0.7 / 0.0 pp of measured coverage. The calibrated low strata land at 89.0 % / 88.7 %, just below the 90 % target on this split (the heuristic row is 89.7 % / 88.7 %); all four strata stay above the 85 % Gate 3 floor, and the finite-sample claim is on the calibration, not on this measured split. The label-aware oracle floor for low/critical on this population is `32.2 % error − 10 % budget = 22.2 %` review; the calibrated policy reaches 21.4 %, 0.8 pp below the floor, because it accepts a few wrong fields and lands at 89.0 % coverage (0.9 pp under the 90 % target on this split). The ranking is recovered; the small difference is a finite split spending slightly less than the full budget, not a threshold-tuning question.

### Groundedness / unsupported-claim rate
A mention field is *grounded* if its cited span contains the expected surface form — `expected_form`, which for a condition is the diagnosis display term it prints, not its code (§3). A coded value is grounded through its mention, never by the code appearing in the text. The **unsupported-claim rate** is `1 − grounded fraction`; the report prints it in the same table as macro and micro F1, per field and per language, and as a clean → degraded delta (lower is better). It is a safety reading beside accuracy, never a replacement for it.

**Denominator.** Both rates use the claims that can be checked: a non-absent claim at a labelled instance whose variant prints a surface form. A claim at an instance the label log omits is already counted as fabricated and stays out, as does a field with no printable form. `report.json` carries `grounded_claims`, `grounded`, `unsupported_claims` and both rates; an empty denominator reports `null`, not `0`.

**Result (Gate 2 run, dev).** Unsupported-claim rate **0.0 % (0/15,762)** clean and **5.1 % (636/12,561)** degraded, against 99.8 % / 79.9 % macro F1 on the same rows. The 95 % paired document-bootstrap CI for the degraded rate is 3.6–6.6 pp; the clean run reached 0.0 % (0/15,762). The 500 degraded claims at instances the variant does not state (absent or unlabelled) are outside the denominator and already cost precision; they are not double-counted here.

The span predicate is the one extraction uses (`cdi.extract.surface.contains_surface_form`, D41), so a quote accepted at extraction cannot score ungrounded. Damage tolerance is the resolver's: the comparison normalises accents and whitespace but does not forgive a paraphrase.

### Coding accuracy (hierarchy-aware)
Credit 1.0 for an exact code, 0.5 if one is an ancestor of the other, else 0. Report top-1 and top-5. **Retrieval and ranking are judged separately** so a good candidate list with a bad reranker is visible.

**OOD coding on CodiEsp (FR-02).** CodiEsp ships diagnosis codes, not mention
spans, so the real-text measurement declares its localiser instead of inventing
gold. For each gold code present in the CIE-10-ES table, the longest contiguous
run of shared content tokens between the note and the code's official
description is the mention, and the run must carry a token with BM25 IDF ≥ 3.0
(a token in at most ~5 % of the table's descriptions). The mention is the note
text. Three denominators are reported separately — **coverage** (gold code
exists in the 2026 table), **evidencing** (a qualifying lexical run exists) and
**end to end** (coverage × evidencing × reranked top-1 over every annotated
instance) — and top-1/top-5/credit are conditional on evidencing. The number is
**oracle-mention and evidence-conditional**: the gold code selects the span,
never the answer, so it bounds the coding step and is never an end-to-end
coding claim. The synthetic control runs the identical procedure on rendered
Spanish notes, which is what makes the synthetic→real delta a corpus delta.
Full protocol, sweep and limits: `13-codesp-ood.md` (D76).

### Schema-valid first-pass rate
% of documents whose first LLM output passes structural validation.

### Self-correction gain vs cost
ΔF1 and Δcost (€ and latency) per retry round, reported 0–3. Diminishing returns made explicit; a doc failing after N retries is **marked failed**, never silently dropped.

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
| **B0 · naive** | deterministic regex/template extraction + **copy-the-code shortcut check** — the floor that says the task is non-trivial and confirms conditions aren't being solved by copying verbatim codes from the text (see D27/D28) |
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

- **All reported numbers come from replay.** The cache is a committed artifact, so a reviewer reruns the eval exactly. This is what makes "reproducible" defensible. The dev split is **not** committed, but it is reproducible: the generator version, seed and manifest are committed, so input hashes are stable across builds. If a generator change would alter those hashes, bump the cache version instead of silently reusing a stale cache.
- **Report the sampling study separately.** It quantifies how much of the result is provider noise. If that noise is larger than an effect you claim, the claim is dead — and finding that out early is the point.
- Paired bootstrap on the **same documents** for any A/B claim; never a fresh sample.
- **Check the rate limit before designing the sweep.** The corpus is 200 + 300 + 60 = 560 patients = 1,120 ES/EN documents; × 2 variants (clean/degraded) = **2,240 base calls**; with up to 3 attempts, budget **~6,720 calls**. Confirm the current Gemini free-tier requests-per-day in the console. If 6,720 exceeds it, build the cache over several days — it is committed — instead of trying to run it in one pass. CI reads the replay cache only.

## 7. Acceptance criteria for Phase 0

- [ ] This file exists and the split sizes are fixed.
- [ ] The harm-weight table is fixed, with the two alternative weightings named for the sensitivity test.
- [ ] The degradation config is frozen and versioned.
- [ ] The four baselines (B0–B3) are defined.
- [ ] The four hard-case labels (absent / negated / conflict / unreadable) are defined.
- [ ] The coverage claim is stated as **per stratum (Mondrian), pooled within stratum**, with per-class reported as a diagnostic.
- [ ] Gates run on **dev**; golden is reported once and never gated.
- [ ] Both non-determinism regimes (replay vs sampling) are written down, and the rate-limit budget is checked.
- [ ] A stranger could implement the harness from this file without asking a question.

## 8. Out-of-distribution evaluation — CodiEsp

**Purpose:** the only real (non-synthetic) Spanish clinical text in the evaluation. It tests whether the **coding step**
transfers.

**What it measures:** code assignment on 250 real Spanish clinical cases, hierarchy-aware (exact / parent / sibling,
top-k).

**What it cannot measure:** full-pipeline field extraction. CodiEsp carries codes, not FHIR annotations, and the document
type (case report) differs from a discharge summary. Say this plainly; overclaiming OOD is easy and fatal.

**Protocol:** download + checksum, never redistribute · the **diagnosis subtask only** (procedure is out of v3 scope)
· the same CIE-10-ES index and the same BM25 + rerank coder as the synthetic fixture; FR-02 calls no model, so prompts
are not part of this comparison · instance-level top-1/top-5 and hierarchy-aware credit conditional on lexical
evidencing, with coverage and evidencing reported as separate denominators (§4) · the test set has no
principal-diagnosis label, so evaluate the complete diagnosis code set · report the **synthetic→real delta**
explicitly — it is Pillar 4's headline.

## 9. Local vs frontier protocol

**Question:** at the same error budget, how much more review does a self-hostable model cost?

**Fixed:** documents (dev), prompts, schema, validation, decoder settings. **Varied:** the model.

| Report | Why |
|---|---|
| Review volume at ≤2% critical miss | the product number |
| €/document | API price vs amortised GPU cost — state the assumption |
| p95 latency and tokens/s | the operational number |
| GPU, VRAM, quantization | makes "self-hostable" checkable |
| The Pareto gap | the result |

**Rules:** no parity claim — report the gap. If the local model cannot reach the budget at any review volume, that *is*
the finding. Never call a Colab run "on-premise": say *self-hostable on commodity hardware* and state the hardware.

## 10. Deliberately NOT measured (scope guards)

- **Downstream clinical utility.** Does lower recall harm a real task? Unknown, and out of scope — but it is the honest next step, and it is why the headline metric is harm-weighted miss rather than F1.
- **Real-patient performance & real Spanish clinical prose.** The synthetic corpus is a controlled benchmark for schema enforcement, validation, scoring and degradation mechanics — **not** evidence about real Spanish clinical language (see `10-realism-gap.md`, D27). CodiEsp measures the *coding* step only on published Spanish case reports (not discharge summaries). Full-pipeline extraction on real discharge summaries is out of scope without a data-use agreement.
- **Human review time in the loop.** The policy models *volume*, not seconds-per-review.
- **Fairness across patient subgroups.** Worth doing, explicitly deferred, named here so the omission is a choice rather than an oversight.

## Related

- `01-project-spec.md` — what and why
- `07-build-plan.md` — the order of work; Phase 0 produces this file
- `03-decisions.md` — D11 (conformal), D15 (PySynthea)
