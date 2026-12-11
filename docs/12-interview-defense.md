# Interview & Technical Defense Cheat Sheet

Everything you must be able to explain **cold, without reading the docs**, to defend `clinical-doc-intelligence` in a senior ML / AI-engineering interview or thesis/workshop review.

*(Internal prep doc — stripped during `FR-13` public release cleanup.)*

---

## 1. The 60-Second Pitch

> "I built an end-to-end clinical document-intelligence pipeline that turns ES/EN discharge summaries into validated FHIR R4 resources and CIE-10-ES codes, with a **finite-sample per-stratum coverage guarantee** and a **human-in-the-loop review policy**.
>
> Instead of reporting a single pooled F1, I built a 7-class degradation engine (`clinical-degradations`), proved where LLM extraction breaks under realistic noise (`99.8% → 79.9%` Macro F1; `0% → 36.1%` critical miss), and wrapped it in **Mondrian Conformal Risk Control** over 4 observable strata (`quality × criticality`) plus **online ACI** under shift.
>
> The key result is an ablation: an out-of-fold calibrated score (AUC `0.921`) **without** Mondrian stratification looks cheap (`2.3%` review) but silently collapses `low/critical` coverage to **`67.8%`**. Combining the calibrated score **with** Mondrian CRC restores all 4 strata above the 85% floor and cuts `low/critical` review from **`63.5% → 21.4%`** (oracle floor `22.2%`). Decoupling `α_critical` from `α_non_critical` cuts degraded review at `≤ 2%` critical miss from **`68.1% → 37.1%`** (`26.8%` clean+degraded combined) at `1.46%` miss."

---

## 2. Core Technical Decisions You Must Know Cold

### A. Conformal Risk Control vs. Label-Free Score Quantile (`F3-01`, `D55`) — *#1 question*

- **The trap:** Taking the `(1 − α)`-th quantile of a label-free score `s(x)` across all calibration fields only guarantees **`auto_acceptance ≈ 1 − α`** (90% accepted / 10% reviewed). It gives **zero** guarantee on correctness coverage — if a stratum has 30% errors, reviewing 10% caps even a perfect oracle at 80% coverage.
- **The right method (Mondrian Conformal Risk Control, Angelopoulos et al. 2024):**
  - Define the monotone accepted-error loss for field $i$ at threshold $\lambda$:
    $$L_i(\lambda) = \mathbf{1}\!\left[s(x_i) \le \lambda \;\wedge\; \hat{y}_i \neq y_i\right] \in \{0, 1\}$$
  - In each observable stratum $g \in \{\text{high}, \text{low}\} \times \{\text{critical}, \text{non-critical}\}$, pick the **largest** threshold $\hat{\lambda}_g$ such that:
    $$\frac{\sum_{i \in \mathcal{C}_g} L_i(\hat{\lambda}_g) + 1}{n_g + 1} \le \alpha$$
  - **Finite-sample guarantee (under exchangeability):** $\mathbb{E}[L_{\text{test}}(\hat{\lambda}_g) \mid G = g] \le \alpha \iff \text{Coverage}_g = 1 - P(\text{accepted error} \mid G = g) \ge 1 - \alpha$.
- **Four rates — never conflate them:**
  1. `auto_acceptance`: share of fields with $s(x) \le \hat{\lambda}_g$.
  2. `review`: $1 - \text{auto\_acceptance}$ (escalated to human).
  3. `coverage`: $(\text{accepted \& correct} + \text{escalated}) / \text{total fields} = 1 - \text{accepted errors} / \text{total fields}$. **This is what CRC bounds.**
  4. `risk` (conditional): $\text{accepted errors} / \text{accepted fields}$. Descriptive only — **not** bounded by CRC.
- **Degenerate strata:** If a stratum is empty or even accepting 0 fields violates the bound, $\hat{\lambda}_g = \text{None}$ → escalate 100% of fields (never invent a threshold). If a stratum has 0 errors, $\hat{\lambda}_g$ stays finite and `risk = 0.0` (never `NaN`).

### B. Why BOTH Calibrated Score AND Mondrian Stratification (`F3-08`, `D62`) — *#2 question*

Know all three rows at `α = 0.10` (37,724 `dev` fields, clean + degraded):

| Policy | `l/c` review | Pooled review | `l/c` cov. | Takeaway |
|---|---:|---:|---:|---|
| `heuristic-v1` + Mondrian CRC | 63.5% | 11.2% | 89.7% (pass) | Holds guarantee, wastes 3× review in `l/c` |
| Calibrated (AUC `0.921`) + global threshold | 0.0% | 2.3% | **67.8% (FAIL)** | Good probability score alone fails silently on hard strata |
| **Calibrated + Mondrian CRC** | **21.4%** | **5.2%** | **89.0% (pass)** | Hits the **22.2%** oracle floor; cuts total review in half |

- **Zero leakage protocol:** The L2 logistic scorer (19 observable feature groups: OCR digit-in-word anomalies, mojibake/non-ASCII ratios, value-vs-evidence edit distance, `structure-damage-v1`, field key/presence, negation/conflict cues) is fitted with **5-fold patient-grouped out-of-fold CV strictly on `calibration`** (300 patients / 600 docs / 60,478 fields). CRC thresholds are fitted on the **OOF scores** (each patient scored by a fold model that never saw it). `dev` is scored by the fold-model mean and never touches a weight or threshold. `golden` remains sealed.

### C. Why Decoupled `α_critical` vs `α_non_critical` (`F3-14`, `D63`) — *#3 question*

- Under a uniform `α = 0.0075` (to reach `≤ 2%` critical miss), Mondrian CRC forces *non-critical* strata to 99.25% coverage too — costing **68.1%** degraded review.
- Because Mondrian CRC calibrates each stratum independently, nothing requires `α_critical = α_non_critical`.
- Holding `α_non_critical = 0.10` (pooled non-critical coverage **92.4%**) and setting `α_critical = 0.0075` (`h/c` **99.4%**, `l/c` **99.2%**) hits the exact same **1.46%** critical miss (`70/4,800`) at **37.1%** degraded review (**26.8%** clean+degraded combined) — saving **31.0 pp** of reviewer workload.

### D. Degradation Blind Spots & Online ACI (`F3-02`, `F3-05`, `D56`, `D59`)

- **Why `F3-02` matters:** Even when all 4 observable strata pass ≥85%, unobserved degradation classes break underneath (`capture` **37.6%**, `encoding` **50.7%**, `lexical` **62.0%**, `negation` **75.3%**) because `structure-damage-v1` only sees section drops/duplication/mojibake, not character-level OCR confusions. That diagnostic directly guided the OCR/evidence features in `F3-08` and motivated online ACI.
- **How ACI works without oracle leakage:**
  - Escalated fields are reviewed (0 loss). Auto-accepted fields are randomly audited at `10%`.
  - Unbiased Horvitz-Thompson window loss per stratum: `loss = (accepted * audited_wrong / audited) / fields`.
  - Update on the **worst stratum** (with ≥ 5 audited fields, so no single stratum drifts silently):
    $$\alpha_{t+1} = \operatorname{clip}\!\big(\alpha_t + \gamma (\alpha_{\text{target}} - \text{loss}_t),\; \alpha_{\min},\; \alpha_{\max}\big)$$
  - On a shifted degraded-only stream (`5 × 400 = 94,590` fields), `α_t` adapts `0.100 → 0.030` and holds **94.9%** post-warm-up coverage (`4/4` strata ≥ 90%).
  - **Honest trade-off:** One shared `α_t` rescuing `high/*` under pure degradation over-tightens `low/critical` (`98.3%` coverage at `89.1%` review). Per-stratum `α_{t,g}` would save review at the cost of slower per-stratum convergence.

### E. Extraction, Validation, Self-Correction & Coding (`F2`, `F3-06`)

- **B1 → B2 → B3 on degraded `dev` (400 docs, paired document bootstrap):**
  - **B1** (`max-retries 0`, strict FHIR/evidence gate): `46.1%` Macro F1, `76.6%` critical miss, `223/400` failed docs.
  - **B2** (`+ self-correction`, max 2 retries): **`79.9%`** Macro F1 (**+33.8 pp**), **`36.1%`** critical miss (**−40.5 pp**), recovers `180/223` failed docs. Round 1 recovers ~98% of recoverable docs; round 2 has almost zero marginal return.
  - **B3** (`+ Mondrian CRC`, `α = 0.10`): **`85.0%`** coverage (**+10.3 pp**), **`21.4%`** critical miss (**−14.7 pp**) at `22.4%` review (`10.4%` with calibrated score).
- **Evidence spans (`FE-03`, `F3-09`):** Every claim must cite a verbatim span containing its normalised surface form (a condition's display term, never its code). Unsupported-claim rate is reported *beside* F1 (`0.0%` clean, `5.1%` degraded).
- **Separation of extraction and coding (`D30`, `D53`):** Extraction outputs printed display terms (never invents SNOMED/ICD codes); CIE-10-ES coding (`FE-06`/`FE-07`) is evaluated separately (BM25 retrieval recall@20 vs lexical reranker top-1, so retrieval recall is visible as the ceiling).
- **Cost, replay, and provider noise (`FE-08`–`FE-10`, `FO-02`):**
  - Replay cache keyed by `(model, prompt, schema, temperature, reasoning)` makes reruns byte-identical at €0 (`1,069/1,069` cache hits).
  - Uncached N=3 sampling study (`D51`) quantifies live provider variance (`SD 2.7–3.4 pp`; ~1 in 5 stable values shifts evidence span).
  - Local `traces.json` is the source of truth and **aborts the run** if tokens/EUR disagree with `costs.json`; Langfuse is an opt-in mirror (`D49`). Total LLM spend across full `dev` + `calibration` = **€3.27** (`€1.24` + `€2.03`).

---

## 3. Hard Follow-Up Questions & Honest Answers

1. **"Isn't `99.8%` clean Macro F1 suspiciously high?"**
   - Yes, because Synthea clean notes are short, list-shaped, deterministic templates (`125` median tokens, `70.5%` bullet lines — measured in [docs/10-realism-gap.md](10-realism-gap.md)). Clean `99.8%` is a sanity floor showing the schema/prompt/validator have no bugs; the actual test is the **−19.9 pp** drop under degradation and **CodiEsp OOD (`F4`)**.
2. **"Isn't your calibrated logistic score overfitting to your own synthetic degradation artifacts?"**
   - Valid concern. It is strictly out-of-fold across patients on `calibration`, so it doesn't overfit `dev`, **but** it *does* learn signatures of our synthetic corruption engine (like `mi9raña` digit-in-word OCR noise). It proves the statistical machinery works in-distribution; transfer to real Spanish clinical prose is what `F4` (CodiEsp) tests, and online ACI (`F3-05`) is what handles distribution shift when static features degrade.
3. **"What if the human reviewer makes mistakes?"**
   - All F3 coverage/Pareto/ACI numbers explicitly model review as perfect (disclosed in every report). If a reviewer has error rate $e_r$, actual post-policy coverage drops by $\text{review\_volume} \times e_r$. In production, dual-review or audit sampling on reviewer edits bounds $e_r$.
4. **"Why document/cluster bootstrap instead of field bootstrap?"**
   - Fields inside the same clinical note are correlated (if a note is badly OCR'd or fails validation, all ~40 fields fail together). Resampling fields independently would artificially shrink CIs by ~5–6×. Resampling **documents** (and drawing clean+degraded twins together for paired Δ) respects the true correlation structure.
5. **"Why 4 strata instead of 28 (4 resources × 7 degradation classes)?"**
   - Two reasons: (a) degradation class is **unobservable** at inference in production — you can only condition deployed quantiles on observable features; (b) 28 strata would leave ~10 docs/stratum, causing noisy quantiles and vacuous 100%-review sets. Four strata keep ~150–300 docs each.
6. **"Why `deepseek-flash --reasoning off` instead of a reasoning model or Gemini?"**
   - Default `reasoning=high` spent ~7.5k completion tokens per call and stalled/truncated on noisy notes; `--reasoning off` cut output to ~2.2k tokens, eliminated timeouts, cleared 94.6% schema validity on 800 variants in ~8.5 min for **€1.24**, and the LiteLLM adapter stays provider-neutral.

---

## 4. Active-Recall Self-Test (Quiz Yourself Cold)

Close everything above and answer these out loud in ≤30 seconds each:

1. What is the difference between a `(1 − α)` score quantile and Conformal Risk Control? Why did the score quantile fail in `low/critical`?
2. Write the finite-sample CRC condition for stratum $g$ and state the exact expectation it guarantees.
3. Why does CRC *not* bound conditional `risk` (`accepted_errors / accepted`)?
4. In the 3-row ablation, why did a 0.921-AUC calibrated score drop `low/critical` coverage to `67.8%`?
5. Why did decoupling `α_critical = 0.0075` from `α_non_critical = 0.10` cut degraded review from `68.1% → 37.1%` without changing critical miss (`1.46%`)?
6. How does `F3-08` prevent data leakage between feature training, CRC threshold fitting, and `dev` evaluation?
7. How does ACI estimate accepted-error loss without seeing ground truth on auto-accepted fields?
8. Why does `eval` use a paired **document** bootstrap instead of resampling fields?
9. What is the declared realism gap between your synthetic corpus and CodiEsp?
10. What happens if `traces.json` disagrees with `costs.json`, and why is Langfuse not the source of truth?
