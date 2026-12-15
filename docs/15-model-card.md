# Model card and risk register — Clinical Document Intelligence

> **Version:** 0.1.0 (pre-v1). **Last updated:** 2026-12-15.
> **Status:** Living document. Evaluated on synthetic `dev` / `calibration`,
> on the once-only final `golden` read, and on CodiEsp coding; a clinical blind
> expert review is still pending. An LLM proxy review of the harm weights is
> recorded in `18-blind-review-results.md` but is not a clinical validation.
>
> This is a technical model card and lightweight risk register for a research
> prototype. It is **not legal advice, not a conformity assessment, and it is
> not a compliance claim**.

## 1. EU AI Act framing

Clinical coding support is treated as a **high-risk candidate by design**. Under
Regulation (EU) 2024/1689 (the EU AI Act), classification depends on the
provider's intended purpose and the system's role: an AI system can be high-risk
as a safety component of a product covered by Annex I (for example, the Medical
Device Regulation) or when it falls within an Annex III use case (for example,
emergency first-response triage). Administrative coding support can fall outside
the high-risk categories if it never informs clinical decisions, but this
project handles allergy, medication dose/frequency, and diagnosis codes that can
feed clinical or reimbursement decisions. We therefore design against the
high-risk provider/deployer controls below and state the gaps plainly.

**We do not claim compliance.** There is no CE marking, notified-body
assessment, full quality management system, clinical validation on real
patients, or legal classification sign-off. The claim is narrower: the system
is **designed to be defensible** and its limitations are measured and
documented. Final classification and obligations are for the deployer and
qualified legal/regulatory review to determine for the specific intended use
and jurisdiction.

| AI Act area | Obligation in outline | What exists in this repo | Gap / open item |
|---|---|---|---|
| Art. 9 — risk management | Continuous risk identification and mitigation | This risk register; declared limits; eval gates; failure taxonomy | No formal clinical hazard analysis or ISO 14971 process |
| Art. 10 — data governance | Relevant, representative, error-checked data | Seeded synthetic corpus with source-record labels; CodiEsp checksummed, never redistributed; realism-gap study | Synthetic text is not real Spanish prose; no real-patient validation or bias audit on protected groups |
| Art. 11 — technical documentation | Design, purpose, performance and limits documented | This card; `01-project-spec.md`; `08-evaluation-design.md`; decision log; ops runbook | Living research doc, not a controlled technical file |
| Art. 12 — record-keeping | Automatic logging of events | `traces.json` ledger with token/cost reconciliation; MLflow run and bundle registry; optional Langfuse mirror | No tamper-evident retention policy or production audit store |
| Art. 13 — transparency | Clear instructions and disclosure of AI use | Evidence spans on fields; model/version stamps; this card; measured limitations | No end-user instruction leaflet or UI disclosure yet |
| Art. 14 — human oversight | Effective human oversight and ability to intervene | Review queue (accept / edit / reject); escalated fields; sampled audits; online ACI | Simulated perfect reviewer in metrics; reviewer protocol and error rate not yet measured (pending blind expert review) |
| Art. 15 — accuracy, robustness, cybersecurity | Declared metrics, resilience to shift and adversarial input | Dev/calibration metrics; CI eval gate; replay cache; drift and coverage alerts; validation/self-correction | OOD collapse on CodiEsp; no prompt-injection or PHI-re-identification evaluation (cut in D18); live-serving auth, per-client rate limiting and daily EUR spend breaker are implemented (V2-06), while the public replay demo remains auth-free |
| Art. 17 — quality management | Documented QMS and change control | Decision log; frozen benchmark; bundle promotion/rollback; CI gate; runbook | Not a certified QMS; no formal CAPA or supplier-management process |
| Art. 72 — post-market monitoring | Ongoing monitoring and feedback | Prometheus/Grafana metrics; proven-red coverage, drift, review and latency alerts; runbook | No real deployment or post-market surveillance process yet |
| Art. 73 — serious incidents | Reporting and corrective action | Rollback/restart procedure in `11-ops-runbook.md`; trace logs | No formal incident-reporting workflow or notified-body process |

**GDPR / EHDS note.** The repository uses synthetic data only and forbids real
patient data, `.env` files and PHI in commits. Any deployment on real health
data would require a separate legal basis, DPIA, access control, retention and
security work, and EHDS/GDPR review. None of that is claimed here.

## 2. System description

| Item | Description |
|---|---|
| System | `clinical-doc-intelligence` v0.1.0 |
| Document type | Discharge Summary, Spanish and English |
| Output | FHIR R4 resources: `Patient`, `Condition`, `MedicationRequest`, `AllergyIntolerance` |
| Extraction | LiteLLM client, prompt `v1`, `--reasoning off`, strict JSON schema, mandatory verbatim evidence span per field, bounded self-correction (up to 2 retries), Pydantic + `fhir.resources` validation |
| Evaluated frontier model | `deepseek/deepseek-flash`; provider-neutral adapter exists, but only this model is benchmarked on dev |
| Local baseline | `Qwen/Qwen2.5-7B-Instruct-AWQ` (4-bit AWQ, group 128) on vLLM with the portable draft-07 JSON Schema; reported as a gap, not a production default |
| Coding | CIE-10-ES (6th edition, January 2026) BM25 retrieval (pool 20) + lexical reranker; condition codes are scored separately from the mention |
| Risk score | `calibrated-lr-v1`: logistic model over observable field, presence, evidence, quality-proxy and cue features, fitted out-of-fold on `calibration` (5 patient-grouped folds; synthetic OOF AUC 0.921, Brier 0.044) |
| Review policy | Mondrian conformal risk control over 4 observable strata (`quality bucket × criticality`); `ocr-noise-perplexity-v2` template-free quality proxy; default decoupled budgets `α_critical = 0.0075`, `α_non_critical = 0.10`; uniform `α = 0.10` alternative; online ACI updates `α_t` from review and 10 % audit labels |
| Human interface | FastAPI extraction + review queue endpoints; `CDI_DEMO_MODE=replay` demo fallback |
| Training | No model fine-tuning or training by this project. Fitted components are the scorer and conformal thresholds, fitted only on `calibration`; `golden` was unsealed once after those were frozen (`19-golden-results.md`) |

### Data and provenance

- **Synthetic corpus:** `tietai-synthea==1.5.0`, Spain locale, seed `20260101`,
  620-patient source pool. Labels come from the generator record, never
  hand-edited. Splits: `dev` 200 patients / 800 note variants (clean + degraded),
  `calibration` 300 patients / 600 documents, `golden` 60 patients / 120
  documents (unsealed once in FR-09), remainder in the pool.
- **Degradation:** seven seeded classes in the standalone
  `clinical-degradations` package (capture, layout, lexical, negation/conflict,
  structural loss, encoding).
- **Real-text OOD:** CodiEsp (CLEF eHealth 2020, CC-BY-4.0) diagnosis annotations
  used for coding-only measurement; the full archive is downloaded locally,
  while 5 attributed CC-BY-4.0 `dev` case reports are bundled in
  `evals/deploy/codiesp_fixture.json` for the live demo.
- **Reproducibility regime:** reported predictions are replayed from the
  committed/cached replay store; live provider noise is measured separately.

## 3. Intended use

**Intended for:**

- Assisting trained clinical coders and reviewers to turn ES/EN discharge
  summaries into four FHIR R4 resources and candidate CIE-10-ES codes, with an
  evidence span for every extracted field.
- Research and benchmark use: measuring extraction under controlled
  degradation, conformal coverage guarantees, human review workload, and the
  cost/accuracy gap between a frontier API model and a local open model.
- A human-in-the-loop workflow where escalated fields are reviewed before the
  output is used, and a sample of auto-accepted fields is audited.

**Intended users:** clinical coders, health-informatics engineers, and ML
evaluation researchers. Not patients, the general public, or autonomous
downstream systems.

**Intended deployment:** local Compose, a controlled demo, or a research
environment. The public demo is replay-only, ephemeral, and has no
authentication; it is not a production service.

**Not intended for:**

- Autonomous final clinical coding, billing, reimbursement, or medical-record
  entry without human review.
- Diagnosis, triage, treatment selection, or any clinical decision.
- Real patient documents, PHI, or EHR integration without a separate governance,
  security, legal and DPIA process.
- Unseen document types, languages other than ES/EN, more than the four listed
  FHIR resources, or claims of real-text validity from synthetic scores.
- Self-hosted on-premise deployment claims: the local baseline runs on Colab
  Pro (A100 40 GB), not on-premise, and costs are amortised GPU assumptions.

## 4. Performance summary

All numbers below are from the recorded runs and are described in more detail
in `README.md`, `08-evaluation-design.md`, `13-codesp-ood.md` and
`14-local-model.md`.

### 4.1 Synthetic dev split — extraction (`deepseek/deepseek-flash`, prompt `v1`)

| Metric | Clean | Degraded |
|---|---:|---:|
| Schema-valid variants | 400/400 (100 %) | 357/400 (89.3 %) |
| Macro F1 | 99.8 % | 79.9 % |
| Critical-field miss | 0.0 % | 36.1 % |
| Unsupported-claim rate | 0.0 % | 5.1 % |
| Negation accuracy | — | 64.9 % |

Overall schema validity is 757/800 (94.6 %); the dev run cost €1.24 over 1,069
calls and replays byte-identically from cache. The extraction gap under
degradation is real: `−19.9 pp` Macro F1 and a 36.1 % critical-field miss before
review.

### 4.2 Synthetic dev split — coverage and review (Gate 3, `α = 0.10`)

| Stratum | Coverage |
|---|---:|
| high / critical | 93.2 % |
| high / non-critical | 93.9 % |
| low / critical | 89.0 % |
| low / non-critical | 88.7 % |

All four strata clear the 85 % Gate 3 floor. The ablation shows why both the
calibrated score and Mondrian stratification are needed: calibrated + global
threshold looks cheap (`2.3 %` pooled review) but collapses `low/critical`
coverage to **67.8 %**; calibrated + Mondrian CRC keeps it at 89.0 % while
cutting pooled review to **5.2 %** and `low/critical` review from 63.5 % to
21.4 %.

**Decoupled error budgets (`α_critical = 0.0075`, `α_non_critical = 0.10`):**
on degraded dev, review is **37.1 %** at **1.46 % critical miss**
(70/4,800); combined clean + degraded review is **26.8 %**. Pooled
non-critical coverage is 92.4 % (`high/non` 93.9 %, `low/non` 88.7 % — the
latter is below its 90 % target on this finite split). This is a single-split
measurement with a simulated perfect reviewer, not a held-out guarantee.

**Online ACI (shifted degraded-only stream, 5 × 400 notes, 94,590 fields):**
one shared `α_t` adapts from 0.100 to 0.030 from review + 10 % audit labels,
holds **94.9 %** second-half coverage (all 4 strata ≥ 90 %), and costs 55.3 %
review volume.

**Degradation-class diagnostic (not a guarantee):** the observable strata pass,
but classes that the quality proxy cannot see break underneath: capture 37.6 %,
encoding 50.7 %, lexical 62.0 %, negation 75.3 % — all below the 85 % floor on
the dev point estimate. Class rows overlap and are not deployment-time inputs.

### 4.3 Real-text OOD coding — CodiEsp (diagnosis only)

This measures the coding step on real Spanish case reports, not the full
pipeline; it is oracle-mention and evidence-conditional.

| Split | Covered | Evidenced (of covered) | Rerank top-1 (of evidenced) | End to end (oracle mention) |
|---|---:|---:|---:|---:|
| dev (2,677 instances) | 91.9 % | 70.0 % | 46.3 % | 29.8 % |
| test (2,842 instances) | 90.8 % | 71.0 % | 46.6 % | 30.0 % |

End-to-end LLM + CIE-10-ES on CodiEsp dev has 20.2 % raw coding accuracy. The
synthetic-calibrated scorer drops from 0.921 synthetic OOF AUC to **0.458**
OOD AUC. Frozen CRC at `α = 0.10` auto-accepts 98.6 % of mentions (1.4 %
review) and collapses to **21.4 % coverage**; the decoupled
`α_critical = 0.0075` setting escalates **99.9 %** of mentions and recovers
99.9 % coverage. Online ACI (10 % audit, `γ = 0.02`) detects the failure and
recovers **92.2 %** second-half coverage at 49.0 % review after one 250-case
stream (99.9 % at 88.3 % review over five epochs). The frozen-threshold failure
is a declared OOD result, not a hidden one.

### 4.4 Local model vs frontier (dev, same documents/prompt/schema)

| Item | Local Qwen2.5-7B AWQ | Frontier `deepseek/deepseek-flash` |
|---|---:|---:|
| Schema-valid variants | 432/800 (54.0 %) | 757/800 (94.6 %) |
| Clean / degraded Macro F1 | 59.6 % / 23.5 % | 99.8 % / 79.9 % |
| Clean / degraded critical miss | 61.7 % / 94.0 % | 0.0 % / 36.1 % |
| €/document (amortised) | €0.00117 | €0.00155 |
| p95 document latency | 98.20 s | 22.93 s |
| Output tokens/s | 113.9 | 319.0 |

Local cost is amortised GPU wall time at €1.50/h on an A100 40 GB (Colab Pro),
excluding model load/startup, electricity and hardware purchase; the local run
totals €0.9345 over 800 attempted documents and the break-even rate is about
€1.99/h. The local 7B does **not** reach the frontier's error budget at any
review volume (61.7 % critical miss even on clean notes). This is a reported
gap, not a parity claim. The one-month capped Colab Pro compute budget (D5) is
the only compute cost; the frontier dev run cost €1.24 and total recorded LLM
spend for dev + calibration is €3.27.

### 4.5 Provider noise and realism gap

- **Provider noise:** at temperature 0 the provider is not deterministic. A
  3-run, 50-document study on `mistral/mistral-medium-latest` measured a Macro
  F1 SD of 2.7 pp clean / 3.4 pp degraded. Replay makes reruns byte-identical,
  but every reported number is one sampled draw.
- **Realism gap:** the synthetic post-fix corpus has a median 125 tokens per
  note vs 334 in CodiEsp, 70.5 % bullet lines vs 8.5 %, no sentence-ending
  punctuation, and 34.0 English pharmacy terms per 1,000 tokens vs 0.0. It is a
  **controlled schema and degradation benchmark**, not a Spanish clinical
  prose benchmark.

### 4.6 Final golden read (FR-09, unsealed once)

Frozen protocol: `deepseek/deepseek-flash` prompt `v1` reasoning off, score and
thresholds fitted only on `calibration`, decoupled `α_critical = 0.0075`,
`α_non_critical = 0.10`, never gated.

| Variant | Macro F1 (raw) | Critical miss after policy | Field review | Note-variant review |
|---|---:|---:|---:|---:|
| clean | 98.8% | 0.0% (0/1,598) | 17.2% | 96.7% |
| degraded | 77.4% | 0.8% (11/1,427) | 39.2% | 100.0% |
| combined | — | 0.4% (11/3,025) | 28.2% | 98.3% |

The live run produced 225/240 valid variants (€0.9078; 15 failures scored as
empty); the replay served 331/331 cache hits with 0 live calls and byte-identical
predictions. Degraded `high/non_critical` coverage is **80.5%** (95% CI
71.5–87.8%), below its 90% target and the 85% Gate 3 floor because the frozen
threshold is 1.0; `low/non_critical` is 89.5% degraded / 89.7% combined. Full
strata, method notes and caveats: `19-golden-results.md` (D84).

## 5. Limitations and failure modes

| ID | Limitation / failure mode | Evidence |
|---|---|---|
| L-01 | Synthetic notes are short, list-shaped and not real Spanish clinical prose; synthetic scores do not establish real-text validity. | Realism-gap study (`10-realism-gap.md`) |
| L-02 | CodiEsp covers the **coding step only**, is evidence-conditional and oracle-mention, and uses the 2020 code vintage against the 2026 table; it is not an end-to-end extraction result. | `13-codesp-ood.md` |
| L-03 | Coverage, Pareto and ACI are reported with a **perfect reviewer by default**. `V2-04` adds an empirical `reviewer_error_rate` bound (`(wrong + e_r * escalated + 1)/(n+1) <= alpha`) and charges ACI coverage, but no real reviewer error rate has been measured yet; a clinical blind review is still pending. | `22-codesp-recalibration.md`; simulation assumption stated in every report; `18-blind-review-results.md` (proxy only) |
| L-04 | Harm weights (critical 5 / important 3 / contextual 1) are a judgment; sensitivity tests exist but a clinical coder has not validated them. An LLM proxy reviewed them and proposed four corrections, which remain unapplied. | `18-blind-review-results.md`, D83; clinical coder validation pending |
| L-05 | Degraded extraction still misses 36.1 % of critical fields before review; the decoupled policy reaches 1.46 % critical miss at 37.1 % degraded review (26.8 % combined) with perfect review, and `low/non` coverage is 88.7 % against a 90 % target on that split. | Dev split; decoupled-budget experiment |
| L-06 | The frozen synthetic CRC and calibrated score do **not** transfer to CodiEsp: OOD AUC 0.458, `α = 0.10` coverage 21.4 %; ACI only recovers after adaptation at high review volume (49–88 %). `V2-04` refits on 150 CodiEsp train notes and reaches 49 % review / 90.9 % coverage offline on dev, but this is the lexical **oracle-mention** bound, not an LLM extraction claim. | CodiEsp OOD report (`13-codesp-ood.md`); recalibration report (`22-codesp-recalibration.md`) |
| L-07 | Observable strata miss degradation-specific blind spots; capture, encoding, lexical and negation classes fall below the 85 % floor, and the quality proxy cannot fully see OCR confusions or lost accents. | Degradation-class diagnostic |
| L-08 | The local 7B baseline is far behind the frontier (54.0 % valid; 61.7 % clean and 94.0 % degraded critical miss) and was measured on Colab Pro, not on-premise; cost is amortised wall time at a stated €1.50/h and excludes electricity/hardware. | Local-vs-frontier report; `14-local-model.md` |
| L-09 | Live LLM output is stochastic, and the adapter depends on a provider API (quota, price, outage, model drift). The provider-noise study covers one older 50-document slice; replay numbers are one sample. | Provider-noise sampling study; replay cache design |
| L-10 | `golden` was unsealed once: degraded critical miss 0.8% (11/1,427) at 39.2% field review (100% note variants), but degraded `high/non_critical` coverage is **80.5%** (95% CI 71.5–87.8%), below its 90% target and the 85% floor (frozen threshold 1.0), and 15/240 variants failed extraction and were scored as empty. Finite 60-patient split; not tuned afterwards. | `19-golden-results.md`, D84 |
| L-11 | Coverage is limited to ES/EN synthetic discharge summaries and a partial Spanish display-term table with English fallback; Synthea's US cohort is skewed (e.g. low heart-failure/stroke prevalence) and leaks US medication names. | D15, D27, D30 |
| L-12 | The LLM can paraphrase, fabricate, or misread negation/conflict; the evidence-span guard catches paraphrases by rejecting the document, but degraded unsupported-claim rate is 5.1 % and 43/400 degraded documents fail after bounded retries. | Gate 2 dev results |
| L-13 | Security and governance are not production-grade: no real PHI, no document-borne prompt-injection or re-identification evaluation (cut in D18), the public replay demo has no auth and an ephemeral queue, and review state/`α_t` are single-process only; live mode now enforces API keys, per-client rate limits and a daily EUR spend breaker. | D18, D67, D73, runbook §7 |

## 6. Mitigations and controls

| ID | Control | What it addresses |
|---|---|---|
| M-01 | Strict Pydantic + `fhir.resources` validation, mandatory verbatim evidence spans, bounded self-correction (max 2 retries), failures recorded and never dropped | L-12, fabrication, malformed output |
| M-02 | Mondrian CRC over observable quality × criticality strata, with decoupled critical/non-critical budgets and a label-free quality proxy | L-05, L-10; keeps escalation targeted |
| M-03 | Online ACI fed by review + 10 % sampled audits of auto-accepted fields; worst-stratum signal | L-04, L-06; adapts to unobserved shift |
| M-04 | Human review queue (accept / edit / reject) on escalated fields; criticality-aware budgets; audit sampling | L-03, L-05; human oversight |
| M-05 | Degradation-class diagnostic plus Prometheus/Grafana alerts: `CoverageBreach`, `QualityProxyDrift`, `ReviewVolumeSpike`, `HighErrorOrLatency` (proven red in tests) | L-06, L-07; early shift and capacity signals |
| M-06 | CI eval gate on frozen dev replay, versioned MLflow bundle registry (`@candidate`/`@production`), digest checks, promotion gate and rollback | L-09, L-10; change control |
| M-07 | Reconciled `traces.json` ledger (tokens/cost), MLflow run metadata, optional Langfuse mirror, Prometheus metrics | Transparency, record-keeping, cost accounting |
| M-08 | This model card, declared limits, realism-gap and CodiEsp reports, local-vs-frontier report, decision log, ops runbook | L-01, L-02, L-08, L-11; transparency |
| M-09 | Synthetic data only; full CodiEsp archive downloaded/checksummed locally (5 attributed CC-BY-4.0 demo cases in `evals/deploy/`); secrets via environment only; no PHI in commits | L-13; data protection |
| M-10 | Local model is reported as a gap, not a parity claim; frontier remains the evaluated default; Colab compute assumption stamped in the report | L-08, L-09 |
| M-11 | Ops runbook: rollback first, bundle restart, alert triage, replay-only demo fallback (`503` on cache miss), single-writer constraint | Operational incidents, L-13 |
| M-12 | Pending gates before release: clinical confirmation of the FR-08 proxy review, Benchmark v1.0 DOI deposit (dataset card and licences shipped), shared state/auth/spend controls | Open governance and validation work |

## 7. Risk register

Ratings are qualitative and pre-deployment: **Severity** reflects potential harm
if the failure reaches a clinical or administrative record (High = wrong
allergy, dose/frequency, or diagnosis code; Medium = non-critical field error or
operational/cost harm; Low = recoverable inconvenience). **Likelihood** is what
is observed or expected in the evaluated setting; it is not a calibrated
probability. Residual risk is what remains after the listed controls.

| ID | Risk (cause → effect) | Affected | Severity | Likelihood | Mitigations | Residual risk / owner action |
|---|---|---|---|---|---|---|
| R-01 | Reviewer accepts or misses a wrong critical field → wrong allergy, dose or condition code enters the record | Patient, coder | High | Medium | M-02, M-03, M-04 | Coverage depends on reviewer accuracy, not yet measured; validate in blind expert review, consider dual review on critical fields |
| R-02 | LLM fabricates or over-claims a field not supported by the note | Patient, billing | Medium–High | Medium (5.1 % degraded unsupported claims) | M-01, M-04 | Guard rejects ungrounded spans but residual unsupported claims remain; keep review mandatory and report the rate |
| R-03 | Negation, uncertainty or conflict is misread (e.g. “niega alergia” returned un-negated) | Patient | High | Medium–High on degraded text | M-01, M-02, M-04 | Degraded negation accuracy is 64.9 %; escalate critical fields and add negation-focused review |
| R-04 | Distribution shift to real prose, a new site, or another language silently breaks frozen thresholds | Patient, operator | High | Medium (observed on CodiEsp) | M-02, M-03, M-05, M-11 | Static CRC covers only 21.4 % on CodiEsp at `α = 0.10`; ACI adapts slowly at high review cost; require drift review before real data |
| R-05 | Degradation classes evade the observable quality proxy (OCR, encoding, lexical, negation) | Patient, coder | Medium–High | High on those classes | M-02, M-03, M-05 | Class coverage is 37.6–75.3 %, below the 85 % floor; treat the proxy as a warning, not validation, and keep audit sampling |
| R-06 | Review workload overwhelms capacity or alerts fatigue → unreviewed backlog | Operator, patient | Medium | Medium | M-03, M-04, M-05, M-11 | Degraded review reaches 37.1 % dev / 39.2 % golden (28.2 % combined); watch `ReviewVolumeSpike` and pending queue; tuning is an offline refit |
| R-07 | Harm weights are unvalidated, so criticality ranking misallocates review | Patient, operator | Medium–High | High until validated | M-02, M-12 | An LLM proxy validated 6 paths and proposed 4 corrections (D83); open until a clinical coder confirms; do not present weights as clinically endorsed |
| R-08 | Synthetic cohort skew or unrealistic templates produce misleading generalization claims | Research, deployer | Medium | High for realism claim | M-08, M-12 | Declared realism gap; no real discharge-summary validation; use CodiEsp only for coding and state the difference |
| R-09 | Local 7B model deployed believing it reaches the frontier budget → high critical-miss rate and false sovereignty claim | Patient, operator | High if deployed | High (measured gap) | M-10 | Not deployable as-is (54.0 % valid, 61.7 % clean critical miss); report gap and require review for any local use |
| R-10 | Provider outage, quota/price change, model version drift or regression → wrong/missing outputs or surprise cost | Operator, coder | Medium | Medium | M-06, M-07, M-11 | Replay cache and eval gate contain regressions; live provider still external; keep `CDI_DEMO_MODE=replay` for demos |
| R-11 | Failed or malformed documents are dropped or silently treated as complete | Patient, coder | Medium | Medium | M-01, M-06 | Failures are recorded and scored as empty, never dropped; 43/400 degraded failures must surface to review/error path in any deployment |
| R-12 | Real PHI leakage, prompt injection or unauthorized access if deployed as-is | Patients, operator | High | Low on synthetic demo; High if real data added | M-09, M-11 | Injection/PHI evals are out of scope (D18); public replay demo is auth-free and replay-only; live mode has API keys, rate limits and a spend breaker; real-data deployment still blocked pending DPIA and durable shared state |
| R-13 | Automation bias: users treat auto-accepted output as final or ignore the AI disclosure | Patient, coder | High | Medium | M-04, M-08, M-12 | No hard UI block yet; require documented human-oversight procedure, training and audit before any real use |
| R-14 | Regulatory misclassification or overclaim of AI Act/GDPR compliance | Organisation, deployer | Medium | Medium | M-08 | This card states non-compliance explicitly; legal/regulatory review is required before any real deployment |
| R-15 | Single-writer review state, ephemeral demo or alert/rollback misuse causes lost tickets or stale policy | Operator, patient | Medium | Medium | M-05, M-06, M-11 | HPA disabled and runbook owns restart; shared persistent state and Alertmanager routing remain open |

## 8. Human oversight and operator controls

- **Escalation is the default for unreliable fields.** The review queue exposes
  escalated fields with evidence spans and accepts `accept` / `edit` / `reject`
  verdicts; rejected or edited fields feed ACI.
- **Auto-accepted fields need an audit sample** (default 10 %) so the online
  loop can observe errors it did not escalate; audits are not optional in a
  live review process.
- **Operators can stop or roll back** by moving the MLflow alias back and
  restarting the service (`bundle rollback`, `docker compose restart api`), or
  by switching to replay mode; thresholds are never patched at runtime.
- **Escalation triggers:** `CoverageBreach` (per-stratum rolling coverage
  < 0.85), `QualityProxyDrift` (KS > 0.25 on any monitored feature),
  `ReviewVolumeSpike`, and `HighErrorOrLatency`. The runbook owns triage.
- **Before any real-data deployment:** complete the clinical blind expert review and
  harm-weight validation, a DPIA/legal review, and a durable shared review store
  (live-mode auth, rate limits and spend controls are implemented).

## 9. Change control, monitoring and review triggers

- **Promotion gate:** `uv run eval gate` must pass on the frozen dev replay;
  promotion and rollback are MLflow alias moves with a service restart.
- **What invalidates this card:** any change to model/provider, prompt,
  extraction schema, terminology table, degradation config, scorer features,
  quality proxy, calibration split, threshold/α, or serving policy. Re-run the
  reproduction commands and update the affected tables before release.
- **Review this card when:** the clinical blind review lands, the benchmark
  package/licence ships, a real-document pilot is proposed, or EU AI Act
  guidance/harmonised standards change the classification or obligations.
- **Known open validation items:** reviewer error rate, clinical harm-weight
  validation, benchmark v1.0 DOI deposit (dataset card/licences are in `evals/benchmark/`), and production hardening
  (shared state, PDF/OCR front end).

## 10. References

- `01-project-spec.md` — architecture, scope, four pillars, definition of done
- `08-evaluation-design.md` — splits, metrics contract, conformal accounting
- `10-realism-gap.md` — synthetic vs CodiEsp surface comparison
- `13-codesp-ood.md` — CodiEsp coding-only OOD and ACI results
- `14-local-model.md` — local 7B baseline, hardware, cost assumptions
- `11-ops-runbook.md` — alerts, bundle promotion/rollback, incidents
- `03-decisions.md` — decision log; D81 records this card's scope and stance, D84 the golden read
- `19-golden-results.md` — FR-09 frozen protocol, final once-only numbers and caveats
- `evals/benchmark/README.md` and `evals/benchmark/DATASET_CARD.md` — Benchmark v1.0 release, dataset card and licences
