# Progress

Check things off as they land. Zero during exam weeks — that's expected, not a
failure. Spec: [01-project-spec.md](01-project-spec.md) (v3). Decisions:
[03-decisions.md](03-decisions.md). Plan: [07-build-plan.md](07-build-plan.md).

**Source of truth for task state is the Kanvas board.** This file is the
human-readable copy; if the two disagree about state, Kanvas wins.

## Pre-work — Sep 2026 → Jan 2027

- [ ] Start the weekly internship log (what shipped, what I learned)
- [ ] Push for Databricks work at Repsol; volunteer for the engineering tasks
- [ ] Read *AI Engineering* (Huyen) — Part I (foundations, evaluation)
- [ ] Hugging Face LLM Course — transformers + embeddings modules
- [ ] Lock the thesis scope (email the professor)
- [ ] Read the HL7 FHIR spec intro (resources, references, profiles)
- [ ] `bootstrap-project` the repo scaffold
- [ ] Install Ollama + pull a 3B model
- [ ] Read `[[Document AI Evaluation]]` + `[[Calibration & Conformal Prediction]]` in the vault
- [ ] Check licences for the public corpora used in the realism-gap study

*Pause: late Oct–Nov midterms, then January exams.*

## F1 · Corpus y benchmark — Nov 2026 (49 h)

- [x] 1.1 Repo scaffold: uv, ruff, pytest, pre-commit, CI, `uv run eval`
- [x] 1.2 Schema: 4 FHIR resources + field schema + criticality weights
- [x] 1.3 `generate_data.py`: pinned PySynthea, seeded → FHIR
- [x] 1.4 Flattening: FHIR → one row per field
- [x] 1.5 Renderer: deterministic templates (ES/EN)
- [x] 1.6 Renderer: seeded variation + abbreviation sampling
- [x] 1.12 Realism-gap study vs CodiEsp text (D27)
- [x] 1.13 Discharge-episode filtering at record construction (before flattening — D29)
- [x] 1.14 Condition display terms (top-50 Spanish table) + post-fix realism-gap rerun (D30)
- [ ] 1.7 Degradation engine: text classes
- [ ] 1.8 Degradation engine: layout, capture, encoding, structural loss
- [ ] 1.9 Splits + manifests (dev 200 / calibration 300 / golden 60)
- [ ] 1.10 Eval harness: predictions + ground truth → markdown + JSON
- [ ] 1.11 Baseline B0: deterministic regex/template extractor + copy-code check
- [ ] **Gate 1 — the benchmark bites** (B0 ΔF1 ≥ 10 pp, paired bootstrap CI > 0; post-fix gap + copy-code check recorded)

## F2 · Extracción y validación — Dec 2026 + Feb–Mar 2027 (45 h)

- [ ] 2.1 Document segmentation (sections, ES/EN)
- [ ] 2.2 Extraction v0: LiteLLM + Gemini, JSON-schema output *(requires `FO-01`)*
- [ ] 2.3 Evidence spans mandatory on every field
- [ ] 2.4 Validation: Pydantic + `fhir.resources`
- [ ] 2.5 Self-correction loop, capped
- [ ] 2.6 Coding v0: CIE-10-ES retrieval
- [ ] 2.7 Coding reranker + retrieval-vs-rerank eval
- [ ] 2.8 Cost and latency logging
- [ ] 2.9 Replay cache keyed by model, prompt hash and inputs
- [ ] 2.10 Sampling study N=3 (uncached, one-off)
- [ ] 2.11 `clinical-degradations` package
- [x] **Gate 2 — first real numbers** (dev table with CIs; schema-valid ≥ 90%; `FO-01`/`FO-02` tracking verified)

### Gate 2 measurement — measured 2026-12-07 (FE-13), signed off (`GT-02`)

Run `llm-dev-deepseek-flash-v1-replay`: 400 dev documents / 800 variants,
prompt v1, `deepseek/deepseek-flash`, reasoning off. Schema-valid 757/800
(94.6 %; clean 400/400, degraded 357/400), replay 1,069/1,069 cache hits with
0 live calls and byte-identical predictions, trace reconciliation PASS, MLflow
run `87ecec20257c4bb4a4583e37e0e9db4f`.

95 % paired document bootstrap over 400 documents, 1,000 resamples, seed
`20260101` (clean and degraded twins drawn together):

| Metric | Clean (95 % CI) | Degraded (95 % CI) | Δ degraded − clean (95 % CI) |
|---|---|---|---|
| Macro F1 (higher is better) | 99.8 % (99.6–99.9) | 79.9 % (77.8–81.6) | −19.9 pp (−21.9 to −18.1) |
| Micro F1 (higher is better) | 99.8 % (99.7–99.9) | 77.5 % (75.2–79.5) | −22.3 pp (−24.6 to −20.2) |
| Presence accuracy (higher is better) | 100.0 % (100.0–100.0) | 85.5 % (81.6–88.5) | −14.5 pp (−18.4 to −11.5) |
| Critical miss (lower is better) | 0.0 % (0.0–0.0) | 36.1 % (33.0–39.5) | +36.1 pp (+33.0 to +39.5) |
| Weighted miss, clinical (lower is better) | 0.2 % (0.1–0.2) | 28.5 % (25.6–32.0) | +28.4 pp (+25.5 to +31.8) |
| Grounded fraction (higher is better) | 100.0 % (100.0–100.0) | 94.9 % (93.4–96.4) | −5.1 pp (−6.6 to −3.6) |
| Unsupported-claim rate (lower is better) | 0.0 % (0.0–0.0) | 5.1 % (3.6–6.6) | +5.1 pp (+3.6 to +6.6) |
| Negation accuracy (higher is better) | — | 64.9 % (60.8–68.7) | — |

Prompt v1 fixed product-strength over-extraction: `doseQuantity` F1 moved
47.7 % → 99.7 % clean and 22.4 % → 76.0 % degraded. GT-02 was signed off on
the board on 2026-12-07; these are the recorded Gate 2 numbers.

## F3 · El contrato — Apr–May 2027 (44 h)

- [ ] 3.1 Mondrian CP over 4 observable strata
- [ ] 3.2 Diagnostic: coverage by degradation class
- [ ] 3.3 Review queue: accept / edit / reject
- [ ] 3.4 Review policy at the error budget
- [ ] 3.5 ACI fed by review-queue labels
- [ ] 3.6 Baselines B1–B3 on dev
- [ ] 3.7 Pareto curve: review volume vs critical-field miss
- [ ] 3.8 Ablation: heuristic vs calibrated vs Mondrian
- [ ] 3.9 Grounding: span-contains-display-term + unsupported-claim rate
- [ ] **Gate 3 — coverage holds per stratum**
- [ ] 3.13 Benchmark v0.1 package + evaluator (after Gate 3)

## FO · Producción, despliegue y observabilidad — hooks Dec/Mar, core May–Jun 2027 (55 h)

- [ ] O.1 (`FO-01`) MLflow experiment tracking wired into `uv run eval` *(hooks after 1.10, before 2.2)*
- [ ] O.2 (`FO-02`) Langfuse LLM tracing & per-document execution ledger *(hooks after 2.8, before Gate 2)*
- [ ] O.3 (`FO-03`) Versioned pipeline bundle & MLflow Registry (`@candidate`/`@production` + rollback)
- [ ] O.4 (`FO-04`) Production FastAPI service + review queue API + `CDI_DEMO_MODE=replay` fallback *(replaces 3.10)*
- [ ] O.5 (`FO-05`) Hardened Docker image & full local Compose MLOps stack *(replaces 3.11)*
- [ ] O.6 (`FO-06`) CI eval gate (proven red) + MLflow baseline diff + GHCR CD *(replaces 3.12)*
- [ ] O.7 (`FO-07`) Prometheus telemetry & Grafana dashboards as code (SRE + LLM + Conformal/ACI)
- [ ] O.8 (`FO-08`) Quality-proxy drift monitor (KS/PSI) & proven Prometheus alerts
- [ ] O.9 (`FO-09`) Live public cloud deploy (Render/Fly) + smoke test + demo fallback
- [ ] O.10 (`FO-10`) Kubernetes + Helm chart + local `kind` cluster verification
- [ ] O.11 (`FO-11`) Terraform IaC (Azure Container Apps) + CI `validate`/`plan`
- [ ] O.12 (`FO-12`) Ops runbook (`docs/11-ops-runbook.md`), load/latency baseline & 60-second walkthrough
- [ ] **Gate O (`GT-05`) — deployed, tracked, monitored, and alerts proven red**

## F4 · Realidad y soberanía — Jul–Aug 2027, Phase 2 (58 h)

- [ ] 4.1 CodiEsp: annotated diagnosis split loader (archive/checksum landed in 1.12)
- [ ] 4.2 CodiEsp OOD: diagnosis-only coding, hierarchy-aware
- [ ] 4.3 Local model setup: 7–13B quantized on Colab Pro
- [ ] 4.4a Local run: same documents and prompts as the frontier run
- [ ] 4.4b Local vs frontier: comparison and report
- [ ] 4.5 Model card + risk register
- [ ] 4.6 Blind expert review: recruit coder + protocol
- [ ] 4.7 Blind expert review: 30–50 fields, validate harm weights
- [ ] 4.8 Final golden run (unsealed, once)
- [ ] 4.9 Benchmark v1.0 package: dataset card, DOI, licence
- [ ] **Gate 4 — comparison holds; a stranger can run it**
- [ ] 4.10 Public release: leaderboard, `submissions/`, evaluator docs
- [ ] 4.11 `clinical-degradations` on PyPI + docs

## F5 · Paper — Sep 2027, Phase 2 (35 h)

- [ ] 5.1 Choose the paper spine and outline
- [ ] 5.2a Draft methods
- [ ] 5.2b Draft results
- [ ] 5.3 Internal review + figures
- [ ] 5.4 Workshop submission
- [ ] 5.5 Revisions and camera-ready
- [ ] 5.6 Artifact appendix + reproducibility check

## General skills & life — Phase 1

### P0 — vital

- [ ] Chinese: HSK4 vocab deck running (Oct 2026)
- [ ] Chinese: mock HSK4 test (Mar 2027)
- [ ] Chinese: solid HSK4 (Jun 2027)
- [ ] Health: weekly energy / sleep / mood check-in
- [ ] Health: deload every 6–8 weeks
- [ ] Finance: read a nómina; understand IRPF + gross vs net
- [ ] Finance: emergency fund target set + automated monthly transfer
- [ ] Finance: start monthly index investing
- [ ] System design: 1 h/week; first design doc (Dec 2026)
- [ ] System design: design-doc portfolio (6+ docs by Jun 2027)

### P1 — career

- [ ] SQL + dbt + data quality
- [ ] LLM security & guardrails
- [ ] AI governance & regulation (EU AI Act, GDPR, model cards)
- [ ] Personal brand: portfolio + LinkedIn polished
- [ ] Writing: one post every two weeks (~20 by Jul 2027)
- [ ] Open-source contribution (HAPI FHIR / Medplum / eval tool)
- [ ] Negotiation prep (before offers)
- [ ] One Repsol mentor
- [ ] Kubernetes + Terraform (inside flagship `FO-10`/`FO-11`, May–Jun 2027)

## Phase 2 — on the job (from Jul 2027)

- [ ] Cloud data breadth (Fabric/Synapse, Snowflake, or BigQuery)
- [ ] Open-model fine-tuning / serving (LoRA, vLLM)
- [ ] Streaming / real-time
- [ ] Go (only if TietAI)
- [ ] Speaking at a meetup
- [ ] Relocation / visa awareness (if considering roles outside Spain)

## Ongoing habits

- [ ] Weekly internship log (Friday)
- [ ] Weekly health check-in (energy / sleep / mood)
- [ ] Vault note for each new technique (FHIR, evaluation, agents)
- [ ] Fortnightly writing slot (technical ↔ general, alternating)
- [ ] 30 min/month finance review
- [ ] One protected block per non-exam week
