# Progress

Check things off as they land. Zero during exam weeks — that's expected, not a
failure. Spec: [01-project-spec.md](01-project-spec.md) (v2, evaluation-first).
Decisions: [03-decisions.md](03-decisions.md).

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

## Dec 2026 — Pillar 1 (pulled forward)

Pillar 1 is LLM-independent and the highest-value piece, so it lands before the
crunch instead of inside it. This is the scheduling fix from the v2 revision.

- [ ] Repo scaffold committed (uv, ruff, pytest, pre-commit, CI)
- [ ] Synthetic generator: **PySynthea** (pinned) cohort → discharge + referral notes (ES + EN)
- [ ] FHIR → field-level ground-truth flattening (we own this layer)
- [ ] **Degradation engine** (capture / layout / lexical / negation / conflict / loss / encoding)
- [ ] **Realism-gap study** vs public non-PHI corpora (comparison only, never redistributed)
- [ ] FHIR-subset Pydantic schema (Patient, Encounter, Condition, meds, labs)
- [ ] Eval harness skeleton + first 10 labelled golden docs

## Feb 2027 — foundation

- [ ] Baseline extraction with LiteLLM + Gemini free tier
- [ ] Evidence spans required on every extracted field
- [ ] Validation layer (Pydantic + fhir.resources)
- [ ] Self-correction loop (errors → agent retry, capped)
- [ ] **Conformal layer v1** (per-field nonconformity + calibrated quantile)
- [ ] Databricks Data Engineer Associate — booked/passed

## Mar 2027 — the statistical contract

- [ ] Calibrated **review policy** + **review-volume vs error Pareto curve**
- [ ] Ablation: heuristic threshold vs calibrated probability vs conformal
- [ ] Human review queue wired to the policy
- [ ] Field-level F1 + **critical-field weighted miss rate** harness
- [ ] Per-degradation ablation table (the failure taxonomy)

## Apr 2027 — ship and gate

- [ ] FastAPI service (upload → structured FHIR + coding + evidence spans)
- [ ] Docker image + deploy (HF Space or Render/Fly)
- [ ] **Eval gate in GitHub Actions (fails on regression)**
- [ ] Injection eval on the document path
- [ ] PHI re-identification red-team + defence
- [ ] Golden set expanded to ~40 docs

## May 2027 — coding and the Spanish axis

- [ ] CIE-10-ES retrieval + reranking over the terminology
- [ ] Hierarchy-aware coding metrics (exact / parent / sibling, top-k)
- [ ] Spanish-native document type + ES/EN comparison results
- [ ] Model card + risk register (EU AI Act framing)
- [ ] Cost + p95 latency table
- [ ] **v2 · orchestration:** typed state + ledger schema
- [ ] **v2 · orchestration:** supervised graph at v1 parity
- [ ] **v2 · orchestration:** Verifier + Reconciler agents
- [ ] **v2 · orchestration:** Coder as an MCP tool + tool server
- [ ] **v2 · orchestration metrics table** (routing, hand-offs, €/run, attribution, retries)
- [ ] **v2 · delta report vs v1**

## Jun 2027 — tell the story

- [ ] README: problem → architecture → eval table → cost
- [ ] Public benchmark + leaderboard + dataset card + Zenodo DOI
- [ ] Demo (video or hosted)
- [ ] Write-up (vault + Medium)
- [ ] Portfolio profile updated
- [ ] 3–5 applications out (enterprise + TietAI)

## Jul 2027 — interviews

- [ ] Interview prep (ML system design, LLM, Python/SQL)
- [ ] Mock interviews
- [ ] Offers / decision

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
- [ ] Kubernetes + Terraform (Mar–Jun 2027)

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
