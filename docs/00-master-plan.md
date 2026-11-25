# Master plan — AI engineering (Phase 1: Sep 2026 → Jul 2027)

## Goal

Land a **junior/mid AI engineering role** by ~July 2027, with the flagship
project in this folder as the centerpiece. Target market: **enterprise**
(energy, banking, healthcare) plus startups like TietAI as an option — not the
plan.

## Two phases

- **Phase 1 (Sep 2026 → Jul 2027):** finish the degree and the internship, ship
  the flagship project, and run the job search. ~4 h/week, rising to ~5 h/week
  Mar–Jun 2027 while Kubernetes + Terraform are in the mix.
- **Phase 2 (Jul 2027 → on the job):** the deferred skills, deeper
  system-design practice, and brand growth. Learning continues — a salary and a
  real codebase make it cheaper.

The prioritised general-skills and life plan (system design, Chinese, health,
finance, personal brand) lives in [05-general-skills.md](05-general-skills.md).

## Constraints and capacity

| Commitment | Load |
|------------|------|
| Repsol internship | Sep 15 2026 – Mar 2027, full-time (Mon–Thu 9–17, Fri 8:30–15:30, 2 remote days) |
| Final year (URJC) | 4 subjects/semester + thesis |
| Chinese | 4 mornings/week (~06:30) |
| Training | 4-day + 2 runs |
| Exams | Midterms late Oct / early Nov; full period in January |

**Phase-1 career-prep budget:** 3–4 h/week on normal weeks (~5–6 h/week Mar–Jun
2027), **0 during exam weeks**. Across ten months that's roughly **150–180
effective hours**. Enough for one craft plus a thin specialisation — not for
everything on a wish list. **The flagship takes ~140 of those hours**; the other
modules are learned through it, not added on top.

## Overlap strategy (do this before adding anything)

1. **Internship = paid data/AI training.** Databricks, CI/CD, Power BI, KNIME,
   Genie. Volunteer for engineering work and keep a weekly log of what shipped.
2. **Thesis = ML-engineering portfolio material.** PDASC (distance-agnostic ANN) gives benchmarking methodology, Polars, MLflow/Airflow and retrieval depth. The cross-lingual sentiment study is a separate project.
3. **Chinese stays.** The cross-lingual sentiment study (not the thesis) keeps it relevant; it's a differentiator.
4. **Vault = cheap compounding.** Capture learnings as you go.

The external track is a thin layer on top of these.

## Track

**AI engineering**, enterprise-oriented: RAG, agents, evaluation, MLOps,
governance. Not research.

**Stack (pick once, stay on it):** Python · FastAPI · a vector DB (pgvector or
Qdrant) · an eval harness (promptfoo / Ragas / DeepEval) · MLflow · Langfuse ·
Docker + GitHub Actions · Azure (enterprise Spain runs on it).

## Modules

The first four rows are **learned through the flagship**, not added on top of it; their hours are
not additive. The flagship is the craft.

| Module | Hours | When |
|--------|-------|------|
| LLM apps + RAG (chunking, embeddings, hybrid search, reranking) | inside the flagship | now–Dec 2026 |
| Evaluation (retrieval metrics, generation faithfulness, LLM-as-judge) | inside the flagship | Dec 2026–Feb 2027 |
| Agents + tool use (ReAct, MCP, multi-agent, guardrails) | 0 — cut in v3 (D18) | revisit after the benchmark ships |
| Production (serving, caching, observability, evals in CI) | inside the flagship | Mar–May 2027 |
| Flagship project (build + write-up) | 140 Phase 1 + 95 Phase 2 | Dec 2026–Sep 2027 |
| Interview prep (ML system design, LLM, Python/SQL) | 15 | May–Jul 2027 |
| Kubernetes + Terraform (deploy/serve depth, not CKA) | 25 | Mar–Jun 2027 |
| General skills (system design, SQL/dbt, LLM security, governance, brand) | ~90 | Phase 1 → 2 |
| FHIR/HL7 | 10 | inside the flagship (four resources) |

Phase 2 (from Jul 2027, on the job) carries the deferred items — cloud data
breadth, fine-tuning/serving, streaming, Go. The total deliberately exceeds the
Phase-1 budget; that is the extended horizon, not a rounding error. See
[05-general-skills.md](05-general-skills.md).

## Phases (mapped to the academic calendar)

| Window | Capacity | Focus |
|--------|----------|-------|
| **Now – Oct 2026** | ~3 h/wk | Internship ramp (Power BI/KNIME → push for Databricks). Read RAG fundamentals. |
| **Late Oct – Nov (midterms)** | ~0 | Pause external. Internship + uni only. |
| **Dec 2026** | ~3–4 h/wk | F1 starts: scaffold, schema, generator, first design doc (15 h). Lock thesis scope. |
| **Jan 2027 (exams)** | ~0 | Pause everything external. |
| **Feb 2027** | ~5 h/wk | F1 finishes (**Gate 1**, 25 h). |
| **Mar – Apr 2027** | ~5 h/wk | F2 extraction and validation (45 h). Databricks cert. |
| **May – Jun 2027** | ~5 h/wk | F3 contract: Mondrian, review queue, deploy, CI gate (**Gate 3**, 55 h). Kubernetes/Terraform. |
| **Jul – Aug 2027 (Phase 2)** | ~8–10 h/wk | F4 reality: CodiEsp, local vs frontier, benchmark v1.0 (**Gate 4**, 60 h). Apply and interview. |
| **Sep 2027 (Phase 2)** | ~8–10 h/wk | F5 paper (35 h). |
| **Jul 2027 → (on the job)** | grows | Phase 2: deferred skills, speaking, deeper system design. |

## Milestones

- **Oct 2026** — HSK4 vocab deck running; finance setup weekend done.
- **Dec 2026** — RAG fundamentals done; thesis scope locked; project scaffolded; first design doc.
- **Feb 2027** — F1 done: the benchmark bites (Gate 1); extraction v0 working; ~5 posts published.
- **Jun 2027** — F3 deployed; **eval gate green in CI** (Gate 3); benchmark v0.1; ~10 posts.
- **Aug 2027** — F4 done: benchmark v1.0 released, local-vs-frontier, demo; ~20 posts; one OSS
  contribution; solid HSK4; 3–5 applications out.
- **Sep 2027 (Phase 2)** — paper submitted.
- **Jul 2027** — interviews.

## Job search (parallel, not last-minute)

- **Target:** junior/mid Data Engineer or AI/ML Engineer. Madrid, Europe, remote.
- **Companies:** 3–5 total. Repsol-type enterprise, one or two banks/energy,
  TietAI as one option.
- **Apply:** Feb–May 2027 for summer/Sept starts.
- **Family connection:** use it for a candid conversation about comp and scope,
  not as the strategy.
- **Note:** TietAI's open role is *Senior* Data Engineer — treat that skill list
  as a 12-month target, apply at junior level.

## Weekly rhythm

- **Normal (4 h/week):** 1 h system design + 3 h module/project.
- **Mar–Jun 2027 (5 h/week):** the above + Kubernetes/Terraform.
- One protected block (Friday rest day or Saturday evening) + 1–2 × 30 min reading slots.
- Fortnightly writing slot; weekly health check-in; 30 min/month finance review.
- **Zero during exam weeks.** Don't try to catch up; just resume.

## Certifications

- **Databricks Data Engineer Associate** — via Repsol, Feb–Mar 2027.
- **Azure AI-102** (AI Engineer) — fits enterprise Spain. After the project.
- Skip everything else.

## Explicitly ignore (for now)

Go · Mirth · FHIR certification · CKA-deep Kubernetes · fine-tuning from
scratch · research publishing · tool-hopping. These are options, not
requirements — Kubernetes/Terraform at deploy depth is now Phase 1 (see
[05-general-skills.md](05-general-skills.md)).

## Success criteria

1. One deployed, evaluated, documented AI-engineering project.
2. A clear story connecting the internship + thesis + project to AI engineering.
3. A shortlist of companies and at least three real applications.
4. Chinese (solid HSK4), health, and the degree still on track — the plan must
   not break these.
