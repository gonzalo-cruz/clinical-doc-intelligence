# 05 — General skills & life (prioritised)

Everything outside the AI-engineering core: the vital-life systems (Chinese,
health, finance), the big one (system design), and the career multipliers.
Prioritised P0 → P2, each with a target, a cadence, and a place in the calendar.

**Horizon.** Phase 1 = Sep 2026 → Jul 2027 (~4 h/week, rising to ~5 h/week
Mar–Jun while K8s/Terraform run). Phase 2 = Jul 2027 onward, learned on the job.

**Budget note.** Most of this overlaps work already scheduled: system design
rides on interview prep and the project's design docs; personal brand rides on
the project write-ups. Only the modules marked "new" add real hours.

## P0 — Vital (protect these or the plan breaks)

### Chinese — mid-HSK3 → solid HSK4 by Jul 2027

Ten months is realistic for that jump at your current pace.

- **Keep the 4 mornings.** Don't add a fifth.
- **Vocab:** HSK4 deck in an SRS you actually use (`ait review`, Anki, or the
  Obsidian spaced-repetition plugin) — 20–30 new cards/day.
- **Grammar + listening:** follow one HSK4 course to the end; don't hop.
- **Speaking is the usual weak spot:** one conversation session per week
  (italki / Tandem / a partner).
- **Tie-in:** this feeds the cross-lingual NLP story on your CV — it's a
  differentiator, not a hobby.

**Milestones:** HSK4 vocab deck running (Oct 2026) · mock test (Mar 2027) ·
solid HSK4 (Jun 2027).

### Health — maintain training, protect sleep, avoid burnout

This is the single most likely thing to break the plan.

- Keep the 4-day + 2-run schedule; **deload every 6–8 weeks**.
- **Sleep 7–8 h, non-negotiable** — you're up at 06:00 for Chinese.
- **Weekly check-in:** energy / sleep / mood, 1–5 each.
- **Two low weeks in a row → cut scope, never sleep.** Drop an external module
  before you drop a training session or an hour of sleep.
- Exam weeks: reduce external load; keep training and sleep.

### Finance — emergency fund + start index investing

First salary lands within the next year; set the system now.

- **Prerequisite (one weekend):** read a payslip end to end, understand IRPF
  and gross vs net.
- **Emergency fund:** target **____ months of expenses** (set during the setup
  weekend); automate a monthly transfer until it's full.
- **Then start investing:** low-cost global index ETF, monthly DCA, automatic.
  Learn the Spain angle — IRPF applies to *realised* gains, not paper ones.
- Builds on `01-Projects/Investment Plan — 20-Year Roadmap.md`.
- **Cadence:** one setup weekend + 30 min/month review.

### System design (data + AI) — ~40 h

The gate for senior and enterprise roles — and AI systems specifically is your
edge.

- **Cadence:** 1 h/week study + **one design doc per month**.
- **Scope:** data-intensive systems · ML system design · AI systems (RAG at
  scale, inference serving, agent orchestration, caching, cost, eval pipelines,
  human-in-the-loop).
- **Output:** a **design-doc portfolio** — write docs for your own project and
  for interview classics. This is a stronger signal than any certificate.
- **Resources:** *Designing Data-Intensive Applications* (Kleppmann) ·
  *System Design Interview* Vol 1–2 (Alex Xu) · *Machine Learning System Design
  Interview* (Aminian & Xu) · [System Design Primer](https://github.com/donnemartin/system-design-primer) ·
  [system-design-101](https://github.com/ByteByteGoHq/system-design-101) ·
  [ByteByteGo](https://bytebytego.com).

## P1 — High-leverage career

| Item | ~Hours | When |
|------|--------|------|
| SQL + dbt + data quality (window functions, query tuning, dbt tests, Great Expectations) | 20 | Phase 1 |
| LLM security & guardrails (prompt injection, OWASP LLM Top 10, tool sandboxing) | 12 | Phase 1 |
| AI governance & regulation (EU AI Act, GDPR, model cards, auditability) | 10 | Phase 1 → 2 |
| **Personal brand** | 10 | Phase 1 → 2 |
| Technical writing (Repsol docs + project write-ups) | ongoing | Phase 1 |
| Negotiation (salary/equity — before the first offer) | 6 | Phase 1 |
| Networking + one Repsol mentor | ongoing | Phase 1 |
| Cost/latency engineering | rides on project | Phase 1 |
| Data-centric AI (dedup, contamination, labelling, synthetic-data quality) | rides on project | Phase 1 |
| Cloud data breadth — one of Fabric/Synapse, Snowflake, BigQuery | 15 | Phase 2 |

### Personal brand — one post every two weeks

~43 weeks of Phase 1 → roughly **20 posts by Jul 2027**. Keep each 600–1,000
words and **reuse** material you already have.

- **Portal + profile:** polished portfolio and LinkedIn, updated to match the
  flagship project (early Phase 1).
- **Writing, two tracks alternating:** a technical/project post (from the
  project or a vault note) and a general essay (use `draft-essay` and the
  weekly review). Same fixed weekend slot each fortnight.
- **Open source:** one contribution to HAPI FHIR, Medplum, or an eval tool
  (Phase 1 → 2).
- **Speaking / meetups:** a lightning talk or demo in Madrid data/AI circles
  (Phase 2) — your student association is the platform.
- **Everything else you want to write** — fiction, political/philosophical
  essays, hybrid forms — lives under the pen name `Gong Zhaolong` on Substack.
  It's a hobby with no cadence; the plan lives in the personal vault
  (`01-Projects/Long Futures — Publication/Writing Plan.md`).

## Kubernetes + Terraform — folded into flagship (`FO-10`, `FO-11`)

Absorbed into `FO · Producción, despliegue y observabilidad` (D31 — May–Jun 2027, deploy/serve depth, not CKA):

- Docker multi-stage + Compose (`FO-05`) → Kubernetes + Helm chart verified on local `kind` (`FO-10`): pods, deployments, probes, limits, HPA, `ServiceMonitor`, ingress, upgrade/rollback.
- Terraform IaC for Azure Container Apps (`FO-11`): cloud provisioning, secrets, Log Analytics, CI `fmt`/`validate`/`plan`.
- Ships as real repo code under `infra/` rather than standalone exercises, and both show up at Repsol and TietAI.

## P2 — Deferred to the job

Learned faster and cheaper with a salary and a real codebase:

- Open-model fine-tuning / serving (LoRA, quantization, vLLM) — ~20 h.
- Streaming / real-time (Kafka + online inference) — ~15 h.
- Go — only if the TietAI path firms up.
- Relocation / visa awareness — only if you'd consider roles outside Spain.

## Skip (for now)

CKA-deep · Mirth · FHIR certification · research publishing · framework-hopping.

## Weekly rhythm

- **Normal (4 h/week):** 1 h system design + 3 h module/project.
- **Mar–Jun 2027 (5 h/week):** the above + K8s/Terraform.
- **Life:** Chinese mornings · training · 30 min/month finance · weekly health
  check-in · writing slot every fortnight.
- **Exam weeks:** zero external. Don't catch up; just resume.

## Milestones

| When | General-skills milestone |
|------|--------------------------|
| Oct 2026 | HSK4 vocab deck running; finance setup weekend done |
| Dec 2026 | Emergency fund building; first design doc written |
| Feb 2027 | 2–3 design docs; ~5 posts published |
| May–Jun 2027 | Project live + Helm (`kind`) & Terraform (`FO-10`/`FO-11`); solid HSK4; ~20 posts; one OSS contribution; portfolio updated |
| Jul 2027+ | Phase 2: deferred skills, speaking, deeper system design |
