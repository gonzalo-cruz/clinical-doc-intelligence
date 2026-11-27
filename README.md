# Clinical Document Intelligence

A plan to move into an **AI engineering** role — **Phase 1 (Sep 2026 → Jul
2027)** finishes the degree, the internship, and the job search; **Phase 2**
continues on the job. It's built around one flagship project: an agent that
turns unstructured clinical documents into **validated FHIR resources with
ICD-10 / CIE-10-ES coding**, with a self-correction loop, a human-in-the-loop
review queue, and an evaluation harness wired into CI.

This folder is the plan. Code comes later, in this same directory.

## Why this shape

- **Goal:** land a junior/mid AI engineering role by ~Jul 2027, in enterprise
  (energy, banking, healthcare) or at a startup like TietAI.
- **Reality:** the final year, the Repsol internship, Chinese, and training
  already fill the week. Career prep gets **3–4 h/week** (~5 h/week Mar–Jun
  2027), not 20.
- **Strategy:** overlap. The internship is paid data/AI training; the thesis is
  AI portfolio material; the flagship project turns both into a story.

## The project in one line

Unstructured clinical docs (discharge summary, ES/EN) → section segmentation →
LLM extraction (structured output + evidence spans) → validation (Pydantic +
FHIR) with a capped self-correction loop → CIE-10-ES coding → Mondrian conformal
review policy + ACI → human review queue → FHIR JSON + evaluation harness, backed
by an end-to-end MLOps plane (MLflow tracking & bundle registry, Langfuse
tracing, Prometheus/Grafana drift & coverage alerting, CI/CD, live cloud deploy,
Helm + Terraform).

## Documents

| Doc | What it covers |
|-----|----------------|
| [docs/00-master-plan.md](docs/00-master-plan.md) | Roadmap, modules, hours, phases, job search |
| [docs/01-project-spec.md](docs/01-project-spec.md) | The flagship project: architecture, data, evaluation, milestones |
| [docs/02-resources.md](docs/02-resources.md) | Curated learning resources per module |
| [docs/03-decisions.md](docs/03-decisions.md) | Why each choice was made (decision log) |
| [docs/04-progress.md](docs/04-progress.md) | Trackable checklist by month |
| [docs/05-general-skills.md](docs/05-general-skills.md) | Prioritised general skills & life: system design, Chinese, health, finance, personal brand |
| [docs/06-networking.md](docs/06-networking.md) | Networking cadence + personal CRM (lives in `~/AI-vault/05-People/`) |
| [docs/10-realism-gap.md](docs/10-realism-gap.md) | Synthetic vs CodiEsp text: the measured gap and what it means |

Writing docs live with the writing identity, in the personal vault:
`~/Gonzalo/Personal/Gonzalo's vault/01-Projects/Long Futures — Publication/`.

## Status

**F1 corpus pipeline through episode filtering + diagnosis display terms (`FC-01`–`FC-06`, `FC-12`–`FC-14` done; `FC-07` ready).** The synthetic corpus is a **controlled schema and degradation benchmark** (not realistic Spanish clinical prose — see [docs/10-realism-gap.md](docs/10-realism-gap.md) and D27/D28). A dedicated **Production & MLOps phase (`FO`, D31)** is planned on the Kanvas board alongside `F1`–`F5`. Next: `FC-07` (text degradation classes).

## Generating the corpus

```bash
uv run python scripts/generate_data.py --seed 20260101 --population 620 --verify-determinism
```

Pinned to `tietai-synthea==1.5.0`, Spain locale, plain R4. Same seed and reference date
produce byte-identical bundles; the corpus SHA-256 lands in `data/corpus-checksum.json`
and the per-file hashes in `data/synthetic/manifest.json`.

## Ground rules

1. **No real patient data, ever.** Synthetic (Synthea) only.
2. **Evaluation is the product.** If it isn't measured, it isn't done.
3. **Scope discipline.** Two document types, one pipeline, one deploy.
4. **One stack, deep.** No tool-hopping.
5. **Ship the write-up.** A project that isn't documented doesn't exist.
