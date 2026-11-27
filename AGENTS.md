# AGENTS.md — clinical-doc-intelligence

Project-local rules for AI agents. Global defaults live in
`~/.agents/AGENTS.md`; this file adds domain context and the non-negotiables.

## What this is

A clinical document-intelligence pipeline: unstructured documents → validated
FHIR resources + ICD-10 / CIE-10-ES coding, with a self-correction loop, a
human-in-the-loop review queue, and an evaluation harness in CI.

Read `docs/01-project-spec.md` for the architecture and `docs/00-master-plan.md`
for the schedule. Current status: **F1 corpus pipeline through episode filtering
and diagnosis display terms (`FC-01`–`FC-06`, `FC-12`–`FC-14` done; `FC-07`
ready)** — schema, seeded generator (`tietai-synthea==1.5.0`, Spain locale),
reference-free flattening, deterministic ES/EN renderer with seeded variation,
discharge-episode filtering, Spanish diagnosis labels, and the CodiEsp
realism-gap measurement before and after the two fixes (`docs/10-realism-gap.md`,
D27/D28). A dedicated **`FO · Production & MLOps`** phase (`FO-01`–`FO-12`,
`GT-05`, D31) covers MLflow tracking/registry, Langfuse tracing,
Prometheus/Grafana + proven-red drift/coverage alerts, CI/CD, live cloud deploy,
Helm (`kind`), and Terraform (Azure Container Apps). Next: `FC-07` (text
degradation classes).

Plan and track work on the Kanvas board; follow `.agents/skills/kanvas/SKILL.md`.

## Non-negotiable rules

1. **No real patient data.** Synthetic (Synthea) only. Never commit a `.env`,
   a real clinical document, or anything that could be PHI.
2. **Evaluation is the product.** Any extraction change must keep the **dev-set eval gate** green; if it regresses, the change doesn't ship. Golden is reported **once**, at the end, and is never gated.
3. **Scope discipline.** One document type (Discharge Summary), four FHIR resources, one pipeline, one deploy. No new document types or UIs until v1 ships.
4. **Cost is a feature.** Log tokens/cost per document; prefer cached and
   free-tier calls.
5. **Don't hand-edit labels.** Ground truth comes from the synthetic generator.

## Stack

Python 3.11 · uv · FastAPI · Pydantic + `fhir.resources` · HAPI validator ·
LiteLLM (Gemini primary, Groq secondary, Ollama fallback) · MAPIE · MLflow
(tracking + bundle registry) · Langfuse (LLM tracing) · Prometheus + Grafana ·
Docker + Compose + GitHub Actions (GHCR) · Render/Fly · Helm/Kubernetes (`kind`)
+ Terraform (Azure Container Apps).

## Commands (once scaffolded)

```bash
uv sync                      # install deps
uv run pytest                # tests
uv run ruff check .          # lint
uv run ruff format --check . # format check
python scripts/generate_data.py --seed 20260101   # build the synthetic corpus
uv run eval                      # run the evaluation (dev; golden only at the end)
uv run uvicorn cdi.serve.app:app --reload
```

## Layout

`src/cdi/{ingest,render,degrade,extract,validate,conformal,code,review,observe,serve,eval}` ·
`ops/` (Prometheus/Grafana) · `infra/{helm,terraform}` · `evals/golden/`
(committed) · `data/synthetic/` (gitignored) · `scripts/` · `.github/workflows/`.

## Env vars (names only — never values)

`GEMINI_API_KEY` · `GROQ_API_KEY` · `OLLAMA_HOST` · `CDI_MODEL` · `CDI_CACHE_DIR` ·
`MLFLOW_TRACKING_URI` · `LANGFUSE_HOST` · `LANGFUSE_PUBLIC_KEY` ·
`LANGFUSE_SECRET_KEY` · `CDI_BUNDLE_ALIAS` · `CDI_DEMO_MODE`

## Conventions

- Match `~/.agents/AGENTS.md`: type hints, Google-style docstrings, 88-char
  lines, `pathlib.Path`, no mutable defaults, no bare `except`, `logging`.
- Prefer composing small modules over framework magic.
- Validate every LLM output against a schema; never trust free text.
- Document decisions in `docs/03-decisions.md`.
