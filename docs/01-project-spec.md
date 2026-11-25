# Project spec — Clinical Document Intelligence

An agent that converts unstructured clinical documents into **validated FHIR
resources with ICD-10 / CIE-10-ES coding**, with a self-correction loop, a
human-in-the-loop review queue, and an evaluation harness wired into CI.

The patterns are the point: **unstructured → validated structured data, measured
and reviewed**. That is the universal enterprise document-AI job (banking,
insurance, energy, healthcare), which is why this transfers even though the demo
is clinical.

## What changed (v2, Oct 2026 — the A+ revision)

v1 was a good engineering design with a weak moat: strip the FHIR vocabulary and
it reads as "LLM extracts JSON from documents", the most common junior project of
2026–27, and **synthetic data with perfect labels removes exactly the part that is
hard**. v2 keeps the domain and the scope discipline but changes the centre of
gravity: **the evaluation is the product**.

Four pillars, in priority order:

1. **A hard, public benchmark corpus** — a degradation engine over labelled
   synthetic documents, plus a per-degradation failure taxonomy.
2. **Abstention as a statistical contract** — conformal prediction per field, and
   a **review-volume vs error** Pareto curve instead of a hand-picked threshold.
3. **Grounding and safety as product features** — evidence spans, document-borne
   prompt injection, PHI re-identification, model card + risk register.
4. **Coding as retrieval, and the Spanish axis** — CIE-10-ES with hierarchy-aware
   metrics; the only cross-lingual clinical extraction benchmark around.

Pillars 1–3 are what make an interviewer stop reading. Pillar 4 is what makes this
impossible to copy.

## Positioning (the one-line story)

> "I built the test: a hard, degraded, Spanish-and-English benchmark for clinical
> extraction, and a conformal review policy that holds a 2% error budget at a
> fraction of the review cost."

## Scope

**In**
- Two document types: **discharge summary** and **referral / consultation note**
  (Spanish-native templates plus English, so the bilingual comparison is intrinsic).
- Synthetic data only, with labels derived from the structured source.
- A **degradation engine** producing realistic corrupted variants, ablated by type.
- FHIR subset + ICD-10 / CIE-10-ES coding, with hierarchy-aware scoring.
- Per-field **conformal abstention** and a calibrated human review policy.
- **Evidence spans** on every extracted field + unsupported-claim rate.
- Injection and re-identification evals, and a model card / risk register.
- One FastAPI service, one deploy.

**Out**
- Real EHR integration, real patient data, a full FHIR server.
- More than two document types.
- A heavy front end (the review queue is the only UI).
- Fine-tuning.
- Redistributing any public real-world corpus (comparison only).

## Architecture — the control plane

The pipeline is wrapped in a **supervised multi-agent graph**. This is not a fifth pillar: it is
*how* pillars 1–3 are implemented, and it is measured like everything else.

```
 document ──► ORCHESTRATOR (deterministic rules + DAG; bounded retries)
                 │
                 ├─ Segmenter   sections + doc type
                 ├─ Extractor   section → FHIR draft + evidence spans
                 ├─ Coder       condition → CIE-10-ES candidates      [MCP tool]
                 ├─ Verifier    span contains value? → bounded repair
                 └─ Reconciler  cross-section contradictions
                 │
                 ├─ interrupt ──► human review (checkpointed, resumable)
                 │
                 └─ typed artifacts + ledger
                        │
                        ▼
             DETERMINISTIC PLANE (never inside the loop)
             conformal coverage · metrics · cost · CI gate
```

### Agent contracts — typed state, never free text

| Agent | In | Out | Tools |
|---|---|---|---|
| **Segmenter** | raw text | `[{section_id, name, span}]`, `doc_type` | layout heuristics |
| **Extractor** | one section + target resource | FHIR draft + `{field, span, confidence}` | — |
| **Coder** | condition text | ranked `[{code, system, score}]` | `search_terminology` |
| **Verifier** | draft + spans | pass/fail per field → repair signal | `validate_fhir` |
| **Reconciler** | all sections | resolved conflicts + audit note | — |

Agents exchange **Pydantic objects**, never conversation. That is the difference between an
enterprise orchestration and a toy.

### The ledger

Every run appends one JSONL record per step: `trace_id, step, agent, input_hash, output_hash,
tokens, eur, ms, retry_index, verdict`. The ledger is what makes **failure attribution**
possible — "which agent produced the wrong field" — and attribution is the question most
multi-agent systems cannot answer.

### Orchestration metrics (reported separately from extraction metrics)

| Metric | Definition |
|---|---|
| Routing accuracy | % of documents sent down the correct path |
| Hand-offs per document | complexity and cost driver |
| € per run, incl. retries and wasted calls | the enterprise question |
| **Failure attribution rate** | % of wrong fields traceable to a single agent |
| Retry distribution | where the system actually struggles |
| Conflict detection / resolution rate | the Reconciler's own score |

### Invariants

1. **Typed state.** No free-text hand-offs between agents.
2. **Deterministic supervisor.** Routing is code; an LLM router is a separate measured sub-task.
3. **The guarantee is last.** Nothing stochastic between final artifacts and the conformal layer.
4. **The ledger is mandatory.** No step exists without a record.

The **self-correction loop**, the **conformal review policy** and the **groundedness metric**
are what make this production-shaped. The orchestration is what makes it *auditable* — and it
only earns its place if the orchestration metrics table above exists.

## Extraction targets

**Discharge summary →**
`Patient` · `Encounter` · `Condition` (with ICD-10 / CIE-10-ES) ·
`MedicationStatement` · `AllergyIntolerance` · `Observation` · `DocumentReference`.

**Referral / consultation note →**
`Patient` · `ServiceRequest` (+ reason) · `Condition` · *(optional)*
`Practitioner` / `Organization`.

Each field carries a **source span** (`char_start`, `char_end`) and a declaration
of whether the value is *present*, *absent*, or *negated* in the document. Absence
is a first-class outcome — see Pillar 2.

## Data strategy (the key trick, now with the realism argument)

1. **Generate** synthetic patients with **PySynthea** (`tietai-synthea`, version-pinned) —
   Python-native, **seeded**, resources bundled. Emits **FHIR R4 / JSON only** (CSV is not
   implemented on 1.4.1), so labels come from FHIR and are flattened to field level by our own
   code. See D15.
2. **Render** discharge summaries and referral notes from the structured data
   (templated; optionally LLM-paraphrased while keeping the structured source).
3. **Labels come from the structured source**, so ground truth is exact and
   evaluation is trustworthy. Zero PHI.
4. Split into a small committed **golden set (~40 docs)** and a larger gitignored
   training/dev set.

Then close the gap v1 pretended did not exist:

5. **Degrade** every rendered document with the parameterised engine below.
6. **Measure the realism gap — committed to v1 (2026-10-18).** Compute degradation
   statistics on a small sample of *public, non-PHI* real clinical-like text (e.g.
   PubMed Central Open Access case reports; verify each corpus's licence and usage
   terms first) and show the synthetic corpus sits in a comparable range. Comparison
   only — **the real data is never redistributed and never mixed into the labelled set.**

## Pillar 1 — Degradation engine and failure taxonomy

| Class | Corruptions | Typical victim fields |
|---|---|---|
| Capture | render → Tesseract round-trip, skew, stamps, contrast | codes, doses, dates |
| Layout | table flattening, multi-column bleed, footnotes | labs, medication tables |
| Lexical | abbreviations, clinical shorthand, ES/EN code-switching | conditions, allergies |
| Negation / uncertainty | "niega", "posible", "descartar", "no constatar" | conditions, family history |
| Redundancy / conflict | duplicated sections, stale copy-paste, contradictions | current meds, active problems |
| Structural loss | missing section, truncation, reordering | whole-resource recall |
| Encoding | mojibake, non-ASCII damage | names, units, accents |

Deliverable: an **ablation table** showing how each degradation class moves each
field's F1. "We built a hard benchmark and mapped where extraction breaks" is the
quotable result; a single accuracy number is not.

## Pillar 2 — Abstention as a statistical contract

Replace the v1 "model-reported or heuristic" confidence score with the machinery in
`[[Calibration & Conformal Prediction]]`:

- Compute a **per-field nonconformity score** (exact-match failure, normalised
  string distance, or code-hierarchy distance for coding).
- Learn a **quantile on a held-out calibration split** → per-field prediction sets
  with finite-sample, distribution-free coverage.
- Define the product decision as a **review budget**: choose the policy that holds
  a target error budget (e.g. ≤2% critical-field miss) at **minimum review volume**.
- Publish the **review-volume vs error Pareto curve**, and ablate heuristic
  threshold vs calibrated probability vs conformal.

Two traps to handle explicitly: calibrate **per document type** (exchangeability
breaks across types), and model **absence separately from value-correctness** — a
field that is not in the document is not a miss.

## Pillar 3 — Grounding, safety, privacy

- **Evidence spans** are mandatory on every field → measure **groundedness** (does
  the cited span contain the value?) and **unsupported-claim rate**.
- **Documents are an attack surface.** A PDF can carry a prompt injection aimed at
  the extraction agent; measure attack success rate, and measure the effect of the
  defence. This is under-explored and genuinely quotable.
- **PHI re-identification red-team** — attack the "de-identified" path with LLM
  re-identification, then defend it, with the adversarial test in CI.
- **Model card + risk register** (`[[Mitchell et al. (2019) — Model Cards]]`).
  Clinical coding support is high-risk under the EU AI Act; intended use,
  limitations, and mitigations documented is rare in a junior portfolio and
  directly relevant to EU employers.

## Pillar 4 — Coding as retrieval, and the Spanish axis

**Committed to v1 (decided 2026-10-18).** This is the axis no competitor can copy, so it does
not get cut for time — the floor is coding-only if the bilingual document type slips.

- **ICD-10 / CIE-10-ES assignment as hybrid retrieval + reranking** over the
  terminology, not "ask the LLM for a code". Evaluate with **hierarchy-aware
  metrics**: exact / parent / sibling credit, plus top-k so the retrieval and
  ranking steps can be judged separately.
- **Spanish + cross-lingual**: CIE-10-ES, Spanish clinical shorthand, ES/EN
  code-switching, and Spanish-native document templates. Framed as: *the first
  public evaluation of clinical extraction and coding on Spanish / code-switched
  notes.* Ties to `[[Cross-lingual Sentiment Study]]`.

## LLM wiring

- **LiteLLM** abstraction so the provider is swappable.
- **Primary:** Gemini Flash free tier (long context, good structured output).
- **Secondary:** Groq (fast Llama) for bulk evaluation runs.
- **Fallback:** Ollama (`qwen2.5:3b` / `llama3.2:3b`) for offline demos.
- **Response caching** for deterministic evaluation.
- **Per-call cost + latency logging** (a metric, not an afterthought).

## Validation and human-in-the-loop

- **Structural:** Pydantic models + `fhir.resources`.
- **Profile/terminology:** HAPI FHIR validator (run in CI, not on every request).
- **Self-correction:** validation errors go back to the agent, capped retries.
- **Review queue:** simple CLI or Streamlit table (accept / edit / reject) — the UI
  is unchanged from v1; what changed is that the **conformal policy decides what
  reaches it**, and the curve justifies the volume.

## Evaluation (the deliverable)

Committed golden set (~40 docs, degraded variants included). Metrics:

| Metric | Detail | Role |
|---|---|---|
| Field-level P/R/F1 | per resource per field, normalised match | baseline strength |
| **Critical-field miss rate** | harm-weighted (meds, allergies, doses) | the clinically meaningful number |
| **Empirical coverage vs target** | per-field conformal validity at each alpha | proves Pillar 2 holds |
| **Review volume @ error budget** | % fields escalated to hold ≤2% critical miss | the product claim |
| **Review-cost vs error curve** | Pareto figure | the headline figure |
| Groundedness / unsupported-claim rate | span contains the value? | Pillar 3 |
| Injection attack success rate | on the document path | Pillar 3 |
| Re-identification rate | before/after defence | Pillar 3 |
| Coding accuracy | exact / parent / sibling, top-k | Pillar 4 |
| Per-degradation F1 delta | failure taxonomy | Pillar 1 |
| Spanish vs English delta | bilingual comparison | Pillar 4 |
| Self-correction gain vs cost | ablation, diminishing returns | quotable negative result |
| Schema-valid first-pass rate | % passing validation on first try | ops |
| Cost / latency | per document, per model; total project cost | enterprise credibility |

CI (GitHub Actions) runs the eval on the golden set and **fails the build on
regression**. The eval report is generated as a markdown table that drops straight
into the README.

## Stack

Python 3.11 · uv · FastAPI · Pydantic + `fhir.resources` · HAPI validator ·
LiteLLM · **LangGraph (control plane only)** · **MCP (tool server)** ·
promptfoo (or a small custom harness) · MAPIE (conformal) · MLflow (tracking) ·
Tesseract (degradation) · Docker + GitHub Actions · HF Space or Render/Fly.

**Framework rule:** `src/cdi/{ingest,degrade,extract,validate,conformal,code,review,safety,eval}`
must not import LangGraph. The graph lives in `src/cdi/orchestration/` and composes them. If the
framework churns, one directory is deleted.

## Repo layout

```
clinical-doc-intelligence/
├── src/cdi/
│   ├── ingest/         # PDF/text → sections
│   ├── degrade/        # Pillar 1: the degradation engine + realism-gap stats
│   ├── extract/        # LLM extraction + schemas + evidence spans
│   ├── validate/       # Pydantic + FHIR + self-correction
│   ├── conformal/      # Pillar 2: nonconformity, quantiles, review policy
│   ├── code/           # Pillar 4: ICD-10 / CIE-10-ES retrieval + reranking
│   ├── review/         # human-in-the-loop queue
│   ├── safety/         # Pillar 3: injection + re-identification evals
│   ├── orchestration/  # v2: supervisor, agents, typed state, MCP client
│   ├── ledger/         # v2: append-only per-document trace records
│   ├── serve/          # FastAPI
│   └── eval/           # metrics + harness + report generator
├── tools/                  # MCP tool server (search_terminology, validate_fhir, …)
├── evals/golden/           # committed labelled set (incl. degraded variants)
├── evals/failure-catalogue/ # Pillar 1 documented failure cases
├── evals/orchestration/    # v2: routing set + orchestration metrics reports
├── data/synthetic/         # generated (gitignored)
├── docs/                   # spec, decisions, build plan, model card, risk register
├── scripts/
│   ├── generate_data.py
│   ├── degrade_corpus.py
│   └── run_eval.py
├── tests/
├── .github/workflows/ci.yml
├── pyproject.toml
└── README.md
```

## Milestones

The v1 schedule put the whole build in Feb–Jun 2027 — the worst quarter of the
year (thesis Phase E/F/G, elective, post-exam recovery, job hunt). v2 pulls the
LLM-independent, highest-value piece forward into **Dec 2026**, which the tracker
already reserves for the scaffold.

| Month | Deliverable | Hours |
|-------|-------------|-------|
| **Dec 2026** | scaffold · **PySynthea** generator (pinned) · **degradation engine + realism-gap study** · FHIR-subset schema · eval harness · first 10 gold docs | ~25 |
| **Feb 2027** | baseline extraction · self-correction loop · validation layer · **conformal layer v1** | ~35 |
| **Mar 2027** | review policy + Pareto curve · evidence-span grounding · review queue · field-F1 harness | ~35 |
| **Apr 2027** | FastAPI + Docker + deploy (**v1**) · **eval gate in CI** · injection + re-identification evals · gold set → ~40 docs | ~30 |
| **May 2027** | CIE-10-ES retrieval + reranking · hierarchy-aware metrics · Spanish doc type · model card + risk register | ~25 |
| **Jun–Jul 2027** | **v2: supervised multi-agent orchestration** · typed state · ledger · orchestration metrics · **delta report vs v1** | ~45 |
| **Jul–Aug 2027** | README v2 (v1 → v2 delta) · public benchmark + leaderboard · demo · write-up | ~25 |
| | **Total** | **~220** |

**Two releases, not one.** v1 ships in April with the single-agent pipeline and the eval gate
green. v2 is a re-architecture in the post-graduation window, measured against v1. The delta
between them is the story — and if orchestration loses on accuracy-at-cost, that negative result
is still the deliverable. **The trade:** the summer was the fallback slot for the optional
tier-1 interview-prep block; building v2 spends it.

**Hours are the binding constraint.** ~220 h does not fit Feb–Jun 2027 at 5 h/wk — see
`07-build-plan.md` §"The cost of everything". The 2026-10-24 capacity re-baseline puts the whole
term at ~106–150 h, so the flagship as specced is roughly *half of everything available*. That is
why v1 and v2 are separate releases, and why the cut list in
`~/AI-vault/01-Projects/CV Portfolio Plan (2026–2027).md` is **pending rather than settled**.

## Definition of done (A+ checklist)

1. Public benchmark corpus + harness + leaderboard that **others can run**
   (Zenodo DOI, dataset card, licence).
2. A **headline number**: "X% of critical-field errors caught at Y% review volume,
   with distribution-free coverage."
3. Per-degradation **failure taxonomy** table.
4. Groundedness + unsupported-claim rate; **injection eval on the document path**.
5. **Spanish / CIE-10-ES results** nobody else has.
6. Eval gate in CI; cost per document and p95 latency; one-command repro; Docker;
   deployed demo.
7. **External validation**: workshop/arXiv preprint, or a module merged upstream,
   or someone adopting the benchmark.
8. The 60-second cold walkthrough.
9. **Orchestration (v2):** typed state, a per-document ledger, an MCP tool server, the
   orchestration metrics table, and a **v1 → v2 delta report** that says whether the
   architecture paid for itself.

## Risks and scope guards

| Risk | Guard |
|------|-------|
| Free-tier rate limits | Cache responses; keep the golden set small |
| Flaky structured output | Validation + self-correction loop |
| FHIR complexity | Fixed resource subset only |
| Scope creep | Two doc types, one pipeline; no real UI beyond the review queue |
| Synthetic realism | Labels stay authoritative; never hand-edit labels; report the realism gap |
| Cost | Log every call; prefer cached/free tiers |
| Schedule | Pillar 1 lands in Dec 2026, before the crunch |
| Public corpus licences | Comparison only; never redistribute; check terms per corpus |
| Conformal validity breaks | Calibrate per document type; check empirical coverage in CI |

## Cut from v1 (deliberately)

- "Improve segmentation" as a module — folded into Pillar 1's degradation realism.
- Optional push to a real FHIR server (HAPI / Medplum) — skipped.
- A standalone "confidence-calibration note" — promoted into Pillar 2, the centrepiece.

## Stretch (only after v1 ships)

- A third document type (insurance claim) — strongest TietAI signal.
- Retrieval/reranking ablations (lexical vs embedding vs hybrid) for coding.
- Confidence-calibration report across models and providers.
- Adopt the benchmark in a course/workshop so outside users exist.

## Related

- `[[Document AI Evaluation]]` — the vault technique note for the metrics and the
  degradation taxonomy
- `[[Calibration & Conformal Prediction]]` — Pillar 2's method
- `[[Cross-lingual Sentiment Study]]` — the multilingual evaluation patterns
- `[[Mitchell et al. (2019) — Model Cards]]` — Pillar 3's documentation standard
- `docs/00-master-plan.md` · `docs/03-decisions.md` · `docs/04-progress.md`
