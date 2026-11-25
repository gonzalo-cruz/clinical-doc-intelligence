# Decision log

Short records of the choices behind this plan, so future-me doesn't relitigate
them without reason. Format: decision → why → alternatives → when to revisit.

## D1 — Track: AI engineering (not data engineering)

**Why:** builds on the retrieval/benchmarking and evaluation methodology from the thesis (later set to
PDASC, distance-agnostic ANN — *not* the sentiment study) and on the
LLM/RAG work already in the vault; enterprise demand for RAG/agents/evals is
strong and growing. Data engineering is already covered by the Repsol
internship, so it accrues for free.

**Alternatives:** data-engineering-first; both equally (rejected — 10 months
can't do two well at 3–4 h/wk).

**Revisit:** if the internship reveals a strong DE specialisation (e.g.,
Databricks) and AI roles dry up.

## D2 — Budget: 3–4 h/week

**Why:** the internship, final year, thesis, Chinese, and training already fill
the week. A bigger number is a plan that gets abandoned in midterm week.

**Alternatives:** 5–6 h/wk (burnout risk during thesis crunch); 0–2 h/wk
(too little to ship a project).

**Revisit:** after the internship ends (Mar 2027) — capacity rises to ~8–10 h/wk.

## D3 — Flagship: Document Intelligence (not LoreCompass)

**Why:** LoreCompass (RAG + knowledge graph) was discarded. Document
Intelligence is the most universally demanded enterprise AI pattern
(unstructured → validated structured data), it forces agents + validation +
evaluation + HITL, and it can be demoed on clinical data to stay relevant to
TietAI.

**Alternatives considered:** multilingual RAG assistant; text-to-SQL agent;
healthcare agentic RAG over FHIR; data-observability agent.

**Revisit:** only if the chosen project stalls — fall back to multilingual RAG.

## D4 — Domain: healthcare-flavoured demo

**Why:** keeps the TietAI door open (FHIR, clinical coding, HITL, synthetic
data) while the underlying patterns remain transferable to banking, insurance,
and energy.

**Alternatives:** general enterprise (invoices/contracts) — more transferable
but less differentiated; both (more work).

**Revisit:** n/a.

## D5 — LLM: free-tier API + local fallback

**Why:** no paid API budget, and ~4 GB VRAM can't run large models. LiteLLM
abstraction + Gemini free tier (primary) + Groq (bulk eval) + Ollama 3B
(offline demo).

**Alternatives:** local-only (weaker accuracy); paid API (cost).

**Revisit:** if free-tier limits block evaluation throughput, or once a role
pays for API access.

## D6 — Documents: discharge summary + referral note

**Why:** the discharge summary is field-rich (diagnoses, meds, allergies, labs
→ many FHIR resources); the referral note is narrative and simpler. Together
they cover structured-ish and free-text extraction with only two templates.

**Alternatives:** lab report (too structured); insurance claim (strong TietAI
signal but revenue-cycle complexity).

**Revisit:** add the claim form only after v1 ships.

## D7 — Output: FHIR resources + ICD-10 / CIE-10-ES

**Why:** strongest domain signal for TietAI; makes validation meaningful
(profiles, terminology); and it's the part most candidates can't fake.

**Alternatives:** generic structured JSON (simpler, less differentiated);
both (more work).

**Revisit:** if FHIR validation eats too much time, ship JSON first and add the
FHIR mapping layer second.

## D8 — Target: enterprise, with TietAI as an option

**Why:** enterprise (energy, banking) offers stability and structured grad
roles; TietAI (father is CEO) depends on salary/conditions and is seed-stage.
Keep the portfolio transferable; don't build the plan around one employer.

**Revisit:** when TietAI or another employer makes a concrete offer.

## D9 — Two homes: plan in the repo, index + knowledge in the vault

**Revised 2026-11-24.** Originally: *"plan lives outside the vault"* (vault = atomic knowledge, project = plan with a
deadline).

**Now:** the **spec, build plan, decisions and evaluation design stay in the repo** (single source of truth, versioned
with the code), and the vault carries (a) a **thin index note** — [[Clinical Document Intelligence]] — so the project is
visible to Dataview, the daily brief and future agent sessions, and (b) **knowledge notes** for anything reusable
([[Document AI Evaluation]], [[Calibration & Conformal Prediction]], FHIR, evaluation).

**Why the change:** with no vault note the flagship was invisible to the vault's own queries and to every session that
starts by reading `Personal Context` — it was the only project in `01-Projects/` missing from the index, and the
biggest one.

**Rule:** the index note links, never duplicates. If the two disagree about *state*, the repo wins; about *why*, the
decisions log wins.

**Revisit:** if the index note starts growing into a second spec, cut it back.

## D10 — Flagship v2: evaluation-first (revision of D3)

**Why:** v1 was a solid engineering design with a weak moat — strip the FHIR
vocabulary and it reads as "LLM extracts JSON from documents", and synthetic data
with perfect labels removes the hard part. v2 keeps the domain and the scope
discipline but makes **the evaluation the product**: a hard public benchmark, a
statistical review contract, grounding/safety evals, and the Spanish axis.

**Alternatives:** leave v1 as-is (cheaper, ~140 h vs ~220 h once D16 lands, but a B-grade
artifact); pivot to a different flagship entirely (rejected — the domain link to
TietAI and the enterprise document-AI pattern are worth keeping).

**Revisit:** at the Mar 2027 review — if the conformal layer or the benchmark is not landing,
trim the *breadth* (drop the bilingual document type) rather than the pillars; Pillar 4 stays,
with coding-only as its floor.

## D11 — Conformal abstention replaces heuristic confidence

**Why:** "model-reported or heuristic" confidence was the weakest module in v1, and
it is the exact spot where an ML engineer separates from a prompt engineer.
Per-field conformal prediction gives finite-sample, distribution-free coverage, and
turns the review queue into a **budget decision** with a published Pareto curve.

**Alternatives:** verbalised LLM confidence + a threshold (weaker, unfalsifiable);
conformalised quantile regression on scalar fields only (narrower).

**Revisit:** if calibration data is too thin per field, pool fields by class.

## D12 — Spanish / CIE-10-ES promoted from stretch to v1

**Why:** it is the only axis no competitor can copy — cross-lingual clinical
extraction and coding on ES/EN code-switched notes — and it links the flagship to
the thesis and the multilingual thread. Cost is bounded (~25 h).

**Alternatives:** English-only (cheaper, undifferentiated); defer to a stretch.

**Revisit:** n/a — committed to v1 (2026-10-18). The floor is **coding-only** if the bilingual
document type cannot ship; the pillar itself is not optional.

## D13 — Pillar 1 pulled forward to Dec 2026

**Why:** v1 scheduled the whole build in Feb–Jun 2027 — thesis Phase E/F/G,
elective, post-exam recovery and the job hunt all land in the same window. Pillar 1
(the degradation engine + realism study + eval harness) is LLM-independent and the
highest-value piece, so it moves into the Dec 2026 slot already reserved for the
scaffold.

**Alternatives:** keep the v1 schedule and accept the completion risk (that is the
bug this fixes).

**Revisit:** if Dec 2026 is lost to exam aftermath, Pillar 1 moves to the Feb block and the
**elective** is dropped instead — Pillar 4 stays (its floor is coding-only).

## D14 — A2 (guardrails / injection) absorbed into Pillar 3

**Why:** the portfolio backlog carried "A2 — Guardrails & Injection Eval Suite" as a
separate Phase-2 project. Document-borne prompt injection and PHI re-identification
belong *in* the flagship, where they get a real attack surface instead of a toy one.
Net effect: one fewer project on the list, more depth here.

**Alternatives:** keep A2 separate (more artifacts, each thinner).

**Revisit:** n/a — A2 is removed from the portfolio plan.

## D15 — Synthetic data: PySynthea (`tietai-synthea`), version-pinned

**Why:** Python-native, so no JVM/JAR/properties plumbing — `pip install` plus a seeded CLI call;
**seeded** generation, which the labels-from-source strategy depends on; all resources bundled
(231 disease modules, CDC growth charts, provider/payer/cost tables) so it runs from any
directory; FHIR R4 output matches the project's target schema. It is also a **TietAI** tool, and
this project exists partly to keep that door open — using, reading and citing their framework is
concrete signal.

**Alternatives:** upstream **Synthea** (Apache-2.0, ~10 years hardened, JAMIA-published, richer
maturity, and it *does* implement CSV export) driven via the JAR; the PyPI package literally
named `pysynthea` (a prebuilt **OMOP** example database — not a generator, wrong tool);
`syntha-ehr` (Turkish cohort, different thing).

**Consequences and guards:**
- **CSV export is not implemented on 1.4.1 and is refused with an error** (it was advertised in
  1.1.0 — walked back). Labels therefore come from FHIR/JSON, and **we own the flattening layer**
  (FHIR → field-level ground truth). Keep that flattening independent of the resource graph, so
  the evaluation does not inherit the generator's FHIR modelling choices.
- **Pin the exact version** and record it in the dataset card; **archive the generated cohort's
  checksums** so evaluation never depends on the generator at runtime.
- Read `CHANGELOG.md`'s "known limitations" before committing, and confirm the package licence.
- **Fallback if the dependency breaks:** upstream Synthea JAR pinned by SHA, behind the same
  `scripts/generate_data.py` interface.

**Revisit:** if the documented limitations block the two required document types, or if clinical
realism proves too thin for the failure taxonomy.

## D16 — Supervised multi-agent orchestration (the agentic control plane)

**Why:** the flagship should demonstrate the system shape a health-AI company actually builds —
a supervisor over specialist agents exchanging **typed state**, an auditable hand-off trail, a
human checkpoint, and a tool plane decoupled from the agents. A single tool loop teaches the
mechanics; orchestration teaches the engineering: attribution, cost, routing, failure
isolation. It also composes with the benchmark — the degradation engine already seeds
cross-section contradictions, so the **Reconciler** has something real to be measured against.

**Topology:** `Segmenter → Extractor → Coder → Verifier → Reconciler`, supervised; interrupt to
human review; tools exposed over **MCP**.

**Invariants (non-negotiable):**
1. Agents exchange **Pydantic objects**, never free text.
2. The **supervisor is deterministic code** (rules + DAG). An LLM router is a separate measured
   sub-task with a labelled routing set.
3. **Nothing stochastic sits between the final artifacts and the conformal layer.**
4. **Every step writes to a per-document ledger** (`trace_id, step, agent, input_hash,
   output_hash, tokens, eur, ms, retry_index, verdict`). Without it there is no failure
   attribution.

**Alternatives:** single tool loop (cheaper, teaches the loop but not the engineering);
free-text multi-agent debate (rejected — unmeasurable, ~3× cost, LLM-judges-LLM oracle);
LangChain agents (rejected — LiteLLM already covers model abstraction).

**Consequences:**
- **+40–60 h**, taking the flagship to ~220 h. It therefore ships as **v1 in April** (single
  agent, eval gate green) and **v2 in Jun–Jul** (orchestrated, measured against v1). The summer
  was the fallback slot for the optional tier-1 prep block; building v2 spends it.
- **Gate:** the orchestration metrics table (routing accuracy, hand-offs, €/run, failure
  attribution, retry distribution, conflict resolution) must exist **before the fourth agent is
  written** — otherwise this is a demo with a diagram.

**Revisit:** if orchestration loses on accuracy-at-cost against v1, report the negative result.
That is a legitimate deliverable and a better story than a win.

## D17 — Kanvas for task state (markdown keeps rationale)

**Why:** the build plan is a ~40-task DAG across 7 phases and 2 releases — exactly the shape a
board handles and prose does not. Kanvas also puts a **review gate on every task**: agents can
propose and finish, only a human marks done. That targets the actual failure mode (projects that
never finish) rather than productivity.

**Scope:** this project, the thesis (technical workstream only — not academic admin), DE6, and
future projects with ≥20 h of work and real dependencies. **Not** coursework or hobby repos.

**The split:** `kanvas.json` owns **state** (what's left, dependencies, status); the markdown owns
**rationale** (why, decisions, metrics, gates). Disagreement about state → Kanvas. Disagreement
about why → the markdown. Do not migrate prose into cards.

**Risk:** a beautiful board is the most comfortable form of procrastination. Guard: a session
either finishes a task or it is over.

**Revisit:** if the board and `07-build-plan.md` diverge twice, drop one of them.
