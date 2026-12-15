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

**Revised 2026-11-25.** No paid *API* budget. Colab Pro for the local-vs-frontier study (FR-03 to FR-05) is
a capped compute cost (one month), not an API budget; record it in the model card.

**Alternatives:** local-only (weaker accuracy); paid API (cost).

**Revisit:** if free-tier limits block evaluation throughput, or once a role
pays for API access.

## D6 — Documents: discharge summary + referral note

> **Superseded 2026-11-25** — v3 uses a single document type, the Discharge Summary (D18). Kept for history.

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

> **Superseded 2026-11-25** — injection and PHI evals are cut from scope (D18). A2 is **retired**, not absorbed.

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

**Pinned 2026-11-25: `tietai-synthea==1.5.0`, locale `es`, export profile `none`.**
1.4.1 cannot produce the corpus: 1.5.0 fixed the engine defects that left every patient without
type 2 diabetes, chronic kidney disease or heart disease and gave 92% of them valve stenosis, so
a 1.4.1 seed cannot produce a usable cohort (and 1.5.0 documents that generated data is outside
its version contract). 1.5.0 also ships the **Spain locale pack**: Spanish names and addresses,
DNI/NIE/NUSS numbers with deliberately invalid check digits, `ES` country, EUR. `--profile none`
keeps **one plain R4 bundle per patient**; the `ehds` default splits a patient across five
document-type bundles, which breaks one-record-per-patient for flattening. `generate_data.py`
enforces the pin, requires both a seed and a reference date (PySynthea defaults the latter to
"today", which would move every date), and records the corpus SHA-256 in
`data/corpus-checksum.json`. Known limitations carried forward and relevant to the realism study
(FC-12): heart failure ~0.3%, stroke below survey prevalence, obesity about half the US rate.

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

> **Superseded 2026-11-25** — the multi-agent v2 is cut (D18). Replaced by CodiEsp OOD + local-vs-frontier (D20, D21).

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

## D18 — Scope v3: one document, four resources, four build phases + paper

**Decided 2026-11-25.** Discharge Summary only; four FHIR resources (Patient, Condition, MedicationRequest,
AllergyIntolerance); four build phases (F1–F4) plus the paper (F5), instead of seven phases and two releases.

**Why:** a vertical slice that runs end to end is worth more than a broad schema that never deploys. The four resources
still carry the four things degradation attacks — codes, doses, dates, negations — so the failure taxonomy survives the
cut. Multi-agent orchestration is dropped as the lowest value-per-hour item (+45 h for a measurement the project doesn't
need); injection and PHI evals are dropped because they need separate security expertise and, on synthetic identities,
have no real referent.

**Alternatives:** keep two document types and seven resources (more surface, later end-to-end); keep the orchestration
v2 (dilutes the measurement).

**Consequence:** **235 h**, not 175. Cutting orchestration (−45), injection/PHI (−10) and the second
document (−8) saves 63 h, but Mondrian (+8), CodiEsp (+15), local-vs-frontier (+18), benchmark
publication (+12) and the paper (+25) add 78 h: 220 − 63 + 78 = 235. One release instead of two;
Phase 1 carries F1–F3 (140 h); Phase 2 carries F4–F5 (95 h).

**Revisit:** add a second document type only after v1 is deployed and the benchmark is public.

## D19 — Mondrian over four observable strata, with degradation as a diagnostic

**Why:** marginal coverage hides exactly the failure this project is about — it collapses under degradation. Mondrian
conformal gives coverage **within a stratum**, but only if the stratum is **observable at inference**. The degradation
class is not: in production nobody tells you the document was scanned at 200 dpi with a broken table.

**Design:**
- **Deployed guarantee:** 4 strata = `quality bucket (2) × criticality (2)`, fields pooled. The quality bucket comes
  from a cheap observable proxy (parse confidence / OCR-quality score), never from the degradation class.
- **Why 4 and not 28:** 4 resources × 7 classes ≈ 10 docs per group → unstable quantiles and vacuous prediction sets.
  Four strata keep ~75 docs each.
- **Diagnostic:** coverage per degradation class, reported as a table. Not a guarantee — the class is unobservable —
  but it shows *where* the marginal claim breaks, and that is a result.
- **ACI (adaptive conformal inference):** the review queue produces labels, so α can be updated online. This is the
  only mechanism that handles *unobserved* shift, and it closes the loop between review and calibration.

**Alternatives:** single marginal CP (what v2 had — hides the failure); 28 strata (vacuous); calibrating by degradation
class (unobservable at test time).

**Revisit:** if the quality proxy proves unreliable, fall back to marginal coverage plus the diagnostic, and say so.

## D20 — The benchmark is a public deliverable

**Why:** external dependence is the only controllable path to S, and datasets get cited far more than a junior's paper.
A leaderboard plus a runnable evaluator turns a download into infrastructure.

**Design:** dataset card + DOI + versioned splits + `submissions/` + evaluator + baseline table. **v0.1 in spring**
(a subset, shipped alongside v1, so it exists during the job hunt) and **v1.0 in August** (full corpus, leaderboard).

**Alternatives:** keep the corpus inside the repo (no adoption path); publish only the paper.

**Guard:** never redistribute CodiEsp, or any public clinical corpus — download + checksum only.

## D21 — The paper is on the flagship, separate from the TFG

**Why:** two findings here are publishable — (a) coverage breaks under degradation and observable strata fix it, (b) the
cost-of-trust frontier between a self-hosted open model and a frontier API. The flagship is not gated by the tutor, so
it can be submitted on its own schedule.

**Decision:** one paper, on the flagship, Sep 2027. The TFG (PDASC / ANN) paper, if it happens, is a *separate*
decision with its own venue and its own tutor conversation.

**Guard:** do not conflate the two in the narrative or the CV. Different contribution, different venue.

## D17 — Kanvas for task state (markdown keeps rationale)

**Why:** the build plan is a ~50-task DAG across four build phases plus the paper, one release — exactly the shape a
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

## D22 — Budget v3: 235 h, split 140 / 95

**Decided 2026-11-25.** The v3 build plan is **235 h**, not 175. D18 counted the cuts but not the
additions; the arithmetic is in D18 and in `07-build-plan.md` §Budget.

**Split:** F1–F3 (140 h) in Phase 1, inside the 150–180 h career-prep budget; F4–F5 (95 h) in
Phase 2, where capacity is 8–10 h/week.

**If it does not fit:** cut benchmark publication (−12) or CodiEsp (−15) before the pillars. Do not
cut the corpus, the conformal contract, or the local-vs-frontier comparison.

## D23 — Extraction schema: closed field catalogue, presence + evidence, R4B models

**Decided 2026-11-25.** `cdi.extract` owns three things: the `ClinicalRecord` (the four FHIR
resources), the `DocumentExtraction` (flattened field instances) and the criticality catalogue.

**Field identity** is `(resource_type, field_path, occurrence_index)`. `field_path` uses the FHIR
element name (`Condition.code`, `MedicationRequest.dosageInstruction.timing`), so flattening and
scoring share one vocabulary. The catalogue is **closed**: an uncatalogued field is a validation
error, not a silent weight of 1. That forces every scored field to have a deliberate harm tier.
`occurrence_index` is the index of the **owning resource instance** in the document, not the
index among rows of that path: a condition with no onset keeps that condition's index, so a
missing sibling field cannot shift later indices onto the wrong patient finding. Nested repeats
(`doseAndRate`, `reaction`) score their first entry in v1.

**Presence model.** `present` / `absent` / `negated`, with the value held separately. `present`
and `negated` require both a value and an evidence span; `absent` must carry no value, but may
cite the sentence that states the absence ("no known allergies"). Conflict is a separate boolean.
This mirrors §3 of `08-evaluation-design.md`, where presence and correctness are two events.

**Values are canonical strings**, but the per-path selector and canonicaliser (code vs display
text, `5 mg` vs `5mg`) land with flattening in FC-04, one test per catalogue path. Until then the
committed fixture is hand-normalised, and FC-04 owns making selector and canonicaliser agree.

**Weights.** Clinical 5 / 3 / 1 is the headline; flat 1 / 1 / 1 and 10 / 3 / 1 are computed from
the same tiers for the sensitivity test. The three tiers collapse to two for Mondrian strata.
`Condition.clinicalStatus` is catalogued at important (3) because the spec weights the *active*
condition code: without the status, a resolved condition's code would collect critical weight.

**Status is a transport hint, not the contract.** Pydantic enforcement stays authoritative: the
JSON Schema generated for LLM structured output cannot express catalogue membership or the
presence/evidence rules, so FE-02 re-validates every model output with `DocumentExtraction`.

**FHIR models.** `fhir.resources` 8.x ships R5 at the top level, R4B and STU3 as subpackages, and
runs on Pydantic v2. `7.x` gives R4 but is Pydantic v1, which cannot nest cleanly inside the
package's v2 models. We import `fhir.resources.R4B.*`: for these four resources R4B keeps the R4
shape (`medicationCodeableConcept`, not R5's `medication`). This is an R4-*shaped* contract, not
proof of R4 conformance: FC-03 smoke-tests real Synthea R4 output against it, and the HAPI R4
differential stays at FE-04. If HAPI rejects anything R4B accepted, pin `fhir.resources<8` and
wrap the v1 models in an adapter rather than loosening the schema.

**Project-level requirement.** A `Patient` must carry a name or an identifier. FHIR itself allows
an empty Patient; a record without either cannot be scored or reviewed, so the record schema
rejects it.

## D24 — Flattening: ground-truth rows, canonical values, no references followed

**Decided 2026-11-25.** `cdi.ingest.flatten` turns a `ClinicalRecord` into a `GroundTruthDocument`
of `GroundTruthField` rows. It emits **one row per catalogue path per resource instance**, including
`absent` rows for values the record does not state, and keeps the owning resource's
`occurrence_index`. The row carries `(resource_type, field_path, occurrence_index, presence, value)`
and nothing else: no resource id, no reference, no evidence.

**Why a separate type, not `ExtractedField`.** D23 makes evidence mandatory for a present field, and
that rule is right for extractor output. Ground truth comes from the structured source before a
document exists; evidence spans are attached when FC-05 renders the note. Keeping the ground-truth
row free of evidence also means the ES and EN renders of one record share identical labels. FHIR
ground truth is never `negated`: negation is a property of the text, not of the source record.

**Canonical values**, so the labels and an extractor's output meet under the matching normalisation:

| Path | Canonical form | Example |
|---|---|---|
| `Patient.name` | given names then family, whitespace collapsed | `Lucía García Ruiz` |
| `Patient.birthDate`, `Condition.onsetDateTime` | ISO-8601, date part only; partial dates keep precision | `1962-03-14`, `2015` |
| `Condition.code` | first coding's code, upper-cased; text fallback | `I10` |
| `Condition.clinicalStatus`, `Patient.gender` | FHIR code as stated (codes are case-sensitive) | `active`, `female` |
| `MedicationRequest.medicationCodeableConcept`, `AllergyIntolerance.code`, `AllergyIntolerance.reaction.manifestation` | text, then coding display, then code | `ramipril`, `Tree pollen (substance)` |
| `MedicationRequest.dosageInstruction.doseAndRate.doseQuantity` | `<value> <unit>`, unit falling back to the UCUM code | `5 mg` |
| `MedicationRequest.dosageInstruction.timing` | `<frequency>/<period> <periodUnit>` | `1/1 d` |

Nested repeats score their first entry (D23); absent optional elements are `absent` rows, not
omitted rows, so reporting absence stays scoreable.

**No cross-resource references.** Flattening reads only the four resource objects it is given and
never follows `subject`, `patient`, `encounter` or `reasonReference`. A dangling reference changes
no label; the test mutates every reference and asserts the rows are unchanged. That keeps the
ground truth independent of the generator's resource graph (D15).



## D25 — Renderer: deterministic ES/EN templates with evidence spans

**Decided 2026-11-26.** `cdi.render` turns one `GroundTruthDocument` into a
discharge-summary note and records, for every present field, the character span
where the note states it. FC-05 renders one fixed template family per language;
FC-06 adds seeded variation and abbreviation sampling on top of it.

**Language-specific forms.** Names, condition codes, medication names, doses and
allergy values are written verbatim. Dates, sex, clinical status and timing are
mapped per language: full dates are `14/03/1962` in ES and ISO-8601 in EN, while
partial dates such as `2015` stay as stated. Canonical timing
`<frequency>/<period> <unit>` becomes prose (`1/1 d` → "cada 24 h" / "every 24
hours"; `2/1 d` → "dos veces al día" / "twice daily"). A named timing such as
`QD` is left as stated. The mapping is exported as `expected_form`, so the
acceptance check and the tests assert the exact string the renderer claims to
write instead of a second, drifting definition.

**Spans.** A span is the exact substring of the note for one
`(resource_type, field_path, occurrence_index)`. `verify_render` checks that
every present row has one, every absent row has none, and every span still
matches its offsets. `verify_critical_fields` then proves every present critical
field's span is the language's expected form and that the text contains it. The
renderer runs both before returning, so a bad template fails at render time.

**Empty instances are omitted.** A resource with no present values contributes
no line; its `absent` rows stay absent rather than being written as a negation.
Negation and contradiction belong to FC-07, not to the clean renderer.

**Why build text and spans in one pass.** A span is recorded while the value is
appended. Formatting the value afterwards could not prove which occurrence of a
repeated value (two conditions, two medicines) a span belonged to.

## D26 — Seeded variation: sampled scaffolding, fixed field values

**Decided 2026-11-26.** `render_document(document, language, seed=None)` keeps one
structural template and samples its **scaffolding**: the title, the order of the clinical
sections, and heading wording (canonical form or an abbreviation such as `Dx`, `Tto. al
alta`, `DOB`, `Rx at discharge`). Sampling reaches only the wording around a field, never
the field value: codes, doses, dates and names go through `expected_form` unchanged for
every seed. That is what keeps FC-05's critical-form guarantee true across the whole
varied corpus, and it leaves *corrupting* values to the seeded degradation engine (FC-07),
where every change is manifested. Concretely, `HTA`, `DM2` or `c/8h` written *instead of*
a condition or timing value is lexical degradation, not rendering: the text that supports
the label changes, so it has to ship with a transform record.

**Seeding.** The generator is `SHA-256(seed:document_id:language)`, so the same seed and
record replay the note byte for byte, while two records under one corpus seed do not share
a template. Hashing the document id matters: one draw per seed would give all 200 dev
notes the same wording, which is the uniformity this task exists to remove. SHA-256
instead of `hash()` because the builtin is salted per process and the corpus must not
depend on the run.

`seed=None` (the default) renders the canonical template; that is the reference form
FC-05 checks and the docs quote. The corpus builder must always pass a seed, and the note
records it (`RenderedNote.seed`) for the split manifest (FC-09).

**Reproducibility cost.** The variant tables are code, so editing them changes what a fixed
seed produces. Seeds are comparable only within one corpus version: changing the tables is
a corpus-version bump, the same rule as the degradation config in
`08-evaluation-design.md` §2.

## D27 — Realism gap: a schema benchmark, not a language benchmark

**Decided 2026-11-26.** FC-12 measured 200 rendered synthetic Spanish notes against 200
unannotated CodiEsp background cases. The full table, provenance and checksums are in
`10-realism-gap.md`; the numbers are reproducible with `scripts/generate_data.py` followed by
`scripts/realism_gap.py --download`.

**The gap is structural, not cosmetic.** The median synthetic note is 796 tokens, and 95.5%
of synthetic lines are bullets: 101 `Condition` resources (27 distinct SNOMED codes) spanning
40 years, written as bare codes, plus 19 medication requests. CodiEsp is a median 334 tokens
of prose. Synthetic notes
have 124.6 six-digit codes per 1,000 tokens against 0.20 in real text, a type–token ratio of
0.17 against 0.73, and no negation cues; 92% of real notes carry at least one. Synthea's US
drug names put 40.2 English pharmacy terms per 1,000 into a Spanish note.

**Decision.** Keep the synthetic corpus, but call it what it is: a controlled benchmark for
schema, validation, scoring and degradation mechanics. It is not evidence about real Spanish
clinical text. Do not pool synthetic and CodiEsp numbers; CodiEsp stays the only real-text
measurement and covers coding only. Report the table as a limitation in the dataset card,
README and paper.

**Two fixes before v1, because they distort labels.** (1) Render the discharge episode or
active problem list, not the patient's lifetime condition history — 101 historical events
inflate recall and misstate the document type. (2) Render a Spanish display term per
condition instead of the bare code — extracting a code already printed verbatim measures
copying, not coding. Both are follow-up tasks; FC-12 measures the gap, it does not close it.

**Why not chase prose realism now.** Negation, abbreviations and narrative connective tissue
belong to the seeded degradation engine, where every change is a recorded transform and can
be attributed. Spending Phase-1 hours making synthetic notes read like case reports would not
create real-text validity.

**Revisit.** If the two fixes leave code density above 50 per 1,000 and clean-text negation at
zero, drop "realistic Spanish discharge summaries" from the README and call them "synthetic
structured notes". If a licensed real discharge-summary corpus appears, rerun the study
against it; CodiEsp is case reports, so the document-type difference is separate and
unquantified by this table.

## D28 — Post-FC-12 plan revision: episode filtering, display terms, copy-code check (+7 h)

**Decided 2026-11-26.** Following D27 and the FC-12 review, the F1 build plan and Kanvas DAG
are revised before degradation (`FC-07`) and splits (`FC-09`) run:

1. **Episode filtering at record construction (`FC-13`, 4 h).** Filter each Synthea bundle to
   the discharge encounter + active problem list and encounter-scoped medications/allergies
   *before* `flatten_record`. This preserves D24's reference-free flattening invariant while
   removing the 101-condition lifetime dump that inflated recall.
2. **Pragmatic Spanish condition display terms (`FC-14`, 4 h).** Replace bare SNOMED codes in
   rendered notes with a curated Spanish label table covering the top 30–50 SNOMED codes in
   the 620-patient corpus (explicitly declared as partial), falling back to Synthea's English
   `coding.display` for the long tail — never bare numeric codes. Rerun `scripts/realism_gap.py`
   and append the post-fix table to `10-realism-gap.md`.
3. **Extraction vs coding boundary + copy-code check (`FC-11`, +1 h).** Once bare codes leave
   the note text, condition mention extraction produces the display text + evidence span, and
   `Condition.code` is scored in the coding step (`FE-06`/`FE-07`). `B0` (`FC-11`) adds an
   explicit copy-the-code shortcut check to confirm zero verbatim-code leakage on conditions.
4. **CodiEsp fetch credit (`FR-01`, −2 h).** Because `FC-12` already downloaded, checksummed
   (`data/codiesp-checksum.json`) and documented the CC-BY-4.0 licence for CodiEsp, `FR-01`
   trims from 4 h to 2 h (loading the annotated diagnosis splits only).

**Budget impact.** F1 moves from 40 h to **49 h** (+9 h); F4 moves from 60 h to **58 h** (−2 h).
Total moves from 235 h (D22) to **242 h** (+7 h net): Phase 1 (`F1–F3`) is **149 h** (still
inside the 150–180 h Phase 1 cap), Phase 2 (`F4–F5`) is **93 h**.

**Claim impact.** The project is framed everywhere as a **controlled synthetic schema and
degradation benchmark with a measured realism gap, plus coding-only real-text OOD (CodiEsp)** —
never as "realistic Spanish discharge summaries". Finding and fixing a benchmark-validity bug
before running LLMs is part of the engineering deliverable, not a detour.

## D29 — Discharge episode: one encounter, one row per problem, current medication

**Decided 2026-11-26.** `cdi.ingest.episode` narrows a lifetime Synthea bundle to one discharge
episode at record construction, before `flatten_record` (FC-13, D28). The filter follows
references; flattening still reads only the four resource objects it is given and follows none,
so D24 holds unchanged.

**Selection rules.**

- **Encounter**: the latest `IMP` encounter by `(period.start, id)`; patients who were never
  admitted (306 of 620 bundles) fall back to the latest encounter of any class. A discharge
  summary belongs to a hospital stay, and the fallback keeps one deterministic note per patient.
  Encounters with `cancelled`, `entered-in-error` or `planned` status are skipped.
- **Problem list**: `Condition`s that are active (`active`, `recurrence`, `relapse`) plus those
  recorded at the discharge encounter, collapsed to one row per distinct `(system, code)`. For a
  duplicate code, an active row wins over a resolved encounter row — never combine a status from
  one row with an onset from another — and the earliest onset describes when the problem began.
  Synthea re-emits a condition at every follow-up, so the raw bundle carries the same problem
  dozens of times.
- **Medication**: requests with `status=active` plus those authored at the discharge encounter,
  excluding `cancelled`, `entered-in-error` and `draft`, collapsed to one row per drug code with
  the latest `authoredOn`. Synthea has no stop date, so `active` is the only signal of what the
  patient takes at discharge.
- **Allergies**: all of them. Synthea never links an allergy to an encounter (0 of 620 bundles)
  and every generated allergy is active; encounter-scoping would erase the critical allergy
  fields. They are a patient-level list, which is what a discharge summary states.

Every output list is sorted by a total key (date, then code identity, then id), so bundle entry
order cannot move an `occurrence_index` or a label.

**Measured effect (seed 20260101, 620 bundles).** Median `Condition` rows per note falls from
103 to **10** (IQR 6–14), median medication requests from 20 to **3**, and allergies stay at 1.
All 620 bundles filter, validate, flatten and render with the critical-field check green; the
same process run twice produces the same digest over the rows and note text.

**Why deduplicate by code.** A problem list names distinct problems. Keeping active-only rows
would still write 49 near-identical lines per note; collapsing to distinct codes is what makes
the note episode-sized and stops recall from counting the same diagnosis at every follow-up.

## D30 — Diagnosis display terms: partial Spanish table, declared fallback

**Decided 2026-11-26.** FC-14 replaces the SNOMED code a rendered note printed
for each diagnosis with a human label (D27, D28). `cdi.render.terms` holds a
curated Spanish table for the **top 50 SNOMED codes**, which cover 5,763 of the
6,486 condition rows (88.9%) the episode filter keeps in the 620-patient
corpus. The remaining **148** distinct codes fall back to Synthea's English
`coding.display`; a Spanish note is therefore mixed-language for the long tail,
and that is declared rather than hidden. English notes require that source
display; the Spanish table is not an English fallback, so a missing label
raises instead of silently switching language. If neither a curated term nor a
source display exists, or the only display is the code itself, rendering raises;
the code is never a fallback.

**Storage.** `GroundTruthField.display` carries the source label beside
`value`, which stays the canonical code. `expected_form` renders `Condition.code`
through the table, so the span check proves the note prints the label. Scoring
is two-step (`08-evaluation-design.md` §3): the mention step returns the label
and its evidence span, and the coding step maps that mention to a canonical
code with hierarchy-aware accuracy. Flattening remains reference-free (D24):
the label comes from the same `Condition` object.

**Why a partial hand-curated table.** A licensed SNOMED Spanish edition is not
available, and machine translation would be unauditable and could invent
clinical wording. Translating all 198 distinct episode codes would spend the
4 h budget on codes that the episode filter rarely keeps; the top 50 carry
nearly nine in ten rows. The table is code, so changing it is a corpus-version
bump, the same rule as D26.

**Labels are clinically faithful, not metric-tuned.** `revisión de medicación
pendiente` and `migraña crónica intratable sin aura` keep their cue words.
Because diagnosis labels are a fixed vocabulary rather than narrative, the
realism study keeps the raw cue count in the symmetric table and reports a
label-masked diagnostic (0.0 per 1,000) separately (`10-realism-gap.md`);
rewording clinical terms to fit a regex would corrupt the label to flatter the
table.

**Measured effect.** 6+ digit code tokens fall from 124.6 to 0.0 per 1,000 in
the 200-note study, and no rendered note contains a diagnosis code. The notes
also became shorter (median 796 → 125 tokens). FC-13's condition-count drop
(101 → 10) dominates that change; this study did not isolate the label-length
contribution, and labels are generally longer than the codes they replace.

**Revisit.** When the corpus seed, locale or episode rule changes, recompute the
top-50 coverage and refresh the table; when a licensed Spanish terminology
edition is available, replace the hand translations and declare the source.

## D31 — Production, deployment, monitoring & experiment tracking phase (`FO`, 55 h)

**Decided 2026-11-27.** Add a dedicated production and MLOps phase — **`FO · Producción, despliegue y
observabilidad`** (Kanvas group `FO · Production & MLOps`, tasks `FO-01`–`FO-12`, human gate
**Gate O · `GT-05`**) — positioned after `F3 · El contrato` and before `F4 · Realidad y soberanía`,
with early tracking hooks wired into `F1`/`F2`.

**Why.** `AGENTS.md`, `00-master-plan.md`, `01-project-spec.md`, `02-resources.md`, and
`05-general-skills.md` already committed to **MLflow**, **Langfuse**, **observability**, a **live
public deploy**, and **Kubernetes + Terraform** (25 h separately budgeted), yet `07-build-plan.md`
and `kanvas.json` had zero tasks for them — leaving only 11 h of local stubs (`F3-10` FastAPI,
`F3-11` local Docker Compose, `F3-12` CI eval gate) tacked onto `F3`. Without real tracking,
versioned bundle promotion/rollback, drift/coverage monitoring, and cloud/IaC deployment, the
flagship reads as an evaluation prototype rather than an end-to-end production AI system.

**Design (four rules).**
1. **No retroactive experiment-tracking theatre.** `FO-01` (MLflow wired into `uv run eval`) hooks
   immediately after `FC-10` and gates `FE-02`; `FO-02` (Langfuse multi-span LLM tracing + offline
   JSON ledger) hooks after `FE-08` and gates `GT-02`. Every F2, F3, and F4 run is tracked as it
   actually happens, with `regime` (`replay`/`sampling`) and `cache_hit` explicitly tagged so
   cached evals never inflate live cost metrics (see `[[MLOps — Experiment Tracking]]`).
2. **Versioned pipeline bundles in MLflow Registry.** Because an LLM + conformal system is not a
   single pickle file, `FO-03` registers immutable bundles `(model_id, prompt_hashes, schema_version,
   terminology_sha, mondrian_quantiles, conformal_alpha, quality_proxy_config)` under `@candidate` /
   `@production` aliases. FastAPI loads by alias and rolls back with zero code changes.
3. **Domain-native monitoring with proven-red alerts.** `FO-07` and `FO-08` pair Prometheus +
   provisioned Grafana dashboards with CDI's own contract signals: rolling per-stratum empirical
   coverage (fed by review-queue verdicts), ACI `α_t`, review escalation volume vs budget, and
   observable quality-proxy covariate drift (KS/PSI against calibration reference) so shift is
   flagged *before* human labels arrive (see `[[MLOps — Model Monitoring]]`). Mirroring Gate 3's
   anti-theatre rule, `FO-08` / `GT-05` require an automated shift-injection test proving
   `QualityProxyDrift` and `CoverageBreach` transition to `FIRING` under degraded traffic.
4. **Multi-target deployment + IaC.** `FO-04`–`FO-06` replace and upgrade the withdrawn `F3-10`–`F3-12`
   proposals into production FastAPI (with `CDI_DEMO_MODE=replay` quota-safe fallback), hardened
   multi-stage Docker + full local Compose MLOps stack, and GitHub Actions CI eval gate (proven red)
   + GHCR image publish (see `[[MLOps — Model Deployment]]`, `[[MLOps — CI-CD for ML]]`). `FO-09`
   ships a live public HTTPS URL (Render or Fly.io); `FO-10` (Helm + local `kind` cluster) and
   `FO-11` (Terraform for Azure Container Apps, scale-to-zero, <€5/mo idle) absorb the standalone
   25 h Kubernetes + Terraform module from `00-master-plan.md`.

**Why `FO` instead of renumbering `F4`/`F5`.** `kanvas.py` does not expose a group-rename CLI
command and repo rules forbid hand-editing `kanvas.json`. Keeping `F1`–`F5` numbers untouched and
adding `FO` preserves 100% Kanvas CLI validity and keeps every historical decision (`D18`–`D30`)
consistent with current IDs.

**Alternatives considered.**
- Putting all experiment tracking in a post-F4 phase (rejected — turns MLflow/Langfuse into
  retroactive screenshot theatre after F2–F4 runs already finished).
- Dropping Langfuse for MLflow-only tracing (rejected — Langfuse is already in `AGENTS.md`,
  `00-master-plan.md`, and `02-resources.md`, and the Compose `--profile tracing` flag keeps 16 GB
  laptop overhead optional).
- Keeping Kubernetes + Terraform outside the flagship as standalone exercises (rejected — folding
  them into `FO-10`/`FO-11` turns study hours into verifiable portfolio code with CI lint/validate).

**Budget and schedule impact.**
- `F3` trims from 55 h to **44 h** (`−11 h`: `F3-10` 3 h, `F3-11` 4 h, `F3-12` 4 h withdrawn).
- `FO` adds **55 h** (`FO-01`–`FO-12`).
- Flagship total moves from 242 h (D28) to **286 h** (`+44 h` inside the flagship): Phase 1
  (`F1–F3 + FO`) is **193 h**, Phase 2 (`F4–F5`) stays **93 h**.
- Across the overall career plan (`00-master-plan.md`), absorbing the standalone 25 h K8s/Terraform
  block makes the net addition **+19 h**. Because `F1` (49 h) finishes in Nov 2026 rather than
  Feb 2027, ~49 h of Dec–Feb Phase-1 headroom opens up — leaving **144 h** (`F2 45 + F3 44 + FO 55`)
  across six active months (Dec 2026 + Feb–Jun 2027, Jan 2027 exams still 0 h).

**Revisit / safety valve.** If June thesis defense compresses bandwidth, slide `FO-10` (Helm/K8s,
6 h) and `FO-11` (Terraform, 6 h) into early July (Phase 2) without blocking `FO-06` (CI eval gate),
`FO-08` (drift/coverage alerts), `FO-09` (live public URL), or `F3-13` (Benchmark v0.1).


## D32 — Text degradation: three seeded classes, labels beside the text, one manifest

**Decided 2026-11-27.** FC-07 implements the three text classes the evaluation design fixes
(`08-evaluation-design.md` §2) in `src/cdi/degrade/`: **lexical** (abbreviation, clinical
shorthand, ES/EN code-switch), **negation** (negation and uncertainty cue insertions) and
**redundancy/conflict** (section duplication, a stale copied line with a contradictory value).
The engine takes one `RenderedNote` and returns a `DegradedNote` carrying a per-note
`DegradationManifest`. FC-08 adds layout, capture, encoding and structural loss to the same
surface.

**The ground truth does not change.** Degradation corrupts the text, not the labels. A negation
cue flips the affected field's `presence` to `negated`; an uncertainty cue sets `uncertain`; a
contradictory copy sets `conflict_present` while the authoritative span and value stay on the
original occurrence. The source record remains authoritative, as `08-evaluation-design.md` §3
requires for the `conflict` label.

**Spans move with the text.** Every edit remaps field spans and already-recorded transform
ranges, so in the final note `text[span.start:span.end] == span.text` and
`text[transform.start:transform.end] == transform.replacement` always hold. `DegradedNote`
validates both invariants on construction. This is what lets the eval harness locate a cue or a
duplicated section in the degraded document instead of replaying a patch.

**One manifest entry per transform.** Each `Transform` records class, kind, target field (when
there is one), removed text, inserted text and the final range. The manifest also carries the
document id, language, root seed, config version and the frozen per-class config, which is what
FC-09's split manifest needs to replay a document exactly. `DegradedNote` rejects a manifest
from another document.

**Seeding and config.** Each class block has a seed and a rate; the generator is
`SHA-256(seed:document_id:language:class)`, the renderer's pattern. Class order is fixed
(lexical, negation, redundancy/conflict) and part of the config version. The tables are code:
changing them is a corpus-version bump (D26). Defaults are `lexical.rate=0.5`,
`negation.rate=0.35` with a 0.4 uncertainty share, `duplication_rate=0.4`,
`conflict_rate=0.25`.

**Scope.**
1. Lexical candidates are diagnosis labels, allergy substances and medication timing. The
   abbreviation table is small and auditable, not a generated abbreviation for every label.
2. Negation and uncertainty target diagnosis and allergy values only.
3. Redundancy duplicates one clinical section verbatim and conflicts one field per note. The
   contradictory value is a decoy table for coded values and a deterministic mutation for doses,
   timings and statuses; it never overwrites the authoritative line. The stale line is appended
   at the end of the note, separated by a blank line, so resolving it needs the section context
   rather than the line next to it.

**A contradiction must really contradict.** For coded values the decoy has to name a different
concept. The alias table maps translations, abbreviations, qualified labels such as `Asthma
(disorder)` and product names such as `Acetaminophen 325 MG Oral Tablet` or `Sulfamethoxazole /
Trimethoprim` to their concepts, and a decoy is rejected when it shares **any** concept with the
value (a combined `Acetaminophen / Ibuprofen` line is not contradicted by either drug). Timing,
dose and status return no conflict when no different value can be produced instead of appending
an annotation. Uncertain fields are not eligible: a copied uncertain line would contradict the
uncertainty, not the value. Nested edits compose into the earlier transform's replacement text,
and an edit that would overwrite a recorded transform raises `DegradationError` rather than
leaving a false manifest entry.

**Why not corrupt the model's labels directly.** Writing a negated or contradictory value into
`GroundTruthDocument` would make the source record and the scored label disagree by design, and
would break D24's reference-free flattening. Labels that describe the text belong beside the
text, which is also where FC-10 reads them.

## D33 — Physical degradation: seeded OCR simulation, block moves, render parameters in the manifest

**Decided 2026-11-27.** FC-08 adds the four remaining classes of `08-evaluation-design.md` §2 to
the FC-07 engine: **layout** (table→flow, two-column bleed, footnote reorder), **capture** (OCR
damage), **encoding** (mojibake, accent loss) and **structural loss** (section drop, truncation at
70/85/95%, reorder). The engine order is lexical → negation → redundancy/conflict → layout →
capture → encoding → structural loss; the physical classes describe the note the content classes
produced, and structural loss runs last because it removes text.

**Capture is a seeded simulator, not a Tesseract round-trip.** A Tesseract build is not
bit-for-bit reproducible across versions and machines, which the replay rule in §6 requires. The
capture class therefore draws the render parameters from the class seed (skew in ±2°, contrast
0.7–1.0, resolution 200/300 dpi) and misreads characters with a small one-to-one confusion table
(`0↔O`, `1↔l`, `5↔S`, …). Skew and low contrast raise the per-field damage probability. The
sampled values and the engine id go in the manifest, so a document's scan is named, not just
implied. A field whose value the scan touched keeps its span and sets `unreadable`, the
`present_unreadable` label of §3.

**Layout and reorders move whole blocks.** Tables collapse bulleted lines into a flow line;
column bleed splices a fragment of a neighbouring line; footnote reorder and structural reorder
move a line or a section. A move remaps every span and transform inside the moved block, and is
refused when a field or transform straddles the block boundary — a half-moved span cannot be
scored honestly.

**Structural loss is the only class allowed to remove stated text.** A field wholly inside the
removed range becomes `absent` with no span; a partial overlap raises `DegradationError`.
Transforms wholly or partly inside the removed range disappear from the manifest with the text
they described, because they no longer describe the degraded document.

**Version.** `DEGRADATION_VERSION` moves to `2.0`; new class defaults are layout 0.5/0.3/0.3,
capture 0.4, encoding 0.25/0.25 and structural loss 0.15/0.15/0.15. The manifest also carries
`render_seed`, the seed the clean note was rendered with, so a split manifest names both halves
of the pipeline.

## D34 — Splits are patient partitions; one degradation config for all four

**Decided 2026-11-27.** FC-09 implements the four splits of `08-evaluation-design.md` §1 in
`src/cdi/eval/splits.py`. Assignment is by **patient id**, not by document or language variant:
patients are ordered by `SHA-256(split-seed:patient-id)` and cut at 200 (dev), 300
(calibration) and 60 (golden), with the remainder in the pool. Hashing makes the partition
independent of bundle order and stable across processes. Both language variants of a patient
(ES and EN) follow that patient into the same split, so the bilingual comparison never leaks a
patient across the dev/calibration/golden boundary.

**Degradation cannot depend on the split.** Every split manifest embeds the same frozen
`DegradationConfig`, corpus seed, render seed and degradation seed. A document's transform
stream is derived from its own id, language and class (D32/D33), and the document id is
`syn-<language>-<patient-id>` — it never contains the split label. Re-splitting the same corpus
with a different split seed can move patients between splits but must leave every document's
degraded bytes unchanged; the test suite checks exactly that.

**Manifest and artifacts.** `uv run eval splits` writes
`<out>/<split>/manifest.json` plus `<out>/<split>/documents/<document-id>.json`. The manifest
carries the split name, document type, generator name and pinned version, corpus/split/render/
degradation seeds, corpus digest, languages, the full degradation config, sorted patient ids and
one row per document (clean/degraded text SHA-256, ground-truth SHA-256, clean/degraded
label-log SHA-256, artifact path, transform log). Each document
artifact carries the clean text, degraded text, shared ground truth, the full degradation
manifest and the two per-variant field label logs D35 scores against, so FC-10 can score
without re-reading FHIR. Default output is `data/splits`
(gitignored); golden is copied to `evals/golden` when the sealed set is released.

**Why hash order rather than RNG or a committed list.** A committed list would drift from the
corpus; an unseeded RNG would be process-dependent. SHA-256 gives a reproducible partition from
the seed alone. The cost is that adding or removing patients can move a boundary, so a
population change is a corpus-version change rather than an in-place re-split.

## D35 — The eval harness contract: per-variant labels, one report, loud failures

**Decided 2026-11-27.** FC-10 adds `cdi.eval.scoring`, `predictions`, `report` and `harness`,
and the `uv run eval score` command. It consumes the split artifacts FC-09 writes and produces
`report.json` plus `report.md`; it never reads FHIR and never calls a provider.

**A prediction run is a directory.** `manifest.json` names `run_id`, `split`, `regime`
(`replay` / `sampling`), `predictor`, the declared `variants` and optional `metadata` (model id,
prompt hash) for lineage. Each variant is a sub-directory of `<document-id>.json` files holding
a `DocumentExtraction`. The variant is the directory, not a field: clean and degraded twins
share one document id (D26), so a flat file name cannot express which half was extracted. A
clean-only run declares only `clean`; it is reported as clean-only rather than silently scored
against an absent degraded set. Declaring a variant and writing no files is an error.

**Labels are per variant.** A degraded note is not scored against the clean labels: structural
loss marks a field `absent`, negation marks it `negated`, OCR damage marks it `unreadable`, a
planted contradiction sets `conflict_present` and an uncertainty cue sets `uncertain`. The split
artifact therefore carries `clean_fields` and `degraded_fields` beside the shared source record;
the harness rejects an artifact whose label log does not cover the document's present fields
exactly. The manifest records a SHA-256 of the ground truth and of each log, every span must
sit at its offsets in the variant text, and a clean log must be unflagged `present` — a
corrupted value or log cannot quietly move a metric. This is what keeps §3's rule — a field the document
does not state is not a miss — true for degraded notes. A structurally removed field is
correct as absent and counted as
structurally absent; a negated field is correct only when returned with the negation flag and
the source value; an unreadable field leaves accuracy and enters the integrity counts; a
conflict keeps the source value authoritative, so returning the stale copy is wrong; an
uncertain cue does not change the value and is counted. Integrity counts are independent of
accuracy exclusion: an unreadable label still contributes its conflict, uncertainty and
negation counts, while negation accuracy is computed over the scored (non-unreadable) negated
labels, so damage cannot hide a critical error.

**Scoring choices.** The scored unit is the field instance of §3. Values match exactly after
NFKC, case folding and whitespace collapse; units and dates are already canonical in the
flattened rows. A wrong value is **both** a missed field and a fabricated one, so precision
and recall stay honest at the field level. Presence is tallied separately over every scored
instance. Precision, recall and F1 share one eligible population — the fields the variant
states at least once — so a field the note never states cannot dilute macro precision. The
report carries per-field rows, macro P/R/F1, pooled micro counts and the three weighted-miss
schemes from `criticality.py`, plus an unweighted critical-tier miss rate.

**Groundedness is a citation check.** A claim is grounded when its evidence span contains the
mention this variant prints for the field — the recorded span text, not the clean renderer's
expected form. Degradation abbreviates and corrupts text, so requiring the clean surface would
score a correct citation as unsupported. Claims without a label or a printed mention are
excluded from the denominator; they already count as fabricated. A wrong value cited against
unrelated text is ungrounded, while a wrong value whose span still states the right mention
remains grounded: the mention is supported, the value is not.

**Failure is loud.** A prediction for a document outside the split, a duplicate variant
declaration, a stray file in a variant directory, a language mismatch, an evidence span that
does not sit at its offsets, a truncated manifest, a malformed or empty ground truth, a missing
or non-covering label log, a label log whose digest or spans do not match, or a document text
that no longer hashes to the split manifest all raise before scoring starts. A claim at an
instance the label log does not contain is no longer an error: D44 scores it as fabricated
before this paragraph could apply. A document the run simply did not produce stays in the
denominator and is listed as missing: a failed document is never silently dropped, and it
earns no presence credit — an empty output is a failure, not a claim that every field is
absent.

**Deterministic and offline.** Reports carry no timestamp, JSON is written with sorted keys and
markdown is generated from the same typed model, so identical inputs produce identical bytes.
The harness opens no socket; a test monkeypatches `socket.socket` to prove it. `regime` records
where the numbers came from, so a sampling run can never be mistaken for a replay result.

**Artifacts and CLI.** `uv run eval score --split-dir data/splits/dev --predictions runs/b0
--out reports/b0` writes both files; `--out` defaults to `data/reports/<run-id>` (gitignored).
Splits written before this decision lack the label logs and must be regenerated with
`uv run eval splits --force`. Coverage, review volume, the Pareto curve and hierarchy-aware
coding accuracy are later tasks (§4 metrics that need calibration or coding outputs); FC-10
establishes the input contract and the field scoring they will extend.

## D36 — Experiment tracking: one MLflow run per report, local SQLite by default

**Decided 2026-11-29.** FO-01 adds `cdi.eval.tracking` and wires it into both scoring paths of
`uv run eval` (`--baseline b0` and `score`). Every scored report becomes one MLflow run;
`--no-track` skips the store.

**The report is the only source.** Parameters and metrics are derived from the typed
`EvalReport`, never recomputed: git SHA, branch and dirty flag; corpus SHA-256; split, render
and degradation seeds; `regime`, predictor and package version; the prediction manifest's
`metadata` (model id, prompt hash) under `run.*`; every variant, language and field metric; the
clean → degraded deltas; and the copy-code counters. Both report artifacts are stored on the
run, so the markdown travels with the numbers. A tracked run and its JSON cannot disagree, and
an undefined metric is omitted instead of logged as zero. Metric names are hierarchical
(`degraded.language.es.macro.f1`, `delta.critical_miss`) and sanitised, so a run of any model
compares column-for-column with B0.

**Local first.** The default target is a SQLite store at `data/mlflow/mlflow.db` (gitignored)
with artifacts beside it; `--tracking-uri` and `MLFLOW_TRACKING_URI` point at a shared server.
The fallback needs no server, so a unit test — and CI — can track offline, and F2 runs are
tracked as they happen rather than retrofitted (D31).

**Tracking failure is not an eval failure.** The report is written before tracking starts, so a
dead store logs an error and leaves the exit status alone; a test asserts it. Nothing about a
score changes because a store is unreachable, and `--no-track` is the explicit opt-out.

## D37 — Gate 1 is a macro-F1 drop with a paired document bootstrap

**Decided 2026-11-29.** FC-11 adds `cdi.eval.gate`; `uv run eval --baseline b0`
now writes a Gate 1 section with the numbers GT-01 gates on.

**The metric.** The gate's "ΔF1" is the report's **macro F1** over field
instances, clean minus degraded, so a positive drop means degradation hurts.
Macro, not micro: `08-evaluation-design.md` §4 makes the per-field table
primary and warns that micro alone hides the field that matters. `Condition.code`
stays in the field set as D30 requires (one instance per coded condition), so
B0's zero on it counts on both sides instead of being dropped to flatter the
delta.

**The interval.** A paired percentile bootstrap resamples **documents** with
replacement — 1,000 draws, seed `20260101` — and both twins of a document
enter every draw together, because fields inside one document are correlated
(§6). F1 is non-linear in counts, so each draw recomputes per-field precision
and recall from the resampled counts instead of averaging stored F1 values.
The seed is recorded in the report, so the interval replays byte for byte.

**The verdict.** B0 passes only when the drop is ≥ 10.0 pp **and** the 95%
CI's lower bound is above zero. The report states both conditions separately
before the verdict, and the CLI prints it. A failing gate does not fail the
command: GT-01 is a human gate, and its remedy is a renderer or degradation
change, never a weaker baseline or a relaxed threshold.

**First measurement (dev: 400 documents, 800 variants).** Clean 90.0% → 80.9%
macro F1 is a 9.1 pp drop with a 95% CI of 7.9–10.5 pp. The drop is real (the
CI excludes zero) but its point estimate misses the 10 pp bar, so Gate 1 fails
as written. Per the gate, the next move is to strengthen the renderer or the
degradation engine — a corpus-version decision under D32/D33 — not to build
extraction.

## D38 — Two-tier capture OCR (`DEGRADATION_VERSION = "2.1"`): resolve Gate 1

**Decided 2026-11-29.** Following D37's Gate 1 failure (`9.14 pp` macro-F1 drop
on dev vs `≥ 10.0 pp`), a single-class ablation on dev exposed a structural bug
in `cdi.degrade.engine._apply_capture`: marking **every** single-character OCR
confusion (`0→O`, `1→l`, `5→S`) as `unreadable=True` excluded **5,711 of 15,762
fields (36.2% of dev)** from F1 scoring — including 59% of `Patient.birthDate`,
57% of `Condition.onsetDateTime`, 61% of `MedicationRequest.dosageInstruction.timing`,
and 43% of `AllergyIntolerance.code`. That both muted capture's F1 bite and
discarded over a third of the evaluation sample size (threatening golden-split
statistical power under `08-evaluation-design.md` §1a).

**Decision (`FC-15`).** Split simulated OCR capture into two tiers and bump
`DEGRADATION_VERSION` from `"2.0"` to `"2.1"`:
1. **Legible OCR confusion (`unreadable=False`, scored in F1):** a single
   character substitution (`198O-04-12`, `50O mg`) remains readable in context
   — it breaks regex B0 while testing whether F2 LLMs can recover the value.
2. **Severe illegible OCR (`unreadable=True`, excluded from F1, counted in
   Integrity):** triggered on `unreadable_share=0.15` of OCR-damaged fields that
   contain at least two confusable characters, corrupting two distinct character
   positions.
3. **Calibrated defaults:** `CaptureConfig(rate=0.15, unreadable_share=0.15)`
   (down from `rate=0.40` with implicit `1.0` unreadable share). Neither B0 nor
   the 10.0 pp Gate 1 threshold is weakened.

**Measured post-fix result (dev: 400 documents, 800 variants, seed 20260101).**
- **Macro F1:** 90.0% clean → 72.6% degraded (**ΔF1 = 17.4 pp**, paired
  bootstrap 95% CI **16.2–18.5 pp** → **Gate 1 PASS**).
- **Micro F1:** 75.0% → 61.5% (−13.4 pp); **Weighted miss (clinical):** 35.2% →
  50.1% (+14.9 pp).
- **Per language:** `en` −16.8 pp, `es` −18.2 pp (balanced across both
  languages; previously `en` was −7.8 pp).
- **Unreadable (excluded):** 249 / 15,762 (**1.6%**, down from 5,711 / 36.2%),
  restoring 14,529 scored fields on degraded dev.
- **Copy-code check:** 0 / 7,888 condition codes printed, 0 copied → **PASS**.

**Revisit.** Re-evaluate only if F2 frontier models show near-zero degradation
on legible 1-char OCR or if severe OCR needs to model multi-token spans; any
change requires a new `DEGRADATION_VERSION` bump and split regeneration.


## D39 — Segmentation is a tiling cut with loud failure (`cdi.ingest.segment`)

**Decided 2026-11-30.** FE-01 adds the segmenter the extractor reads from. Its
contract is deliberately narrow: a rendered discharge summary is cut into
`title`, `patient`, `conditions`, `allergies` and `medications` sections whose
spans **tile the document** (`"".join(span.text) == text`) and re-slice exactly.
A section span runs from its heading (or header line) to the start of the next
section, so the round-trip is the partition, not a lookup by heading. The
fixture test asserts both directions in ES and EN, across every sampled wording
variant.

**What it tolerates.** The renderer's wording variants and abbreviations
(`Dx:`, `Tto. al alta`, `DOB`) are recognized after casefolding and accent
stripping. A heading may share its line with the first bullet, which is what
table-flow degradation produces. Duplicate clinical sections are preserved:
redundancy appends a verbatim copy, and the extractor, not the segmenter,
decides which occurrence is authoritative.

**What fails.** Empty text, an unrecognized title, an unknown header line,
an unknown heading-like line, a patient header after a clinical section, or no
clinical section at all raises `SegmentationError` with the character offset.
Silence would be worse than a failure: every evidence span downstream inherits
a bad cut. Structural reorder can move the title out of first position or split
a bullet from its heading; that document raises rather than guessing a
different document shape. A fallback for physically reordered input is F2
scope, not a reason to weaken the schema check here.

**Why the vocabulary is duplicated.** `cdi.render.templates` imports `ingest`,
so `ingest.segment` cannot import the renderer. The headings, titles and
patient labels are copied the same way B0 copies them, and
`tests/test_segment.py` pins every copy to its renderer source (D26's pattern).

## D40 — Extraction v0 sends a flat schema and never trusts model offsets (FE-02)

**Decided 2026-11-30.** FE-02 adds `cdi.extract.llm` and `uv run eval extract`.
The production adapter is LiteLLM with `response_format={"type": "json_schema"}`;
Gemini is the primary model (`gemini/gemini-2.5-flash`, overridable with
`CDI_MODEL`), and the client is injected so tests and future replay runs never
need a provider.

**Why not send the Pydantic schema directly.** `DocumentExtraction.model_json_schema()`
uses `$ref`, `anyOf` and defaults. Providers accept different subsets, and a
provider-side schema error would not name the clinical field. The model sees a
flat payload (`fields` with `resource_type`, `field_path`, `occurrence_index`,
`presence`, `value`, `evidence_text`); this module translates it into the
project schema and raises a field-level `ExtractionError`.

**Evidence is quoted, not counted.** A model cannot count character offsets, so
it returns the shortest exact quote. `resolve_evidence` finds that quote in the
note — exactly first, then casefolded and accent-stripped — and returns offsets
that slice back to the source. The canonical value is a fallback only when the
quote is missing and the value is verbatim. An ungrounded quote fails the
document rather than shifting a span. FE-03 tightens this into the mandatory
surface-form check.

**A schema-valid document is the acceptance unit.** It parses as the provider
payload, names a catalogue path, carries a value and resolvable evidence for
every present or negated field, and validates as `DocumentExtraction`.
`uv run eval extract` writes valid documents as a standard prediction run plus
`schema_validity.json` (counts, rate, failures) so the 90% threshold is
reproducible from the run directory. Invalid documents are omitted, never
scored as if they were valid.

**Not in this task.** No retry loop (FE-05), no token/cost ledger (FE-08), no
replay cache (FE-09), and no model-routing fallback. Those are separate tasks;
v0 is one call and a strict parse.

**Provider choice.** Gemini is the default, but the client is provider-neutral:
`CDI_MODEL` accepts any LiteLLM model id, and the same schema/validation path
serves `mistral/`, `groq/` and `openrouter/`. A first Mistral Medium run through
`uv run eval extract` is the current live check; the offline adapter round-trip
over all 800 dev document variants remains the CI-safe contract test, not a
model-quality claim.

**Live check (2026-11-30, Mistral Medium).** The first 50 dev documents / 100
variants produced **97 schema-valid documents (97.0%)**, above the 90% threshold.
All three failures were degraded notes whose evidence quote did not survive the
damage. This is a sample, not the final Gate 2 number: the full 400-document dev
run still needs to be recorded. Mistral Large 4.0 timed out at both 90 s and
240 s per call and is not a practical batch model here; Medium answered in
roughly 10–16 s.

## D41 — A citation must contain the surface form, not just resolve (FE-03)

**Decided 2026-12-01.** FE-02 resolved a model quote to a span that slices back
to the note, but a span can slice back to the source and still not support the
field: the model may cite a nearby sentence, and a condition's span may hold
only the code. FE-03 closes that hole. `resolve_evidence` now accepts a span
only when it contains the field's surface form after normalisation.

**Which text must the span contain.** The text the note prints, for the fields
whose value *is* a surface. The catalogue now tags each field `PRINTED` or
`CANONICAL` (`ValueForm`): a condition's `code` value is its display term, a
medication's `medicationCodeableConcept` is its name, and so the span must
contain it — or a close damaged copy, because OCR turns `1` into `7`. A code
cited instead of the term is relocated to the term's span or rejected. That is
the D30 rule made mechanical.

A `CANONICAL` value may be a rendering of another surface — an ISO `birthDate`
for `14/03/1962`, `5 mg` for `5mg`, `female` for `mujer` — so it cannot
constrain the span without rejecting correct quotes. Those fields are grounded
by the quote alone. Checking that an ISO value matches the printed date is
parsing (FE-04), not a span rule; this task declares the limit instead of
pretending the span proves a rendering.

**Candidates, in order.** The quote, the value (at the field's
`occurrence_index`, so a repeated term is not read from another resource), then
a fuzzy match for a quote damaged by OCR or mojibake. A candidate that resolves
but fails support is skipped rather than returned. A value occurrence the note
does not have is not replaced by the first: that would cite another resource's
identical text. A quote that repeats is matched at its first occurrence — the
mentions are textually identical, so the field's `occurrence_index` already
identifies the instance.

**Damage is not a different term.** A near match grounds a printed value only
when the similarity is high (0.85) and the surface's digits survive. OCR turns
`1` into `7` or drops an accent; `diabetes mellitus tipo 1` is not a damaged
`tipo 2`, and the digit rule rejects it where similarity alone would not.

**Negation must be cited by the mention's clause.** A negated field whose span
says only `penicilina` does not show that the note denies it. The span is
widened to its clause (sentences split at `.?!;\n` and at contrast markers
`pero`, `aunque`, `sin embargo`, `no obstante`, `but`, `however`, `although`,
`yet`), and a cue must sit in that clause. `Niega asma, pero confirma alergia
a penicilina` therefore cannot ground a negated allergy. The cue vocabulary is
shared through `cdi.extract.cues` and pinned to the degradation vocabulary by
`test_b0`; uncertainty cues stay out of it, and the prompt now says so, because
the evaluation labels an uncertain field as present, not negated.

**Normalisation.** Grounding and extraction share
`cdi.extract.surface.normalise_surface`: NFKD, combining marks removed, case
folded, whitespace collapsed. Accent loss is OCR and model behaviour, not a
different surface. `cdi.eval.scoring.contains_surface_form` is the same
predicate the resolver uses, so a span cannot pass extraction and score
ungrounded. Value equality (`normalise_value`) stays accent-sensitive: `López`
and `Lopez` are different names, which is a correctness question, not a
grounding one.

**Whitespace is formatting.** The folded search collapses whitespace runs, so a
model quote that joins two lines still grounds. FE-02 left this open; a
correct quote rejected over a line break was a schema-validity failure, not a
grounding finding.

**What this does not do.** No span repair beyond relocation and clause widening
(a paraphrase is still ungrounded), no coding (FE-06), and no relaxation of the
mandatory span: a present or negated field without evidence still fails the
document.

## D42 — Validation parses canonical values and names every failing field (FE-04)

**Decided 2026-12-01.** `cdi.validate` turns a schema-valid `DocumentExtraction`
into the four-resource `ClinicalRecord`. It is the step between extraction
(FE-02/FE-03) and self-correction (FE-05): FE-05 calls `validate_extraction`,
feeds the issues back, and stops after its cap.

**Parse, do not trust.** The extraction schema only proves a value is a
non-empty string. `values.py` parses the canonical form per path and rejects
what the contract does not allow: ISO dates with a real calendar check (partial
dates keep their precision), the FHIR administrative sex, the
`condition-clinical` codes, a positive dose with an optional unit, and
`<frequency>[/<period>] <periodUnit>` timing. Timing also accepts the named
abbreviations flattening keeps as stated (`QD`, `Q8H`, D25), but not an
arbitrary string: rendering `cada 24 h` is an example of the second case, and
**is** a validation error, not a value to accept quietly. The evaluator
compares canonical strings, so the field would be scored wrong anyway; the
retry is what turns it into a correct field. A dose unit is a free-text token
because flattening falls back to the UCUM code, which can be `[IU]` or
`mg/kg`; known units also get a UCUM code, unknown ones stay as stated.

**Record plumbing.** The `Patient.id` is the document id and every condition,
medication and allergy references that patient. `MedicationRequest.status` is
`unknown` and `intent` is `order`: a discharge summary lists current treatment
but does not state the order's lifecycle. With those two filled, the FHIR
required fields are satisfied without inventing clinical facts.

**Errors name the field and the reason.** `FieldIssue.field` uses
`Resource[occurrence].path` (`MedicationRequest[0].dosageInstruction.timing`),
the same instance vocabulary as the extraction row, and `reason` is a sentence
naming the expected form. Every value-contract issue of a document is collected
before `ClinicalValidationError` is raised, so one retry sees all of them. The
`fhir.resources` R4B gate runs once the values parse; its Pydantic errors are
rewritten into the same vocabulary, with the record-list position translated
back to the extraction's occurrence index, so a caller never sees a raw
location such as `('patient', 'id')` or a compacted `MedicationRequest[0]` for
the document's third order.

**Only stated findings become resources.** Absent and negated rows are not
materialised. A negated allergy is a documented denial; writing it as an
`AllergyIntolerance` would assert what the note denies, and v1 has no
refuted-status review path to carry the denial. The rows remain in the
extraction for scoring and review. When the identifying field is negated
(`Condition.code`, `MedicationRequest.medicationCodeableConcept`,
`AllergyIntolerance.code`), the whole instance is suppressed instead of being
written without its identifying value. That is not an error: the benchmark's
own degraded labels negate a condition's code while its status and onset stay
present, so rejecting the shape would fail valid output. Every non-absent value
is still parsed against the canonical contract — negated values and the present
siblings of a suppressed instance included — because scoring reads them even
though FHIR does not. A patient with no name is rejected because the record
would be unidentifiable (the D23 project rule), not because FHIR requires a
name.

**Fixture.** The hand-written extraction fixture now carries `1/1 d` as the
timing value while quoting `cada 24 h`, which is exactly the canonical-versus-
printed distinction D41 describes; it is the reference input for the validation
tests.

**What this does not do.** It does not prove a canonical value matches the
printed surface it cites: the D41 limit stands, because matching
`cada 24 h` to `1/1 d` would duplicate the renderer's per-language forms and
reject correct quotes for canonical fields. It does not call HAPI, code the
condition (FE-06) or retry (FE-05). The named-timing list is a closed set of
abbreviations, not a general "timing text" field: an arbitrary phrase would
make the timing check toothless. `uv run eval extract` still reports FE-02's
schema validity only; a FHIR-valid rate belongs to the FE-05 loop.

## D43 — Self-correction retries named issues, capped and accounted (FE-05)

**Decided 2026-12-01.** `cdi.validate.extract_with_correction` now runs one
document through extraction, `build_extraction` and `validate_extraction`, and
on a rejected response sends the model its own answer plus every named issue,
up to a cap. `uv run eval extract` uses it by default, so the run's validity
number means "became a valid four-resource record", not "parsed as the
extraction schema": D42 moved the FHIR gate here. The FE-02 sample of 97%
schema-valid documents measured the earlier, narrower contract and is not
directly comparable with this rate.

**Why feed the issues back.** FE-04 already collects every value failure of a
document before raising, so one retry can fix all of them instead of spending a
round per field. The repair prompt replays the rejected response verbatim and
lists the issues as `Resource[occurrence].path: reason`, then asks for the
complete object again. The list is capped at 20 bullets with the omitted count
stated, so a pathological document cannot turn feedback into a second document.
The base extraction prompt and `PROMPT_VERSION` do not change; only a retry
carries the extra turn.

**The cap is a parameter, 0–3, default 2.** The evaluation design reports
rounds 0–3, and three is enforced as the hard maximum. `--max-retries 0`
reproduces FE-02's single call and is the B1 baseline for gain. Two rounds is
the default because it recovers the common one-error document without paying for
a third call on a document the model cannot fix.

**Gain and cost are run artifacts, not claims.** Each attempt records its named
issues and wall-clock time. `write_llm_run` writes `corrections.json` beside
`schema_validity.json`: valid on the first attempt, documents recovered by each
retry round, the recovered ids, the failed ids with their last issues, and cost
as provider calls, retry calls and seconds. ΔF1 comes from scoring the two runs
(`--max-retries 0` versus the loop) on the same split;
`docs/08-evaluation-design.md` §4 defines the per-round gain/cost table. Token
and euro cost is deliberately not computed here:
FE-08 owns the per-call token/€/ms ledger, and inventing a second accounting
path in this loop would give the two artifacts a chance to disagree.

**A document failing at the cap is marked failed, not dropped.** It stays in
`schema_validity.json` and in `corrections.json` with its attempt count and last
issues, and no prediction file is written. The harness then reports it as
`documents_missing`, so it earns no presence and cannot silently become a
correct absence (D38). The CLI also logs each failed document by id.

**Some failures do not earn a retry.** A provider/transport error carries no
model output to correct, so it ends the document after one attempt instead of
replaying a dead call; a batch run should not multiply a quota error by the cap.
A document id that fails the FHIR id rule is also final: the id comes from the
split manifest, not the model, so no feedback can repair it. A retry needs
every issue to be feedback-fixable, not just one: a document that also carries
an id failure would re-fail it on every attempt, so it ends after the first.

**Live check (2026-12-02).** First live measurement, `mistral/mistral-medium-latest`
at temperature 0, on the first **50 documents per variant** of the dev split (100
document variants per run): `--max-retries 0` versus 2. Validity went 78/100 →
88/100; 81 were valid on the first call, round 1 recovered 7, round 2 recovered
0. Cost: 100 → 131 provider calls and 1276 → 1832 s. The 12 survivors each
spent both retries and still failed, so 24 of the 31 retry calls bought nothing
(4.4 retry calls per recovered document); their dominant reason is a grounding
failure on a degraded note, which feedback did not repair here. Along the
recorded trajectories, a cap of 1 would have produced the same 7 recoveries for
119 calls. Macro F1 on the **100 attempted** document variants: clean 72.6 →
78.9 % (+6.3 pp), degraded 46.4 → 53.8 % (+7.4 pp).

Those F1 figures come from `scripts/score_subset.py`, which narrows the
population to the manifest prefix the run attempted. The stored `eval score`
reports (`data/reports/{b1,b2}-dev50`) score against the whole split, so the 350
unattempted variants count as missing and their headline is 16.8 → 19.1 %
(clean) and 9.1 → 11.4 % (degraded); they are the run-level record, not the
source of the numbers above. A partial run is never quoted without its limit.

The delta is an **observed run-pair difference, not an isolated loop effect**: at
temperature 0 two runs on identical inputs still disagree (first-attempt
validity 78 vs 81; on the 47 clean documents both runs produced, F1 differs by
+2.3 pp, and on the 31 degraded by −0.5 pp). What the loop did buy is the 7
documents for which B1 produced **no valid extraction** — they now score F1 0.78
(clean) and 0.60 (degraded) instead of 0. The full dev split (400 documents per
variant) was not run — ~3.5 h per run sequentially — so these are subset numbers.
No token/€ figure: FE-08 owns that ledger.

**What this does not do.** No token/€ ledger (FE-08), no replay cache (FE-09),
no model routing, no prompt change to the base extraction, and no repair of a
provider-side schema rejection (there is no response to feed back). A retry is
still one temperature-0 sampling call, so the sampling study (FE-10) remains the
place to measure provider noise.

## D44 — A claim outside the label log is fabricated, not a scoring error (FE-05)

**Decided 2026-12-02.** `score_document` no longer raises when a prediction names
a `(resource, field, occurrence)` the variant's label log does not contain. The
claim is tallied as predicted and not correct — a fabricated field: precision
pays, recall does not. A predicted `absent` on an unlabelled instance is
ignored, and every evidence span is still proven against the variant text, so
malformed offsets remain an error.

**Why.** The label log lists only the fields the variant states (D30, §3), so
the instances it contains are the field population; a value outside it is
exactly what §4 calls fabricated. The raise made LLM output unscoreable: the
first live dev run (D43) aborted on 38 of 47 clean documents, e.g. a dose
returned for a medication the note prints without one. B0 never hit it because
B0 is label-driven, so the strict check survived until a predictor that is not
label-driven existed. Scoring a failed document as an entirely empty extraction
already existed for the same reason: a run that is scored cannot drop or invent
documents silently.

**Consequences.** Micro precision and the fabricated count include these claims.
For macro F1 the boundary is the field path: a claim in a path the variant
states somewhere is pooled with that field's true positives, so the field's
precision — and with it macro F1 and any gate computed from it — falls; a claim
in a path the variant never states stays in the per-field and micro tables,
because macro averages only fields with a defined recall. Presence accuracy,
weighted miss and critical miss are unchanged: the instance is outside the label
population, so it creates neither presence credit nor a miss. No existing
number moves: the B0 dev report has zero unlabelled instances. Every extraction
run (B1, B2, FE-06) depends on this rule to be scoreable at all; there is no
earlier LLM number to rebase.

**Verified.** `tests/test_scoring.py` covers a claim in a field path the variant
never states (micro precision falls), an extra occurrence of a stated field
(macro F1 falls while presence accuracy and weighted miss do not), and an
unlabelled `absent` claim (not fabricated); `tests/test_eval_harness.py` scores a
prediction with `occurrence_index 99` instead of expecting a `HarnessError`, and
checks that the population can be narrowed to an attempted prefix. Full suite
passes, ruff clean.

## D45 — CIE-10-ES retrieval v0: an official, checksummed table and BM25 (FE-06)

**Decided 2026-12-02.** Coding v0 is lexical retrieval over the **Ministerio de
Sanidad** reference table for CIE-10-ES Diagnósticos, 6.ª edición (enero 2026),
sheet `ES2026 Finales`: 74,260 assignable codes. The workbook (11.7 MB) is
pinned by URL and SHA-256 in `scripts/build_coding_index.py`, downloaded to
`data/external/cie10es/` and **never redistributed** — the same rule as CodiEsp
(D27). The compact artifact (`cie10es-2026-index.json`) and a manifest with both
checksums are rebuilt with `--download`; `--check` re-reads the workbook and
proves every indexed code exists in it. The workbook SHA is the
`terminology_sha` that `FO-03` will stamp into a pipeline bundle.

**Why only final nodes.** `Nodo_Final = 0` rows are chapters, blocks and
categories (`A00-A09`, `A00`); they organise the table but cannot be assigned.
Keeping them would let retrieval return a code that exists in the file yet is
invalid as a diagnosis, so the reader drops them and refuses to build from an
empty or malformed sheet.

**Why BM25, not embeddings yet.** The vocabulary is controlled and the corpus
is small; BM25 needs no model download, runs offline, and every failure is
explainable (a term absent from all descriptions scores nothing). An embedding
index is the obvious next step when recall is the bottleneck, not before there
is a baseline to compare against. Generation is excluded on purpose: an LLM
that writes codes can invent one, and the acceptance criterion for this stage
is that every returned code exists in the official table.

**Two lexical rules that are not cosmetic.** A description's negated tail
(`… sin insuficiencia cardíaca`) is not indexed, because otherwise that code
becomes a strong match for the very condition it excludes. `no especificada/o`
is dropped because it names the generic form rather than new clinical content;
without that, specific variants are longer documents and the unspecified code
sinks on BM25 length normalisation. Query-side shorthand expansion
(`HTA`, `DM2`, `EPOC`, …) is a declared partial table, like the Spanish display
terms (D30), and an unknown abbreviation contributes nothing rather than
guessing.

**Scope and the SNOMED gap.** This index returns CIE-10-ES codes. The synthetic
corpus states SNOMED codes in its ground truth, so scoring synthetic conditions
against this table would need a SNOMED-to-CIE-10-ES map that v0 does not have;
the real-text coding evaluation (CodiEsp, F4) is the path this module serves.
Retrieval and ranking stay separate: v0 must put the right code in the
candidate list, and the reranker (FE-07) is what improves top-1 — several
specific variants legitimately outscore the generic code on BM25.

**Verified.** `scripts/build_coding_index.py --download` builds 74,260 codes;
`--check` prints `OK: 74260 index codes, all present in the official table`.
`tests/test_code_terminology.py` parses a hand-built workbook fixture (headers,
non-final rows, malformed rows, duplicates, artifact round-trip) and, locally,
the real workbook; `tests/test_code_retrieval.py` pins top-1 on a fixture,
recall@5 for generic mentions on the real index, candidate validity and
determinism. Full suite and ruff pass.

**Follow-up hardening (FE-06 review).** A checksum mismatch during `--download`
now removes the `.part` file instead of leaving it behind; `--check` re-verifies
the workbook SHA and the index's recorded source before parsing, and compares
descriptions as well as code sets; `Nodo_Final` is a required header, so a
workbook without it cannot quietly index category rows; a shared-string
reference outside the table raises `TerminologyError` like every other workbook
failure. Each has a test, and the real index still prints `--check` OK.

## D46 — A declared-partial SNOMED→CIE-10-ES map for the coding fixture (FE-07 prep)

**Decided 2026-12-02.** The synthetic notes print a Spanish label for a SNOMED
concept (D30), but the coding target is CIE-10-ES. The coding fixture for
FE-07 therefore needs a map between the two. `cdi.code.synthetic_targets` holds
it: **45 of the 50** concepts in the display-term vocabulary are mapped to an
official CIE-10-ES code, and **5 are declared unmapped with a reason** instead
of being forced onto a code that means something else.

**Why some concepts have no gold.** "Medication review due", "university
education", "full-time employment", "part-time employment" and "not in the
labour force" are care-management or social situations, not diagnoses. CIE-10-ES
can describe *problems related to* some of them (Z55, Z56), but that is a
different proposition; mapping them would teach the coder a false equivalence.
They are skipped by the fixture, and the coverage is reported rather than hidden.

**Ambiguity is declared, not averaged away.** CIE-10-ES asks for detail the
SNOMED concept does not carry. The map chooses one default and records the
caveat in `CAVEATS`: diabetic nephropathy assumes type 2 (E11.21), major
depression uses the single-episode unspecified form (F32.9), low back and neck
pain codes do not encode chronicity, risky drinking uses F10.10 (harmful use,
not a screening code), suicidal risk uses the ideation code (R45.851, not a
risk-assessment code), current intimate-partner violence uses T74.91XA, and the
social-determinant targets are the closest generic Z codes. The fixture builder
must exclude records a caveat rules out (e.g. type 1 diabetes) and must not
treat an approximate target as exact. Multi-gold scoring is out of scope for
v0; if a concept needs two acceptable codes, that is a fixture change, not a
silent coin flip.

**Alternatives.** Use CodiEsp directly as the fixture (pulls F4 work forward and
mixes real text with the synthetic benchmark); score retrieval only, with no
gold code (weaker claim and no top-1 measurement); machine-translate SNOMED
labels into CIE-10-ES (unauditable, and D30 already rejected invented labels).

**Verified.** `tests/test_code_synthetic_targets.py` asserts the 50 concepts are
exactly covered, mapped and unmapped sets are disjoint, every target is a
canonical code that exists in the downloaded official table, every exclusion has
a reason, and every caveat belongs to a mapped concept. The full suite and ruff
pass.

**Revisit.** When the display-term table changes (corpus version bump, D30), map
or exclude the new codes in the same commit. Replace the hand map with a
licensed SNOMED→CIE-10-ES release when one is available; keep the caveats until
the fixture can resolve them from record context.

## D47 — A lexical reranker, and a coding eval that separates recall from ranking (FE-07)

**Decided 2026-12-02.** Coding v0's BM25 retrieval and the new reranker are
measured separately on the **dev** split, never golden. The fixture is built
from the split's `Condition.code` rows: the Spanish display label is the
mention, `cdi.code.synthetic_targets` supplies the gold (D46), and rows whose
concept has no curated Spanish label stay outside the fixture instead of mixing
the English fallback label (D30) into the measurement. The mention is the case
key; occurrence counts and row-level coverage are reported beside it so a
frequent label cannot dominate the accuracy, and two mapped concepts sharing a
label are refused instead of silently collapsed.

**Why a lexical reranker, not an LLM.** The candidate list is small, the
vocabulary is controlled and the whole coding path must stay offline and
explainable. An LLM reranker would add cost, latency and a second source of
non-determinism before there is evidence that a lexical signal is insufficient
— and it could not be tested in CI without a cache. `cdi.code.rerank` re-scores
the BM25 pool with five transparent rules relative to the mention: a curated
penalty for specificity qualifiers the mention never stated (chronicity,
severity, laterality, type, stage, treatability, encounter), an IDF-weighted
penalty for any other unmatched description token, parenthetical glosses
ignored, and a negated qualifier (`no intratable`) treated as absent. Negation
scope runs through the phrase's continuation words (`no especificada`, `sin
otra especificación`, `no debido a`) and stops at the first content word, so
`sin desplazamiento de apófisis posterior` still counts the anatomy as
specificity. A
one-token mention prefers the table's unspecified head form, because choosing a
named subtype would add detail the record never documented. Reranking only
reorders: every returned code is still a candidate from the official table.

Two choices keep the measurement honest. The pool is **20**, and recall@20 is
reported as the ceiling the reranker cannot exceed — 18 of the 45 mentions never
put their gold in the pool, mostly genuine SNOMED→CIE-10-ES vocabulary gaps
("lumbalgia" vs "dolor en la parte inferior de la espalda", "molares incluidos"
vs "dientes impactados"), which is retrieval work (CodiEsp/F4), not ranking
work. The weights are fixed at 0.5/0.3/0.5; a coarse sweep over qualifier
0.3–0.6 × unmatched 0.1–0.4 leaves top-1 at 21 in every cell, so the gain is
not a knife-edge tuned number. That sweep is in-sample on the same 45 designed
cases: it shows stability, not that the weights transfer to unseen mentions.

**Result (dev, 45 distinct mentions, 2,524 mapped rows of 3,534 in the curated
Spanish vocabulary; 1,010 unmapped rows, 0 rows excluded by a caveat).**
Retrieval recall@20 **27/45 (60.0%)**, retrieval top-1 **17/45 (37.8%)**,
hierarchy-aware credit **0.378**; rerank top-1 **21/45 (46.7%)**, credit
**0.467** — **+4 cases (+8.9 points)**, and every reranked answer is still a
candidate in the pool. No retrieval-correct top-1 is demoted: all 17 correct
answers are retained and the four gains are a strict superset. The gain is not
carried by the approximate targets: exact targets go **16/31 → 19/31**,
approximate targets **1/14 → 2/14**, and both are reported separately. The one
implemented caveat exclusion is diabetic nephropathy with documented type 1
diabetes (the map assumes E11.21); the dev corpus has no such record, so it
reports 0. Recurrence for major depression and the encounter status of
intimate-partner violence cannot be resolved from the corpus and remain declared
approximate targets (14 of 45 mentions).

**Alternatives.** Tune the reranker on the fixture and report only the tuned
number (overfits 45 cases); rerank over the whole table (a second retriever, not
a reranker, and slow in Python); use hierarchy-aware credit as the top-1
criterion (it would hide exact misses inside parent credit — it is reported
beside exact top-1, never instead of it); pull CodiEsp forward (mixes real
OOD text with the synthetic benchmark and belongs to F4).

**Verified.** `uv run eval coding --split-dir data/splits/dev` prints the
coverage, recall, both top-1 numbers and the delta;
`tests/test_code_rerank.py` fixes candidate scores to prove each rerank rule in
isolation, and, locally, asserts the reranker beats retrieval top-1 on the dev
fixture; `tests/test_coding_eval.py` covers mapped/unmapped/outside-vocabulary
rows, deduplication, the type-1 exclusion, hierarchy credit, empty fixtures and
the rendered report. The fixture is keyed by mention and refuses two mapped
concepts that share one Spanish label instead of keeping the last one seen, and
`eval coding` warns when it is pointed at the golden split (read-only, but
reported once). Full suite (597 tests) and ruff pass. The workbook and index are
unchanged.

**Revisit.** When CodiEsp (F4) lands, re-run the same split on real Spanish
text and report the synthetic→real delta. If recall@20 remains the bottleneck,
the next step is an embedding or synonym-expanded retriever, not a larger
reranker.

## D48 — A per-call token, euro and millisecond ledger owned by the adapter (FE-08)

**Decided 2026-12-02.** Every provider call now appends one row to the
`CallLedger` of the client that made it, and `uv run eval extract` writes the
ledger beside the run as `costs.json`. The artifact carries one row per call —
model, prompt/completion/total tokens, USD, EUR, milliseconds and the error
when the call raised — plus a totals row and the USD→EUR rate used. A retry is
a row like any other, and a transport failure keeps its latency and error
instead of disappearing from the accounting. An empty answer is a failed call
row too, not a silent success.

**Why the adapter owns it.** `CompletionClient.complete` is the only place that
sees the provider response, so token usage and LiteLLM's cost cannot be
reconstructed by the caller. Putting the ledger on the protocol also means no
code path can make a call without recording it, which is the acceptance rule;
a caller-side ledger would have to be passed through `extract_document`,
`extract_with_correction` and every future entry point, and one forgotten
argument would silently under-report. `corrections.json` keeps its own
`calls`/`retry_calls`/`elapsed_seconds`, but it does **not** price anything:
LiteLLM is the single accounting path, so the two artifacts cannot disagree
about cost (D43).

**Totals are known-only, and say so.** Token and cost totals sum only the calls
that reported a value; when no call reports one they are `null`, never `0`.
`tokens_complete` and `cost_complete` are `false` when some call could not be
measured, so a partial sum cannot be read as the run's full cost. The run
artifact is a snapshot of the calls appended during that run — a client reused
across runs cannot leak earlier calls into a later `costs.json` — and
`write_llm_run` refuses to write if the snapshot's row count differs from
`corrections.json`'s call count.

**What is measured.** Tokens come from the response's `usage` block; a missing
total is derived from prompt + completion, and a missing part stays `null`.
USD comes from the hidden `response_cost` LiteLLM stamps on the response, then
`usage.cost`, then LiteLLM's bundled cost map; a model the map cannot price is
recorded as `null` and counted in `unpriced_calls`, never as free. Latency is
the provider request only; `corrections.json`'s `elapsed_seconds` also includes
parsing, grounding and FHIR validation, so it is larger by design — `FO-02`'s
trace should reconcile tokens and cost against `costs.json`, not assume the two
latency figures match.

**Euros use one pinned rate.** LiteLLM prices in USD, so the ledger converts
with `CDI_EUR_PER_USD` (default `0.92`, a planning rate, not a live quote) and
stamps the rate into the artifact. A live FX lookup would make two runs of the
same split incomparable and would put a network dependency inside evaluation;
re-pricing a batch means setting the variable for that run, and the old
artifacts keep the rate they actually used. A non-finite or non-positive rate is
refused at ledger construction rather than serialised as `Infinity` or a
negative cost.

**Alternatives rejected.** Per-document aggregation only (loses retry rows and
what `FO-02` needs to reconcile); a decorator around the client (cannot see
`usage`, only the returned text); computing prices from a repo-side table
(duplicates LiteLLM's map and drifts from it); live FX at write time (not
reproducible offline).

**Verified.** `tests/test_observe_cost.py` pins the totals arithmetic, the
known-only/null rule, the pinned/env rate, the refusal of a non-finite or
non-positive rate, and the run snapshot. `tests/test_extract_llm.py` drives the
adapter with LiteLLM-shaped responses to prove usage capture, the derived
total, the three cost sources and their precedence, an unpriced model, a failed
call and an empty response; the bundled-map path prices a real
`litellm.ModelResponse` offline at $0.00055 for 1,000 + 100 tokens on
`gemini/gemini-2.5-flash`. The run-level tests assert `costs.json` has one row
per `corrections.json` call and that a reused client's earlier calls stay out.
Full suite (624 tests) and ruff pass. No live provider call was made for this
change.

**Revisit.** `FE-09` adds the replay cache and must mark a cache hit so its row
is not counted as a live charge; `FO-02` reconciles these tokens and euros in
Langfuse and may replace the local ledger's role as the primary sink. If
free-tier provider reports start including their own prices, prefer that figure
and keep the LiteLLM fallback only for unpriced calls.

## D49 — A local trace ledger is the source of truth; Langfuse is an opt-in mirror (FO-02)

**Decided 2026-12-02.** Every extraction run now writes `traces.json` beside
`costs.json`: one trace per document variant, with a
`document -> segment -> extract/retry -> validate` tree and one `llm_call` child
per provider call. `write_llm_run` refuses to write the run if the trace does
not reconcile with `costs.json` — call count, prompt/completion/total tokens,
USD, EUR, the completeness flags, provider milliseconds and the pinned rate.

**Why the local ledger leads.** A replay must work offline, with no Langfuse
package, key or network. `traces.json` always exists and is the artifact a
reviewer can open or diff. Langfuse is enabled only when the optional
`tracing` extra is installed and `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY`
are set; every SDK call is guarded because a tracing outage must not fail an
extraction. The CLI says which mode it used and keeps the local ledger either
way.

**How the numbers stay honest.** The trace does not measure the provider a
second way. `extract_with_correction` snapshots the client ledger before each
attempt and copies the new `CallUsage` rows into `llm_call` spans, so tokens,
USD and latency are the exact FE-08 values; EUR is priced with the run's
`CallLedger.eur_per_usd`. Local stages carry their own wall-clock duration, so
a document's span duration is larger than the summed provider latency by design
(D48).

**Cache hits.** `ExtractionInput.cache_hit` and `write_llm_run(cache_hit=True)`
open a replay trace; the flag is inherited by every child span and the totals
report `live_calls`, `cache_hit_calls`, `live_cost_eur` and
`replay_cost_eur`. A replay cannot inflate the live number, which is the
accounting rule FE-09 will rely on.

**Hierarchy and ids.** Trace ids carry a per-invocation suffix, so rerunning
the same prediction-run id in a new directory does not merge traces in a
remote viewer. Span ids are ordered (`trace:0000`), the root parents each
stage, and `llm_call` sits under the extract/retry span that made it. The
`segment` stage runs the existing segmenter on the final text as a best-effort
measurement; a segmentation error is a trace fact, not a new extraction
failure. `code` is in the taxonomy, but coding is still scored by its own
fixture eval, so it does not attach to this trace yet.

**Alternatives rejected.** LiteLLM's Langfuse callback alone (generations
without the local stages or an offline path); re-measuring usage in the trace
(two sources of truth); making Langfuse a hard dependency (offline eval and CI
would need keys); failing the run when tracing is down (observability must not
be a single point of failure).

**Verified.** `tests/test_observe_trace.py` pins the span tree, the
known-only totals, the live/replay split, a token drift, a missing call span,
the disabled sink and the SDK mirror. `tests/test_extract_llm.py` checks that a
run writes a reconciled `traces.json`, that a recovered document shows its
rejected `extract` attempt and its `retry`, and that `cache_hit=True` tags the
run. Full suite (638 tests) and ruff pass. A live single-document run
(`mistral-medium-latest`, one clean document, `--max-retries 0`) wrote 1 trace
and 5 spans with 1,205 prompt + 3,591 completion = 4,796 tokens and USD
0.028740 → EUR 0.026441 at the pinned 0.92 rate, identical to `costs.json`;
`reconciliation.ok` was true.

A local Langfuse 4.91.0 server (`ops/langfuse/`) ingested the same trace: the
Observations API returned five nested observations
(`document -> segment, extract -> llm_call, validate`) on one connected trace,
and the generation carried `usage_details` 1,205/3,591/4,796 and
`cost_details.total` 0.028740 — the same figures as `costs.json`. No cloud
Langfuse server was used; the stack is local-only and bound to localhost.

Review finding (1) is fixed and proved against the same server: `_open` now
sets a span's error status before its sink context closes, so the observation
receives `level=ERROR` and the bounded `status_message`. A synthetic failing
`extract` span arrived with both the document and extract observations marked
ERROR, not with a clean status. Finding (2), a producer for `cache_hit`, stays
with FE-09: the plumbing and tests exist, but no current CLI run is a replay.

**Revisit.** When FE-09 lands, a replay that serves cached responses without a
provider call should keep `costs.json` at zero calls and mark the trace
cache_hit; the reconciliation then proves both artifacts agree. SDK v5 does not
expose trace-level tags, so if Langfuse becomes the primary viewer, set them
through the ingestion API instead.

## D50 — A replay cache keyed by the request, wrapped around the client (FE-09)

**Decided 2026-12-02.** `cdi.extract.cache` adds a `CachedClient` that wraps any
`CompletionClient` and a `ReplayCache` directory (default `data/cache/llm`,
override with `CDI_CACHE_DIR`). The key is SHA-256 over a canonical JSON object
holding the model, the SHA-256 of the messages, the schema name and body, the
sampling temperature and a cache-format version. The response text is stored
verbatim; parsing, grounding and validation rerun on replay, so a hit is not a
stored prediction — it is the same provider answer, and the prediction is
bit-for-bit identical. `eval extract` writes and reads the cache by default;
`--no-cache` forces live calls and `--cache-dir` picks another store.

**Why wrap the client.** The cache only needs the request and the response; the
run layer, the correction loop and the validator stay unchanged and never know
whether a response was live. Putting the cache in `LiteLlmClient` would have
coupled a provider adapter to a local store and made the scripted test client
unreplayable. There is no TTL: an evaluation cache that expires silently is
worse than one that needs an explicit deletion, and the key already misses on
every input that can change the answer.

**Accounting.** A hit is not a provider call, but the run layer counts attempts
and refuses a ledger that lost one. So a hit appends a `CallUsage` row with
`cache_hit=True` and no tokens, cost or latency. `costs.json` reports
`live_calls` / `cache_hit_calls`; replay rows are excluded from the
unpriced/complete checks so a replay is not mistaken for a broken price. This
deliberately refines D49's "zero calls" to "zero live calls": the artifact keeps
one row per attempt and the trace reconciles call for call. `_mark_replay` tags
a document trace when all of its rows were replays, so a second run needs no
extra flag; the manifest records `cache_hit: true`.

**Verified.** `tests/test_extract_cache.py` pins key stability and sensitivity
(model, prompt, schema, schema name, temperature), the miss-then-hit path with a
provider client that fails if called, a model change as a miss, the loud
`CacheError` on a corrupt entry, the env-driven directory, and the acceptance
run: run 1 populates the cache, run 2 replays it via `write_llm_run`, every
prediction file under `clean/` is byte-equal, `costs.json` has one row with
`cache_hit: true`, `live_calls: 0`, `cost_usd: null`, and `traces.json`
reconciles with every trace tagged. `tests/test_observe_cost.py` pins the
replay-row totals; `tests/test_cli.py` pins the flags. Full suite and ruff pass.
No live provider call was made for this change.

**Revisit.** FE-10 must use `--no-cache`: a sampling study over a warm cache
would report provider noise of zero. If the dev set grows large enough that a
single cache directory is awkward, shard the entry path further; the key does
not change.

## D51 — A sampling study sizes the noise; replay stays the reported regime (FE-10)

**Decided 2026-12-02.** The provider-noise estimate is N = 3 uncached runs on
the **first 50 documents per variant** of dev, same model, prompt and
temperature as the recorded `b2-dev50` run (D43). `scripts/sampling_study.py`
scores each run on the prefix it attempted, then reports the mean, sample SD and
spread of the headline metrics plus document- and field-level agreement (value,
presence, and whether the cited evidence span moved). Its numbers measure the
provider; they are never a headline result. The report is
`docs/11-provider-noise.md`.

**Why 50 per variant and not the full split.** Three full dev runs are ~9 h and
~EUR 25 for a number the cache cannot reproduce anyway. The 50-document prefix
is the one D43's loop comparison used, so the study is apples-to-apples with the
only recorded dev numbers, and the prefix is fixed, so the spread is not
confounded with document sampling. Three runs took 1 h 48 m and EUR 8.53
known-only; nine calls were unpriced.

**What it found.** Macro F1 across runs: clean 74.9 / 79.9 / 79.1 (mean 78.0,
SD 2.7 pp, spread 5.0 pp), degraded 50.0 / 54.5 / 56.5 (mean 53.6, SD 3.4 pp,
spread 6.6 pp). Precision is stable (SD 0.5–0.8 pp) and recall carries the noise
(2.9–4.9 pp). Validity moves too (clean 96–100 %, degraded 70–78 %). Output is
byte-identical on only 9 of 48 clean and 3 of 34 degraded documents every run
extracted. About one stable value in five cites a different evidence span
(402/2051 clean, 209/1107 degraded), so grounding is noisier than field F1. The
degraded variant has more validity flips, value disagreements and presence flips
(52 vs 3), but fewer claim-only disagreements (4.7 % vs 8.5 %) — not uniformly
less stable. The degraded estimate is an upper bound: four of run 3's failures
were a `402 API budget exhausted` quota event, and excluding those documents
narrows the degraded spread from 6.6 to 6.2 pp (SD 3.1 pp).

**Consequence for earlier claims, stated carefully.** These are descriptive
statistics over three draws of the **same arm**; they do not estimate the
variance of a paired B1–B2 difference, because only B2 was resampled. D43's
self-correction delta (+6.3 pp clean, +7.4 pp degraded) lies inside the observed
spread of a single arm, so that comparison cannot separate the loop's effect
from provider noise. It is not refuted and it is not established; matching the
two arms with replicate runs on the same documents is the test. Replay makes a
comparison reproducible but freezes one draw of each arm, so its paired
bootstrap is conditional on the cached sample — this study says how far a redraw
of an arm can move.

**Alternatives considered.** (a) N = 3 on the full dev split: ~9 h and ~EUR 25,
and the per-run drift already dominates at 50. (b) Reuse three cached runs:
impossible by construction — a warm cache reports noise of zero, which is why
FE-09 deferred this. (c) Report only the spread of precision/recall and skip the
agreement counters: rejected because similar F1 through different predictions is
the fact that makes the spread interpretable. (d) Keep the earlier
"~5–7 pp is not an effect" rule: retracted after review — a three-draw range of
one arm cannot license a threshold for a two-arm comparison.

**Verified.** `tests/test_sampling_study.py` (8 tests) pins the sample SD, the
value normalisation, and the agreement counters, including a value stable across
runs with a moved evidence span and the invariant that stable + claim + value
disagreements equals the instance count — the first draft counted distinct field
keys globally while counting stability per document, and the invariant test
caught it. Full suite 655 passed; ruff check and format clean. No provider call
in the tests. Independent review found the failure accounting and the
same-arm inference wrong; both were corrected here.

**Revisit.** Acceptance is partially met: no replay reference exists because the
cache is empty and the provider budget cap was exhausted before a fresh run
could populate it. Populate the cache with one live run (after a top-up) and
quote that replay next to this estimate before Gate 2. N = 3 has two degrees of
freedom — do not quote a prediction interval from it. One model, one day, one
prefix. Per-degradation-class noise is unmeasured until FE-11.


## D52 — `clinical-degradations` is a standalone distribution; `cdi.degrade` is a shim

**Decided 2026-12-05.** FE-11 extracts the degradation engine from
`src/cdi/degrade/` into `packages/clinical-degradations/` (distribution
`clinical-degradations`, module `clinical_degradations`). The acceptance is
that the package imports from outside this repository and its tests pass
without it; the parent project keeps working through a thin `cdi.degrade`
re-export.

**Dependencies point one way.** The package depends only on `pydantic>=2.7`.
It owns the small vocabulary it needs — `Language`, `Presence`,
`ResourceType`, `EvidenceSpan`, `FieldKey`, `FieldInstance`, `RenderedNote` —
in `clinical_degradations.types`. `cdi.extract` stays the parent project's
canonical extraction schema and does not import the degradation package; D32
requires extraction to stay independent of degradation, so canonicalising the
vocabulary into the package would invert the layering. The engine converts a
caller's note at its boundary (copying span text and offsets into its own
model), which is what keeps a foreign `RenderedNote` acceptable.

**Two `StrEnum`s, one value.** `clinical_degradations.Language` and
`cdi.extract.Language` are different classes with the same string values.
Equality and hashing agree (`StrEnum` is a `str`), and Pydantic validates one
into the other by value, so JSON artifacts, split manifests and label logs are
unchanged. Tests that compared enum members with `is` across the boundary now
compare with `==`; that is the only semantic difference callers see.

**Packaging.** The root `pyproject.toml` declares `clinical-degradations` and
maps it to the local path with `[tool.uv.sources]` (editable). No uv workspace:
one path dependency is enough, and the package keeps its own `pyproject.toml`,
ruff config and test suite. The package has no CLI and no I/O; publishing to
PyPI (build plan 4.11) is a separate, post-Gate-4 task.

**Verified.** The engine's behaviour is unchanged: full root suite passes
(656 tests), the B0 dev report still reads 90.0 % clean → 72.6 % degraded
(ΔF1 17.4 pp, CI 16.2–18.5) and two consecutive runs are byte-identical. The
built wheel was installed into a clean virtualenv outside the repository; it
imports without `cdi`, and its 16 standalone tests pass there.


## D53 — Extraction-stage scoring aligns `Condition.code` with the display term and canonicalises timing/allergy formatting (FE-12)

**Decided 2026-12-07.** Re-scoring the first full `deepseek/deepseek-chat` dev
replay (`llm-dev-deepseek-chat-replay`) exposed three artefactual scoring
penalties that would otherwise dominate F3 Mondrian conformal calibration
instead of genuine clinical errors:

1. **`Condition.code` vs SNOMED ground truth.** Under D30 and FE-03 (`llm.py`),
   the extraction stage is instructed to return the printed diagnosis display
   term and explicitly forbidden from inventing a SNOMED or ICD code, because
   code assignment belongs to the separate coding stage (`cdi.eval.coding`).
   `cdi.eval.harness.expected_fields` still passed `GroundTruthField.value` (the
   SNOMED code) into `score_document`, pinning `Condition.code` F1 to 0.0 %,
   inflating clean `critical_miss` to 87.9 %, and collapsing degraded
   `negation_accuracy` to 7.1 % even when negation presence was right.
   `expected_fields` now resolves `Condition.code` to
   `condition_display(row.value, row.display, language)` when `language` is
   supplied (falling back to `row.display or row.value` otherwise). The
   flattened ground truth (`GroundTruthField.value`) stays the canonical SNOMED
   code so `cdi.eval.coding`, `cdi.eval.copy_code`, and `cdi.render` keep one
   source of truth.
2. **Equivalent timing period units.** `normalise_value` in `cdi.eval.scoring`
   canonicalises `MedicationRequest.dosageInstruction.timing` period units
   within fixed-duration (`wk`, `d`, `h`, `min`, `s`) and calendar (`a`, `mo`)
   groups while preserving the stated frequency, so `1/24 h` and `1/1 d` both
   normalise to `1/1 d` (and `1/7 d` / `1/168 h` to `1/1 wk`) without conflating
   distinct schedules such as `1/12 h` and `2/1 d`.
3. **Synthea semantic parenthetical tags on `AllergyIntolerance.code`.**
   `normalise_value` strips trailing `(substance)`, `(organism)`, `(finding)`,
   and `(disorder)` tags on `AllergyIntolerance.code` so `'Animal dander'`
   matches `'Animal dander (substance)'` while preserving inner substance
   modifiers (`'Eggs (edible) (substance)'` → `'eggs (edible)'`).

**Alternatives considered.** (a) Keep `Condition.code` scored against SNOMED in
the extraction harness and run the coder inline before Gate 2: rejected because
extraction and coding are evaluated as separate stages with distinct inputs and
metrics (D45–D47), and mixing them would hide whether a miss came from text
extraction or terminology mapping. (b) Prompt the LLM to emit `1/1 d` and keep
Synthea `(substance)` tags strictly: `1/24 h` is clinically synonymous with
`1/1 d` and `(substance)` is ontology metadata rather than a clinical entity, so
punishing them in the scorer measures formatting quirks instead of clinical
accuracy. (c) Strip all trailing parentheticals indiscriminately: rejected
because `'Eggs (edible)'` carries a clinically relevant modifier.

**Measured effect (zero API spend, re-scoring `llm-dev-deepseek-chat-replay` on
dev).**
- `Condition.code` F1: clean 0.0 % → 99.4 %, degraded 0.0 % → 60.8 %.
- `MedicationRequest.dosageInstruction.timing` F1: clean 50.0 % → 99.0 %,
  degraded 39.5 % → 77.8 %.
- `AllergyIntolerance.code` F1: clean 51.4 % → 99.8 %, degraded 52.4 % → 74.0 %.
- `critical_miss`: clean 87.9 % → 3.8 % (isolating `doseQuantity` at 47.7 % for
  FE-13), degraded 90.2 % → 41.1 %.
- `negation_accuracy` (degraded): 7.1 % → 57.3 %.
- Macro F1: clean 74.0 % → 93.7 %, degraded 61.2 % → 73.3 %.
- `b0-dev` Gate 1 still passes with margin: ΔF1 = 20.4 pp (95 % CI 19.1–21.6 pp).

**Verified.** Unit tests in `tests/test_scoring.py` and
`tests/test_eval_harness.py` cover all three rules and their negative cases;
full `pytest` and `ruff check`/`ruff format` pass.

## D54 — Extraction prompt v1 stops strength-as-dose; Gate 2 dev replay numbers (FE-13)

**Decided 2026-12-07.** The v0 full-dev replay put
`MedicationRequest.dosageInstruction.doseAndRate.doseQuantity` at 47.7 % F1
clean and 22.4 % degraded, the largest residual critical-field miss after D53
fixed the scoring artefacts. Reading the predictions showed the cause: the
model copied the strength out of a Synthea product name. In
`lisinopril 10 MG Oral Tablet 1 every 24 hours` it returned `10 mg` as the
dose, although the note states a separate dose of `1`; in a product-only line
such as `Penicillin V Potassium 250 MG Oral Tablet` it invented `250 mg`.
The ground truth dose is the amount the note states separately, so the output
was wrong even though the characters appear in the line.

**Prompt v1.** `PROMPT_VERSION` becomes `v1`. The system prompt now says that
`doseQuantity` is the separately stated amount per administration and that a
strength embedded in a product name describes the product, not a dose; a
product-only line has an absent dose. It also names a bare count before a
frequency (`1 every 24 hours`) as the stated dose, so the model does not drop
that case while suppressing strengths. `cannot confirm` and `no constatar` are
called out as negation cues rather than uncertainty: they mean the field is
`negated`, while `posible` / `probable` / `descartar` / `rule out` /
`not excluded` keep a stated field `present`.

**Model substitution.** The task named `deepseek/deepseek-chat`; the human
supplied a DeepSeek platform key and asked for DeepSeek v4.1 Flash. The
platform exposes that model as `deepseek-flash` (DeepSeek-V4.1-Flash), so the
run uses `deepseek/deepseek-flash`. Its default reasoning effort (`high`) spent
roughly 7.5 k completion tokens per call and returned no content when the
8,192-token cap truncated the answer; `reasoning=off` produced the same
parseable payload in roughly 2.2 k tokens. The client gained
`--reasoning off|low|high|max`, and the replay cache key now includes a
non-default reasoning setting, while `None` keeps every pre-existing key
valid. The run therefore uses `--reasoning off`, `--workers 32`,
`--max-tokens 8192`.

**Run.** 400 dev documents / 800 variants, corpus and split seed `20260101`,
replay cache `data/cache/llm`, run `llm-dev-deepseek-flash-v1`. It made 1,069
calls (985 live, 84 replayed from the 20-document smoke run), 0 provider
failures, 4,188,494 tokens and **EUR 1.2411**. The replay run
`llm-dev-deepseek-flash-v1-replay` served 1,069/1,069 calls from the cache,
made **0 live calls**, wrote byte-identical `clean/` and `degraded/`
predictions (`diff -rq` reports no difference), and its `traces.json`
reconciles with `costs.json` (`ok: true`, no mismatches). MLflow logged the
scored replay as run `87ecec20257c4bb4a4583e37e0e9db4f` in experiment
`cdi-eval`.

**Schema validity.** 757/800 variants are valid (**94.6 %**, threshold 90 %):
clean 400/400, degraded 357/400. All 43 failures are degraded notes, mostly
`Patient.name` (13) and `Condition.code` evidence quotes that did not survive
the damage.

**Gate 2 metrics (dev, 95 % paired document bootstrap).** Intervals resample
the 400 documents with replacement (1,000 resamples, seed `20260101`,
percentile interval); a document's clean and degraded twins enter each resample
together, so every Δ is paired. Point estimates match `report.json`.

| Metric | Clean (95 % CI) | Degraded (95 % CI) | Δ degraded − clean (95 % CI) |
|---|---|---|---|
| Macro F1 (higher is better) | 99.8 % (99.6–99.9) | 79.9 % (77.8–81.6) | −19.9 pp (−21.9 to −18.1) |
| Micro F1 (higher is better) | 99.8 % (99.7–99.9) | 77.5 % (75.2–79.5) | −22.3 pp (−24.6 to −20.2) |
| Presence accuracy (higher is better) | 100.0 % (100.0–100.0) | 85.5 % (81.6–88.5) | −14.5 pp (−18.4 to −11.5) |
| Critical miss (lower is better) | 0.0 % (0.0–0.0) | 36.1 % (33.0–39.5) | +36.1 pp (+33.0 to +39.5) |
| Weighted miss, clinical (lower is better) | 0.2 % (0.1–0.2) | 28.5 % (25.6–32.0) | +28.4 pp (+25.5 to +31.8) |
| Grounded fraction (higher is better) | 100.0 % (100.0–100.0) | 94.9 % (93.4–96.4) | −5.1 pp (−6.6 to −3.6) |
| Negation accuracy (higher is better) | — | 64.9 % (60.8–68.7) | — |
| Schema-valid variants (800) | 400/400 (100.0 %) | 357/400 (89.3 %) | 757/800 (94.6 %) |

**Effect versus the v0 replay.** `doseQuantity` F1 moved 47.7 % → **99.7 %**
clean and 22.4 % → **76.0 %** degraded; clean predictions no longer contain a
single strength-as-dose value. Macro F1 moved 93.7 % → 99.8 % clean and
73.3 % → 79.9 % degraded; critical miss 3.8 % → 0.0 % clean and 41.1 % →
36.1 % degraded; degraded negation accuracy 57.3 % → 64.9 %. These numbers
also change the model (`deepseek-chat` → `deepseek-flash`), so they are not a
prompt-only ablation; the dose fix is attributable because the remaining
predicted doses are all bare counts, not product strengths.

**Gate 2 status.** Signed off on the board (`GT-02` done, 2026-12-07).
Schema validity clears 90 %, the replay is byte-identical, trace
reconciliation passes, and the metric table above carries its intervals.

**Verified.** `uv run pytest` (extraction, cache, CLI and scoring suites) and
`ruff check` / `ruff format --check` pass on the touched files; the replay was
diffed against the live run; `scripts/gate2_cis.py` reproduces the table from
the replay run and writes `data/reports/llm-dev-deepseek-flash-v1/gate2_cis.json`.

## D55 — The Mondrian score, strata and coverage accounting (F3-01)

**Decided 2026-12-07, corrected the same day.** F3-01 fixes the four-stratum
contract before the review policy or ACI exists, so every later number reads
the same definition. Five choices were not specified by D19 and had to be made
here.

**Correction: label-free split conformal was the wrong calibration.** The first
implementation took the `ceil((n + 1)(1 − α))`-th smallest *score* per stratum.
That pins the share of fields auto-accepted near 1−α, but says nothing about
whether the accepted fields are correct — exactly the failure the low-quality
strata showed (70.7 % coverage at 9.6 % review). A second review caught it, and
the calibration was replaced with **Mondrian conformal risk control**
(Angelopoulos et al., 2024), which uses the calibration split's ground-truth
labels. The score itself is unchanged (`heuristic-v1`): fixing a weak score is
F3-08, not F3-01.

**The nonconformity score is label-free and hand-set (`heuristic-v1`).** The
extraction schema has no model-reported confidence, and asking the model for one
would be free text we could not trust. The score is a sum of observable
penalties: abstaining (`absent`) and negating are riskier than asserting a
value; a printed surface (condition display term, medication name, allergy
substance) is riskier than a canonical rendering; a worse quality proxy raises
the score; a damaged evidence quote adds a penalty. The weights are a judgment,
fixed before calibration. F3-08 is the place to compare this with a calibrated
score; swapping it means a new `SCORE_VERSION` and a new calibration artifact,
never reusing the old thresholds.

**The quality proxy is structural (`structure-damage-v1`).** It reuses the F2
segmenter: the share of the five expected section kinds found, minus a penalty
for duplicated clinical sections, plus a mojibake/control-character damage rate.
The bucket cutoff is the median of the calibration notes, stored in the
artifact. Lexical, negation and redundancy damage leave the structure intact, so
those notes land in the high bucket — that is exactly the residual break F3-02
measures, not a bug to hide.

**Calibration is risk control, not a quantile.** For a threshold λ, the loss of
a field is the accepted-error indicator `L_i(λ) = 1[s_i ≤ λ and wrong_i]`. Each
stratum takes the largest λ whose finite-sample bound meets the budget:
`(sum_i L_i(λ) + 1) / (n + 1) ≤ α`. Because the loss is in `[0, 1]`, the bound
is on the **marginal** expected accepted-error loss — accepted-and-wrong fields
over all fields — so expected coverage is ≥ 1 − α per stratum, under
exchangeability of calibration and evaluation fields within the stratum.
Candidate thresholds are the observed scores, so the policy never invents an
intermediate cutoff; accepting everything is represented by 1.0, which
intentionally admits any score a future field can take. The error budget is
`floor(α(n + 1) − 1)`, computed from the decimal string of α so a value just
below a boundary stays below it.

**Three rates, never conflated.** `auto_acceptance` is the share of fields the
threshold does not escalate. Risk control chooses it endogenously to spend the
error budget, so it is **not** pinned near 1−α and is 36.5 % in LLM
low/critical. `risk` is the accepted-error rate among auto-accepted fields, a
descriptive conditional rate that risk control does **not** bound — its 28.2 %
in LLM low/critical is compatible with the bound. **`coverage`** is the metric
the docs and Gate 3 mean: accepted-and-correct plus every escalated field the
reviewer resolves, over all fields — i.e. `1 − accepted errors / fields`. The
population is every evaluable labelled instance — an absent label is a
prediction too — plus fabricated claims, which enter as wrong outcomes in their
own stratum. OCR-unreadable instances stay excluded, and a document with no
output earns no credit for its absent labels. The bootstrap resamples documents,
not fields.

**Degenerate strata.** An empty stratum, or one where `1 / (n + 1) > α` (too few
fields to certify even an empty acceptance set), is uncalibrated and escalates
every field instead of inventing a threshold. A zero-error stratum has zero loss
at every threshold, so it accepts everything (`threshold = 1.0`) and reports
`risk = 0.0`. If the empty acceptance set is certified but the best-scoring
field is wrong, the threshold sits just below the smallest score: no calibration
field is accepted, and a better-scoring field at inference still is. When that
placement would fall below 0 — the smallest score is itself 0 and wrong — no
field in the score domain can be accepted, so the stratum is uncalibrated and
escalates all. `risk` is `None` when nothing was accepted, never `NaN`.

**Numbers (B0 and LLM, alpha = 0.10, 1,000 document resamples).** Two pairs
are reported. B0 is the free deterministic baseline that pins the machinery; the
LLM pair is the first production-style measurement. The LLM calibration run is
`llm-calibration-deepseek-flash-v1` (600 documents / 1,200 variants, 1,572
calls, 1,145/1,200 schema-valid, **EUR 2.03**) and the evaluated run is the
Gate 2 replay `llm-dev-deepseek-flash-v1-replay`. The B0 pair was regenerated at
zero model cost.

| Predictor | Stratum | Fields | Coverage (95 % CI) | Review | Risk |
|---|---|---:|---|---:|---:|
| B0 | high/critical | 12,064 | 94.8 % (94.1–95.5) | 0.0 % | 5.2 % |
| B0 | high/non-critical | 15,007 | 95.5 % (94.5–96.2) | 0.0 % | 4.5 % |
| B0 | low/critical | 4,347 | 91.9 % (90.8–93.0) | **50.1 %** | 16.2 % |
| B0 | low/non-critical | 5,945 | 90.1 % (89.1–91.1) | 18.8 % | 12.2 % |
| LLM | high/critical | 12,106 | 93.2 % (91.9–94.4) | 0.0 % | 6.8 % |
| LLM | high/non-critical | 15,085 | 93.9 % (92.5–95.2) | 0.0 % | 6.1 % |
| LLM | low/critical | 4,431 | 89.7 % (87.4–91.7) | **63.5 %** | 28.2 % |
| LLM | low/non-critical | 6,102 | 88.7 % (86.1–91.1) | 23.4 % | 14.7 % |

**Every stratum clears the Gate 3 floor (85 %) on both predictors.** That is an
empirical finite-sample check, not a proof of the guarantee: the bound needs
calibration and dev fields to be exchangeable within a stratum, and documents
are clustered and appear as paired clean/degraded variants, which weakens that
assumption. The cost is review volume: the weak low/critical score cannot
separate wrong from right, so risk control escalates 63.5 % of that stratum to
buy the bound. The high-quality strata need no review because the score already
sorts their errors below the budget. This is the honest trade the contract
makes: coverage holds on dev, review is expensive where the score is weak.
Closing that gap with a calibrated score is F3-08; spending a tighter α or a
different review budget is F3-04. The earlier label-free numbers (70.7 % /
81.4 %) showed the quantile bug, not a data artefact.

**Verified.** `tests/test_conformal.py` covers the error budget `floor(α(n + 1)
− 1)` including decimal boundaries and a value just below one, largest-threshold
selection, the one-error budget boundary, the zero-error stratum, the
empty/uncertifiable stratum, the empty-but-certified set just below the minimum
score, the negative-threshold score-domain case, inclusive thresholding, the
three denominators, the fabricated-claim and failed-document calibration
population, the document bootstrap, the quality proxy against a rendered
fixture, and the fit/evaluate glue on a one-document run plus the cross-split
rejection; `tests/test_cli.py` pins the command defaults, the alpha = 0.95
boundary and a clean CLI error on a malformed prediction. Full `pytest` (728)
and `ruff check` pass. Artifacts:
`data/reports/conformal-b0-dev/` and `data/reports/conformal-llm-dev-v1/`,
reproducible with
`uv run eval conformal --predictions data/runs/<run> --calibration-predictions data/runs/<calibration-run>`.
The B0 calibration run had to be regenerated first: the stored one carried
evidence offsets from an older B0 and no longer passed the harness span check.

## D56 — The degradation-class diagnostic attributes by edit, not by document (F3-02)

The deployed claim is the four observable strata; the degradation class is
unobservable at inference, so a per-class row cannot be a guarantee. F3-02 adds
the separate diagnostic table `docs/08` §4 promises: coverage on the degraded
variant, conditioned on the class that edited the field.

**Attribution.** A layout, duplicated-section or structural-loss transform
rewrites structure, so every field of the affected document is in scope
(`document`). Capture, lexical, negation, accent-loss and mojibake transforms
name the field they edit, so only that instance is in scope (`fields`). A
target-less leaf edit — an accent lost in a header, say — changed no scored
field and enters no row. A class that is targeted in some documents and
structural in others is `mixed`. The alternative, every field of every document
that carries the class, was measured first and dilutes the signal: because
classes co-occur, it reported 86.6–88.9 % for every class and located nothing.
The edit-level view answers the diagnostic question — where does this damage
break coverage — and is still conservative: a damaged neighbour inside an
untouched field is not attributed to the class.

**Rows overlap.** A field can be OCR-damaged and carry a negation cue in the
same document, so the rows are conditional slices, not a partition; they never
sum to the pooled total. The clean row is the undegraded reference. The table
shows two checks: `target` (`1 − α`, the deployed claim) and `floor`
(`1 − α − 0.05`, the Gate 3 tolerance). A class that misses the target but
clears the tolerance is a finding, not a pass, and both columns keep that
visible. A target-less class (layout, structural loss) has no field counterfactual,
so its row is document-wide by construction and is not comparable to a targeted
row's denominator.

**Result (alpha = 0.10, 95 % document bootstrap; cached runs, EUR 0).**

| Predictor | Class | Scope | Fields | Excl. | Coverage (95 % CI) | Review | Risk |
|---|---|---|---:|---:|---|---:|---:|
| B0 | capture | fields | 1,938 | 249 | **13.1 % (10.4–16.0)** | 12.3 % | 99.2 % |
| B0 | encoding | fields | 373 | 1 | **41.8 % (34.2–49.5)** | 39.7 % | 96.4 % |
| B0 | lexical | fields | 242 | 5 | **56.6 % (49.6–63.8)** | 16.9 % | 52.2 % |
| B0 | negation | fields | 1,543 | 23 | **84.3 % (82.2–86.4)** | 36.0 % | 24.5 % |
| B0 | redundancy | mixed | 6,466 | 86 | 87.0 % (84.4–88.9) | 15.0 % | 15.3 % |
| B0 | layout | document | 14,189 | 183 | 87.8 % (86.4–89.0) | 18.8 % | 15.0 % |
| B0 | structural loss | document | 7,366 | 91 | 88.9 % (86.2–90.7) | 24.4 % | 14.7 % |
| LLM | capture | fields | 1,938 | 249 | **37.6 % (33.4–41.7)** | 20.2 % | 78.3 % |
| LLM | encoding | fields | 373 | 1 | **50.7 % (42.8–58.5)** | 46.4 % | 92.0 % |
| LLM | lexical | fields | 242 | 5 | **62.0 % (54.3–69.1)** | 23.1 % | 49.5 % |
| LLM | negation | fields | 1,543 | 23 | **75.3 % (71.8–78.5)** | 36.7 % | 39.0 % |
| LLM | redundancy | mixed | 6,648 | 86 | 85.6 % (81.9–88.7) | 25.2 % | 19.3 % |
| LLM | layout | document | 14,438 | 183 | 85.5 % (83.2–87.6) | 23.7 % | 19.0 % |
| LLM | structural loss | document | 7,490 | 91 | 85.2 % (81.1–88.9) | 32.1 % | 21.8 % |

The clean references are 100.0 % for B0 and 99.8 % for the LLM; the pooled
degraded rows are 87.9 % (B0) and 85.0 % (LLM). **Every class misses the 90 %
target; capture, encoding, lexical and negation also miss the 85 % floor on the
point estimate.** For comparison, the four observable strata all pass the floor
(D55): the per-stratum gate is not contradicted, but its coverage is pooled over
fields whose damage the quality proxy does not see. The guarantee is conditional
on that proxy, and the diagnostic is the evidence of where the condition bites.

**What this locates.** The break concentrates in token-level damage. The
cost-based quality proxy is structural; it cannot see OCR confusions or lost
accents, so those fields stay in the high bucket: in B0 every one of the 917
capture-targeted fields in the high bucket is wrong *and* auto-accepted.
Lexical shorthand behaves the same (72/72 high-bucket wrong fields accepted).
Mojibake is only partly invisible — the proxy counts mojibake characters — yet
encoding-targeted fields still sit at 41.8 % coverage with 96.4 % accepted-error
risk: the proxy sees the damage, but the low-bucket error budget is spent
across a far larger population than the damaged fields. Negation is the
striking LLM result: 75.3 % against B0's 84.3 %, so the LLM loses negation cues
the regex baseline still reads — an extraction finding (FE-13/FE-14), not a
calibration one. Layout, structural loss and duplicated sections sit just above
the floor because a structurally damaged note is visible to the proxy and
escalated more (24–32 % review).

**What the rows do not say.** Two limits keep this descriptive. First, the
harness drops unreadable fields before attribution: 249 of the 2,187
capture-targeted fields (11.4 %) are excluded, so the capture row describes the
damage that stayed evaluable, and the table carries an `Excl.` count per class.
Second, rows overlap, a fabricated claim enters a field-scoped row only when it
sits on an edited instance, and document-wide rows pool a different denominator.
These are exposure slices, not causal per-class effects; a paired, same-document
contrast would be needed to attribute a coverage delta to one class.

**Decision.** Keep the four-stratum contract unchanged. Route the score gap to
F3-08 (a calibrated score that sees token-level damage) and the review budget
to F3-04; do not re-cut the strata by class, because the class stays
unobservable in production. The targeted rows are small (242–1,938 fields):
the lexical and encoding intervals are 14–16 pp wide, and they overlap in the
LLM run (encoding 42.8–58.5, lexical 54.3–69.1), so only capture is cleanly
separated from every other class. Report the point estimates and intervals;
do not read a full class ordering into them.

**Verified.** `tests/test_conformal.py` covers the edit-level scope (targeted
instance vs document-wide kind), class-only attribution, the missing-degraded
run, the unreadable exclusion count, and the rendered table; `uv run pytest` (733) and
`ruff check` pass. Artifacts:
`data/reports/conformal-b0-dev/conformal.{md,json}` and
`data/reports/conformal-llm-dev-v1/conformal.{md,json}`, regenerated from the
cached prediction runs at zero model cost.

## D57 — The review queue records a verdict, not a second policy (F3-03)

**Decided 2026-12-07.** F3-03 turns the conformal accept/review decision into a
human workflow. The queue is deliberately thin: it does not re-score fields or
invent a second cutoff. `cdi.review.build_queue` measures the note's quality
proxy, scores each extracted claim with `heuristic-v1`, and calls the same
`decision_for` the F3-01 contract uses. A field is escalated exactly when its
stratum's calibrated threshold does not accept it; auto-accepted fields are
carried in the artifact untouched, and an uncalibrated stratum escalates all of
its fields.

**One document, one extraction, one calibration.** The CLI path is
`uv run eval review --document N --extraction E --calibration C`; it never reads
a split manifest, a prediction run or a corpus. `--calibration` accepts either a
standalone `MondrianCalibration` or the `calibration` member of an existing
`conformal.json`, so the artifact F3-01 already writes is the source of truth.
The note's evidence spans are re-checked against its text before the queue is
shown; offsets copied from another note stop the command instead of displaying
a quote that is not there. `apply_decisions` re-hashes the text against the
queue's `document_sha256`, so a library caller cannot ground a correction in a
different note while keeping the original provenance. The queue also refuses a
calibration whose `quality_proxy` or `score_version` differs from the current
implementation: thresholds are only meaningful for the score that fitted them,
and D55 already requires a refit after a version bump.

**Three verdicts, three meanings.** `accept` says the original claim was
correct and keeps it. `edit` says it was wrong and carries the corrected field;
a stated correction must be grounded — the evidence quote must occur in the
document, and an edit whose value is absent from the note is refused rather
than invented. A quote that occurs more than once is rejected unless the caller
supplies explicit offsets, rather than silently picking the first occurrence.
An edit to `absent` is how a reviewer removes a false positive, so the
corrected record keeps an explicit absent claim instead of silently dropping
the instance. `reject` says the claim was wrong and supplies no replacement;
the field is omitted from the final fields. Thus only `accept` labels the
original claim correct, which is exactly the label ACI needs in F3-05.

**Labels are not coverage.** The artifact labels the fields a human reviewed;
auto-accepted fields carry no label. That is inherent to a review queue, and
escalation is score-based, so the reviewed set is not a random audit of the
accepted tail. `labels` therefore cannot be read as a long-run coverage
measurement on their own. F3-05 must either add a sampled audit of
auto-accepted fields or estimate its update on a labelled split; F3-03 does not
pretend the queue observes accepted errors it never showed a human.

**Complete or nothing.** Every escalated instance needs exactly one decision;
missing, duplicate or unknown instances are errors, and no partial artifact is
written. Interactive mode builds the same `DecisionInput` objects as a
decisions file, so both paths share one validator. A note with no escalated
field completes without a decisions file, which keeps the auto-accepted case
honest. Outputs are `review.json` (queue, verdicts, final fields, labels,
calibration provenance) and `review.md` (a reviewer-readable table and the
review volume). `data/reviews/` is gitignored.

**What the standalone queue cannot see.** It reviews the claims the extractor
produced. A field the extractor silently omitted is not a claim and cannot be
shown without a label source, so this path cannot measure recall or charge a
missed field to review; that is a property of the stranger path, not a hidden
assumption. The split-driven and ACI-driven policies remain F3-04/F3-05 work.
The artifact therefore records review volume over the claims shown, not over
the labelled field population the coverage report uses.

**Verified.** `tests/test_review.py` pins the policy partition, critical-first
ordering, the uncalibrated stratum, the three verdicts, the absent correction,
evidence grounding (quote, offsets, ambiguity), the calibration-version refusal,
the wrong-document refusal, the strict one-verdict-per-field contract, both
decisions-file shapes, both calibration-file shapes, the non-interactive guard,
the interactive path, overwrite protection, and the acceptance case: a document
id no split knows goes from text + extraction + calibration through the CLI to
`review.json`/`review.md`. `uv run pytest` (756 tests) and `ruff check` /
`ruff format --check` pass.

## D58 — The split-driven review policy reports two workloads at alpha (F3-04)

**Decided 2026-12-07.** F3-04 turns the per-field accept/review decision into
the workload a held-out split implies. It adds no second policy: the summary
reuses `decision_for` and `summarize_policy`, so a field is escalated exactly
when F3-01's calibrated threshold does not accept it. The calibration artifact
and its `alpha` are the config the numbers are reproduced from; the report now
carries the summary so a reader does not have to remember it.

**Two workloads, because one is gameable.** The policy reports escalated
fields over evaluable fields, and note variants with at least one escalated
field over scored note variants. A field-only percentage can be lowered by
inflating the field count, and a document percentage answers the scheduling
question ("how many notes does a reviewer open?"). The denominator is note
variants, keyed on `(variant, document_id)`: the clean and degraded text of
one source document are different notes a reviewer sees, so unioning them by
source id would silently measure "either variant needed review" and understate
the per-note workload. Clean and degraded variants of a document can carry
different strata because the quality proxy sees different text.

**Certified bound and measured loss are different numbers.** The calibration
table's `(accepted errors + 1) / (n + 1) <= alpha` per stratum is the certified
bound. The policy summary's `accepted_error_rate` is the held-out observed loss
`accepted-and-wrong / fields`, and `pooled_within_budget` compares the pooled
rate with alpha as a descriptive check on this split. A stratum can be above
alpha while the pool is below it, so this flag never substitutes for the
per-stratum check. A finite dev sample can land on either side of
alpha without contradicting the per-stratum guarantee, exactly as coverage can
fluctuate; D55's caveats still apply.

**Minimality is conditional, not an oracle claim.** Risk control takes the
largest certified threshold per stratum, so among observed-score thresholds
this is the least review volume that stays within the budget on the calibration
split. It does not prove that fewer fields could be reviewed by a policy that
knows the labels; the oracle gap is F3-08's ablation, and the critical-miss vs
review Pareto curve is F3-07's. The report says this next to the numbers so
"minimum review volume" is not read as a global optimum. The all-field
`alpha = 0.10` budget also does not establish the product's `<= 2 %`
critical-miss target: that is the Gate 3 / Pareto accounting, not this summary.

**Numbers (alpha = 0.10, dev, cached runs).** Every stratum clears the Gate 3
floor; the cost is concentrated in the weak low/critical score.

| Predictor | Fields reviewed | Note variants reviewed | Pooled accepted-error loss |
|---|---:|---:|---:|
| B0 | 8.8 % (3,298 / 37,363) | 27.6 % (221 / 800) | 6.0 % |
| LLM (`deepseek-flash`, prompt v1) | 11.2 % (4,239 / 37,724) | 29.0 % (232 / 800) | 7.6 % |

The artifact stores the counts behind each percentage, so a percentage can be
recomputed and a zero-denominator case stays `null` rather than `NaN`.

**Verified.** `tests/test_conformal.py` pins field and note-variant counts
(including clean/degraded variants of one source document), the empty
evaluation, the uncalibrated stratum escalating everything, the
`pooled_within_budget` verdict, and the rendered artifact section. `uv run pytest`
(762) and `ruff check` / `ruff format --check` pass; both stored conformal
reports were regenerated from the cached prediction runs at zero model cost.

## D59 — ACI moves one budget from the worst audited stratum (F3-05)

**Decided 2026-12-07.** F3-05 closes the online loop. It adds
`cdi.conformal.aci` and `uv run eval aci`, which replay a labelled split through
the same policy F3-01–F3-04 use: the calibrated thresholds decide, escalated
fields are reviewed, and a sampled audit labels auto-accepted fields. Per
window the loop updates

    alpha_{t+1} = clip(alpha_t + gamma * (alpha_target - loss_t), min, max)

and the next window refits every stratum's risk-controlled threshold at the
new budget. Raising `alpha` spends the budget; lowering it escalates more. The
thresholds are never fitted on the stream: `thresholds_for` calls the same
`risk_controlled_threshold` on the same calibration samples, so the loop moves
the budget, not the score or the labels.

**The audit is not optional.** An escalated field is covered after review and
contributes no loss, but an auto-accepted field carries no label, and
escalation is score-based, so the reviewed set is not a random sample of the
accepted tail (D57). Without an audit the loop is blind: on the stress stream it
accepts wrong fields forever and reports 0 % coverage while never moving
`alpha`. `audit_rate` (default 0.10) draws the latent label of an accepted
field; a window with no audited field records `None` and holds `alpha`
unchanged rather than inventing a zero loss. The window loss is
`accepted * (audited_wrong / audited) / fields`, the accepted-error rate over
all fields reweighted by the audited share.

**Worst stratum, one alpha.** The signal is the maximum audit-reweighted loss
across strata with at least `MIN_STRATUM_AUDITS` (5) audited fields; below that
the pooled rate is the fallback. A pooled signal would let one drifting stratum
hide behind strong ones, and the deployed guarantee is per stratum. On the
degraded dev stream the pooled rate at `alpha = 0.1` is 15 % while the two
high-quality strata sit near 17 %: a pooled controller would tighten too slowly
and leave them below target. The cost is real: one global `alpha_t` cannot
tighten only the drifting stratum, so the low strata are over-reviewed. The
report states the volume next to the coverage; a per-stratum `alpha_t` is the
natural next step if the cost matters, and is not this task.

**What "long-run" means here.** The report tracks latent post-review coverage
(a field is covered when escalated or accepted-and-correct) over the whole
stream and over its second half. The verdict is the second half plus every
populated stratum: the first half is adaptation, so cumulative coverage can sit
below target while the loop recovers. `minimum_window_coverage` is a
volatility diagnostic, not a gate; a single window may dip and recover.

**Numbers.** Calibration on the mixed calibration split, stream = the 400
degraded dev notes replayed 5 times, `gamma = 0.02`, audit 10 %, window 20,
seed `20260101`, target 90 %. The loop tightens from `alpha = 0.1` to 0.030.
Long-run coverage is **94.9 %** (cumulative 93.4 %) and all four strata hold:
high/critical 91.3 %, high/non-critical 91.3 %, low/critical 98.3 %,
low/non-critical 97.3 %. Review volume is 55.3 % of 94,590 fields — the
stress-stream price of one global budget. The stream is a labelled proxy for a
shift, not a claim that deployment sees only degraded traffic; clean traffic is
near-perfect and cannot exercise the loop.

**Not a live reviewer.** The simulation resolves every escalated field
perfectly and the audit draws latent labels from the labelled split; that is
the "estimate its update on a labelled split" branch D57 allows. A reviewer who
accepts a wrong edit lowers coverage outside this model, and the report says so.

**Verified.** `tests/test_aci.py` pins the update direction and clipping, the
refit tightening, the uncalibrated stratum, the blind loop (no audit, no
movement), the shift recovery, the stable stream, deterministic replay, epoch
accounting, the empty stream, malformed scores, the four-stratum contract, the
parser defaults and the JSON/markdown artifact. `uv run pytest` (782 tests) and
`ruff check` / `ruff format --check` pass. The artifact was regenerated at zero
model cost from the cached prediction runs:
`data/reports/aci-llm-dev-deepseek-flash-v1-replay-degraded/aci.{json,md}`
(gitignored).

## D60 — B1–B3 are one paired table, and B3 is B2 plus the policy (F3-06)

**Decided 2026-12-09.** F3-06 measures the three learned baselines from
`docs/08-evaluation-design.md` §5 on the same dev documents:

- **B1** — one zero-shot extraction call (`--max-retries 0`).
- **B2** — the same call plus FHIR validation and the capped self-correction
  loop.
- **B3** — B2's extraction behind the fitted Mondrian review policy.

B3 does not change extraction, so its macro F1 is B2's. What the row adds is
field coverage after review, the critical miss that survives review and the
review volume that policy costs. Reporting an invented "post-review F1" would
have meant correcting per-field predictions, not measuring the policy the
project deploys.

**Same documents, one draw.** Every row scores every document in the manifest.
A note a run failed to extract is a failure, not a missing row: the harness
(D43) and the conformal population both count it as wrong, so B1's 576/800
valid notes and B2's 757/800 stay comparable without narrowing the population
to the intersection of their valid sets. The bootstrap resamples documents with
replacement and uses the same draw for every row and variant, so each delta is
paired; fields inside one note are correlated (§6). The population is the
conformal one — every evaluable label, absent labels included, plus any
fabricated claim as a wrong field. Critical miss counts stated critical labels
only, matching the harness, and a B3 escalation resolves a wrong critical field
because review is modelled as perfect.

**Numbers (`deepseek/deepseek-flash`, prompt v1, dev, 400 source documents,
1,000 resamples, seed `20260101`, alpha 0.10).**

| Baseline | Degraded macro F1 | Degraded coverage | Degraded critical miss | Review volume | Missing degraded |
|---|---:|---:|---:|---:|---:|
| B1 zero-shot | 46.1 % (41.0–50.9) | 30.1 % (25.5–34.5) | 76.6 % (72.7–80.7) | 0 % | 223/400 |
| B2 + validation/self-correction | 79.9 % (77.8–81.6) | 74.7 % (71.3–77.6) | 36.1 % (33.0–39.5) | 0 % | 43/400 |
| B3 + Mondrian policy | = B2 | 85.0 % (82.7–86.9) | 21.4 % (18.9–24.1) | 22.4 % (19.3–26.0) | 43/400 |

Clean is near the ceiling for every row: B1 99.7 %, B2 99.8 %, B3 99.8 %
coverage, 0.0 % critical miss and 0 % review. The paired deltas are
**B2 − B1** degraded macro F1 **+33.8 pp** (29.2–38.6), coverage **+44.6 pp**
(39.8–49.5) and critical miss **−40.5 pp** (−45.1 to −36.2); **B3 − B2**
degraded coverage **+10.3 pp** (7.6–13.4) and critical miss **−14.7 pp**
(−18.3 to −11.6). The policy buys its gain with review on the degraded half
only, which is why the clean row has no workload.

**What this does not establish.** B3 is the policy at one configurable alpha,
not the Pareto frontier: the review-volume / critical-miss curve is F3-07, and
the heuristic/calibrated/Mondrian ablation is F3-08. The critical-miss numbers
are post-review counts from the same outcomes the coverage table uses; they are
not the product's `<= 2 %` target and do not replace Gate 3.

**Verified.** `scripts/baseline_table.py` builds the table and
`tests/test_baseline_table.py` pins macro-F1 agreement with
`cdi.eval.scoring`, the paired draw, the interval and an end-to-end three-row
table. B1 was replayed at zero model cost from the existing cache (800/800
hits); B2 and the calibration run are the recorded Gate 2 artifacts. Full suite
**785 passed**, `ruff check` and `ruff format --check` pass. Artifact:
`data/reports/baselines-dev/table.{json,md}` (gitignored).

## D61 — The Pareto curve is two policies on one definition, and the figure is a committed SVG (F3-07)

**Decided 2026-12-09.** `docs/08-evaluation-design.md` §4 names the
review-cost / critical-miss curve as the README figure but leaves the
accounting open. F3-07 fixes it against the definitions the rest of F3 already
uses, so the curve cannot tell a different story from the coverage table.

**The axes.** `x` is reviewed fields over evaluable fields: the share a reviewer
opens. `y` is **stated** critical fields still wrong after review over stated
critical fields. An escalated wrong field is resolved because review is
modelled as perfect, exactly as B3 does (D60); an absent critical label is not
a miss, and a fabricated claim is a false positive, not a critical miss. The
zero-review endpoint is the raw extraction; the full-review endpoint is a zero
miss by construction. The curve between them is the measurement, and the
2 % product target is a line on the plot, not a claim that the line is reached
on unseen documents.

**Two policies, not three.** The sweep measures the heuristic-v1 global
threshold and the Mondrian risk-controlled policy. The calibrated-score line
needs an out-of-fold model and is F3-08's ablation; the report keeps a list of
curves so that task appends to the same artifact and figure instead of
rewriting them. Delivering a made-up third line here would have been worse than
leaving the gap visible.

**The heuristic has no guarantee.** A threshold sweep on the label-free score
is the naive reference. It can look competitive at the target on this split,
but it has no per-stratum coverage claim and no finite-sample bound. Mondrian
refits the F3-01 threshold at each alpha on the calibration split; the
evaluated split never touches a threshold. The alpha = 0.10 point reproduces
F3-06's B3 row exactly (22.4 % review, 21.4 % critical miss).

**The target reading is a swept point, never an interpolation.** The
least-review point at or below 2 % is reported with the parameter that produced
it. The alpha grid is deliberately tight near the target because the policy is
stepwise: on dev, 0.0125 gives 75.9 % review / 0.81 % miss, and the next
observable configuration (0.0128–0.0130) gives 74.1 % / 2.23 %, so no point
with less review meets the target. The heuristic grid is coarser but its
crossing is flat: an off-grid check at 0.1005 still gives 71.8 % review /
1.98 % miss, so 0.01 spacing does not inflate its workload. A dominated point
is not plotted; the JSON keeps the distinct sweep points and a `frontier` flag.

**Why an SVG, not matplotlib.** Every report in this project is deterministic
and committed artifacts replay byte for byte. A pure-Python SVG keeps the
figure dependency-free, diffable, and reproducible in CI without pulling a
plotting stack into the runtime. The figure is `docs/figures/pareto.svg`; the
data artifact is `data/reports/pareto-<run-id>-<variant>/pareto.{json,md}`
(gitignored). The figure is measured on the degraded variant: the clean curve
sits near the origin and would flatten the axes.

**Numbers (`deepseek/deepseek-flash`, prompt v1, dev, degraded, 400 documents,
18,918 evaluable fields, 4,800 stated critical fields, calibration on
`calibration`).**

| Policy | Setting | Review volume | Critical miss |
|---|---|---:|---:|
| heuristic-v1 threshold | score ≤ 0.10 | 71.8 % (13,591 / 18,918) | 1.98 % (95 / 4,800) |
| Mondrian CRC | α = 0.0125 | 75.9 % (14,366 / 18,918) | 0.81 % (39 / 4,800) |
| Mondrian CRC | α = 0.10 (operating) | 22.4 % (4,239 / 18,918) | 21.40 % (1,027 / 4,800) |

The reading is the one F3-02/F3-08 anticipated: `heuristic-v1` does not
separate the accepted tail well, so the 2 % target costs about three quarters
of the fields. The per-stratum guarantee does not make review cheaper on this
score; a calibrated score is the lever (F3-08), not a tighter alpha.

**What this does not establish.** It is a single-split measurement, not a
held-out gate, and it does not replace Gate 3. The clean variant is not plotted.
The at-target workload is conditional on the swept grid and is read off the
same split, so the operating point is optimistic: the Mondrian thresholds are
fitted on calibration, but the choice of alpha is not a held-out estimate. The
JSON carries every distinct point so a finer sweep can be audited. Review time
in seconds is out of scope (§10).

**Verified.** `tests/test_pareto.py` pins the stated-critical denominator, the
review-resolves-the-miss rule, the frontier, the target selection, the
Mondrian refit and the byte-identical SVG; `tests/test_cli.py` pins the CLI
defaults and alpha parsing. `uv run eval pareto` on the cached dev replay
reproduces the table above and the committed figure. Full suite and lint are
recorded in the task note.

## D62 — A calibrated score is fitted out-of-fold, and the ablation closes the oracle gap (F3-08)

**Decided 2026-12-09.** F3-07 left the calibrated-score line open because a
score fitted on labels needs an out-of-fold contract. F3-08 fixes that contract
and measures whether the score or the stratification is the bottleneck.

**The score.** `cdi.conformal.calibrated` builds one feature vector per
evaluator field from signals available at inference: the field catalogue key,
presence state (including a missing claim), the structure-damage quality bucket
and duplicated sections, whether the document produced no extraction, the
printed/canonical value form, the claim's conflict flag, and evidence quality
(digits inside alphabetic tokens, mojibake and non-ASCII ratios, upper-case
anomalies, clause punctuation, a span that cuts a token, normalised value-to-span
edit distance, span length, and negation/uncertainty/conflict cue words in the
span). An L2-regularised logistic regression over the one-hot vector turns the
buckets into an estimated error probability in `(0, 1)`. The linear form is
deliberate: it can allocate weight across correlated signals — a condition
display term on a failed document is not the same risk as the same term in a
clean note — which independent per-feature penalties cannot.

**Why out-of-fold.** The calibration split supplies both the labels and the
thresholds, so a score fitted on all of it and then thresholded on the same rows
would overfit. Patients (not documents) are grouped into five disjoint folds;
every calibration row is scored by the model fitted on the other four. Dev is
scored by the average probability of the five fold models, none of which saw a
dev document. The one-hot encoder is unsupervised and fitted once on the
calibration feature values; no label enters it. The thresholds are then fitted
on the out-of-fold calibration scores at each alpha, exactly as the heuristic
policy is. Dev labels only measure the
finished policy; they never fit a feature weight or a threshold. No model call
is made: the whole ablation replays cached predictions.

**The three rows, same population.** `uv run eval ablation` scores the dev
clean + degraded twins (37,724 fields) at alpha = 0.10:

| Policy | h/c review | h/n review | l/c review | l/n review | pooled review | h/c cov. | h/n cov. | l/c cov. | l/n cov. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| heuristic-v1 + Mondrian CRC | 0.0 % | 0.0 % | 63.5 % | 23.4 % | 11.2 % | 93.2 % | 93.9 % | 89.7 % | 88.7 % |
| calibrated + one global threshold | 0.0 % | 0.9 % | 0.0 % | 12.0 % | 2.3 % | 93.2 % | 94.9 % | 67.8 % | 84.7 % |
| calibrated + Mondrian CRC | 0.0 % | 0.0 % | 21.4 % | 16.7 % | 5.2 % | 93.2 % | 93.9 % | 89.0 % | 88.7 % |

The out-of-fold score has AUC 0.921, log loss 0.168 and Brier 0.044 on 60,478
calibration fields (300 patients, 5 folds). The Mondrian row cuts low/critical
review from 63.5 % to 21.4 % and low/non from 23.4 % to 16.7 %, for 0.7 / 0.0 pp
of measured coverage. The calibrated low strata land at 89.0 % / 88.7 %, just
below the 90 % target on this split (the heuristic row is 89.7 % / 88.7 %); all
four strata stay above the 85 % Gate 3 floor, and the finite-sample claim is on
the calibration, not on this measured split. The **global** row is the control:
pooling the strata before risk control looks far cheaper (2.3 % pooled review)
and destroys the per-stratum claim in exactly the low-quality stratum (0.0 %
review, 67.8 % coverage in low/critical). Its degraded at-target reading is
59.3 % review / 1.94 % miss — cheaper than either Mondrian line only because it
stops protecting the low/critical stratum. The stratification is load-bearing,
not bookkeeping.

**The oracle gap closes.** The label-aware floor for low/critical on this
population is `32.2 % error − 10 % budget = 22.2 %` review. The calibrated
policy reaches 21.4 %, 0.8 pp below the oracle's review volume and 0.9 pp below
the coverage target on this split: the observable score has recovered the
label-aware ranking. A finite split need not spend the full alpha budget — the
realized accepted errors sit just under `alpha * fields` — so measured review
can land either side of the floor. The gain comes from one weight vector
trading off correlated observable signals, not from a new feature.
At the 2 % critical-miss target the calibrated
line is 68.1 % review / 1.46 % miss, against 71.8 % / 1.98 % for the heuristic
threshold and 75.9 % / 0.81 % for heuristic Mondrian.

**The figure.** `docs/figures/pareto.svg` now carries the calibrated Mondrian
curve as its third line. The sweep refits the calibrated thresholds at each
alpha from the out-of-fold samples; the committed SVG replays byte for byte.

**Limits.** Single split (dev), not a held-out gate. The feature set is fixed
from the F3-02/F3-08 guidance before measurement, not tuned on dev; the estimator
and its `C` are the standard L2 logistic defaults, not a dev-selected
hyperparameter. The encoder is unsupervised, but it is fitted on the calibration
feature values. Calibration scores are single-model out-of-fold; dev is scored
by the mean of the five fold models, which is an approximate cross-conformal
(bagged) construction rather than an exact exchangeable one. The thresholds are
fitted on the out-of-fold scores from the same split, and the reported
coverage/risk is measured on dev after the policy, not certified on unseen
documents. Determinism across environments rests on the committed `uv.lock`
pin; the artifact replays byte for byte in that locked environment. Report
artifacts stay gitignored; the committed figure is the reproducible artifact.

**Verified.** `tests/test_calibrated.py` pins the feature buckets, patient-grouped
disjoint folds, determinism and the out-of-fold/no-dev contract; `tests/test_ablation.py` pins the three rows, the
sum-to-pooled accounting, the per-stratum coverage and the oracle arithmetic;
`tests/test_pareto.py` extends the target/frontier/SVG checks to three curves;
`tests/test_cli.py` pins the `ablation` defaults. `uv run eval ablation` and
`uv run eval pareto --figure docs/figures/pareto.svg` reproduce the numbers and a
byte-identical figure from the cached runs. Full suite and lint are recorded in
the task note.

## D63 — Critical and non-critical fields get separate error budgets (F3-14)

**Decided 2026-12-09.** F3-08's calibrated curve still applies one `alpha` to
all four strata. That is the wrong default for the product target: critical
safety is stated as `<= 2 %` miss, while non-critical fields are held to the
coverage target only so the record stays usable. Spending the critical budget on
non-critical fields buys coverage nobody asked for and pays for it in review.

**The change.** `calibrate` takes an optional `non_critical_alpha`. The two
critical strata keep `alpha`; the two non-critical strata use the second
budget, and `MondrianCalibration` records both (`non_critical_alpha` is `None`
when the budgets are uniform). The Pareto report adds a fourth curve that holds
`alpha_non_critical = 0.10` fixed while sweeping `alpha_critical`; `uv run eval
pareto` and `uv run eval conformal` expose it as `--non-critical-alpha`. Uniform
alpha remains the default, so existing artifacts and commands replay unchanged.

**Why uniform alpha wastes capacity.** On the cached dev degraded fields at
`alpha = 0.0075` the uniform calibrated curve reviews 68.1 % (12,880 / 18,918)
for a 1.46 % critical miss (70 / 4,800). Decoupling reaches the **same** critical
miss at **37.1 %** review (7,028 / 18,918): the critical thresholds are
identical, and the 31.0 pp difference is the non-critical fields that no longer
inherit the critical budget. Combined clean + degraded, review falls from 46.8 %
uniform to 26.8 % (10,128 / 37,724). High/non-critical review drops to 0.0 % and
low/non to 16.7 %; pooled non-critical coverage is 92.4 % (high/non 93.9 %,
low/non 88.7 % under its own 90 % target on this finite split, the same small
shortfall D62 reports). Against the heuristic-Mondrian 75.9 % the decoupled
curve removes 38.8 pp of degraded review without giving up the 2 % target.

**Alternatives.** Keep one budget and accept the over-coverage (rejected: it
hides a 31 pp workload decision inside a safety setting); fit a second
calibration artifact and join it at inference (rejected: two artifacts can
drift and double the provenance); loosen the critical threshold to buy back
review (rejected: the target is the safety contract, not a tuning knob).

**Limits.** The 0.10 non-critical budget is a policy choice, not a certified
optimum: it is the deployed operating alpha and keeps non-critical coverage at
the 90 % target. The at-target `alpha_critical` is still read off dev, so this
remains a single-split measurement, not Gate 3. Low/non-critical lands just
below its nominal target on this split, which is the finite-sample effect D62
already documents; the guarantee is on calibration, not this measurement.

**Verified.** `tests/test_conformal.py` pins the decoupled budgets, per-stratum
allowed errors and per-stratum coverage targets plus the out-of-range rejection;
`tests/test_pareto.py` pins the fixed non-critical sweep, the fourth curve and
byte-identical JSON/Markdown/SVG regeneration; `tests/test_cli.py` pins both
`--non-critical-alpha` defaults. `uv run eval pareto
--non-critical-alpha 0.10 --figure docs/figures/pareto.svg` reproduces the
numbers from the cached runs at EUR 0.

## D64 — Groundedness is reported as an unsupported-claim rate beside accuracy (F3-09)

**Decided 2026-12-09.** The harness has counted grounded claims since FC-09 and
the span predicate landed in FE-03/D41, but the safety reading had no named
complement: the report showed a grounded fraction, and the Gate 2 table placed
it beside F1 without saying what the unsupported share was. F3-09 completes the
reporting contract.

**What changed.** `Summary`/`ScoreSummary` carry `unsupported_claims` and
`unsupported_claim_rate = 1 − grounded_fraction`. The headline, per-field and
per-language tables print both rates beside macro/micro F1; the clean → degraded
delta table adds `unsupported_claim_rate` with lower-is-better.
`scripts/gate2_cis.py` adds the same metric, so its paired document-bootstrap
interval is reported next to accuracy instead of being recomputed outside the
harness.

**Denominator.** Both rates are over checkable claims: non-absent claims at
labelled instances whose variant prints a surface form. Claims at unlabelled
instances are already counted as fabricated (D44) and stay out; a field with no
printable form has no expected surface to check. `report.json` carries the
numerator, denominator and both rates; an empty denominator is `null`, not `0`.

**Not instead of accuracy.** The rate is a complement, so it cannot be read
alone: a system that claims nothing has no unsupported claims and a 0 % rate.
The report keeps precision, recall, presence and critical miss in the same row,
and the docs state the denominator explicitly.

**Result (Gate 2 run, dev).** Unsupported-claim rate **0.0 % (0/15,762)** clean
and **5.1 % (636/12,561)** degraded, against 99.8 % / 79.9 % macro F1 on the same
rows. The 95 % paired document-bootstrap CI for the degraded rate is
`3.6–6.6` pp. The 500 degraded claims at instances the variant does not state
(absent or unlabelled) are excluded and already cost precision.

**Limits.** Grounding proves the citation contains the printed mention, not that
the canonical value parses to it (D41's canonical-rendering limit); a paraphrase
is still ungrounded. The metric is claim-level, not document-level, and this is a
single-split measurement, not a Gate 3 result.

**Verified.** `tests/test_scoring.py` pins the complement, the exclusion of
unlabelled claims and the `null` empty denominator; `tests/test_eval_harness.py`
pins both rates on a perfect run, the ungrounded wrong-citation case and the
report rendering beside accuracy. `uv run eval score` on the cached replay
regenerates the headline at EUR 0 with no live calls, and
`scripts/gate2_cis.py` reproduces the interval from the same cached run.

## D65 — Benchmark v0.1 is a verified slice with a frozen calibration, not a second scorer (F3-13)

**Decided 2026-12-10.** Benchmark v0.1 ships as `evals/benchmark/v0.1/`: a
deterministic 20-patient / 40-document slice of dev, the frozen B1 and B2
predictions for exactly those documents, the Mondrian calibration fitted on the
**full** 600-document calibration split, and the resulting table. One command
rebuilds it offline:

```bash
uv run benchmark                       # or: uv run python evals/benchmark/evaluate.py
```

**Why a slice.** The full inputs are ~70 MB of gitignored artifacts, and
re-running B1/B2 needs a provider key and a cache. Committing the full split
would make every clone pay for data the git history already regenerates; not
shipping anything would leave "someone else can run the table" as an
instruction to download a private dataset. The slice keeps the release under
5 MB while preserving the exact scoring contract: same manifests, same label
logs, same predictions, same bootstrap seed. The selection is by sorted patient
id, so no metric can influence which documents ship.

**Why the calibration is an artifact.** B3's thresholds are fitted state, not
dev data. Repeating the 600-document calibration split in the release would
triple its size for no gain, so `calibration.json` ships the fitted
`MondrianCalibration` and the release records its provenance
(`calibration_run`, `calibration_split`, document count). Scoring from the
artifact is bit-identical to scoring from the run; the equivalence is pinned by
`tests/test_benchmark_release.py` and was re-checked on full dev when this
release was cut.

**Integrity is part of the package.** `release.json` lists the SHA-256 and size
of every file. `verify_release` rejects a changed, missing or unlisted file,
and `evaluate_release` compares the rebuilt table with the committed one before
printing anything. A number therefore always names the bytes that produced it;
a scorer change is a new release, not an edit to `table.json`.

**What this is not.** The slice is not a replacement for the 200-patient dev
table in the root README, and its CIs are correspondingly wider. v0.1 reproduces
the baselines; external `submissions/` and leaderboard scoring stay in the v1.0
package (F4). The repo still has no LICENSE file, so a public release needs that
decision first.

**Verified.** The artifact-built full-dev table is element-for-element the
recorded `data/reports/baselines-dev/table.json` from D60 (apart from the new
embedded calibration field), and the run-built and artifact-built tables are
identical. `uv run benchmark` rebuilds both `table.json` and `table.md` exactly,
and a throwaway checkout with no `data/` tree and no secrets ran `uv sync &&
uv run benchmark` to the same table. `tests/test_baseline_table.py` and
`tests/test_benchmark_release.py` cover the slice selection, digest
verification, stray-file rejection, missing run manifest, table and Markdown
mismatch, and the overwrite guard.

## D66 — A pipeline bundle is a registered, digest-checked artifact, and the alias is the switch (FO-03)

**Decided 2026-12-11.** `FO-03` adds `cdi.observe.registry` and
`cdi.serve.bundle`. An LLM plus a conformal policy is not one pickle, so the
serving unit is a typed `PipelineBundle`: `model_id`, SHA-256 of the system and
repair prompts, a content-addressed extraction-schema id, the CIE-10-ES workbook
`terminology_sha`, the four Mondrian thresholds with their fitted field counts,
`conformal_alpha`, and the quality-proxy version, cutoff and weights. The
calibration run and split stay in the payload as lineage.

**Why an artifact, not configuration.** Every field is already computed by an
earlier task; restating it in a `.env` or a YAML file creates a second source
that can disagree. The bundle joins the real artifacts, and the two derivations
that could drift are content-addressed: the schema version hashes the JSON
schema actually sent to the provider, and the prompt hashes cover the exact
templates extraction sends. A schema or prompt edit therefore produces a new
bundle identity without asking anyone to remember a version bump.

**Registry mechanics.** Each bundle is logged once in its own MLflow run under
`cdi-bundles`, then registered as the next model version whose source is
`runs:/<run_id>/bundle`. Registration never rewrites an existing version. The
artifact wrapper stores the bundle plus a SHA-256 over its canonical JSON; every
load recomputes the digest and refuses a mismatch. `@candidate` marks what is
being evaluated, `@production` what the service serves. Promotion and rollback
are both `set_registered_model_alias`, exposed as `eval bundle promote` and
`eval bundle rollback`.

**Serving contract.** `cdi.serve.BundleLoader` resolves the alias, caches the
result for the request path, and stamps `bundle_version` on the response body,
overwriting any caller-supplied value. `refresh()` re-resolves the alias, so a
rollback takes effect on the next call or process start with no code edit. The
loader is deliberately separate from FO-04's FastAPI app: this task delivers the
contract the service consumes, not the service itself.

**Rejected alternatives.** A pickled pipeline or base-model artifact (rejected:
it hides prompts, schema and terminology behind opaque bytes and cannot explain
a version); a local `bundle.json` as production's source of truth (rejected:
promotion would be a file copy with no audit trail, and rollback would mean
editing a deployment); pinning the version in an environment variable (rejected:
that is the code edit the acceptance forbids). The local SQLite store remains
the offline default for tests and demos.

**Verified.** `tests/test_bundle.py` registers two real MLflow versions in a
temporary SQLite store, promotes v1, moves `@production` to v2, rolls back to
v1, and asserts the loader's stamped `bundle_version` follows each move while
the v1 bytes stay unchanged; it also pins the artifact digest, tamper rejection,
the four-stratum labels and the CLI package path. End to end, a bundle packaged
from the recorded deepseek calibration and one from the B0 calibration were
registered as v1/v2, promoted, rolled back to v1 and read back with
`eval bundle show`. The full suite (863 tests) and `ruff check` / `ruff format
--check` pass.

## D67 — One FastAPI process serves extraction, review and a quota-safe replay demo (FO-04)

**Decided 2026-12-11.** `FO-04` adds `cdi.serve.app`, the service the project
has been building toward: `POST /v1/extract` runs the F2 extraction and
self-correction loop, validates the FHIR record, builds the F3-01 review queue
and returns the active `alpha_t`; `GET /v1/review` and `GET /v1/review/{id}`
expose the pending queue; `POST /v1/review` applies accept/edit/reject verdicts,
writes the `review.json`/`review.md` artifact and feeds audited labels into the
F3-05 ACI controller. `GET /health/live` and `GET /health/ready` separate
process liveness from serving readiness. The app is a factory
(`create_app(settings, loader, client)`) so tests inject a static bundle and a
scripted completion client; the module-level `app` is only the uvicorn target.

**Review labels need an audit to move alpha.** A reviewed field is covered by
the reviewer and is not loss under D57; an auto-accepted field carries no label
unless it is audited. `POST /v1/review` therefore accepts optional `audits`
(cast as the existing `ReviewLabel`) alongside the verdicts, and computes the
window loss with the F3-05 rule — worst stratum with at least five audits, or
the pooled reweighted rate. A review without audits records a window, reports
`updated: false`, and holds `alpha_t`. Inferring loss from the escalated
verdicts alone would overstate the accepted-error rate and contradict the
method the offline ACI report measures; inventing a label is worse than waiting
for one.

**One window is one review.** The offline replay uses 20-document windows, but
the API has no batching layer yet; each completed review is a window. The
per-stratum branch only fires once a stratum accumulates five audited fields,
so early updates use the pooled fallback. A production deployment with sampled
audits would batch windows before this matters, and the state file keeps the
recent trace (`data/serve/aci_state.json`, last 200 windows) for the FO-07
dashboard.

**`alpha_t` is a steering signal online, not an actuator.** F3-05's mechanism
is `alpha` falls → thresholds refit at the tighter budget → more fields
escalate. In the service the first half is live and observable, but the policy
decision still reads the bundle's frozen Mondrian thresholds: refitting needs
the labelled calibration samples, which D66 deliberately keeps out of the
bundle. A review therefore moves `alpha_t` and the FO-07 dashboard can alert
on it, while the actual actuator is the offline refit plus a bundle promotion
followed by a restart. Shipping per-request refits from a different source
would make the served thresholds disagree with the bundle version stamped on
the response, so the honest contract is to say this explicitly rather than
imply that review volume changes online. A future bundle format that carries
the samples can close the loop without changing this API.

**Replay is a hard guarantee, not a fallback.** `CDI_DEMO_MODE=replay` builds a
`ReplayOnlyClient` behind the existing `CachedClient`: a cache hit is served at
zero cost, and a miss raises `ReplayMissError` and returns 503 instead of
opening a provider connection. Live mode wraps `LiteLlmClient` in the same
cache, so a repeated note is free but a miss is allowed. This is the mode a
public demo runs in; its cache is seeded by a recorded eval run.

**Operational surface.** Every dependency is resolved once and cached in
`ServiceState`; readiness retries a failed bundle load or client build, so a
transient registry or key problem recovers without a restart. A promotion is
picked up on restart, and the persisted `alpha_t` is reset when its
`bundle_version` no longer matches the served bundle, because a budget fitted
against another policy must not be inherited. Requests are bounded by
`CDI_REQUEST_TIMEOUT` (worker thread) and `CDI_LLM_TIMEOUT` (per provider call);
a timeout is 504, a missing bundle/key or replay miss is 503, a provider outage
is 502, a malformed or unvalidatable document is 422, an oversized document is
413, an unknown review is 404, and an already-completed or already-persisted
review is 409. The repair loop records a transport failure on the attempt
itself (`Attempt.transport_failure`), so 502-vs-422 is typed rather than
inferred from provider wording. Logs are one JSON object per line with a
request id, method, path, status and duration; the note text is never logged.

**Known limits.** Pending tickets live in one process's memory; completed
artifacts and `alpha_t` are on disk, but a multi-worker deployment would need a
shared queue and file locking for `aci_state.json` (last writer wins today);
FO-05's Compose stack runs one worker. Pending tickets are unbounded and hold
the note text, and re-extracting the same note opens a second ticket; a
long-lived deployment needs a TTL or a `document_sha256`-keyed dedupe. The
shared `CachedClient` counters are best-effort under concurrent extracts
(metrics only, not correctness). The queue is re-scored from a bundle-derived
calibration whose thresholds are exact but whose calibration counts are
placeholders, because the bundle carries the serving inputs rather than lineage
counts.

**Verified.** `tests/test_serve.py` (22 tests) drives the ASGI app through
httpx's `TestClient`: a note through extract to a pending ticket, accept/edit/
reject persisted to `review.json` with an audit that lowers `alpha_t`, a
review without audits that holds it, a permissive calibration that opens no
ticket, 422 bodies and unparseable documents, a typed 502 provider outage, an
oversized 413, 404/409 conflicts, a disk failure reported as 503 instead of a
conflict, both health probes (including an unresolvable bundle and a missing
key), a request timeout, the replay hit/miss pair without a provider client,
the persisted `alpha_t` surviving a restart and resetting on a new bundle
version, and the JSON formatter's top-level fields. The full suite (885 tests),
`ruff check` and `ruff format --check` pass.

## D68 — The local stack seeds MLflow, runs the API non-root, and proves persistence from the volume (FO-05)

**Decided 2026-12-11.** `FO-05` adds a multi-stage, non-root API image and one
root Compose project: `api`, `mlflow`, `prometheus` and `grafana`, with the
existing Langfuse stack under an optional `tracing` profile. Every long-running
service has a healthcheck and a named volume; the API healthcheck uses
`/health/ready`, not liveness, so a container that cannot resolve its bundle is
never reported healthy. Image tags are explicit (`python:3.11.14-slim-bookworm`,
`ghcr.io/astral-sh/uv:0.12.5`, `mlflow:v3.18.0`, `prometheus:v3.6.0`,
`grafana:12.2.1`), and the Langfuse images remain pinned by its own file.

**MLflow is the only bundle source, so the stack seeds it.** The service has no
file-backed bundle fallback (D66); `bundle-init` registers the sealed
`evals/smoke/bundle.json` as `@production` before the API starts. The seed is
idempotent: `scripts/ensure_demo_bundle.py` compares the active digest and does
nothing when the alias already points at it, so restarting the stack does not
accumulate versions. The API image carries no fixtures or calibration; the
replay cache and the bundle are read-only host mounts.

**The smoke policy is deliberately not the production calibration.** The demo
bundle keeps the replay model id (`deepseek/deepseek-flash`) but sets all four
Mondrian thresholds to `null`, so every field escalates. A recorded degraded
note from the dev split then exercises extract → review → artifact → `alpha_t`
deterministically, without a provider key. This is a smoke fixture, not a
claim about the policy; `evals/smoke/README.md` says so.

**Persistence is verified where it actually lives.** Pending tickets are
in-process by design (D67), so an API restart clears the pending queue. The
durable records are the completed `review.json` under `CDI_REVIEW_DIR` and
`aci_state.json` under `CDI_STATE_DIR`; `scripts/smoke_compose.py` restarts the
API container and reads both from the `cdi-data` volume, comparing the
persisted `alpha_t` with `/health/ready`. A completed review is intentionally
not re-listed by `GET /v1/review` after a restart, because the queue is a work
list rather than an audit index.

**Port defaults avoid the common collisions.** The stack binds
`127.0.0.1` only: API `8000`, MLflow `5000`, Prometheus `9092`, Grafana `3002`
(overridable through `API_PORT`, `MLFLOW_PORT`, `PROMETHEUS_PORT`,
`GRAFANA_PORT`). Prometheus already declares the `api:8000/metrics` target;
`/metrics` itself and the provisioned dashboards/alerts are `FO-07`.

**Verified.** `docker compose up -d --wait` (images built) reached all healthy
in 15.5 s; the second `up` left `@production` at v1, so the seed is idempotent.
`uv run python scripts/smoke_compose.py` extracted the 65-field degraded note,
accepted all 65 escalated fields, restarted `api`, and read back the persisted
review artifact and `alpha_t = 0.1` with persisted ACI windows. `uv run pytest`
(888 passed), `ruff check` and `ruff format --check` pass.

## D69 — The eval gate replay is the frozen benchmark, and the weighted-miss budget is baseline-relative (FO-06)

**Decided 2026-12-11.** `FO-06` adds `cdi.eval.ci_gate` and `uv run eval gate`.
The gate scores the committed `evals/benchmark/v0.1` release instead of calling
a provider: the CI runner has no keys, and a merge gate that moves with
provider noise cannot block anything. The release carries the frozen B2
predictions, the labels and the calibration fitted on the full calibration
split, so the replay is deterministic (two runs produce the same `gate.json`
bytes). Its scope is the contract and the scorer: a model or prompt change
ships a new benchmark release (the release rule in
`evals/benchmark/README.md`), and that release is what the gate then holds to
the thresholds. The freshness lock below makes a code change that skips the
release fail loudly instead of passing against stale predictions.

**Three checks, one contract file.** `evals/gate/thresholds.json` fixes schema
validity at 90 % (Gate 2), the per-stratum floor at `1 − alpha − 0.05` (Gate 3,
with `coverage_slack` required to equal the conformal evaluation's
`GATE_TOLERANCE`), and the degraded harm-weighted miss budget. The coverage
check reads the same `evaluate_strata` rows the conformal report prints; the
weighted miss is computed on the harness's stated-label population after the
review policy, with clinical harm weights.

**The weighted-miss budget is absolute plus relative.** The absolute ceiling is
15 %; the relative part is the `@production` baseline plus 0.5 pp, and the
tighter value wins. The packaging slice measures 11.98 %, so an absolute-only
15 % budget would let a 3 pp regression through, while a baseline-only budget
would keep accepting a slice that had already drifted. The baseline is a
committed metric snapshot (`evals/gate/baseline.json`) of the `@production`
benchmark replay; `--mlflow-run`/`--tracking-uri` read the same keys from a
live run, and `--track` logs the gate back, recording its run id. CI uses the
snapshot because the runner has no MLflow server. The baseline cannot be
loosened quietly: `tests/test_ci_gate.py` recomputes the release and asserts
the committed snapshot still matches it, so a baseline-only edit fails CI; a
new number needs a release change and a review.

**Proving red is a job, not a claim.** `--regress-drop N` deletes N degraded
predictions from a temporary copy and rescoring follows the real path.
Dropping nine takes schema validity to 82.5 %, the worst stratum to 72.5 % and
the weighted miss to 26.4 %, so all three checks fail. The workflow runs the
fault-injected gate after a green gate on every push and pull request, and
`publish-image` needs both: a regression cannot publish. The image tag is the
commit SHA only (no mutable `latest`), built from the `runtime` stage of the
existing Dockerfile and pushed to GHCR on green `main`.

**A frozen replay needs a freshness lock, or it blesses code it never ran.**
`evals/gate/replay.lock` pins a SHA-256 over the prediction path
(`packages/clinical-degradations`, `src/cdi/{degrade,extract,ingest,render,
validate}`, `pyproject.toml`, `uv.lock`). The gate recomputes it before
scoring; a changed byte on that path reds with "the committed replay is
stale", so a prompt or extractor edit cannot publish an image whose code the
benchmark never measured. A new module on the prediction path must be added to
`REPLAY_INPUTS` in the same change. Cutting a new release ends the red with
`--write-replay-lock`, a separate assertion from `--write-baseline`. The
fingerprint is recorded in `gate.json` and the report header.

**Verified.** `uv run eval gate` passes (93.75 % schema-valid, 87.41 % worst
stratum, 11.98 % weighted miss) and `--regress-drop 9` exits 1 with all three
checks red; the report is byte-identical across reruns. Appending one comment
byte to `src/cdi/extract/llm.py` makes the gate exit 2 with the stale-replay
message, and restoring the file returns it to green. `tests/test_ci_gate.py`
covers the green and red paths, the threshold/coverage-slack consistency, the
baseline release guard, the snapshot round trip, the replay lock, the MLflow
log/read round trip and the 0/1/2 exit-code contract. The full suite passes
(902 tests); `ruff check` and `ruff format --check` pass.

**Update after review.** Two follow-ups. The fingerprint root no longer comes
from the working directory: `ci_gate` resolves the checkout from its own
installed path (`DEFAULT_REPO_ROOT`), and `run_gate` threads that root through
the bootstrap path, the measurement and `--write-replay-lock`. Before this,
running `eval gate` from a subdirectory failed with "replay input is missing"
instead of scoring, and a lock written there would have pinned the wrong tree.
Second, the CD wiring is now a test rather than a review habit:
`tests/test_ci_workflow.py` parses `ci.yml` and fails if `publish-image` stops
needing both gates, loses its main-only condition, gains a mutable tag or a
job outside it asks for `packages: write`, so a weakened publish path is caught
by the pull request that weighs it. Marking the two gate jobs as required
checks is still a repository setting (the README carries the `gh api` call);
that one step stays manual because it needs admin on the repository, not code.

Both follow-ups are verified: `uv run eval gate` run from `src/` now returns
the same verdict and fingerprint as from the root, and the bootstrap path run
from `src/` with a stale lock still exits 2 with the stale-replay message and
writes no baseline. `uv run pytest` passes (915 tests; 926 with the in-flight
FO-07 tests in the working tree), `ruff check` and `ruff format --check` pass,
and mutating `ci.yml` to drop `eval-gate-proven-red` from `needs` or to tag
`latest` turns `tests/test_ci_workflow.py` red.

## D70 — Prometheus telemetry is hand-exposed, and the dashboards read the process, not a window (FO-07)

**Decided 2026-12-11.** `FO-07` adds `cdi.observe.metrics`, a private
`Metrics` instance per app and `GET /metrics` on the serving API. Three families
answer the questions the dashboards ask: SRE requests, latency (a histogram, so
Prometheus computes p50/p95/p99), 5xx and replay-cache ratio; LLM calls, tokens,
EUR, retries, schema validity and failures, copied from the FE-08 ledger; and
the CDI contract — fields per Mondrian stratum, escalations, coverage,
`alpha_t`/target and pending reviews. The app records the HTTP request in the
access middleware (route template, not raw path, so a document id does not
create a series) and records each extraction from the ledger rows that document
appended. `/metrics` is excluded from its own request counters.

**No `prometheus_client` dependency.** The exposition primitives are about 150
lines here. Adding the client library changes `pyproject.toml` and `uv.lock`,
which the FO-06 replay lock hashes: every frozen benchmark prediction would be
declared stale and publishing would stop until a new benchmark release was cut.
The text format is stable, `counter`/`gauge`/`histogram` are all this service
needs, and the hand-written histogram is tested to stay monotonic. The module
stays a leaf of the dependency graph: the app passes `(stratum, escalated,
covered)` tuples, so `observe` does not import `review` or `conformal`.

**Coverage is only claimed where an outcome is known.** An escalated field is
covered once the reviewer resolves it, whatever the verdict, because the policy
did send it to a human. An auto-accepted field enters the ratio only when an
audit labels it, and is covered only when that label says the claim was correct.
An unaudited accepted field is excluded rather than counted as free coverage;
that is the same rule D67 uses to hold `alpha_t` without an audit. In the
50-document replay only the two low-quality strata have known outcomes, because
the benchmark calibration auto-accepts every field in the high-quality strata
and the service opens no ticket to audit them. That is visible in the panel, not
hidden by a fabricated review.

**A batch replay has no rate window, so the panels are cumulative.** The replay
fits between two Prometheus scrapes; the counter goes from absent to 50 without
a zero sample, so `rate()` and `increase()` return 0 and every panel looks
broken. Panels therefore read the cumulative counters and `histogram_quantile`
over the raw buckets. They describe "since process start", which is the honest
statement for a one-off replay and remains correct for a long-lived process; a
restart is the reset boundary. The SRE latency and error panels keep the same
labels so a future continuous-traffic dashboard can swap in a range function
without changing the exposition.

**The replay fixture is recorded output, not fabricated labels.**
`scripts/replay_telemetry.py` selects the first 50 dev notes that have a
prediction from the recorded `deepseek-flash` run, re-serialises each prediction
as the provider payload the current schema expects, and writes it under the
current cache key. Extraction, grounding and validation run again; nothing is
hand-edited. A verdict is `accept` when the claim matches the split's ground
truth and `reject` otherwise, and every third auto-accepted field is audited,
which is what lets ACI move. `ops/compose.replay.yml` swaps the smoke bundle for
a benchmark-calibrated bundle packaged with `eval bundle package --model
deepseek/deepseek-flash`, and `CDI_CACHE_DIR_HOST` points the API at the
prepared cache. The API stays in `CDI_DEMO_MODE=replay`: the run is offline and
costs nothing.

**Zero-click means Grafana reads files, not an API call.** The datasource was
already provisioned in FO-05; FO-07 adds a dashboard provider and two JSON
dashboards under `ops/grafana/`, mounted read-only by Compose. The acceptance
check never POSTs a dashboard: it reads both by uid from Grafana, waits for
Prometheus to scrape the batch, and compares the panel values with the replay
(50 documents, 186 verdicts, a positive `alpha_t`, per-stratum coverage and a
non-zero latency quantile). `tests/test_grafana_dashboards.py` checks every
PromQL family against `DECLARED_METRICS`, so a renamed metric breaks the build
instead of leaving an empty panel.

**Review follow-ups (still FO-07).** Five non-blocking findings from the first
review are fixed rather than documented as caveats:

- **A failed request spends an attempt.** When the outcome is missing (504
  timeout, replay miss, corrupt cache), the extraction metric recorded zero
  attempts even though a provider call window was spent, which contradicted
  the ledger rows the same scrape counted as calls. Attempts now floor at one
  and never trail the calls in the ledger slice.
- **Probes and scrapes are not workload.** `/metrics`, `/health/live` and
  `/health/ready` are excluded from `cdi_http_requests_total` and the latency
  histogram. A future frequent Docker healthcheck would otherwise move the
  p50/p99 quantiles, which aggregate across routes.
- **The replay fixture is committed.** `evals/replay/fixture.json` carries the
  50 notes, their labels and the recorded predictions, so a fresh clone can run
  the acceptance replay without the gitignored synthetic split or a paid call.
  `--refresh-fixture` rebuilds it from a local dev run.
- **An empty replay mount fails readiness.** The compose override defaults
  `CDI_CACHE_DIR_HOST` to `data/replay/cache/llm`, so starting it by hand can no
  longer mount the one-note smoke cache; if the directory is empty anyway,
  `/health/ready` returns 503 naming the command that prepares it, instead of
  one `ReplayMissError` per note.
- The duplicated `_metrics(request)` lookup in `submit_review` is gone.

**Verified.** `scripts/replay_telemetry.py --up --reset-prometheus` ran 50
documents (0 failures, 25 tickets, 186 verdicts, 296 audits) and reported
`documents=50`, `cache_hits=50`, `review_verdicts=186`, `escalation_rate≈0.088`,
`alpha_t=0.001`, p95≈0.19 s and 0 % 5xx, while Grafana returned both
dashboards by uid. `uv run pytest` (915 tests), `ruff check` and
`ruff format --check` pass.

**Verified after the follow-ups.** `scripts/replay_telemetry.py --up --build
--reset-prometheus` rebuilt the API image and replayed the committed fixture:
50 documents, 0 failures, 25 tickets, 186 verdicts, every panel series present,
`cdi_extraction_attempts_total` = `cdi_llm_calls_total` = 50, no
`/health/*` or `/metrics` series in the request counters, p99 0.75 s. The
fixture rebuilds byte-identically (`--refresh-fixture` twice, same SHA-256).
`uv run pytest` (933 tests), `ruff check` and `ruff format --check` pass.

## D71 — Drift is measured against a committed calibration sample, and the alert file is proven by a small PromQL evaluator (FO-08)

**Decided 2026-12-11.** `FO-08` adds `cdi.observe.drift`: five observable
inference features (`quality_score`, `low_bucket`, `token_length`,
`ocr_noise`, `character_noise`, `perplexity`, `es_share`), their two-sample KS
distance and PSI against the
calibration split, a 200-note rolling window, and four gauges
(`cdi_drift_ks{feature}`, `cdi_drift_psi{feature}`, `cdi_drift_observations`,
`cdi_drift_reference_documents`). The request path appends one feature vector
(`Metrics.observe_inference`); the sort happens on scrape (`render`), so a
request pays one deque append, not five sorts. `QualitySignals` later
exposed the template-free noise components and perplexity penalty (V2-02/D87).

**The reference is package data, not the live corpus.** The API image carries
no corpus and CI has no `data/splits`, so
`src/cdi/observe/drift_reference.json` stores the per-feature samples of the
600 degraded calibration notes, plus the corpus digest, proxy version and
bucket cutoff. `scripts/build_drift_reference.py` rebuilds it, and a stale
`quality_proxy`/digest is then visible in the file rather than silent. The
reference is the **degraded** variant on purpose: that is the serving regime
the corpus models and the replay demo serves, so mixing clean notes in would
make every nominal replay look like drift. The acceptance traffic is a
separate, held-out artifact: `evals/monitoring/traffic.json` is 20 ES + 20 EN
degraded notes sampled from the **dev** split, so the nominal sample is not the
reference resampled. The FO-07 replay, by contrast, is English-only (its 50
fixture ids sort before every ES note), so on that demo the `es_share` gauge
legitimately reports a 0.5 KS: the served mix is not the calibration mix, and
saying so is the monitor doing its job. The acceptance sample is
language-balanced for that reason.

**KS alerts; PSI is a dashboard trend.** At a 50-note window the null PSI with
five bins is around 0.08 and its tail reaches the conventional 0.25 without any
shift, while the two-sample KS 95 % critical value against 600 notes is about
0.20 (`1.358 * sqrt((n+m)/(n*m))`). Five features are evaluated per scrape, so
a nominal crossing is likelier than one statistic alone suggests; the 0.25 line
sits above the critical value and `for: 5m` plus the measured 0.14 nominal
margin are the guard. The `QualityProxyDrift` rule therefore fires on
`cdi_drift_ks > 0.25` and the file carries no PSI condition; the gauge is still
exported because the metric is the one readers expect and it tracks large
shifts cleanly once the window fills. `tests/test_prometheus_alerts.py` asserts
the drift rule does not reference PSI, so the reasoning is enforced rather than
remembered.

**Four rules, one file, thresholds tied to existing contracts.**
`ops/prometheus/alerts.yml` declares `CoverageBreach` (per-stratum coverage
below `1 − alpha − 0.05`, Gate 3's line), `QualityProxyDrift` (KS above 0.25),
`ReviewVolumeSpike` (stratum escalation ratio above 0.5 or more than 25 pending
tickets) and `HighErrorOrLatency` (5xx ratio above 5 % or p95 above 2 s).
`prometheus.yml` loads the file and Compose mounts it read-only. The alerts are
what Gate O proves.

**The proof runs offline, with no Prometheus binary.** Adding a Python PromQL
library would change `pyproject.toml`/`uv.lock` and invalidate the FO-06 replay
lock (the same reason D70 avoided `prometheus_client`), and CI has no
Prometheus. `tests/promql_lite.py` implements exactly the subset the file
uses — instant/range selectors, `sum`/`max` with `by`, `rate`,
`histogram_quantile`, arithmetic, comparisons, `and`/`or` — and raises on
anything else. The acceptance test drives the real `Metrics` API for 14
simulated minutes, parses the rendered exposition and evaluates the committed
rules: nominal traffic keeps all four inactive; the same notes with lost section
headings, mojibake, truncation, a 70 % escalation rate, 50 % coverage, 30
pending tickets and 20 % 5xx reach `firing`. The measured nominal maximum KS is
0.14 and the shifted quality KS is 0.83, so the 0.25 line has margin on both
sides. A separate test makes `es_share` drift by sending English-only traffic,
which proves the language-mix feature is not decorative.

**Review follow-ups.** `cdi.review.queue` now exports
`build_queue_with_signals`, so the serving layer records the drift vector from
the measurement the queue already made instead of segmenting the note twice;
`build_queue` keeps its signature and is implemented in terms of the new
function. The test evaluator reads the rule file with PyYAML, which is a hard
dependency of `litellm` (runtime) and `pre-commit` (dev) and stays undeclared on
purpose: a second declaration would change `pyproject.toml`/`uv.lock` and
invalidate the FO-06 replay lock, the same trade-off D70 records for
`prometheus_client`. The KS rationale now states the 0.20 critical value instead
of 0.18 and names the five-features-per-scrape effect that `for: 5m` guards
against.

**Alternatives considered.**
- Alert on PSI because it is the familiar credit-risk statistic — rejected at
  this window size, where its null distribution overlaps the threshold.
- Export histograms and let PromQL reconstruct KS — impossible; the statistic
  needs the reference sample, not just the window.
- Run `promtool` in a container in CI — no Docker in the test job and a slow,
  flaky dependency for four expressions.
- Build the reference at service start from the calibration split — the image
  has no corpus and the dashboard would be empty until a volume was mounted.

**Revisit.** Rebuild the reference when the corpus seed, calibration split or
quality threshold changes (the file records all three). If the serving window
grows to thousands of notes, PSI can join the alert with a separate threshold;
if the rule file learns a construct outside the subset, extend
`tests/promql_lite.py` in the same change.

**Verified.** `uv run pytest` (958 tests, including the 24 new FO-08 tests and
the one-segmentation queue test), `uv run ruff check .` and
`uv run ruff format --check .` pass; the FO-06 eval gate still passes
(`schema 93.75 %`, worst stratum `87.41 %`, weighted miss `11.98 %`).
Prometheus v3.6.0's own `promtool check rules` reports `SUCCESS: 4 rules
found`, and `promtool check config` accepts `prometheus.yml` with the mounted
rule file. The committed reference is 600 degraded calibration notes and the
traffic fixture 40 notes; the nominal history leaves all four alerts inactive
and the shifted history turns all four to `firing`.

## D72 — The public demo is a scale-to-zero Azure Container App, and the image seeds its own registry (FO-09)

**Decided 2026-12-12.** `FO-09` ships on **Azure Container Apps** (Azure for
Students, consumption plan, `minReplicas: 0`), not Render or Fly.io. The
constraint that decides it is cost: the Container Apps monthly free grant plus a
zero idle replica is EUR 0/month, while the original D31 targets either need a
paid instance or a sleeping workaround.

**One image, one process.** The public app is the same GHCR image Compose runs,
with a deploy-only wrapper. `scripts/start_deploy.py` registers the committed
bundle in a container-local SQLite MLflow store and then execs uvicorn. D66
still holds — the alias is the switch and the bundle is digest-checked — but the
demo does not need a second MLflow container, a corpus mount or a provider key.
The image carries `evals/deploy/`: one visibly degraded Spanish and one English
note, their recorded predictions, the replay cache and a copy of the
benchmark-calibrated bundle. `scripts/prepare_deploy_fixture.py` regenerates
those files from the local dev split and recorded run; the committed output is
what makes a fresh clone and the Container App work offline.

**Replay is the deployment mode.** `CDI_DEMO_MODE=replay` is set in the manifest,
so a cache miss is a 503 and never a paid call. The calibrated bundle
auto-accepts high-quality strata and escalates low-quality ones, which is why
the smoke can prove both the review queue and an ACI update instead of an
all-escalate smoke policy. State (`reviews`, `alpha_t`, the local registry) is
ephemeral across scale-to-zero; that is acceptable for a demo and explicitly not
the durable store that `FO-11` can add with Azure Files or a database.

**Deployment path.** The university Entra tenant blocks local `az login`
(`AADSTS50105`), but `portal.azure.com`/Cloud Shell authenticate. `FO-09`
therefore ships `infra/azure/containerapp.yaml` (external managed HTTPS on 8000,
readiness/liveness probes, `minReplicas: 0`, GHCR token as a Container Apps
secret) and `infra/azure/deploy.sh`, which creates the environment with
`--logs-destination none` to avoid Log Analytics charges. `FO-11` replaces the
script with Terraform against the same manifest contract.

**Alternatives considered.**
- Render/Fly.io as D31 originally said — rejected on cost and idle behavior.
- Running MLflow as a second Container App — rejected: an extra always-on
  service for a demo whose registry never changes.
- A file-path bundle fallback in `BundleLoader` — rejected: it would weaken the
  D66 registry contract for every deployment, not just the demo.
- Log Analytics by default — rejected: the free grant does not cover ingestion
  for a portfolio demo that only needs `kubectl`-style logs for a few minutes.

## D73 — Helm ships the same single-writer service, and the HPA stays off until state is shared (FO-10)

**Decided 2026-12-12.** `FO-10` adds `infra/helm/cdi/`, a Kubernetes chart for
the image `FO-05`/`FO-09` already build and run. It is not a second deployment
path with its own configuration: the ConfigMap carries the same `CDI_*`
contract, the command stays `scripts/start_deploy.py` so the committed bundle is
seeded exactly as on Azure, and replay remains the default mode. Compose, the
Container App and Kubernetes therefore serve the same bundle and replay cache.

**One replica is a correctness constraint.** Pending review tickets and the
online ACI state live in process memory (D67). A Deployment that scaled to two
pods would split the queue and `alpha_t`, so the chart defaults to
`replicaCount: 1` and ships the HPA disabled. Enabling the template without
moving that state to a shared store would be MLOps theatre: the manifest would
look elastic while the product broke. The template is still rendered and
validated in CI with `autoscaling.enabled=true` so it does not rot, and the
values file says what must change first.

**Hardening without a PVC.** The pod runs as uid 10001 with a read-only root
filesystem, drops all capabilities, uses `RuntimeDefault` seccomp and mounts
only `/tmp` and `/var/lib/cdi` as `emptyDir`. The SQLite registry, reviews and
`alpha_t` are therefore ephemeral, matching the Azure demo: a rollback or pod
restart reseeds the bundle and loses review state. A `StatefulSet` and PVC were
rejected for v1 because the review store is not durable on any other target
either; making Kubernetes the only durable one would misrepresent the product.

**Optional objects need their operators.** `ServiceMonitor` requires the
Prometheus Operator CRDs and the HPA needs metrics-server, so both are off by
default. CI renders the full set (Secret, HPA, `ServiceMonitor`, Ingress) and
validates it with `kubeconform` against the Kubernetes 1.31 schemas plus the
CRDs catalog; the local kind run exercises the default objects, the probes, the
Ingress and upgrade/rollback.

**kind is a local gate, not a CI gate.** The kind verification needs Docker,
pulls a node image and bootstraps a cluster; that is minutes of setup on every
pull request for a check a developer runs once locally with the same script.
CI runs `helm lint --strict` and `kubeconform` on every push and pull request;
`infra/kind/verify.sh` runs the executable acceptance locally: build the image,
load it into kind, wait for readiness, scrape `/metrics`, upgrade the log level,
roll back to revision 1 and assert the ConfigMap reverted. The kind config maps
host ports 18080/18443 so a local web server on 8080 does not break the run.

**Alternatives considered.**
- A second manifest tree per environment — rejected: values files already do
  that, and duplicated manifests drift.
- HPA enabled with `maxReplicas: 2` "to show it works" — rejected: it would
  split the in-memory review queue (D67) in exactly the demo that must not fail.
- A PVC for `reviews`/`alpha_t` — rejected for v1: it makes one target durable
  and the others not, which hides the actual product limitation.
- kind in GitHub Actions — rejected: Docker-in-Docker cluster setup and node
  image pulls add minutes and flakiness to every PR for a check that a developer
  can run once locally with the same script.

## D74 — Terraform mirrors the Container App manifest, and CI plans it with a mocked provider (FO-11)

**Decided 2026-12-12.** `infra/terraform/` provisions the `FO-09` demo as two
small modules — the environment (Log Analytics workspace + Container Apps
environment) and the app (image, GHCR secret/registry, probes, ingress, scale) —
composed by a root module that can create or reuse the resource group. It is not
a second deployment contract: the image, port, probe paths, CPU/memory and
`CDI_*` variables match `infra/azure/containerapp.yaml`, so the script path and
the Terraform path cannot drift without a visible diff.

**Scale-to-zero stays the cost guarantee.** `min_replicas = 0` and
`max_replicas = 1` are defaults, not per-environment overrides. The second
replica remains off because the review queue and online ACI live in process
memory (D67); the same constraint that keeps the Helm HPA disabled (D73) keeps
the Container App at one revision.

**Log Analytics is on, but capped.** `FO-09` used `--logs-destination none` to
avoid ingestion charges; `FO-11` asks for a workspace, so the module creates one
with 30-day retention and a **0.1 GB/day cap** (~3 GB/month, inside the Azure
Monitor free grant). The workspace has no fixed monthly fee, so an idle demo is
still EUR 0/month; `enable_log_analytics = false` restores the stream-only
posture without editing code.

**CI verifies the plan without a subscription.** `terraform fmt -check`,
`terraform validate` and `terraform test` run on every push. The tests use
Terraform's `mock_provider`, so five plan-only runs assert the values that
matter — scale-to-zero, probe paths, image propagation, GHCR secret wiring, the
ingestion cap — without credentials. The file pins `ghcr_*` and `verify.sh`
scrubs `TF_VAR_*` for the test step: `terraform test` otherwise reads the
caller's shell, so the GHCR credentials an `--apply` run needs for a private
package would plan a registry block and fail the public-package assertion. A real `plan` job exists but is disabled by
default (`TF_PLAN_ENABLED`); it needs GitHub OIDC federation to an Azure app.
Acceptance for the real cycle is `infra/terraform/verify.sh --apply`: it applies
into `cdi-tf-verify-rg` (refusing `cdi-demo-rg`), smokes the public origin, and
destroys from an `EXIT` trap.

**The subscription is explicit, not inferred.** azurerm 4.x stopped reading the
subscription from an Azure CLI session, so every real plan needs
`ARM_SUBSCRIPTION_ID`. `verify.sh --apply` exports it from `az account show`
before the first plan, and the optional CI plan job passes the same three
`ARM_*` variables to the Terraform step (with `ARM_USE_OIDC`) instead of relying
on `azure/login` to leave them behind. The job also skips pull requests: fork
PRs cannot read the `AZURE_*` secrets, so a plan there would only turn the check
red without proving anything. A test asserts both wirings, because the failure
only appears on the first real plan.

**State is local by default.** The demo is disposable and the test cycle
destroys it, so a remote backend would add setup without changing the outcome.
The README documents an encrypted `azurerm` backend for a shared deployment and
warns that the GHCR PAT lands in state when the package is private. Durable
review state (Azure Files or a database) is still out of scope: `FO-11` buys
provisioning parity, not a shared review store.

**Alternatives considered.**
- Port `deploy.sh` to Terraform line by line and delete the script — rejected:
  Cloud Shell is the only working auth path, and the script is a useful
  no-Terraform fallback.
- Log Analytics off in Terraform too — rejected: `FO-11` explicitly asks for a
  workspace, and the daily cap addresses the cost objection that removed it
  from `FO-09`.
- A real plan in CI with stored service-principal secrets — rejected for now:
  long-lived cloud credentials in a student repo for a check that `validate` +
  mocked plan already covers; OIDC is the documented upgrade.
- Test only through `terraform validate` — rejected: validation accepts a
  Container App with `min_replicas = 1`, so it cannot prove the scale-to-zero
  or secret-wiring acceptance values; the mocked plan can.

## D75 — The ops baseline is replay, closed-loop and tracked, and the runbook owns the restart (FO-12)

**Decided 2026-12-12.** `FO-12` adds `scripts/load_test.py` and
`docs/11-ops-runbook.md`. The baseline is a closed-loop replay of the committed
deploy fixture against `/v1/extract`: both the local process and the public
Container App serve the same bundle and cache, so the only variable between the
two rows is the deployment. A live-provider baseline was rejected because it
would spend money and mix provider variance into a capacity number; provider
latency belongs in the sampling study, not here.

**What is measured.** Each request's wall time covers the full response,
including JSON decoding. Warm-up requests are sequential and excluded from the
percentiles, because the first replay extraction pays for lazy imports and FHIR
validation; their total is logged as `warmup_seconds`. The percentile is the
usual `(n − 1) × q` interpolation, so a four-value p95 can be checked by hand.
The run logs p50/p95/p99, mean, throughput, success throughput, error rate,
response bytes and status counts to the `cdi-load` experiment; the metric keys
are the runbook table's columns. `--no-track` exists for a quick check, and a
tracking failure exits `2` rather than pretending the row was recorded.

**What the table says.** One uvicorn worker is the ceiling because the review
queue and `alpha_t` are in process memory (D67). On this host, throughput is
about 8 req/s sequentially, 4.9 req/s at concurrency 4 and 4.8 req/s at
concurrency 8; past 4 the extra concurrency only raises p95, which crosses the
2 s SLO at 8 (1,574 ms p50, 2,798 ms p95). The public Container App at 0.25 CPU
sustains 1.9 req/s at concurrency 1 (822 ms p50, 922 ms p95) and queues to a
3,800 ms p95 at concurrency 4. That is a capacity statement, not a regression:
the demo is a €0 single-user deployment, and the SLO page is correct to fire
under a burst.

**The runbook is executable.** It names the four alerts with the thresholds and
window from `ops/prometheus/alerts.yml`, gives the first query for each, and
keeps the Alertmanager route tree next to the rules. It also records two
operational facts that are easy to get wrong: `BundleLoader` caches the alias,
so a promotion or rollback includes a process restart; and the public demo's
registry is container-local and re-seeded from `evals/deploy/bundle.json` on
every cold start, so promotion there is a new image, not an alias move.

**The 60-second walkthrough** is defined as a cold process with an empty
registry reaching a validated extraction, an accepted review and a moved
`alpha_t`, not a cold Docker build (that is CI's job). `scripts/smoke_deploy.py`
is the timed command; it verifies replay mode, evidence spans, FHIR resources,
the review path and the ACI update. Measured 6.9 s locally from an empty
registry and 0.8 s against the warm public origin.

**Alternatives.** Locust or k6 (rejected: a new tool for one table, while
`httpx` is already the client the smoke uses); a sequential-only measurement
(rejected: it hides the knee that causes the p95 alert); measuring the provider
(rejected: cost and noise, and the public demo is replay-only).

**Verified.** `uv run python scripts/load_test.py` logged five runs to
`cdi-load` (`c615a943…`, `d5276f88…`, `fcd4707b…`, `f9490ee8…`,
`4b619203…`). The cold local walkthrough exits `0` in 6.9 s and the public
origin in 0.8 s. `tests/test_load_test.py` pins the percentile arithmetic, the
MLflow payload and the error accounting; `tests/test_ops_runbook.py` ties the
runbook to the four alert names and severities, the public URL from the README
and the incident endpoints.

## D76 — CodiEsp OOD coding is measured from the note's words, with its limits stated (FR-02)

**Decided 2026-12-13.** `FR-02` adds `uv run eval codiesp` and
`docs/13-codesp-ood.md`. CodiEsp annotates whole case reports with CIE-10
(2020) diagnosis codes and ships no mention spans, so a mention-level score
needs a localiser. The project refuses invented gold, and the alternative
readings were rejected: *query the official description* measures the table
against itself (93.6 % top-1 — a ceiling, not coding), and *document-level BM25
over the whole note* is a new retriever nobody else uses.

**The protocol.** For each covered gold code, the longest contiguous run of
shared content tokens between the note and the code's official description
becomes the mention, and the run must carry a token with IDF ≥ 3.0 (a token in
at most ~5 % of the 74,260 descriptions; `no` is 2.65). The mention is the
**note text** — `duodenal` for K26.9, `hemangioma` for D18.09 — so the existing
BM25 + reranker codes the words the note used. Coverage (table vintage),
evidencing (lexical localisation) and end to end are separate denominators,
and top-1/top-5/credit are conditional on evidencing. The measurement is
oracle-mention: the gold code picks the span, never the answer. That is the
same declared boundary the synthetic fixture already has (D47), and it is
labelled in every table.

**Why this and not a dictionary baseline.** A gazetteer of the
description's first three content tokens localises 3 % of gold codes in real
notes, and the full description is stricter: the 2026 descriptions and 2020
case report prose rarely share a multiword phrase. Requiring only the longest run
with an informative token is the cheapest rule that measures the coder instead
of building a second, undeclared project. The synthetic control runs the
identical procedure on the dev split's clean Spanish notes, so the delta
isolates the corpus rather than the protocol.

**Result.** Dev (2,677 instances): 91.9 % covered, 70.0 % of covered evidenced,
retrieval 43.6 % top-1 / 60.4 % top-5, rerank 46.3 % top-1 / 60.9 % top-5,
credit 0.463, 29.8 % end to end. Test (2,842): 90.8 %, 71.0 %, 44.7 % / 61.1 %,
46.6 % / 62.1 %, 0.466, 30.0 %. Synthetic control (1,262 ES instances): 100 %
covered, 76.7 % evidenced, rerank 46.7 % top-1 / 47.6 % top-5, credit 0.467,
35.8 % end to end. The delta is **−8.1 pts coverage, −6.7 pts evidencing,
−0.4 pts top-1, +13.3 pts top-5, −6.0 pts end to end**.

**Reading.** The mention→code step transfers: a Spanish condition is coded at
46.3 % top-1 on real case reports against 46.7 % on rendered notes. The gap is
vocabulary, not ranking: 8.1 % of real diagnoses are outside the 2026 table,
and three in ten covered diagnoses are not lexically named. The real
top-5 being 13 points higher says real mentions are broader, so the right code
reaches the pool more often than the reranker promotes it. Hierarchy credit is
0.463 against 46.3 % top-1: on these spans the coder is exact or wrong, and
parent answers are rare.

**The floor is not tuned.** Fixed on train and swept 2.5/3.0/3.5: evidence
72.1/69.1/68.3 %, rerank top-1 46.4/48.4/48.8 %, end to end 30.8/30.8/30.7 %.
Stricter evidence trades denominator for precision almost exactly, so the
composite is flat across the sweep and the reported 3.0 is not a selection.

**Alternatives.** Report only coverage + label-driven retrieval (rejected: the
acceptance asks for coding and a synthetic→real delta, and this measures the
coder on real spans); build a synonym/stemming gazetteer (rejected for FR-02:
an undeclared NLP project with its own evaluation, not a 6-hour measurement);
weight by instance vs distinct code only (rejected: instances match the
annotation and the synthetic control's row-level denominator; distinct counts
are reported beside them).

**Verified.** `uv run eval codiesp --split dev` and `--split test` print the
tables in `docs/13-codesp-ood.md`; `tests/test_codesp_coding.py` pins the
offset-preserving tokeniser, abbreviation spans, the negated-tail rule, the
IDF floor, the annotated→covered→evidenced waterfall, parent credit, the
synthetic ES filter and unmapped exclusion, the renderer's delta and the JSON
round trip. Full suite and ruff pass.

**Revisit.** When a mention-annotated Spanish corpus exists, replace the
localiser with real spans and make the number end-to-end. A stemmed or
synonym-expanded localiser is the first upgrade if evidencing stays under
~70 %; an embedding retriever is the answer if recall@20 becomes the ceiling.

## D77 — End-to-end LLM + OOD Mondrian CRC + ACI on CodiEsp (FR-14)

**Decided 2026-12-13.** `FR-14` adds `cdi.eval.codiesp_extract`,
`cdi.eval.codiesp_llm`, and `uv run eval codiesp-llm`, running the real LLM +
verbatim grounding + CIE-10-ES coding + zero-shot synthetic Mondrian CRC +
online ACI pipeline on all 250 CodiEsp dev case reports without refitting any
synthetic calibration parameter on CodiEsp.

**Why diagnosis-only extraction instead of the 4-resource Patient validator.**
CodiEsp notes are Spanish journal case reports annotated with document-level
CIE-10 diagnosis codes only (no Synthea headings, no `Patient`/`MedicationRequest`/
`AllergyIntolerance` gold). Running the Synthea 4-resource validator would fail
every document for a missing `Patient` header. `cdi.eval.codiesp_extract` keeps
the same `LiteLlmClient`, `ReplayCache`, `CallLedger`, `TraceRecorder`
(reconciled against `costs.json`), flat `ProviderPayload` JSON contract, and
mandatory verbatim evidence-span grounding, scoped to `Condition.code` only. It
also lives in `cdi.eval` rather than `cdi.extract` so the `FO-06` frozen
Synthea prediction-path lock (`evals/gate/replay.lock`) remains intact.

**Real Spanish prose negation cues.** Synthea's `cues.py` only covers four
synthetic Spanish cues (`niega`, `sin`, `no presenta`, `no constatar`). Real
case reports use `No antecedentes de…`, `negativo/a`, `ausencia de`, `se
descarta`, etc. `resolve_diagnosis_evidence` extends clause-level negation
grounding to real Spanish prose negation markers while still rejecting any
negated claim whose clause lacks a negation cue.

**What broke zero-shot and what held (honest OOD findings):**
1. **Extraction & grounding (`deepseek/deepseek-flash --reasoning off`):**
   `223/250` (`89.2 %`) schema-valid (`205/250` attempt 0, `18` recovered by
   retry, `27` failed — all `27` caught by mandatory verbatim span grounding on
   paraphrased/normalised terms). Cost **EUR 0.1645** (`326` calls, `679,418`
   tokens); `--replay-only` hits `326/326` cache entries (`0` live calls,
   **EUR 0.0000**) with byte-identical extractions.
2. **End-to-end coding (no oracle localiser):** `2,796` present mentions yield
   `20.0 %` exact document-level micro-F1 (`21.7 %` P / `18.6 %` R; `20.9 %`
   micro-F1 on ES2026-covered gold; `23.9 %` micro-F1 with 3-char block
   credit), `11.2 pp` below FR-02's `29.8 %` oracle-mention recall bound.
3. **Where synthetic calibration breaks zero-shot:** `structure-damage-v1`
   classifies `250/250 (100 %)` CodiEsp notes as `low` quality (`0/250`
   segmented, `section_drop = 5.0/5`), firing `FO-08` `QualityProxyDrift` on
   all 5 features (`KS = 0.428–0.652 > 0.25`). Worse, `F3-08`
   `calibrated-lr-v1` drops from `0.921` synthetic OOF AUC to **`0.458`** OOD
   AUC because CodiEsp text is clean UTF-8 prose with verbatim spans (no OCR
   or mojibake), whereas OOD errors come from downstream lexical coding
   mismatch (`20.2 %` raw accuracy). At `alpha = 0.10` (`low/critical` threshold
   `0.7359`), frozen CRC auto-accepts `98.6 %` (`1.4 %` review) and collapses
   to **`21.4 %` exact coverage** (`79.8 %` accepted-error risk). Tightening to
   `F3-14`'s decoupled `alpha_crit = 0.0075` (`0.0294`) recovers **`99.9 %`
   coverage** by escalating `99.9 %` (`2,793/2,796`) of mentions.
4. **Online ACI adapts and catches the shift:** At `10 %` audit rate
   (`gamma = 0.02`, `window = 20`), ACI detects the `61–90 %` accepted-error
   loss in windows 1–7, drives `alpha_t` from `0.100` down to `0.0125`
   (exact), and recovers second-half long-run coverage to **`92.2 %` (`pass`)**
   within the single 250-case stream (and `99.9 %` over 5 epochs).

**Verified.** `uv run pytest tests/test_codiesp_llm.py tests/test_ci_gate.py`,
full `pytest`, `ruff check`, `ruff format --check`, live 250-case CodiEsp dev
run, and offline `--replay-only` byte-identity check all pass.

**Revisit.** Adding coding-aware features (BM25 score margin, IDF coverage,
rank gap) to `calibrated-lr-v1` — or replacing lexical coding with a Spanish
clinical embedding retriever — is the direct fix for the `0.458` OOD scorer AUC
before deploying conformal abstention on unannotated external prose.

## D78 — The local baseline is 7B at 4-bit AWQ behind vLLM, with an explicit schema dialect (FR-03)

**Decided 2026-12-13.** FR-03 fixes the self-hosted baseline for FR-04/FR-05:
`Qwen/Qwen2.5-7B-Instruct-AWQ` (4-bit AWQ, group size 128, ~4.5 GB on disk)
served by vLLM's OpenAI-compatible endpoint on Colab Pro, consumed through the
existing `LiteLlmClient` with the `hosted_vllm/` prefix. One document from the
committed replay fixture is the setup check; FR-04 runs the dev split with the
frozen prompt and schema.

**Why 7B AWQ.** 7B is inside the task's 7–13B band and fits a 16 GB T4 after KV
cache; 13–14B at 4-bit uses 8–9 GB for weights alone and leaves no room on that
card. AWQ is GPU-oriented and vLLM serves it natively. llama.cpp/GGUF was
rejected for the baseline because vLLM is the serving path the project
documents and the local run must share the frontier run's OpenAI-compatible
contract. Qwen2.5-7B-Instruct is Apache-2.0, strong in Spanish and supports
strict JSON output.

**Schema dialect.** `extraction_json_schema()` uses OpenAPI's `nullable: true`
because Gemini accepts it. vLLM's guided decoder targets JSON Schema draft-07
and ignores that keyword, which would make every nullable field a required
string and forbid `null`. `PortableSchemaClient` wraps the existing
`LiteLlmClient` and sends `portable_json_schema()`: the same paths, enums and
required list with `type: ["string", "null"]`. The wrapper is in
`cdi.eval.local_model`, not `cdi.extract`, because the FO-06 replay lock hashes
the extraction package; the frontier path and the frozen benchmark are
untouched.

**Measurement.** `scripts/local_model_setup.py` runs one document through
`extract_document` and records GPU, total and peak VRAM, quantization, context,
load seconds, tokens, output tokens/s and vLLM's `/metrics` decode rate. A
warm-up call is excluded so grammar compilation is not charged to the measured
call. Peak VRAM is a pool ceiling at `--gpu-memory-utilization 0.90`, not a
minimum: the doc reports the weights-on-disk size and the server's KV-cache log
lines beside it. Colab is not on-premise; the report says *self-hostable on
commodity hardware* and names the card.

**Revisit.** If the 7B cannot hold the schema or the error budget at any review
volume, that is the result FR-05 reports. A 13–14B at 4-bit on L4/A100 is the
next point on the curve, not a replacement chosen after seeing the numbers.

## D79 — FR-04 runs through the eval CLI and proves coverage with a separate checker

**Decided 2026-12-13.** The split run is `uv run eval extract` over
`data/splits/dev`, not a bespoke Colab script. The CLI already writes the run
layout, validity report, retry history, costs and traces that the harness and
FR-05 read; a second runner would drift. Three changes make it usable against a
self-hosted decoder:

- `--local-schema` wraps the provider in the FR-03 `PortableSchemaClient`
  inside the eval process, so the local run and the frontier run share one
  prompt and schema contract in two dialects.
- `--timeout` exposes the client's per-call limit. The 90 s default is shorter
  than an FR-03 call (105 s), so without it every local document would fail on
  the provider timeout rather than on the model.
- `--workers 8` uses the harness's existing isolated-ledger worker path;
  `PortableSchemaClient.with_ledger()` forwards the clone so a concurrent local
  run works. vLLM batches the requests, which turns a ~23 h batch-1 run into
  hours.

`--no-cache` is deliberate: a local call costs nothing and has no replay entry,
so the cache would only add a key layer between the model and the run.
`--min-valid-rate 0` keeps a low schema-valid rate from becoming a non-zero
exit during data collection; the failures are still recorded.

**Acceptance is a check, not a sentence.** `scripts/verify_local_run.py`
reconciles the split manifest with the run's variant directories and
`schema_validity.json`. It fails on a missing variant, an unknown document, a
document that is both predicted and failed, or a contract mismatch against the
frontier manifest (split, variants, prompt version, extractor, retry cap). The
model id is the one expected difference. This is the artifact FR-05 starts
from, and it is what makes "every document produced; failures recorded, not
dropped" reproducible.

**Scope.** The checker and flags live in `cdi.eval`, not `cdi.extract`: the
FO-06 replay lock hashes the extraction package, and the frontier path must not
be declared stale by a self-hosted-only affordance.

**Revisit.** If a full run cannot finish inside one Colab session, the next
change is resumable chunked extraction, not a different model or a smaller
split. FR-04's comparison only holds on the full dev split.

## D80 — Local-vs-frontier comparison reports the gap and checks comparability first (FR-05)

**Decided 2026-12-15.** `cdi.eval.local_compare` and `uv run eval local-compare`
turn the FR-04 local run and the frontier run into one deterministic
`local_vs_frontier.{json,md}` report. The command re-runs FR-04's coverage and
contract checks, then reports schema validity, p50/p95 document and call
latency, output tokens/s, €/document, hardware, failure categories, valid rate
by degradation class and per-field F1. It returns non-zero when the runs do
not share the split/prompt contract or when either run's coverage is
incomplete, but still writes the report so the mismatch is inspectable.

**Accounting choices.** Local cost is amortised GPU wall time at a stamped
rate (`DEFAULT_GPU_EUR_PER_HOUR = 1.50`, override with `--gpu-eur-per-hour`),
divided by attempted documents; the wall envelope comes from document-root
trace timestamps, and load/startup, electricity and hardware purchase are
excluded. Frontier cost is the ledger's `cost_eur` over attempted documents.
The break-even rate against the frontier ledger is ~€1.99/h on the FR-04 A100.
`tokens/s` is completion tokens over live provider call milliseconds (retries
included); p95 document latency uses live document-root spans, excluding
cache-hit replay traces. Failed documents are scored as empty extractions and
count in the denominator, never dropped.

**Hardware is recorded separately.** Run artifacts do not carry the card, so
`evals/local-run/fr04-hardware.json` records the FR-04 profile: A100 40 GB,
4-bit AWQ group 128, context 8192, concurrency 8, and a 12,288 MiB VRAM pool
ceiling at 0.30 utilisation (a reservation, not a sampled minimum; the driver
was not saved). The report keeps the model id as the only contract difference
and leaves the frontier path untouched; the module lives in `cdi.eval`, so the
FO-06 extraction-package hash is unchanged.

**Finding.** On dev the 7B is far behind: 432/800 valid vs 757/800 (54.0% vs
94.6%), clean macro F1 59.6% vs 99.8%, degraded 23.5% vs 79.9%, critical miss
61.7% vs 0.0% clean and 94.0% vs 36.1% degraded. The gap is worst on lexical
(19.1% valid), encoding (20.4%) and negation (25.6%) classes. Local is
nominally cheaper per document at €1.50/h (€0.00117 vs €0.00155) but 4.3× the
p95 document latency (98.2 s vs 22.9 s) and 2.8× slower output tokens/s
(113.9 vs 319.0). Report the gap; do not claim parity.

**Verified.** `uv run pytest -q` (new `tests/test_local_compare.py` plus full
suite), `uv run ruff check .`, `uv run ruff format --check .`, and a real
offline `uv run eval local-compare` over the dev artifacts.

**Revisit.** If the card or GPU rate changes, pass a new `--gpu-eur-per-hour`
or hardware profile and regenerate; the report stamps the assumption. If the
FR-04 notebook is rerun, save the live `nvidia-smi`/KV-cache output and replace
the pool ceiling with the sampled reading.

## D81 — The model card treats clinical coding support as high-risk-adjacent and claims defensibility, not compliance

**Decided 2026-12-15.** `docs/15-model-card.md` is the living model card and
risk register for v0.1.0. It records the system and its fitted components,
intended use and out-of-scope uses, measured performance on synthetic `dev`,
CodiEsp OOD and local-vs-frontier, limitations `L-01`–`L-13`, mitigations
`M-01`–`M-12`, risks `R-01`–`R-15`, and scans the system against EU AI Act
high-risk obligations (Arts 9–15, 17, 72–73). The one-month capped Colab Pro
compute cost (D5) is recorded there next to the €1.50/h amortised GPU
assumption.

**Framing.** Treat clinical coding support as a high-risk candidate by design,
not as legally classified or compliant: final qualification depends on the
intended purpose (Annex I via MDR/IVDR, Annex III use cases, or neither) and
needs legal review. The card claims "designed to be defensible"; it states
explicitly that there is no CE marking, conformity assessment, full QMS or
real-patient validation. The gaps stay visible in the card: perfect-reviewer
assumption, unvalidated harm weights, OOD CRC collapse, degradation blind
spots, local-model gap, no injection/PHI evaluations, no auth or durable review
state.

**Alternatives.** Waiting for blind expert review and the golden run before
writing the card was rejected — the pre-review numbers and open gaps belong in
the card before blind review, and the card is updated afterwards. Waiting for a
legal classification before documenting mitigations was rejected — the card
records the candidate classification and open legal questions instead of
guessing.

**Revisit.** After blind expert review, the once-only golden run, benchmark
v1.0, before any real-data deployment, or after any change to model, prompt,
schema, terminology, degradation config, quality proxy, calibration or policy
threshold.

## D82 — The blind harm-weight review is locked before any field is shown (FR-07)

**Decided 2026-12-15.** `docs/16-blind-review-protocol.md` and
`docs/17-harm-weight-rubric.md` define the independent clinical-coder review of
the harm weights, and `docs/blind-review-lock.json` records their SHA-256
hashes, the timestamp and `fields_shown: false` before any field packet exists.
A test re-hashes both files against the lock, checks the `fields_shown`
assertion, and confirms the protocol fixes recruitment, blinding, sampling and
decision rules.

**Protocol.** Recruit a clinical coder with at least two years' CIE-10-ES/ICD-10
discharge-summary experience, with conflict and consent checks; the reviewer
never sees current tiers/weights, model outputs, ground-truth labels, metrics
or another reviewer's responses. `FR-08` shows 44 synthetic field instances —
four per one of the 11 catalogue paths — sampled deterministically (seed
`20260101`) from clean `dev` notes, never `golden`. Reviewer tiers map to
`critical = 5 / important = 3 / contextual = 1`; a path is validated or
corrected by its modal tier when at least 3 of 4 instances agree, otherwise it
is logged as an unresolved split. Every disagreement, agreement statistic
(quadratic weighted kappa) and confidence/rationale is recorded. Corrections
update the catalogue and re-run the dev evaluation and CI gate; any amendment
after release is a reported protocol deviation.

**Alternatives.** Informal feedback on the spec and showing the current
weights or model outputs were rejected — neither is blind and neither can
validate the weights. Reviewing only the 11 field definitions was rejected for
`FR-08` because the brief asks for 30–50 fields and context-specific judgments;
the protocol expands the unit to 44 concrete instances while covering every
path. Making `n = 1` sound like inter-rater reliability was rejected: the
result is a descriptive single-coder validation with that limitation stated.

**Revisit.** When `FR-08` releases the field packet and records results; update
the model card limitations/risk register (`L-04`, `R-07`) and the catalogue if
weights are corrected; before any real-data deployment.

## D83 — FR-08 runs the locked review with an LLM proxy and records, but does not apply, four corrections

**Decided 2026-12-15.** No independent clinical coder was recruited for
`FR-08`. Under an explicit protocol deviation, one non-expert LLM
(`deepseek/deepseek-chat`) rated the blinded packet through the locked rubric;
the result is reported as **reviewed, not clinically validated** in
`docs/18-blind-review-results.md`. The command is
`uv run eval blind-review packet|rate|analyse`; the packet, coordinator log and
raw responses stay in the gitignored `data/blind-review/`.

**Packet.** The protocol asks for 44 instances, four per one of the 11
catalogue paths. `AllergyIntolerance.reaction.manifestation` has **zero present
instances** in `clean_fields` across dev, calibration, pool and golden: the
Synthea ES locale emits `reaction: null`, so the note never states it. The
packet therefore has **40 instances over 10 paths**, two Spanish and two
English each, all from clean `dev` documents (no pool fallback was needed). The
missing path is recorded as a second deviation; inventing an excerpt would
have fabricated ground truth. The packet was generated after the D82 lock and
its SHA-256 is in the report.

**Result.** Exact agreement 24/40 (0.600), quadratic weighted kappa 0.669, no
"unable to judge". Six paths' modal tier agrees with the catalogue (name,
gender, clinicalStatus, dose, timing, allergy substance). The locked 3-of-4
modal rule proposes four corrections:

| Path | Current | Proxy modal |
|---|---|---|
| `Patient.birthDate` | important | contextual (4/4) |
| `Condition.code` | critical | important (3/4) |
| `Condition.onsetDateTime` | important | contextual (4/4) |
| `MedicationRequest.medicationCodeableConcept` | important | critical (4/4) |

The 16 judged disagreements are listed with confidence and rationale in the
report. The proxy cost one call, 7,144 tokens and $0.0035.

**The catalogue is unchanged.** A non-expert LLM cannot correct clinical harm
weights. Applying these four tiers would also move `Condition.code` and
medication names between the critical and non-critical Mondrian strata, which
invalidates the calibration artifact, benchmark v0.1's rebuilt table and the
gate's replay lock; doing that properly means refitting the calibration and
publishing a new benchmark release. The four paths stay as **open
disagreements** until a clinical coder confirms them. If confirmed, apply the
tiers, refit the calibration, publish the next benchmark release, re-pin
`evals/gate/replay.lock`, re-export the baseline and report the before/after
gate values.

**Deviations recorded.** (1) LLM proxy instead of an independent clinical
coder; recruitment, conflict and consent steps were not executed. (2) 40
instances instead of 44 because one path has no data. (3) The packet's neutral
definitions replace the catalogue descriptions, which sometimes justify a tier.
The protocol/rubric lock is untouched; its hashes still match.

**Alternatives.** Fabricating a `reaction.manifestation` excerpt was rejected:
it would violate the synthetic-ground-truth rule. Silently applying the proxy
corrections was rejected: it would present an LLM judgement as clinical
evidence and break the frozen release contract. Publishing benchmark v0.2 in
this task was rejected as out of scope; the revisit trigger below owns it.

**Revisit.** When a clinical coder confirms or rejects the four proposals;
before the once-only `golden` run and before any release that presents the
weights as validated. Files: `src/cdi/eval/blind_review.py`,
`tests/test_blind_review.py`, `docs/18-blind-review-results.md`.

## D84 — The golden split is unsealed once with the frozen decoupled policy (FR-09)

**Decided 2026-12-15.** The final holdout read is made once, after freezing the
protocol in `docs/19-golden-results.md`: golden split 60 patients / 120
documents (240 note variants, manifest SHA-256 `2a1e58c0b61f…`), extractor
`deepseek/deepseek-flash` prompt `v1` `--reasoning off` (`max_retries=2`,
`max_tokens=8192`, 32 workers), calibration run
`llm-calibration-deepseek-flash-v1` only, `structure-damage-v1` quality proxy,
`calibrated-lr-v1` out-of-fold score (5 patient-grouped folds, seed `20260101`),
and the dev-selected decoupled policy `alpha_critical = 0.0075`,
`alpha_non_critical = 0.10` (D63). The production prediction-path fingerprint
`bc6218dfd823…` was unchanged. The primary endpoint is the degraded golden
critical-field miss after the policy (target ≤ 2%) and its review volume; golden
is never gated.

**Implementation.** `src/cdi/eval/golden.py` and `uv run eval golden` reuse the
calibration-only score/threshold fit, measure the fixed decoupled policy per
variant and combined, and write `golden.json`/`golden.md` with per-stratum
coverage cluster-bootstrap intervals and raw harness quality. It refuses the
evaluated split as calibration, refuses golden as a calibration split, and
requires the degraded variant; it never sweeps an alpha or reads a golden label
to fit anything. `tests/test_golden.py` pins those guards, the CLI defaults and
stable report output.

**Result.** The single live run produced 225/240 valid variants (93.8%; clean
118/120, degraded 107/120), 331 calls (319 live, 12 cached repair prompts, 0
failed provider calls), 698,813 prompt + 782,363 completion tokens and **€0.9078**;
the replay produced 331/331 cache hits with 0 live calls and byte-identical
predictions. Degraded golden: **0.8% critical-field miss (11/1,427)**,
**39.2% field review (2,228/5,682)** and **100.0% note-variant review
(120/120)**. Clean: 0.0% miss, 17.2% field review; combined: 0.4% miss, 28.2%
field review (26.8% on dev). Raw extraction quality was 98.8%/77.4% macro F1
(clean/degraded), 42.7% degraded critical miss and 5.3% unsupported claims. The
honest weak spot is degraded `high/non_critical` coverage: **80.5%** (95% CI
71.5–87.8%), below its 90% target and the 85% Gate 3 floor because the frozen
threshold is 1.0; the low/non stratum is 89.5% degraded / 89.7% combined. Per-
stratum intervals are descriptive on 60 patients (§1a), review is modelled as
perfect and the corpus is synthetic.

**No tuning.** The numbers are reported as measured; no alpha, threshold,
weight or prompt was changed after the read, and the FR-08 proxy correction
proposals remain unapplied. Re-running golden after seeing the result, gating
on it, or dropping the high/non stratum from the report was rejected: each
would turn the once-only test into a dev set.

**Verified.** `uv run pytest -q` (1,113 passed), `uv run ruff check .` and
`uv run ruff format --check .` clean, `uv run eval gate` PASS (schema 93.75%,
worst stratum 87.41%, weighted miss 11.98%), and the golden replay is
byte-identical with 0 live calls. Files: `src/cdi/eval/golden.py`,
`src/cdi/eval/cli.py`, `tests/test_golden.py`, `docs/19-golden-results.md`.

**Revisit.** Benchmark v1.0 packaging (FR-10) can cite this frozen read; any
change to model, prompt, schema, weights, calibration or thresholds invalidates
it and needs a new release and holdout read, not a patch.

## D85 — Benchmark v1.0 ships the full dev split with explicit licences and DOI-ready metadata (FR-10)

**Decided 2026-12-15.** Benchmark v1.0 is `evals/benchmark/v1.0/`: the full
200-patient / 400-document dev split (800 clean/degraded note variants), the
frozen B1/B2 `deepseek/deepseek-flash` prompt `v1` predictions for exactly
those documents, the full 600-document calibration threshold artifact, and the
published B1–B3 table. `uv run benchmark` now defaults to v1.0; the frozen
v0.1 20-patient slice stays committed and is still the fast CI eval-gate replay
(`uv run benchmark evals/benchmark/v0.1`, ~2 s). The v1.0 table matches the
root README's full dev table (degraded F1 46.1 %/79.9 %, B3 coverage 85.0 %,
critical miss 21.4 %, review volume 22.4 %).

**Why full dev, not a new slice.** The v0.1 slice was a packaging compromise
for the job-hunt artifact; v1.0 is the citable benchmark and must carry the
whole evaluated dev split while the 42 MB release remains self-contained and
offline. A mixed-split package would double the bytes for no scoring gain: the
calibration split enters as fitted state (`calibration.json`), golden is reported
once in `docs/19-golden-results.md` and never gated, and the pool is only a
regeneration source.

**Licences are explicit.** Repository code is MIT (`LICENSE` at the root);
the synthetic benchmark data, predictions, labels and documentation under
`evals/benchmark/` are CC-BY-4.0 (full legal text in `evals/benchmark/LICENSE`).
Synthetic data only, no real patient data/PHI; CodiEsp (CC-BY-4.0) remains
downloaded/checksummed and is never redistributed. FR-13 can still revisit the
repo-wide licence choice for the public cleanup, but v1.0 itself is unambiguous.

**Versioning, metadata and DOI.** `dataset_card` (`evals/benchmark/DATASET_CARD.md`),
`CITATION.cff` (dataset, version `1.0`) and `LICENSE` ship inside `v1.0/` and
are bound by `release.json`'s SHA-256 list like every data file. `release.json`
gains `license`, `dataset_card`, `citation` and an optional `doi` validated as
`10.<prefix>/<suffix>`; the builder accepts `--license-name`, `--dataset-card`,
`--citation` and `--doi`, and copies the metadata files into the release so the
evaluator's strict stray-file check still holds. Root `CITATION.cff` and
`.zenodo.json` prepare the Zenodo deposit. **No DOI is fabricated**: minting
requires the human Zenodo account/deposit, so `release.json` currently carries
`doi: null` and the card says so; after the deposit mints the real DOI, record
it in `CITATION.cff` and `release.json` without editing the data bytes, and
consider that the v1.0 DOI is then immutable.

**Alternatives.** MIT-only data was rejected because attribution is expected
for a benchmark dataset; CC-BY-4.0-only code was rejected because the codebase
is a software artifact and MIT matches its dependencies' practice. Keeping
`uv run benchmark` on v0.1 was rejected: a stranger running the documented
command should reproduce the release that the paper/README cites; the gate
keeps its explicit v0.1 replay. Committing golden split text was rejected: its
single reported number is frozen in `docs/19-golden-results.md` and the package
already reproduces the dev benchmark without exposing another tuning surface.

**Verified.** `uv run benchmark` verifies all 1,742 files of v1.0 and rebuilds
`table.json`/`table.md` in ~13 s with no keys/cache; v0.1 still verifies in
~2 s; `uv run pytest -q` and ruff check/format pass; `uv run eval gate` still
replays v0.1 and passes (replay lock untouched). Files: `src/cdi/eval/benchmark.py`,
`tests/test_benchmark_v1.py`, `evals/benchmark/v1.0/`, `evals/benchmark/DATASET_CARD.md`,
`evals/benchmark/LICENSE`, `CITATION.cff`, `.zenodo.json`, root `LICENSE`, docs/README.

## D86 — Submissions are prediction runs with strict metadata, and the leaderboard is regenerated deterministically from the verified release (FR-11)

**Decided 2026-12-15.** External systems are scored on Benchmark v1.0 by
adding `evals/benchmark/submissions/<slug>/`: a strict `submission.json`
(`name`, `authors`, `description` required; optional contact/links/licence,
`extra="forbid"`) beside a prediction run laid out exactly like B1/B2
(`manifest.json`, `clean/*.json`, `degraded/*.json`, `DocumentExtraction`
schema). `uv run eval submit <dir>` verifies the release and the submission,
applies the release's frozen Mondrian calibration, and emits the scored entry
as JSON. Unknown documents, malformed JSON, wrong split, missing metadata and
missing variants fail loudly; omitted documents stay allowed and are reported
as `missing` and scored as failures, matching B1/B2.

**Scoring contract.** A submission is scored as B2's extraction behind B3's
frozen policy: `macro_f1` comes from the raw extraction (the policy does not
change extraction), while `coverage`, `critical_miss` and `review_volume` are
measured after the release's `calibration.json` policy with the perfect-reviewer
model and 95 % document bootstrap (`1000` resamples, seed `20260101`). The new
`score_prediction_run` in `src/cdi/eval/baseline_table.py` reuses the existing
row loader and bootstrap, so a submission built from the frozen B2 run
reproduces the published B2 macro F1 and B3 policy numbers (pinned by
`tests/test_leaderboard.py`).

**Leaderboard is code, not a hosted service.** `uv run eval leaderboard`
combines the release's verified B1–B3 rows with every scored submission and
writes deterministic `leaderboard.json`, `leaderboard.md` and a self-contained
`index.html` under `evals/benchmark/leaderboard/`. Ranking is degraded critical
miss (ascending), degraded coverage (descending), degraded review volume
(ascending), then id, so ties are stable. `--check` compares against the
committed files so a submission PR cannot publish stale numbers;
`.github/workflows/pages.yml` runs the check, builds `_site` and deploys GitHub
Pages on `main`. No API keys, provider cache, split tree or network access are
needed because the release carries the split, calibration and baselines.

**Docs and alternatives.** `evals/benchmark/EVALUATOR.md` is the evaluator
contract (verification, submission format, metric formulas, frozen policy,
ranking, failure modes, limits); `evals/benchmark/submissions/README.md` and
`TEMPLATE.json` are the contributor path. Serving the leaderboard from the
FastAPI extraction service was rejected: it would couple the benchmark site to
the clinical-extraction deployment and make public reads depend on that demo.
Trusting self-reported scores was rejected: the workflow rescoring from
submitted predictions is what makes the numbers comparable and reproducible.

**Verified.** `uv run eval leaderboard` generated the committed v1.0 page from
the verified release; `uv run eval leaderboard --check` passes; the v0.1
submission test reproduces the published B2/B3 rows, rejects bad metadata/split/
variants/JSON/unknown docs, ranks deterministically and escapes HTML metadata;
`uv run pytest` and `uv run ruff check .` / `uv run ruff format --check .` pass.
The Pages deployment itself runs on the next push to `main` (no push in this
task; enable Pages with GitHub Actions as the source if the repository has not
done so yet). Files: `src/cdi/eval/leaderboard.py`,
`src/cdi/eval/baseline_table.py`, `src/cdi/eval/cli.py`,
`evals/benchmark/EVALUATOR.md`, `evals/benchmark/submissions/`,
`evals/benchmark/leaderboard/`, `.github/workflows/pages.yml`,
`tests/test_leaderboard.py`.

## D87 — Mention-level partial grounding and a template-free quality proxy (V2-02)

**Decided 2026-12-15.** Two structural bottlenecks exposed by FR-14 on real
CodiEsp prose are fixed without changing any synthetic label or CodiEsp gold:

1. **Partial grounding (`cdi.eval.codiesp_extract`).** A payload mention whose
   evidence span cannot be resolved verbatim is now dropped and counted
   (`UngroundedMention` / `dropped_ungrounded_mentions`), rather than rejecting
   the whole document. Schema violations (wrong path, missing value, duplicate
   instance) still reject the document, and a document with no grounded mention
   left still fails so a pure hallucination is not accepted as an empty
   extraction. Every accepted mention stays 100 % verbatim grounded. On CodiEsp
   dev this recovers all 27 previously failed documents: **250/250 (100 %)**
   documents valid on attempt 0, 3,844 accepted mentions (3,184 present / 660
   negated), 52 ungrounded mentions dropped across 45 documents, final
   groundedness **100.0 %** (3,844/3,844). The replay uses the same 250 cached
   attempts, 0 live calls, EUR 0.0000.

2. **Template-free quality proxy (`ocr-noise-perplexity-v2`,
   `cdi.conformal.quality`).** `structure-damage-v1` depended on the five
   Synthea headers and scored 100 % of CodiEsp notes at 0.200. The replacement
   combines three text-only signals: OCR mixed-token noise (letter+digit tokens
   excluding legitimate uppercase clinical codes such as `I10`/`E11`),
   encoding/control character noise, and raw-deflate compression perplexity
   (bits per character, neutral below 400 chars). Long repeated lines still
   feed the calibrated score's `duplicates` feature. The proxy version, weights
   and scales are recorded in `QualityProxyConfig` and every committed bundle;
   drift tracks `ocr_noise`, `character_noise` and `perplexity` instead of
   `section_drop`. On CodiEsp dev the quality bucket now has spread: **35/250
   (14.0 %) low / 215/250 (86.0 %) high** (cutoff 0.8881; median score 0.934,
   range `[0.676, 1.000]`; mean OCR noise 0.053, character noise 0.000,
   perplexity 0.178) versus 90.0 % low in the synthetic degraded reference.

**Consequences.** Calibration and all frozen artifacts were refit/regenerated
under the new proxy: benchmark v0.1/v1.0 calibration and tables, leaderboard,
CI gate baseline, replay/smoke/deploy bundles, deploy policies and the drift
reference. The v0.1 CI gate stays green (schema 93.75 %, worst stratum 87.43 %,
weighted miss 12.06 %). CodiEsp OOD coding improves to 21.8 % exact micro-F1
(22.7 % ES2026-covered) as grounded mentions from recovered documents enter
coding; the OOD calibrated scorer AUC remains low (0.447), so the honest
failure mode is now the scorer/coder, not invalid documents or collapsed
quality buckets.

**Verified.** New unit tests cover partial grounding and the template-free
proxy's headerless-prose / OCR / mojibake behavior; `uv run pytest -q`
(1,132 passed, 1 skipped), `uv run ruff check .`, `uv run ruff format --check .`,
`uv run eval gate`, and the CodiEsp dev replay
(`--replay-only`, 250 hits / 0 live calls) all pass.


## D88 — Optional PDF/OCR ingestion feeds OCR confidence into the quality proxy (V2-09)

**Decided 2026-12-15.** The pipeline now accepts uploaded text, PDF and scanned
image files through `cdi.ingest.ingest_document` and `POST /v1/extract/file`
without adding a mandatory third-party dependency. A small pure-Python PDF
extractor handles Flate/uncompressed content streams and OCR text layers, with
optional `pypdf` and Tesseract backends when available; image/scan OCR returns
mean word confidence. The offline fixture
`tests/fixtures/scanned_discharge_summary_es.pdf` carries an image XObject, an
invisible OCR text layer and a `CDIOCRConfidence` marker (0.93).

**Quality integration.** `quality_signals` accepts optional `ocr_confidence`;
when supplied, the OCR-noise severity becomes `max(mixed-token noise,
1 - ocr_confidence)` before the existing `ocr-noise-perplexity-v2` weights are
applied. Omitting confidence leaves every calibrated score unchanged. The
value is threaded through `build_queue_with_signals` / `build_variant_queue`
into the review queue and exposed in `ExtractResponse.ingestion`; a clean
fixture at confidence 0.93 scores ~0.9755 instead of 1.0.

The replay-lock fingerprint was refreshed because `src/cdi/ingest`,
`pyproject.toml` and `uv.lock` are prediction-path inputs; text predictions and
committed metrics are unchanged.

**Verified.** New tests cover PDF text/confidence extraction, corrupt uploads,
language detection, proxy sensitivity to confidence, the offline fixture
running `POST /v1/extract/file -> review -> FHIR`, and 422 handling. Full
`uv run pytest -q` (1,126 passed, 14 skipped), `uv run ruff check .` and
`uv run ruff format --check .` pass.


## D89 — Review tickets and online ACI state share a transactional SQLite/Postgres store (V2-05)

**Decided 2026-12-15.** Pending review tickets and the online `alpha_t` window
history leave process memory for `cdi.serve.database`. The store uses SQLAlchemy
Core with two tables: `review_tickets` (queue JSON, note text, status, completed
review JSON, timestamps) and `aci_state` (one row per bundle version with
`alpha`, `target_alpha`, `gamma` and the last 200 windows). The default is a
SQLite file under `CDI_STATE_DIR` (`cdi_state.sqlite3`); setting
`CDI_DATABASE_URL` (alias `CDI_STATE_DB_URL`) to a Postgres URL such as
`postgresql+psycopg://user:password@host:5432/cdi` shares the same state across
container replicas. `CDI_DATABASE_URL` is read once in `ServiceSettings` and
normalised to the psycopg3 driver. SQLAlchemy is already in the locked
environment through MLflow, and the runtime image installs `psycopg[binary]`
separately so adding the Postgres driver does not change the FO-06 replay
fingerprint (`pyproject.toml`/`uv.lock`).

**Concurrency is transactional, not last-writer-wins.** SQLite opens every
transaction with `BEGIN IMMEDIATE` plus WAL/busy-timeout pragmas; Postgres uses
`SELECT ... FOR UPDATE` on the ACI row and ticket row. `ReviewStore.complete`
locks the ticket, refuses a second completion with `ReviewConflictError`, updates
status/review atomically and writes the existing `review.json`/`review.md`
artifacts in the same unit of work (a write failure rolls the status back).
`OnlineACI.observe` reads the current row inside the transaction, computes the
next `alpha_t` and window, and writes it before commit, so concurrent reviews
on different workers never lose a window or step from a stale budget. Read
endpoints call `OnlineACI.refresh()` so every replica reports the shared
`alpha_t`; the old JSON snapshot is still mirrored for compatibility and a
legacy `aci_state.json` is imported once if no database row exists.

**Deployment contract.** `scripts/start_deploy.py` honours `CDI_WORKERS`
(fallback `WEB_CONCURRENCY`, default 1), and the Dockerfile uses the same
variable. The Helm chart enables the HPA by default (`minReplicas: 1`,
`maxReplicas: 3`) and ships a chart-managed Postgres Service/Deployment (with an
opt-in PVC) wired to `CDI_DATABASE_URL`; setting `config.databaseUrl` points at
a managed Postgres instead. `infra/azure/containerapp.yaml`/`deploy.sh` and the
Terraform `database_url` input expose the same URL, while a blank value keeps
the container-local SQLite fallback (single replica, ephemeral across
scale-to-zero). Azure scale-to-zero durability and Helm multi-replica scaling
therefore require Postgres; nothing in the API silently splits state.

**Verified.** `tests/test_serve.py` adds restart persistence, two-replica
concurrent review submission (one 200, one 409), concurrent ACI updates without
lost windows, and a multi-process subprocess test exercising both ticket races
and shared ACI windows. `helm lint --strict` and `helm template` render the
default and full-feature charts with the HPA, Postgres and ConfigMap database
URL; kubeconform validates all 19 rendered resources. `uv run pytest`
(1,120 passed, 14 skipped), `uv run ruff check .` and
`uv run ruff format --check .` pass.

**Alternatives.** Keeping the JSON file with file locks was rejected: it has no
transactional read-modify-write and breaks across nodes. A ReadWriteMany PVC
for SQLite was rejected: not portable across clusters and still single-writer.
SQLAlchemy Core over raw drivers was chosen because one schema and one row-lock
pattern cover both SQLite and Postgres with the drivers already in the lockfile.


## D90 — Live serving is guarded by API keys, per-client rate limits and a daily spend breaker (V2-06)

**Decided 2026-12-15.** `CDI_DEMO_MODE=live` now protects `/v1/extract` and
`/v1/review` before any provider call. `CDI_API_KEYS` (comma-separated, or a
single `CDI_API_KEY` fallback) is compared in constant time from `X-API-Key` or
`Authorization: Bearer`: a missing key is `401` with `WWW-Authenticate: ApiKey`,
a wrong key is `403`, and neither the configured key nor the presented one is
echoed in the response or logged. Public replay stays open when no keys are
configured because it cannot spend money; live mode without keys fails closed
at readiness and returns `503` on the protected routes instead of serving
unauthenticated.

**Rate limit and spend breaker.** A sliding window keyed by a truncated SHA-256
of the authenticated key (peer address only when auth is off in replay) returns
`429` with `Retry-After`; two keys have independent buckets. The hard daily EUR
cap (`CDI_DAILY_SPEND_CAP_EUR`, default 10 EUR, zero refuses all live calls)
reads known live EUR from the FE-08 `CallLedger.live_spend_eur()` and persists
only its UTC-day aggregate under `CDI_STATE_DIR/spend_state.json`. The breaker
checks before a request and wraps the client so a retry loop stops before the
next provider call once the cap is hit; the refusal is `503` with a pointer to
`CDI_DEMO_MODE=replay`, where cache hits remain free and never trip it. Cache
hits and unpriced calls contribute zero, following FE-08's known-only rule; a
call made after UTC midnight before the first check has no timestamp to separate
it from the previous day, so it stays in the prior baseline. Multi-worker
deployments need a shared spend store, the same single-writer limit as
`aci_state.json`.

**Verified.** `tests/test_serve.py` covers `401`/`403` on both protected
routes, Bearer auth, health staying open, fail-closed live mode without keys,
`429` with a second key unaffected, the spend-cap `503` before another provider
call, zero cap, restart persistence and replay staying available under a zero
cap, with secret keys absent from every response. `uv run pytest` (1125 passed,
14 skipped), `ruff check .` and `ruff format --check .` pass.


## D91 — Spanish AEMPS/CIMA medication lexicon and seeded prose renderer (V2-08)

**Decided 2026-12-15.** Post-v1 realism work maps Synthea's US English
medication product strings to Spanish generic names (AEMPS/CIMA naming style)
and adds a seeded free-prose paragraph style (`RenderStyle.PROSE`) alongside
the existing bullet templates. The default `render_document` stays the bullet
template so splits, Gate 1 and frozen benchmark predictions keep their
contract; `scripts/realism_gap.py` opts into prose by default, with
`--style template` preserving the legacy comparison.

**Why.** The post-fix realism table still had two structural artefacts that
were cheap to fix without PHI or real-text redistribution: 70.5% of synthetic
lines were bullets with no sentence punctuation, and 34.0 English pharmacy
terms per 1,000 leaked from `Amoxicillin 250 MG / Clavulanate ... Oral Tablet`
style names into Spanish notes. Translating medication display names follows
the same principle as D30's diagnosis display terms: the source record stays
canonical metadata, the rendered note prints a language-appropriate human
label. The prose style is deterministic from the existing render seed and
samples only scaffolding (prose leads, headings, section order), never field
values, so every span and critical-form check still holds.

**What changed.**

- `src/cdi/render/medications.py` maps English ingredient/brand aliases to
  Spanish generic names (combinations preserve source order, salts and US
  dosage forms are dropped); all 153 unique medication strings in the seeded
  620-patient corpus map, and an unknown string falls back unchanged rather
  than guessing.
- `render_document(..., style="prose")` writes title/patient/clinical sections
  as sentence-punctuated paragraphs with no bullets. `style` accepts
  `RenderStyle` or its string value; the existing default remains `template`.
- `src/cdi/eval/harness.py` scores a Spanish medication against the generic
  display when the variant's label span actually prints it, and keeps the raw
  source value for frozen legacy spans, so released benchmark metrics are
  unchanged.
- `scripts/realism_gap.py` defaults to prose, records `synthetic_style`, and
  keeps `--style template`; `data/realism-gap-metrics.json` and
  `docs/10-realism-gap.md` carry the new rerun.

**Result.** On the unchanged CodiEsp sample and corpus (seed 20260101):
bullet-list lines **70.5% → 0.0%** (CodiEsp 8.5%), English pharmacy terms
**34.0 → 0.0 per 1,000** (CodiEsp 0.0), sentence-ending punctuation **0.00 →
3.74 per 100 tokens** (CodiEsp 4.19), notes with a ≥40-token line **0% → 80%**
(CodiEsp 98%). Median note length is still **116** vs CodiEsp 334 (2.9×
shorter). Measurement tokens fall from 31.1 to 0.0 because the old count was
mostly strength text inside US product names, not clinical measurement prose;
the report says so rather than claiming an improvement. Label-masked negation
stays 0.0 per 1,000; raw text still counts 9.5 from the fixed diagnosis
labels. B0 dev Gate 1 is **clean 100.0% → degraded 80.1%, ΔF1 19.9 pp (95% CI
18.6–21.1)**, passing the ≥10 pp gate.

**Alternatives.** Keeping US drug strings and only changing the prose layout
was rejected because it left 34 per 1,000 English pharmacy terms; bundling
prose into the default split renderer was rejected because it would invalidate
frozen benchmark predictions and turn a surface-study change into a full
benchmark release; adding narrative negation/abbreviations was rejected as
FC-07's job through the degradation engine.

**Revisit.** If V2-10 measures prose-mode extraction/coding, evaluate it as its
own declared variant; do not pool its surface metrics with the bullet template
or treat prose skeleton text as real clinical narrative. Files:
`src/cdi/render/medications.py`, `src/cdi/render/templates.py`,
`src/cdi/eval/harness.py`, `scripts/realism_gap.py`,
`tests/test_medications.py`, `docs/10-realism-gap.md`,
`data/realism-gap-metrics.json`, `evals/gate/replay.lock`.


## D92 — Hybrid retrieval, official crosswalk and batched LLM candidate reranking break the lexical coding wall (V2-01)

**Decided 2026-12-15.** Post-v1 `V2-01` keeps the FR-14 extraction run and its
frozen lockfile untouched while adding five coding-stage pieces:

- `cdi.code.dense` + `cdi.code.hybrid` embed all 74,260 CIE-10-ES descriptions
  with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d,
  cached under gitignored `data/cache/coding-dense`) and fuse BM25 + dense by
  RRF (`k = 60`, lexical weight 0.8, depth 100). `HybridIndex.retrieve_contextual`
  retrieves bare mention and mention+sentence and deduplicates the union
  (20 per query, cap 40) as the reranker pool. `scripts/build_coding_embeddings.py`
  builds the matrix; `requirements-dense.txt` carries the optional `fastembed`
  stack without changing `pyproject.toml`/`uv.lock` (changing them would stale
  the FO-06 replay lock).
- `cdi.code.context_rerank` scores the top-20 candidates with a multilingual
  ONNX cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, Apache-2.0,
  INT8; optional fastembed backend BGE-reranker-v2-m3-int8) and adds a small
  z-scored additive signal (`0.01`) over the lexical reranker plus an
  IDF-weighted sentence-overlap bonus (`0.1`); pair scores cache in SQLite.
- `cdi.eval.codiesp_llm_rerank` adds the batched contextual LLM candidate
  reranker: one JSON-schema call per CodiEsp document (250 calls through
  `LiteLlmClient` + `CachedClient`/`ReplayCache` + `CallLedger`;
  `deepseek/deepseek-flash --reasoning off --workers 24 --max-tokens 8192`),
  passing each present mention, its surrounding sentence, and its
  context-expanded candidates (code + official Spanish description). Any
  non-null choice must be strictly in that mention's candidate list; out-of-list
  choices become `invalid_choice` and are never used. Artifacts are
  `rerank.json`, `manifest.json`, `costs.json`; replay hits are zero-cost rows.
- `cdi.code.crosswalk` + committed `src/cdi/code/cie10es-crosswalk.json`
  reverse the official Ministerio de Sanidad 2026 conversion workbook into
  1,726 retired codes → active successors with transitive chaining, prefix
  expansion and trailing-X fallback. `scripts/build_crosswalk.py --download`
  regenerates it with provenance and SHA-256.
- `cdi.eval.hybrid_coding` + `uv run eval codiesp-hybrid` score all stages on an
  existing CodiEsp run with paired document bootstrap CIs (2,000 resamples,
  seed `20260101`, 95 %) and report candidate-pool recall@20/@50 explicitly.
  The baseline reproduces FR-14 exactly (20.020 % micro F1).

**Candidate ceiling check.** Bare mention hybrid recall is 40.7 % @20 / 47.4 %
@50, below the reviewer's ~55 % target; mention+sentence recall is 51.3 % @20 /
58.0 % @50; the context-expanded union pool (20 per query, cap 40, mean 34.2
candidates) reaches **57.7 % @20** (union@50 63.8 %), so the LLM reranker is no
longer capped by the bare-mention pool. Gold membership uses the active 2026
crosswalk successors.

**Result (CodiEsp dev, 250 docs, 2,677 gold codes).** Crosswalk resolves
217/217 retired instances (130/130 retired codes), 100 % of the 8.1 pp vintage
gap. Exact micro F1: FR-14 baseline 20.0 % → baseline+crosswalk 21.4 % (+1.37 pp,
CI [+0.91, +1.87]) → hybrid+crosswalk 21.6 % (+1.59 pp, CI [+0.65, +2.52]) →
hybrid+crosswalk+ONNX 21.9 % (+1.85 pp, CI [+0.85, +2.83]) → **+ batched LLM
candidate reranker 38.1 % (+18.10 pp, 95 % CI [+16.06, +20.11], p(Δ≤0)=0.0000;
macro +16.16 pp, CI [+14.03, +18.25]; hierarchy ancestor +17.41 pp and 3-char
block +18.20 pp both exclude 0)**. Mention top-1 rises 20.2 % → 30.0 %;
precision 21.7 % → 56.6 %, recall 18.6 % → 28.7 % because the LLM abstains on
1,101/2,796 mentions (1,600 selected, 95 invalid choices rejected, 0 missing,
0 failed docs). Live ledger: 250 calls (221 live, 29 content-keyed cache hits),
2,614,219 prompt + 35,554 completion tokens, **EUR 0.372754** (slightly above
the rough EUR 0.20–0.30 estimate because the context-expanded pool averages
34.2 candidates); offline `--replay-only` produced 0 live calls and
byte-identical `rerank.json` + report bytes. Full table and caveats:
`docs/20-hybrid-codesp.md`.

**Why the LLM is a selector, not a generator.** The model never writes a free
code: it selects from the passed candidate list or abstains, and out-of-list
answers are rejected by validation. This keeps the official-table invariant
while adding Spanish clinical semantics that generic web embeddings lacked.
Pure ONNX cross-encoder reranking was measured worse than the lexical rules;
the offline cross-encoder stays a small additive signal so the contribution is
visible and the LLM stage remains independently replayable.

**Alternatives.** Editing `pyproject.toml`/`uv.lock` for the dense extra was
rejected because the replay lock hashes them and the FO-06 gate must stay
green; keeping the 2026 table as sole gold was rejected because the retired
vintage gap is 8.1 pp; hand-authoring a crosswalk from dev labels was rejected
in favour of the official conversion workbook; an unconstrained LLM code
generator or a second LLM query-expansion call was rejected in favour of one
validated candidate-selection call per document plus context-expanded union
retrieval.

**Verified.** `uv run pytest -q` (full suite; `tests/test_ci_gate.py` green),
`uv run ruff check .`, `uv run ruff format --check .`, live full-dev
`uv run eval codiesp-hybrid --llm-rerank`, and offline `--replay-only` replay
with 0 live calls and byte-identical `rerank.json` and report JSON/MD. Files:
`src/cdi/code/{dense,hybrid,context_rerank,crosswalk}.py`,
`src/cdi/code/cie10es-crosswalk.json`,
`src/cdi/eval/{hybrid_coding,codiesp_llm_rerank,cli,codiesp_llm}.py`,
`scripts/{build_crosswalk,build_coding_embeddings}.py`,
`tests/test_{code_crosswalk,code_dense_hybrid,context_rerank,hybrid_coding,codiesp_llm_rerank}.py`,
`docs/20-hybrid-codesp.md`, `requirements-dense.txt`.

**Revisit.** V2-03's calibrated coder can consume the LLM-selection margin,
candidate recall, cross-encoder score and abstention flag as features; V2-07
wires the hybrid coder into live `/v1/extract`. Before production, evaluate on
a mention-annotated real corpus (not oracle spans) and consider reducing the
mean 34.2-candidate prompt or batching across documents for cost.

## D93 — Domain-agnostic coder scorer replaces formatting cues with retrieval/rerank/semantic uncertainty (V2-03)

**Decided 2026-12-15.** `V2-03` adds `cdi.conformal.coder` and
`cdi.eval.coder_scorer` + `uv run eval codiesp-scorer`. The old
`calibrated-lr-v1` learned OCR/formatting cues that vanish on clean real prose
(synthetic OOF AUC 0.921 -> CodiEsp OOD 0.458, Brier 0.750). The replacement
buckets domain-agnostic uncertainty instead: hybrid retrieval top1-top2
relative margin and normalised top-k entropy, lexical reranker top1-top2
margin and entropy, mention-to-selected/top1-description dense cosine
similarity, LLM selection status/rank/offline-agreement, view consistency
across retrieval/rerank/LLM, and optional `llm_logprob` or N=2-3
`llm_self_consistency` (majority agreement helper + repeatable
`--consistency-run-dir`). It is an L2 logistic regression fitted out-of-fold
with 5 patient-grouped folds (seed `20260101`) on 3,360 mapped Spanish
synthetic calibration mentions from 247 patients, then applied zero-shot to
the 2,796 FR-14 CodiEsp dev mentions.

**Result.** Synthetic OOF AUC 0.872 / Brier 0.144 / log loss 0.428; zero-shot
CodiEsp OOD AUC **0.707** / Brier **0.202** offline and AUC **0.691** / Brier
**0.203** with the V2-01 LLM reranker. The OOD collapse is closed (+0.249 AUC
and -0.548 Brier vs FR-14 `calibrated-lr-v1`) on the same mentions; the lower
synthetic AUC than the old formatting score is intentional because no
formatting cues are learned.

**Honest limits.** The frozen single-sample rerank artifact leaves
`llm_logprob` and `llm_self_consistency` at `na` in the committed report;
`view_consistency` is populated and the N=2-3/logprob paths are implemented
and tested. Unmapped SNOMED concepts are excluded from synthetic training.
Full report and caveats: `docs/21-coder-scorer.md`.

**Verified.** `uv run eval codiesp-scorer` offline on calibration + CodiEsp
dev, `tests/test_coder_scorer.py`, full `pytest`, `ruff check` and
`ruff format --check`.

**Revisit.** V2-04 can recalibrate this scorer on CodiEsp train and add
per-stratum ACI; when a provider exposes token logprobs or a 2-3 sample rerank
run is cached, wire those signals through `consistency_from_artifacts` and
re-fit.


## D94 — `/v1/extract` codes Condition mentions with the hybrid CIE-10-ES stack and traces `code` (V2-07)

**Decided 2026-12-15.** Post-v1 `V2-07` wires the V2-01 coder into
`POST /v1/extract` and `POST /v1/extract/file`:

- `cdi.code.coder` adds `HybridCoder` / `MentionCoding`. For each present
  `Condition.code` mention it retrieves the contextual union from the hybrid
  BM25+dense index (or lexical `CodeIndex` when the optional dense stack/cache
  is unavailable), reranks with `CodeReranker` / an injected contextual
  reranker, and returns the top-`k` official candidates (default 5) beside the
  mention, occurrence index and surrounding sentence.
- `ExtractResponse.coding` returns `occurrence_index`, `mention`, `context`,
  ranked `candidates` (`rank`, `code`, `description`, `score`), `codes` and
  `top_code`; `trace_id` identifies the request trace. The terminology index
  is configured with `CDI_CODING_INDEX` (aliases `CDI_TERMINOLOGY_PATH`,
  `CDI_CODE_INDEX`; default `data/external/cie10es/cie10es-2026-index.json`).
  A missing artifact leaves extraction working with an empty `coding` list, and
  coding errors fail open with an error `code` span rather than a 5xx.
- Each API request opens a `TraceRecorder` (or reuses an externally activated
  one) around `document -> segment -> extract -> [retry ->] validate -> code`.
  With `LANGFUSE_*` keys the optional `LangfuseSink` mirrors every stage,
  including `SpanKind.CODE` as a plain span under the document root; locally
  the request trace is merged into `<CDI_STATE_DIR>/traces.json` with a
  `reconciliation` block proving calls/tokens/EUR agree with the request's
  FE-08 ledger slice. `SpanKind.CODE` stays usage-free; a replay request marks
  the whole trace `cache_hit`.
- `write_llm_run`/`run_extraction` accept an optional `coder` so offline eval
  runs emit the same `code` span in their reconciled `traces.json`; the frozen
  extraction run is unchanged when no coder is passed.

**Verified.** `tests/test_serve.py` (live coding response, retry hierarchy,
replay cache-hit trace, Langfuse sink mirror), `tests/test_code_coder.py`
(mention selection, lexical fallback, eval trace with coder and reconciliation)
and `tests/test_observe_trace.py` (code span parent/mirror) pass; full suite,
ruff check and format pass.


## D95 — CodiEsp-train recalibration, per-stratum ACI and reviewer-error bound (V2-04)

**Decided 2026-12-15.** `V2-04` closes the production OOD recovery loop:

- `cdi.eval.codiesp_recalibration` implements trigger-driven refit on 100–200
  labelled CodiEsp `train` notes (150 default, deterministic seed `20260101`,
  article-id disjointness from dev/test enforced). It fits the V2-03 coder
  scorer out-of-fold with patient-grouped folds, calibrates Mondrian CRC
  thresholds from those OOF scores, emits a pure-JSON `CoderScoreWeights`
  package plus provenance/trigger, SHA-256 seals it, registers it as an
  immutable `cdi-coder-scorer` version and promotes `@production` through the
  local MLflow Registry. `uv run eval codiesp-recalibrate` is the CLI.
- `cdi.conformal.aci.run_aci` now updates an independent `alpha_{t,g}` per
  Mondrian stratum (each with its own threshold refit), so a drifting stratum
  does not over-review healthy ones. `per_stratum=False` preserves the old
  single-budget loop for callers that need it.
- `calibrate`/`risk_controlled_threshold` accept `reviewer_error_rate` and fold
  expected errors on escalated fields into the finite-sample bound
  `(wrong_accepted + e_r * escalated + 1) / (n + 1) <= alpha`. ACI charges the
  same term in window loss and coverage. At `e_r = 0` the serialized
  `MondrianCalibration` is unchanged, keeping committed benchmark releases
  byte-identical.

**Result (offline CodiEsp dev, `--no-dense`).** Trigger fired on the 100 %
fail-safe review volume; 150 train notes yielded 1,113 rows, OOF AUC 0.864;
dev 1,723 mentions AUC 0.889. At alpha 0.10 the recalibrated policy reviews
49.0 % of mentions at 90.9 % coverage (high/critical 90.6 %, low/critical
93.2 %, both pass), and the dev Pareto curve reaches ≤2 % miss at 74.3 % review
(alpha 0.03). Full report and limits: `docs/22-codesp-recalibration.md`.

**Verified.** `uv run eval codiesp-recalibrate --no-dense` offline with a local
MLflow store (v1 registered/promoted), `tests/test_codiesp_recalibration.py`,
full `uv run pytest -q`, `uv run ruff check .` and `uv run ruff format --check .`.

**Revisit.** Supply an empirically audited clinical reviewer error rate when a
real review stream exists; evaluate the refit on the FR-14 LLM-extracted
mentions once a CodiEsp-train extraction run is cached; wire per-stratum
`alpha_{t,g}` into serving's `OnlineACI` when online multi-stratum budgets are
promoted.

## D96 — V2 beats V1 end to end on CodiEsp but still pays 71.6 % review to certify 91.4 % coverage (V2-10)

**Decided 2026-12-15.** Post-v1 `V2-10` runs one controlled V2 vs V1 comparison
on the same documents, with paired document bootstraps (2,000 resamples, seed
`20260101`, 95 %). V1 is the frozen FR-14 run
(`codiesp-dev-deepseek-flash-v1-replay`, 223/250 valid, BM25 + lexical +
`calibrated-lr-v1`). V2 is V2-02 partial grounding (250/250 valid) -> V2-01
hybrid BM25+dense RRF + official crosswalk + batched LLM candidate reranker ->
V2-03/V2-04 domain-agnostic coder scorer and Mondrian CRC, with the scorer
refit only on 150 CodiEsp `train` notes (article-id disjoint from dev/test).
`uv run eval head-to-head --replay-only` assembles the report from cached
artifacts and makes no provider call. Full report: `docs/23-head-to-head.md`;
figure: `docs/figures/codesp-pareto.svg`.

**Result — coding.** End-to-end exact micro F1 rises **20.0 % -> 40.8 %**
(+20.79 pp, 95 % CI [+18.82, +22.72], p(Delta<=0)=0.0000; macro +19.03 pp
[+16.78, +21.26]). Ancestor micro is +20.11 pp [+18.19, +22.04] and 3-char
micro +21.58 pp [+19.74, +23.47]; mention top-1 rises 20.2 % -> 29.5 %. Every
interval excludes zero.

**Result — OOD scorer.** V1 `calibrated-lr-v1` reproduces its collapse: AUC
**0.445**, Brier **0.755** on its own 2,796 mentions (the task brief's
`0.458 / 0.639` is not reproduced on this checkout). V2-03 zero-shot reaches
AUC **0.693** / Brier **0.202** (+0.248 AUC [+0.213, +0.282], -0.553 Brier
[-0.578, -0.526]); the V2-04 train refit reaches AUC **0.895** / Brier
**0.119** (+0.450 AUC [+0.422, +0.480], -0.636 Brier [-0.659, -0.611]). The
recalibrated model does not read dev/test labels. Because 1,371/3,184 (43.1 %)
V2 mentions are reranker abstentions (`selected_code=None`), `docs/23-head-to-head.md`
also reports coded-only (non-abstained, 1,813 rows, 48.2 % wrong) metrics:
V2-03 reaches AUC **0.648** / Brier **0.288** and V2-04 reaches AUC **0.730** /
Brier **0.209**, proving discrimination on emitted codes without the
deterministic abstention signal.

**Result — review policy.** V1's static synthetic thresholds review 0.1 % and
accept 79.76 % of mentions wrong (coverage 20.24 %); the fail-safe reference is
100.0 % review. V2 at alpha 0.10 reviews **71.6 %** at **8.57 %** critical miss
and **91.43 %** coverage; reaching the <=2 % target costs **89.0 %** review at
**1.92 %** miss (alpha 0.025). On the 1,813 coded mentions alone, the deployed
policy reviews **50.1 %** (auto-accepting 49.9 % at 69.8 % exact precision),
and coded-only Mondrian CRC (routing abstentions separately) achieves **91.29 %**
coverage at **63.3 %** review (`alpha=0.10`) and **1.38 %** miss at **89.6 %**
review (`alpha=0.025`). Reviewer-error sensitivity keeps coverage above
90 % at `e_r = 0.02` (90.99 %) and `e_r = 0.05` (90.82 %) only because review
volume also rises to 73.6 % / 78.6 %. Per-stratum V2 coverage passes both
populated critical strata (high/critical 91.3 %, low/critical 92.6 %); CodiEsp
has no non-critical gold, so those strata stay fail-safe.

**Result — ACI.** V1's single-budget loop needs five epochs for 98.4 % exact
long-run coverage at 87.0 % review; one epoch is 89.8 % and fails. V2's
per-stratum loop reaches 90.4 % exact long-run coverage at 70.8 % review in one
epoch and 90.4 % at 70.3 % in five; ancestor and 3-char pass in both. At one
epoch the high/critical stratum is 89.9 %, a 0.1 pp finite-sample near-miss, so
the strict stratum verdict is FAIL and the five-epoch run passes.

**Synthetic dev.** V1 Benchmark 1.0 B3 keeps clean 99.8 % macro F1 / 0.0 %
critical miss and degraded 79.9 % / 16.0 %; the V2 current policy on the same
template predictions lowers degraded critical miss to **1.7 %** at 40.8 %
review but covers 85.6 % versus 88.1 %, an honest trade. The V2-08 prose mirror
(clean, 400 documents) gets 99.9 % macro F1 / 0.0 % critical miss / 99.9 %
coverage at 3.0 % review. Cost per document: V1 CodiEsp extraction EUR 0.00066
(3,174 ms/doc) and rerank EUR 0.00149 (1,068 ms/doc); V2 extraction EUR 0.0000
(250/250 cache replay) and rerank EUR 0.00026 (38 live + 212 cache, 228 ms/doc);
synthetic V1 live EUR 0.00310/doc (16,855 ms/doc), V2 prose EUR 0.00122/doc
(4,658 ms/doc).

**Alternatives.** Pooling the CodiEsp lexical-oracle row with the end-to-end
headline was rejected: the task requires no oracle mentions. Reusing the
synthetic-fitted thresholds on real prose was rejected for the same reason
V2-04 exists: they collapse to 20.2 % coverage. Reporting only the <=2 % target
was rejected because 89.0 % review is the actual cost; the alpha 0.10 row is
shown beside it. Treating prose as another template surface was rejected
(D91): it is its own declared variant.

**Verified.** `uv run --no-sync eval head-to-head --resamples 2000 --replay-only`
(with `requirements-dense.txt` installed) wrote the report with 0 live calls;
the V2 train extraction/rerank and dev rerank are in the replay cache
(`data/cache/llm`), the dev V2 extraction is a 250/250 replay, and the prose
run is a 401-call cached run. Targeted `pytest` batches (409+ tests across
`head_to_head`, CLI, CodiEsp, conformal/Pareto, coding, harness, and golden;
full suite skipped locally to avoid OOM), `uv run ruff check .`, and
`uv run ruff format --check .` pass. Files:
`src/cdi/eval/head_to_head.py`, `src/cdi/eval/cli.py`,
`tests/test_head_to_head.py`, `docs/23-head-to-head.md`,
`docs/figures/codesp-pareto.svg`, `docs/13-codesp-ood.md`.

**Revisit.** High/critical ACI at one epoch misses by 0.1 pp; a longer stream or
a slightly lower `alpha` floor would fix the finite-sample verdict. With 70.5 %
raw error on all mentions (43.1 % abstentions), even an oracle scorer faces a
60.5 % review floor at `alpha=0.10` (68.5 % at `<=2 %` miss): further review
reduction requires higher end-to-end coding recall (`32.3 %` today) or routing
abstentions separately from coded-mention CRC. Measure degraded prose when a
cached run exists, and supply a measured clinical reviewer error rate.

## D97 — Freeze V2 after V2-10 audit and move to public v2.0 release (`V2-11`)

**Decided 2026-12-15.** Human Go/No-Go gate (`V2-11`) freezes the V2 pipeline
for `V2-12` (public v2.0 release + merge `v2 -> main`) and F5 paper drafting
(`FP-01..FP-07`). The V2-10 audit verified zero train/dev leakage (150 vs 250
disjoint articles), paired bootstrap gains excluding zero across all coding and
OOD-scorer rows, and added the coded-only (`1,813` non-abstained mentions)
AUC/Brier and Mondrian CRC decomposition offline (`--replay-only`, EUR 0.0000)
along with table-label fixes in `docs/23-head-to-head.md`. Further recall or
degraded-prose iterations are deferred post-v2.0 as diminishing-ROI scope.
