# Resources

A short, curated list — not a link dump. Pick one per topic and finish it.
Links verified at time of writing.

## Start here (one book, one course)

- **AI Engineering** — Chip Huyen (O'Reilly). The best single overview of the
  discipline: evaluation, RAG, agents, finetuning, production. <https://huyenchip.com/books/>
- **Hugging Face LLM Course** — free, hands-on, transformers + LLM basics. <https://github.com/huggingface/course>
- **DeepLearning.AI short courses** — 1–2 h each, good for RAG/agents/evals foundations. <https://www.deeplearning.ai/short-courses/>

## LLM apps + RAG

- Structured output: OpenAI guide (concepts transfer to any provider). <https://platform.openai.com/docs/guides/structured-outputs>
- LiteLLM — one interface for every provider (Gemini, Groq, Ollama, …). <https://github.com/BerriAI/litellm>
- LlamaIndex / LangChain — RAG building blocks; learn the concepts, don't marry the framework. <https://docs.llamaindex.ai> · <https://python.langchain.com>
- Vector stores: pgvector (Postgres, simplest) or Qdrant. <https://github.com/pgvector/pgvector> · <https://qdrant.tech>

## Evaluation

- **promptfoo** — config-driven eval + CI, ideal for the eval gate. <https://github.com/promptfoo/promptfoo>
- **Ragas** — retrieval + generation metrics for RAG. <https://github.com/explodinggradients/ragas>
- **DeepEval** — pytest-style LLM assertions. <https://github.com/confident-ai/deepeval>
- For this project, the core metric is custom **field-level F1** — write it yourself; it's ~50 lines.

## Agents

- ReAct + tool use: covered in the vault (`agentic-coding`, `options-and-tradeoffs` notes on agents/RAG).
- MCP — relevant to the harness you already use; good to understand tool protocols.
- Guardrails + the self-correction loop are the parts interviewers probe.

## Production / MLOps / observability

- **Langfuse** — LLM tracing, cost, evals. <https://github.com/langfuse/langfuse>
- **MLflow** — experiment tracking (you already use it at Repsol). <https://mlflow.org>
- **FastAPI** — the service. <https://fastapi.tiangolo.com>
- **Pydantic** — schemas + validation. <https://docs.pydantic.dev>
- **uv** — packaging/env. <https://github.com/astral-sh/uv>

## Healthcare data + FHIR

- **HL7 FHIR spec (R4/R5)** — the source of truth. <https://www.hl7.org/fhir/>
- **HAPI FHIR** — Java server + validator. <https://github.com/hapifhir/hapi-fhir>
- **Medplum** — open-source FHIR server (TS). <https://github.com/medplum/medplum>
- **fhir.resources** — Pydantic FHIR models for Python. <https://github.com/nazrulworld/fhir.resources>
- **Synthea** — synthetic patients + FHIR bundles. <https://github.com/synthetichealth/synthea>
- Terminology: SNOMED CT, LOINC, ICD-10; Spanish variant **CIE-10-ES**.
- Compliance background: HIPAA, GDPR, **EHDS**, **EU AI Act** (high-risk AI).

## Model access

- Gemini API (free tier): <https://ai.google.dev/gemini-api/docs>
- Groq (fast, free tier): <https://console.groq.com/docs>
- Ollama (local fallback): <https://github.com/ollama/ollama>

## Interview prep

- Use the vault: [[System Design for ML]], [[ML Engineer Interview Prep]],
  [[Behavioral Interview — STAR]], [[RAG Architectures]], [[LLM Evaluation]].
- The project *is* the story: be able to explain every metric and trade-off.
