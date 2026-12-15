# Local model baseline — 7B at 4-bit behind vLLM (FR-03/FR-04)

**Task:** FR-03, extended by FR-04. **Measured:** 2026-12-13 on a Google Colab
Pro Tesla T4 (15,360 MiB), vLLM 0.35.0, Qwen2.5-7B-Instruct-AWQ at 4 bits.

This document proves one self-hostable model can load and run one document
through the project's real prompt and schema, and records the hardware facts
the claim needs: GPU, VRAM, quantization, context and tokens per second. It is
**not** a quality result. FR-04 runs the full dev split on the same prompt and
schema; FR-05 reports the local-vs-frontier gap. Colab is not on-premise: the
claim is *self-hostable on commodity hardware*, and the report names the card.

## Model and runtime

| Field | Value |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct-AWQ` |
| Parameters | 7.6B (7B class, inside the 7–13B band) |
| Quantization | 4-bit AWQ, group size 128 |
| Weights on disk | ~4.5 GB |
| Serving | vLLM OpenAI-compatible server (`hosted_vllm/` in LiteLLM) |
| Context | 8,192 tokens |
| Batch | 1 (one document per request) |
| Guided decoding | `portable_json_schema()` — standard JSON Schema draft-07 |
| Client | `PortableSchemaClient` over `LiteLlmClient` |
| Hardware | Google Colab Pro, Tesla T4 15,360 MiB, driver 580.82.07 |

**Why this model.** 7B is the low end of the task's band and fits a 16 GB T4
after KV cache; a 13–14B at 4-bit uses 8–9 GB for weights and leaves no room on
that card. AWQ is GPU-oriented and vLLM serves it natively. Qwen2.5-7B-Instruct
is Apache-2.0, strong in Spanish and commonly used for strict JSON output.
llama.cpp/GGUF was rejected for the baseline because vLLM is the serving path
the project documents and both FR-04 and the frontier run need the same
OpenAI-compatible contract.

## Schema dialect

`extraction_json_schema()` marks nullable fields with OpenAPI's
`nullable: true`, which Gemini accepts. vLLM's guided decoder targets JSON
Schema draft-07; an unknown keyword is ignored, which would make nullable
fields required strings and forbid `null` for absent rows. The local client
therefore sends `portable_json_schema()`: the same paths, enums and required
list with `type: ["string", "null"]`. Hosted runs are untouched. The conversion
lives in `cdi.eval.local_model`, not `cdi.extract`, because the FO-06 replay
lock hashes the extraction package: a self-hosted-only dialect must not declare
the frozen benchmark stale.

## How to run it

The notebook `notebooks/fr03_local_model_colab.ipynb` is the Colab path. It
unpacks a zip of the working tree (the repo is private and this work is
uncommitted), installs the repo and vLLM, downloads the AWQ weights, starts the
server, times the load, runs one fixture document, and prints a JSON report to
paste back.

The same measurement without Colab:

```bash
HOSTED_VLLM_API_BASE=http://127.0.0.1:8000/v1 \
HOSTED_VLLM_API_KEY=local \
uv run python scripts/local_model_setup.py \
    --model hosted_vllm/qwen2.5-7b-instruct-awq \
    --quant "awq-4bit (group 128)" \
    --context 8192 \
    --gpu-memory-utilization 0.90 \
    --load-seconds 95
```

The document is the first note in the committed `evals/replay/fixture.json`
(English), so the check needs neither the synthetic corpus nor the external
data. A warm-up call pays grammar compilation and CUDA graph capture once and
is excluded from the measured window; `--no-warmup` disables it.

## Split run (FR-04)

FR-04 runs the same extraction contract as the frontier run over the 400-note
dev split: 800 document variants (clean + degraded), the v1 prompt and flat
schema, and the same two-retry correction cap as
`llm-dev-deepseek-flash-v1`. Only the model changes. The run reuses the normal
eval CLI, so its layout and reports are the ones the harness already scores:

```bash
HOSTED_VLLM_API_BASE=http://127.0.0.1:8000/v1 \
HOSTED_VLLM_API_KEY=local \
uv run eval extract \
    --split-dir data/splits/dev \
    --model hosted_vllm/qwen2.5-7b-instruct-awq \
    --run-id llm-dev-qwen2.5-7b-instruct-awq \
    --local-schema --no-cache --workers 8 --timeout 600 \
    --min-valid-rate 0
```

- `--local-schema` wraps the client in `PortableSchemaClient`, so vLLM gets the
  draft-07 dialect; the frontier path is untouched.
- `--timeout 600` because the client's 90 s default is shorter than one local
  call (FR-03 measured 105 s).
- `--no-cache` because these calls are local and have no replay entries; the
  cache would only add a key layer.
- `--workers 8` lets vLLM batch eight requests. The FR-03 KV cache held about
  13 concurrent 8k requests, so this fits a 16 GB card.
- `--min-valid-rate 0` keeps a weak extraction rate from turning data collection
  into a non-zero exit. A document that fails is still written to
  `schema_validity.json` and `corrections.json`; it is never dropped.

The Colab path is `notebooks/fr04_local_run_colab.ipynb`. It starts the server,
smoke-runs two documents, runs the split, verifies acceptance and downloads the
run. On an A100 expect roughly 40–60 minutes for the ~2.15 M completion tokens
the frontier run used; an L4 is roughly 2–3 h.

Acceptance is checked, not asserted. `scripts/verify_local_run.py` reconciles
the split manifest with the run:

```bash
uv run python scripts/verify_local_run.py \
    --split-dir data/splits/dev \
    --run-dir data/runs/llm-dev-qwen2.5-7b-instruct-awq \
    --frontier-run data/runs/llm-dev-deepseek-flash-v1 \
    --out data/runs/llm-dev-qwen2.5-7b-instruct-awq/coverage.json
```

It exits non-zero when any expected variant is missing, unknown to the split,
or both predicted and failed; it also fails when split, variants,
`prompt_version`, `extractor` or `max_retries` differ from the frontier
manifest. The model id is the only field allowed to differ. FR-05 reports the
local-vs-frontier numbers after this run completes.

**FR-04 result (2026-12-14, A100 40 GB).** The run completed with
`coverage.complete: true`: 432 of 800 variants were valid (54.0%), 368 were
recorded as failures, and there were no missing, unknown or overlapping
variants. The split, variants, prompt version, extractor and retry cap matched
`llm-dev-deepseek-flash-v1`, whose comparison point is 757/800 (94.6%). That is
a 40.6 pp validity gap before field-level analysis; FR-05 reports where it comes
from by field and degradation class.

## Local vs frontier (FR-05)

The FR-05 report is generated from the two run directories and the recorded
hardware profile, with no provider calls:

```bash
uv run eval local-compare \
    --split-dir data/splits/dev \
    --local-run data/runs/llm-dev-qwen2.5-7b-instruct-awq \
    --frontier-run data/runs/llm-dev-deepseek-flash-v1 \
    --hardware evals/local-run/fr04-hardware.json \
    --out data/reports/local-vs-frontier
```

It writes `local_vs_frontier.json` and `local_vs_frontier.md`. The command
re-checks FR-04's contract and coverage before reporting: both runs cover
800/800 variants, and split, variants, prompt `v1`, extractor `llm-v0`,
`max_retries=2` and `self_correction=on` match. The model is the only difference.

| Item | Local (7B AWQ) | Frontier (`deepseek/deepseek-flash`) |
|---|---|---|
| Schema-valid variants | 432/800 (54.0%) — 303 clean, 129 degraded | 757/800 (94.6%) — 400 clean, 357 degraded |
| Clean / degraded macro F1 | 59.6% / 23.5% | 99.8% / 79.9% |
| Clean / degraded critical miss | 61.7% / 94.0% | 0.0% / 36.1% |
| Total cost | €0.9345 (amortised GPU) | €1.2411 (provider ledger) |
| € / document | €0.00117 | €0.00155 |
| p50 document latency (live) | 34.78 s | 7.80 s |
| p95 document latency (live) | 98.20 s | 22.93 s |
| p95 provider call latency (live) | 48.48 s | 14.18 s |
| Output tokens/s (live calls) | 113.9 | 319.0 |
| Completion tokens | 4,008,374 | 2,150,394 |
| Calls (live / cache hits / failed) | 1597 (1597 / 0 / 35) | 1069 (985 / 84 / 0) |
| Retry calls | 797 | 269 |
| Run wall time | 2242.70 s (37.4 min) | 235.04 s (3.9 min) |

Hardware profile (`evals/local-run/fr04-hardware.json`): NVIDIA A100 (40 GB,
Colab Pro), 4-bit AWQ group size 128, context 8192, concurrency 8, total VRAM
40,960 MiB, peak/pool VRAM 12,288 MiB at `gpu_memory_utilization=0.30` (a vLLM
pool ceiling, not a sampled minimum; the driver string was not saved).

**Cost assumption.** Local €/document is amortised GPU wall time at a stated
**€1.50/h**: 2242.70 s / 3600 × 1.50 = €0.9345 over 800 attempted documents.
It excludes model load/server startup, electricity and hardware purchase, and
Colab Pro is not on-premise. Frontier €/document is the provider ledger
(€1.2411, retries and failed calls included, cache hits zero) over 800
documents. The break-even rate is about €1.99/h: above that the self-hosted
run is more expensive per document on this card, before review costs. Override
the assumption with `--gpu-eur-per-hour`; the report stamps the rate it used.

**Where the gap comes from.** The local run's failures are dominated by
grounding (164 of 368: 52 clean + 112 degraded) and negated fields without a
value (87), then context-window failures (35), invalid JSON (44) and canonical
timing/dose validation (11). Frontier failures are 43 total, 26 grounding,
13 missing patient name, 3 invalid dates and 1 malformed JSON. By degradation
class the local valid rate is lowest on `lexical` (19.1%), `encoding` (20.4%)
and `negation` (25.6%), against 82.3–89.3% frontier; the field table in the
report shows the largest degraded F1 gaps on
`MedicationRequest.dosageInstruction.doseAndRate.doseQuantity`
(3.3% vs 76.0%), `Condition.code` (10.1% vs 63.2%) and
`AllergyIntolerance.code` (12.4% vs 76.9%). Classes overlap, so class rows are
not mutually exclusive.

**Reading.** The 7B does not reach the frontier's error budget at any review
volume: it misses 61.7% of critical fields even on clean notes, before
degradation. That is the FR-05 gap, not a parity claim; the next point on the
curve is a 13–14B at 4-bit, not a better prompt for the 7B.

## Reading the numbers

- **Peak VRAM is a pool ceiling.** vLLM reserves
  `--gpu-memory-utilization × total` before serving (0.90 on the 16 GB T4 run;
  the notebook's 40 GB A100 default is 0.30), so the peak is roughly the
  reservation, not the model's minimum. The report keeps the total and the
  utilization fraction, and the notebook prints the weights-on-disk size and
  vLLM's KV-cache lines. To claim a smaller footprint, lower the utilization
  and rerun; do not quote the pool as a requirement.
- **Output tokens/s uses the provider call**, not the whole document path:
  `completion_tokens / call_seconds` from the run ledger. vLLM's
  `avg_generation_throughput_toks_per_s` is recorded separately as its own
  lifetime average.
- **One request, batch 1, 8k context.** A throughput number without those
  three facts is not comparable.

## Results

One document (`syn-en-0090bac5900580ef`, English fixture note), batch 1, on
the card Colab actually allocated — a T4, not the requested A100.

| Item | Value |
|---|---|
| Run date | 2026-12-13 |
| GPU / driver | Tesla T4, 15,360 MiB, driver 580.82.07 |
| Total VRAM | 15,360 MiB |
| Peak VRAM (pool at 0.90) | 12,683 MiB |
| Quantization | 4-bit AWQ, group 128 |
| Context / batch | 8192 / 1 |
| Weights on disk | 5.58 GB (model dir, tokenizer included) |
| Model load seconds | 176.2 total; 24.3 s weight load, 5.28 GiB |
| KV cache | 6.54 GiB, 112,640 tokens (13.75× concurrency at 8k) |
| Prompt / completion tokens | 1,246 / 3,530 |
| Output tokens/s (call) | 33.6 (105.0 s wall for the call) |
| Total tokens/s (call) | 45.5 |
| vLLM decode tokens/s | not available (`/metrics` gauge null) |
| Extraction valid / fields | false / 0 |

The call completed and the model produced 3,530 tokens in 105.0 s (33.6 output
tokens/s). The extraction was then rejected by the mandatory verbatim
grounding guard on field 12 (`Condition.code`): the 7B's quote for one
diagnosis is not present in the note. That is a result about the model, not a
setup failure — a frontier model can paraphrase a term the same way, and the
guard exists to catch it. FR-04 measures how often this happens across the dev
split and how much the bounded retry loop recovers; FR-03 only establishes
that the 7B loads and runs the real prompt and schema.

The server's Prometheus gauge was not reachable from the measurement script, so
`server_generation_tokens_per_second` stayed null; the rate above is the run
ledger's call time, not a server estimate. The peak is the 0.90 vLLM pool
(12,683 MiB); the sampler's post-load baseline already sat at that value, so
the call added no measurable VRAM. The weights are 5.28 GiB in vLLM's log and
5.58 GB on disk; the 6.54 GiB KV cache is the rest of the reservation.

## Limits

- One document on an English fixture note, not the 400-document dev split and
  not Spanish prose. FR-04 covers coverage and failures; FR-05 covers the
  split-level cost, latency and field gap above.
- Quantization quality is not assumed: a 7B that cannot hold the schema is a
  result, and invalid documents are recorded, never dropped.
- The Colab GPU tier (T4, L4 or A100) changes tokens/s and load time; FR-05
  reports the card with the gap.
