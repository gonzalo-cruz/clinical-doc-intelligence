# Local model baseline — 7B at 4-bit behind vLLM (FR-03)

**Task:** FR-03. **Measured:** 2026-12-13 on a Google Colab Pro Tesla T4
(15,360 MiB), vLLM 0.35.0, Qwen2.5-7B-Instruct-AWQ at 4 bits.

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
  not Spanish prose. FR-04 covers coverage and failures; FR-05 covers p95 and
  €/document.
- Quantization quality is not assumed: a 7B that cannot hold the schema is a
  result, and invalid documents are recorded, never dropped.
- The Colab GPU tier (T4, L4 or A100) changes tokens/s and load time; FR-05
  reports the card with the gap.
