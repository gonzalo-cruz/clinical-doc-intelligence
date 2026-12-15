# CodiEsp hybrid CIE-10-ES coding — V2-01

**Task:** V2-01. **Measured:** 2026-12-15. **Sample:** the same 250 CodiEsp dev
case reports and 2,796 present diagnosis mentions as FR-14
(`data/runs/codiesp-dev-deepseek-flash-v1-replay`); extraction and calibration
were not refitted. **Baseline:** FR-14 BM25 + lexical reranker, **20.0 %**
exact document-level micro F1.

## Components

1. **Hybrid BM25 + dense retrieval** (`cdi.code.dense`, `cdi.code.hybrid`,
   `scripts/build_coding_embeddings.py`). All 74,260 CIE-10-ES descriptions
   are embedded once with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   (384-d; 109 MB cached matrix) and fused with BM25 by Reciprocal Rank Fusion
   (`k = 60`, lexical weight 0.8, depth 100). Exact-code queries bypass fusion.
2. **Context-expanded candidate retrieval** (`HybridIndex.retrieve_contextual`).
   Each mention is retrieved twice — bare mention and mention + surrounding
   sentence — and the deduplicated union (20 per query, capped at 40) is the
   reranker pool. This breaks the candidate-recall ceiling below before any
   reranker runs.
3. **Offline contextual cross-encoder signal** (`cdi.code.context_rerank`).
   A multilingual ONNX cross-encoder
   (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, Apache-2.0) scores the top-20
   pool; its z-scored score enters as a small additive signal (`0.01`) over the
   lexical reranker plus an IDF-weighted surrounding-sentence overlap bonus
   (`0.1`). Pair scores cache in SQLite.
4. **Batched contextual LLM candidate reranker** (`cdi.eval.codiesp_llm_rerank`).
   One JSON-schema call per document (250 calls through `LiteLlmClient` +
   `CachedClient`/`ReplayCache` + `CallLedger`; `deepseek/deepseek-flash`,
   `--reasoning off`, `--workers 24`, `--max-tokens 8192`). The call receives
   every extracted present mention, its surrounding sentence and its
   context-expanded candidate list (code + official Spanish description), and
   must select one code strictly from that list, or null/NONE to abstain.
   Out-of-list choices are rejected (`invalid_choice`, never used), missing
   selections are recorded, and each call is one ledger row with replayable
   provider bytes. Run artifact: `rerank.json`, `manifest.json`, `costs.json`
   under `data/runs/`.
5. **2020 ↔ 2026 retired-code crosswalk** (`cdi.code.crosswalk`,
   `scripts/build_crosswalk.py`, committed `src/cdi/code/cie10es-crosswalk.json`).
   Reversed official Ministerio de Sanidad 2026 conversion workbook: 1,726
   retired codes → active successors with transitive chaining, prefix expansion
   (`C50.9` → `C50.911`…) and trailing-X fallback (`T81.4XX` → `T81.40…`).
   On dev resolves **217/217** retired instances (130/130 retired codes), 100 %
   of the 8.1 pp vintage gap (coverage 91.9 % → 100 %).

## Candidate-pool recall (the ceiling before the LLM)

Gold membership is checked against the active 2026 equivalents of every
document gold code (via the crosswalk); 2,796 mentions. The LLM cannot select a
code outside its candidate list, so these numbers bound the reranker.

| Query mode | Recall@20 | Recall@50 |
|---|---:|---:|
| Mention only (hybrid BM25+dense) | 40.7 % | 47.4 % |
| Mention + surrounding sentence | 51.3 % | 58.0 % |
| Union — actual LLM candidate pool (20 per query, cap 40; mean 34.2 candidates) | **57.7 %** | **63.8 %** |

The bare-mention recall@20 is **40.7 %**, below the reviewer's ~55 % ceiling
check. Retrieving the surrounding-sentence query and giving the union pool to
the one-call LLM reranker raises candidate recall to **57.7 %** at the actual
pool (and 63.8 % at the union of top-50 lists), beyond the ~55 % target while
keeping a bounded ≤40-candidate prompt.

## Results — paired document bootstrap vs FR-14

2,000 document-level resamples, seed `20260101`, 95 % percentile intervals. The
baseline reproduces FR-14 exactly (`20.020 %` micro F1, rounded `20.0 %`).

| Stage | Retriever | Reranker | Crosswalk | Mention top-1 | Micro P | Micro R | Micro F1 | Macro F1 |
|---|---|---|---|---:|---:|---:|---:|---:|
| baseline | BM25 | lexical | no | 20.2 % | 21.7 % | 18.6 % | **20.0 %** | 17.6 % |
| baseline + crosswalk | BM25 | lexical | yes | 20.2 % | 23.2 % | 19.9 % | 21.4 % | 19.0 % |
| hybrid retrieval | BM25+dense RRF | lexical | no | 22.0 % | 20.7 % | 20.0 % | 20.4 % | 18.0 % |
| hybrid + crosswalk | BM25+dense RRF | lexical | yes | 22.0 % | 22.0 % | 21.3 % | 21.6 % | 19.3 % |
| hybrid + ONNX context | BM25+dense RRF | contextual CE | yes | 22.3 % | 22.2 % | 21.5 % | 21.9 % | 19.6 % |
| **+ batched LLM top-K** | BM25+dense RRF | **LLM contextual** | yes | **30.0 %** | **56.6 %** | **28.7 %** | **38.1 %** | **33.8 %** |

### Paired bootstrap deltas vs FR-14 baseline

| Stage | Scope / match | Baseline micro F1 | Stage micro F1 | Δ micro F1 (pp) | 95 % CI (pp) | p(Δ≤0) | Δ macro F1 (pp) | 95 % CI (pp) |
|---|---|---:|---:|---:|---|---:|---:|---|
| baseline + crosswalk | all / exact | 20.0 % | 21.4 % | +1.37 | [+0.91, +1.87] | 0.0000 | +1.34 | [+0.69, +2.32] |
| hybrid retrieval | all / exact | 20.0 % | 20.4 % | +0.34 | [−0.46, +1.16] | 0.2090 | +0.42 | [−0.52, +1.34] |
| hybrid + crosswalk | all / exact | 20.0 % | 21.6 % | +1.59 | [+0.65, +2.52] | 0.0005 | +1.70 | [+0.50, +2.94] |
| hybrid + ONNX context | all / exact | 20.0 % | 21.9 % | +1.85 | [+0.85, +2.83] | 0.0000 | +2.00 | [+0.78, +3.26] |
| **+ batched LLM** | **all / exact** | **20.0 %** | **38.1 %** | **+18.10** | **[+16.06, +20.11]** | **0.0000** | **+16.16** | **[+14.03, +18.25]** |
| + batched LLM | all / ancestor | 20.7 % | 38.1 % | +17.41 | [+15.42, +19.31] | 0.0000 | +15.49 | [+13.45, +17.52] |
| + batched LLM | all / 3-char block | 23.9 % | 42.1 % | +18.20 | [+16.36, +20.08] | 0.0000 | +16.53 | [+14.55, +18.53] |
| + batched LLM | ES2026-covered / exact | 20.9 % | 37.2 % | +16.26 | [+14.31, +18.16] | 0.0000 | +14.17 | [+12.06, +16.35] |

**Reading.** Crosswalk alone recovers +1.37 pp (+0.91…+1.87) and hybrid + ONNX
reaches +1.85 pp (+0.85…+2.83), while the batched contextual LLM selection adds
**+16.25 pp** over the offline row, reaching **38.1 % exact micro F1**
(95 % CI +16.06…+20.11 vs FR-14 baseline; p(Δ≤0)=0.0000). Precision jumps to
56.6 % because the LLM abstains on non-codable/uncertain mentions (1,101
null/NONE selections; 1,600/2,796 selected) and 95 out-of-list choices (3.4 %)
are rejected by validation rather than used.

### LLM run accounting

| Quantity | Value |
|---|---:|
| Documents / ledger calls | 250 / 250 (one call per document) |
| Live calls / cache hits | 221 / 29 (content-keyed cache; 27 failed FR-14 docs share empty payloads) |
| Selected / null / invalid / missing | 1,600 / 1,101 / 95 / 0 |
| Failed documents | 0 |
| Prompt / completion / total tokens (live) | 2,614,219 / 35,554 / 2,649,773 |
| Live cost (pinned ledger rate) | **EUR 0.3728** |
| Offline `--replay-only` | **0 live calls**, **EUR 0.0000**, byte-identical `rerank.json`, report JSON/MD |

The live cost is slightly above the reviewer's rough EUR 0.20–0.30 estimate
because the context-expanded pool averages 34.2 candidates per mention; the
exact ledger is `data/runs/codiesp-rerank-dev-deepseek-flash-v1/costs.json`.

## Honest findings and limits

- **Pure cross-encoder reranking is worse than the lexical rules on this task.**
  BGE-reranker-v2-m3, mmarco-MiniLMv2 and Jina-reranker-v2 alone dropped
  sample/dev micro F1 sharply (e.g. BGE pure on 20 docs: 20.0 → 14.6 %); the
  coding-generic/form rules are load-bearing, so the ONNX model stays a small
  additive signal and the LLM receives the candidate list to *select*, not to
  write a code from memory.
- **A full sentence in the cross-encoder query hurt**; the sentence enters via
  candidate retrieval and the explicit IDF overlap bonus in the offline row,
  and is passed directly to the LLM reranker.
- **The extraction is unchanged:** the same 27/250 failed FR-14 documents
  still yield no predictions. The gain is in the coding stage, not extraction.
- **The LLM abstains and is validated:** every non-null answer must be strictly
  in that mention's candidate list; 95 out-of-list answers were rejected, not
  coerced. Missing answers would be reported as `missing` (0 here).
- **Same dev split, no new holdout.** Weights were chosen from dev ablations and
  reported as a dev measurement; no CodiEsp test numbers were read for V2-01.
  The crosswalk artifact derives only from the official conversion workbook.
- **Caches/models are gitignored.** Dense matrices, ONNX models, SQLite score
  cache and the replay cache stay under `data/cache/` (no real-text responses
  are committed); the compact crosswalk JSON (103 KB) is committed with
  provenance and SHA-256.

## Reproduce

```bash
# Dense optional dependencies do not alter the frozen extraction lockfile.
uv pip install -r requirements-dense.txt
uv run python scripts/build_coding_index.py --download
uv run python scripts/build_coding_embeddings.py
uv run python scripts/build_crosswalk.py --download

# Live dev run: offline stages + one batched LLM rerank call per document
uv run eval codiesp-hybrid --split dev \
  --from-run data/runs/codiesp-dev-deepseek-flash-v1-replay \
  --llm-rerank --llm-workers 24 --llm-run-dir data/runs/codiesp-rerank-dev-deepseek-flash-v1 \
  --lexical-weight 0.8 --resamples 2000 \
  --out data/reports/codiesp-hybrid-dev

# Offline replay: zero live calls and byte-identical predictions/report
uv run eval codiesp-hybrid --split dev \
  --from-run data/runs/codiesp-dev-deepseek-flash-v1-replay \
  --replay-only --llm-cache-dir data/cache/llm \
  --llm-run-dir data/runs/codiesp-rerank-dev-deepseek-flash-v1-replay \
  --lexical-weight 0.8 --resamples 2000 \
  --out data/reports/codiesp-hybrid-dev-replay
cmp data/runs/codiesp-rerank-dev-deepseek-flash-v1/rerank.json \
    data/runs/codiesp-rerank-dev-deepseek-flash-v1-replay/rerank.json
```

Replay verification on this checkout: live and replay `rerank.json` and report
JSON compare byte-identical; replay `costs.json` records 250 cache hits and 0
live calls.
