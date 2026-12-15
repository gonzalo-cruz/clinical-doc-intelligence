# Hybrid CIE-10-ES coding on CodiEsp dev — V2-01

**Task:** V2-01. **Measured:** 2026-12-15. **Sample:** the same 250 CodiEsp dev
case reports and 2,796 present diagnosis mentions as FR-14
(`data/runs/codiesp-dev-deepseek-flash-v1-replay`); no extraction was re-run
and nothing was refitted. **Baseline:** FR-14 BM25 + lexical reranker,
**20.0 %** exact document-level micro F1.

## What changed

1. **Hybrid BM25 + dense retrieval** (`cdi.code.dense`, `cdi.code.hybrid`,
   `scripts/build_coding_embeddings.py`). All 74,260 CIE-10-ES descriptions
   are embedded once with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   (384-d, 109 MB cached matrix) and fused with BM25 by Reciprocal Rank Fusion
   (`k = 60`, lexical weight 0.8, per-retriever depth 100). The dense matrix
   cache is keyed by model and table digest; exact-code queries bypass fusion.
2. **Contextual top-20 reranker** (`cdi.code.context_rerank`). A multilingual
   cross-encoder (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, Apache-2.0,
   ONNX INT8, ~6 min for the full dev mention pool on CPU) scores the retrieved
   top-20. Its score enters as a small z-scored additive signal (`0.01`) over
   the lexical reranker, and the surrounding sentence contributes an
   IDF-weighted description-overlap bonus (`0.1`). Pair scores are cached in
   SQLite so reruns and ablations are free. A `fastembed` backend
   (`BAAI/bge-reranker-v2-m3-int8`) is also supported.
3. **2020 ↔ 2026 retired-code crosswalk** (`cdi.code.crosswalk`,
   `scripts/build_crosswalk.py`, committed `src/cdi/code/cie10es-crosswalk.json`).
   The official Ministerio de Sanidad 2026 conversion workbook is reversed into
   1,726 retired codes → active 2026 successors, with transitive chaining,
   prefix expansion for split codes (`C50.9` → `C50.911`…), and a trailing-X
   fallback (`T81.4XX` → `T81.40…`). On dev it resolves **217/217** retired
   instances (130/130 retired codes), recovering **100 % of the 8.1 pp vintage
   gap** (coverage 91.9 % → 100 %).

## Result — paired document bootstrap vs FR-14

2,000 document-level resamples, seed `20260101`, 95 % percentile interval.
The baseline reproduces FR-14 exactly (`20.020 %` micro F1, rounded `20.0 %`).

| Stage | Retriever | Reranker | Crosswalk | Mention top-1 | Micro P | Micro R | Micro F1 | Macro F1 |
|---|---|---|---|---:|---:|---:|---:|---:|
| baseline | BM25 | lexical | no | 20.2 % | 21.7 % | 18.6 % | **20.0 %** | 17.6 % |
| hybrid retrieval | BM25+dense RRF | lexical | no | 22.0 % | 20.7 % | 20.0 % | 20.4 % | 18.0 % |
| + crosswalk | BM25+dense RRF | lexical | yes | 22.0 % | 22.0 % | 21.3 % | 21.6 % | 19.3 % |
| **full** | BM25+dense RRF | contextual | yes | **22.3 %** | **22.2 %** | **21.5 %** | **21.9 %** | **19.6 %** |

| Stage | Scope / match | Baseline | Stage | Δ micro F1 (pp) | 95 % CI (pp) | p(Δ≤0) | Δ macro F1 (pp) | 95 % CI (pp) |
|---|---|---:|---:|---:|---|---:|---:|---|
| hybrid retrieval | all / exact | 20.0 % | 20.4 % | +0.34 | [−0.46, +1.16] | 0.2090 | +0.42 | [−0.52, +1.34] |
| + crosswalk | all / exact | 20.0 % | 21.6 % | +1.59 | [+0.65, +2.52] | 0.0005 | +1.70 | [+0.50, +2.94] |
| **full** | **all / exact** | **20.0 %** | **21.9 %** | **+1.85** | **[+0.85, +2.83]** | **0.0000** | **+2.00** | **[+0.78, +3.26]** |
| full | all / ancestor | 20.7 % | 21.9 % | +1.18 | [+0.31, +2.08] | 0.0045 | +1.34 | [+0.28, +2.38] |
| full | all / 3-char block | 23.9 % | 25.3 % | +1.46 | [+0.53, +2.34] | 0.0005 | +1.39 | [+0.33, +2.42] |
| full | ES2026-covered / exact | 20.9 % | 21.5 % | +0.57 | [−0.30, +1.44] | 0.1005 | +0.79 | [−0.20, +1.81] |

**Reading.** The crosswalk is the largest single contributor (+1.59 pp CI
excludes 0): retired 2020 gold codes become reachable by their active 2026
successors. Dense hybrid retrieval adds candidate recall and +1.8 pp mention
top-1 but alone is neutral on document F1 (+0.34 pp, CI includes 0). The
contextual signal adds +0.3 pp over hybrid+crosswalk by using the sentence
around each mention; its effect is modest because legal near-duplicate labels
are the hard part, not paraphrase recall.

## Honest findings and limits

- **Pure cross-encoder reranking is worse than the lexical reranker on this
  task.** Replacing lexical with BGE-reranker-v2-m3, mmarco-MiniLMv2 or
  Jina-reranker-v2 dropped full-dev/sample micro F1 substantially (e.g. 20 →
  14.6 % on the 20-doc slice for BGE pure). The coding-convention rules
  (generic-form preference, specificity penalty) are load-bearing, so the
  cross-encoder is used as a small additive signal, not as a replacement.
- **A full sentence in the cross-encoder query also hurt** (it pulls attention
  to other entities in the sentence). The sentence is therefore used through
  the explicit IDF-weighted context-overlap bonus; the cross-encoder pair is
  mention vs label. Both choices are measured, not assumed.
- **The extraction is unchanged:** the same 27/250 failed documents from FR-14
  still contribute zero predictions; this is a coding-stage gain, not an
  end-to-end extraction improvement.
- **Same dev split, no new holdout.** Weights were chosen from small dev
  ablations and reported as a dev measurement; no CodiEsp test numbers were
  read for V2-01. The crosswalk artifact is derived only from the official
  conversion workbook, not from dev labels.
- **Model cache is not committed.** Dense and cross-encoder models download
  once into gitignored `data/cache/`; the committed crosswalk artifact is a
  100 KB code-only JSON with provenance and SHA-256.

## Reproduce

```bash
# Optional dense dependencies (does not change the frozen extraction lock)
uv pip install -r requirements-dense.txt
uv run python scripts/build_coding_index.py --download
uv run python scripts/build_coding_embeddings.py
uv run python scripts/build_crosswalk.py --download

# Offline ablation on the FR-14 CodiEsp dev extraction run (0 LLM calls)
uv run eval codiesp-hybrid --split dev \
  --from-run data/runs/codiesp-dev-deepseek-flash-v1-replay \
  --lexical-weight 0.8 --resamples 2000 \
  --out data/reports/codiesp-hybrid-dev
```

The cross-encoder downloads lazily through `huggingface_hub` into
`data/cache/coding-models`; the first full run is dominated by the ONNX rerank
(~6 min on 10 CPU threads) and subsequent runs hit the SQLite score cache.
