# Domain-agnostic coder scorer — V2-03

**Task:** V2-03. **Measured:** 2026-12-15. **Sample:** the FR-14 CodiEsp dev run
(`data/runs/codiesp-dev-deepseek-flash-v1-replay`, 250 cases / 2,796 present
diagnosis mentions) and the frozen synthetic `calibration` run
(`llm-calibration-deepseek-flash-v1`, 600 documents, Spanish mapped present
`Condition.code` mentions). The scorer is fitted out-of-fold on synthetic
patients only and applied zero-shot to CodiEsp; no real-text label enters the
fit or fold assignment.

## Why the old scorer collapsed

`calibrated-lr-v1` learned OCR/formatting cues from synthetic notes. On clean
UTF-8 CodiEsp prose those cues are absent while coding errors are lexical
retrieval misses, so its synthetic OOF AUC of 0.921 collapsed to 0.458 (0.447
on the V2-02 re-measurement) with Brier 0.750. The replacement scorer
(`cdi.conformal.coder`) uses uncertainty signals that exist in both domains:

| Feature | Definition |
|---|---|
| `retrieval_margin` | Relative top-1/top-2 gap in hybrid retrieval scores |
| `retrieval_entropy` | Normalised top-k entropy of candidate scores |
| `rerank_margin` | Relative top-1/top-2 gap after lexical reranking |
| `rerank_entropy` | Normalised top-k entropy after reranking |
| `semantic_similarity` | Mention-to-selected-description dense cosine |
| `top1_similarity` | Mention-to-offline-top-1-description dense cosine |
| `llm_status` | LLM selection status (`selected` / `none` / `invalid` / `missing` / `failed`) |
| `llm_rank` | Selected code's rank in the presented candidate list |
| `llm_agreement` | Whether the LLM selected the offline top-1 code |
| `llm_self_consistency` | Majority agreement across N=2–3 repeated LLM rerank samples |
| `llm_logprob` | Optional provider log-probability bucket |
| `view_consistency` | Agreement across retrieval, rerank and LLM top-1 views |

All features are bucketed before a portable one-hot L2 logistic regression, so
the artifact schema is JSON-derived and no note-format cues remain. The model
is fitted with 5 patient-grouped folds (seed `20260101`); a patient's clean and
degraded twins stay in one fold. Dense similarity uses the cached
`paraphrase-multilingual-MiniLM-L12-v2` matrix from V2-01.

## Result

| Population | Rows | Wrong | AUC | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Synthetic OOF (5 patient-grouped folds) | 3,360 | 58.6 % | **0.872** | **0.144** | 0.428 |
| CodiEsp OOD offline coder | 2,796 | 78.0 % | **0.707** | **0.202** | 0.680 |
| CodiEsp OOD LLM rerank | 2,796 | 70.0 % | **0.691** | **0.203** | 0.715 |

The collapse is fixed on the same mentions: zero-shot CodiEsp OOD AUC rises
from `0.458` (FR-14 `calibrated-lr-v1`) to **`0.707`** offline / **`0.691`**
with the V2-01 LLM reranker, and Brier falls from `0.750` to `0.202` / `0.203`.
The synthetic OOF AUC is deliberately lower than the formatting-heavy old
score (`0.872` vs `0.921`): it measures only uncertainty signals that transfer.

## Honest limits

- The frozen CodiEsp rerank artifact has one deterministic sample per document,
  so `llm_logprob` and `llm_self_consistency` are `na` in the table above; the
  report includes `view_consistency` across retrieval, rerank and LLM views.
  `--consistency-run-dir` accepts two or three rerank run directories and
  `consistency_from_artifacts` computes the N-sample majority agreement feature
  for critical mentions; provider logprobs can be passed through the same
  bucket when the provider exposes them.
- `3,360` synthetic rows cover `247` calibration patients with at least one
  mapped Spanish present mention; unmapped SNOMED concepts are excluded rather
  than scored against a missing gold.
- Same CodiEsp dev split as FR-14/V2-01; no new holdout was read.

## Reproduce

```bash
uv pip install -r requirements-dense.txt
uv run eval codiesp-scorer --split dev \
  --calibration-split-dir data/splits/calibration \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1 \
  --from-run data/runs/codiesp-dev-deepseek-flash-v1-replay \
  --rerank-run-dir data/runs/codiesp-rerank-dev-deepseek-flash-v1 \
  --out data/reports/codiesp-scorer-dev
```

The decision is D93 in `docs/03-decisions.md`; tests are
`tests/test_coder_scorer.py`.
