# V2 vs V1 head-to-head benchmark

- Created: 2026-12-15T17:01:17+00:00
- CodiEsp split: `dev` (250 case reports)
- Paired document bootstrap: 2000 resamples, seed 20260101, 95% percentile interval
- Corpus digest: `100c9f16dfcd9bd4a549bf9bc369f5232acea6d736ea8ce9f6421c1e4d3693ba`

## 1. CodiEsp dev end-to-end CIE-10-ES coding

V1 is the frozen FR-14 run `codiesp-dev-deepseek-flash-v1-replay`; V2 is `codiesp-dev-deepseek-flash-v2` with the batched LLM reranker `codiesp-rerank-dev-deepseek-deepseek-flash-v1`. V1 extracted 2796 present mentions from 223/250 valid documents; V2 extracted 3184 from 250/250.

| Gold scope | Match | V1 micro F1 | V2 micro F1 | Δ micro (95% CI) | p(Δ≤0) | V1 macro F1 | V2 macro F1 | Δ macro (95% CI) |
|---|---|---:|---:|---|---:|---:|---:|---|
| all | exact | 20.0 % | 40.8 % | +20.79 pp [+18.82, +22.72] | 0.0000 | 17.6 % | 36.6 % | +19.03 pp [+16.78, +21.26] |
| all | hierarchy_ancestor | 20.7 % | 40.8 % | +20.11 pp [+18.19, +22.04] | 0.0000 | 18.3 % | 36.6 % | +18.36 pp [+16.23, +20.56] |
| all | hierarchy_block3 | 23.9 % | 45.4 % | +21.58 pp [+19.74, +23.47] | 0.0000 | 21.3 % | 41.6 % | +20.29 pp [+18.29, +22.39] |

Mention top-1: V1 20.2 % → V2 29.5 %.

## 2. CodiEsp OOD scorer

| Population | Rows | Wrong | AUC | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| calibrated-lr-v1 (FR-14, zero-shot) | 2796 | 79.8 % | 0.445 | 0.755 | 3.336 |
| coder-v2 (V2-03, synthetic OOF, zero-shot) | 3184 | 70.5 % | 0.693 | 0.202 | 0.708 |
| coder-v2 (V2-04, CodiEsp train OOF) | 3184 | 70.5 % | 0.895 | 0.119 | 0.346 |
| V2-04 CodiEsp-train OOF | 2200 | 70.5 % | 0.884 | 0.125 | 0.359 |
| coder-v2 (V2-03, coded mentions only — non-abstained) | 1813 | 48.2 % | 0.648 | 0.288 | 1.006 |
| coder-v2 (V2-04, coded mentions only — non-abstained) | 1813 | 48.2 % | 0.730 | 0.209 | 0.607 |

Abstention split on V2 dev mentions: 1813 coded (56.9 %) vs 1371 abstained (43.1 %). The coded-only rows exclude reranker abstentions (`selected_code=None`) so AUC/Brier measure discrimination on emitted codes without the deterministic abstention signal.

Paired document-bootstrap deltas (exact, ancestor, and 3-char correctness; a positive AUC delta is better, a negative Brier delta is better):

| Model | Metric | V1 | V2 | Δ | 95% CI | p(Δ≤0) |
|---|---|---:|---:|---:|---|---:|
| V2-03 zero-shot | auc_exact | 0.445 | 0.693 | +0.248 | [+0.213, +0.282] | 0.0000 |
| V2-03 zero-shot | brier_exact | 0.755 | 0.202 | -0.553 | [-0.578, -0.526] | 0.0000 |
| V2-04 recalibrated | auc_exact | 0.445 | 0.895 | +0.450 | [+0.422, +0.480] | 0.0000 |
| V2-04 recalibrated | brier_exact | 0.755 | 0.119 | -0.636 | [-0.659, -0.611] | 0.0000 |
| V2-03 zero-shot | auc_hierarchy_ancestor | 0.452 | 0.681 | +0.229 | [+0.196, +0.264] | 0.0000 |
| V2-03 zero-shot | brier_hierarchy_ancestor | 0.742 | 0.211 | -0.530 | [-0.557, -0.504] | 0.0000 |
| V2-04 recalibrated | auc_hierarchy_ancestor | 0.452 | 0.900 | +0.448 | [+0.420, +0.477] | 0.0000 |
| V2-04 recalibrated | brier_hierarchy_ancestor | 0.742 | 0.120 | -0.622 | [-0.646, -0.598] | 0.0000 |
| V2-03 zero-shot | auc_hierarchy_block3 | 0.472 | 0.676 | +0.204 | [+0.171, +0.235] | 0.0000 |
| V2-03 zero-shot | brier_hierarchy_block3 | 0.672 | 0.236 | -0.435 | [-0.464, -0.407] | 0.0000 |
| V2-04 recalibrated | auc_hierarchy_block3 | 0.472 | 0.915 | +0.443 | [+0.416, +0.470] | 0.0000 |
| V2-04 recalibrated | brier_hierarchy_block3 | 0.672 | 0.132 | -0.540 | [-0.566, -0.514] | 0.0000 |

## 3. CodiEsp dev review policy and Pareto curve

| Policy | Fields | Review volume | Accepted errors | Critical miss | Coverage |
|---|---:|---:|---:|---:|---:|
| V1 fail-safe (no CodiEsp-calibrated threshold) | 2796 | 100.0 % | 0 | 0.00 % | 100.00 % |
| V1 static calibrated-lr-v1 (alpha=0.10, synthetic thresholds) (alpha=0.1) | 2796 | 0.1 % | 2230 | 79.76 % | 20.24 % |
| V2 recalibrated coder + Mondrian CRC (alpha=0.10) (alpha=0.1) | 3184 | 71.6 % | 273 | 8.57 % | 91.43 % |
| V2 least-review point at <=2% critical miss (alpha=0.025) | 3184 | 89.0 % | 61 | 1.92 % | 98.08 % |
| V2 alpha=0.10, e_r=0.02 (alpha=0.1) | 3184 | 73.6 % | 240 | 9.01 % | 90.99 % |
| V2 alpha=0.10, e_r=0.05 (alpha=0.1) | 3184 | 78.6 % | 167 | 9.18 % | 90.82 % |

Coded-only decomposition (non-abstained V2 mentions; abstentions routed separately):

| Policy | Fields | Review volume | Accepted errors | Critical miss | Coverage |
|---|---:|---:|---:|---:|---:|
| V2 deployed policy on coded mentions only (all-mention thresholds) (alpha=0.1) | 1813 | 50.1 % | 273 | 15.06 % | 84.94 % |
| V2 coded-only Mondrian CRC (alpha=0.10, abstentions routed separately) (alpha=0.1) | 1813 | 63.3 % | 158 | 8.71 % | 91.29 % |
| V2 coded-only least-review point at <=2% critical miss (alpha=0.025) | 1813 | 89.6 % | 25 | 1.38 % | 98.62 % |

V2 per-stratum coverage at alpha=0.10 (reviewer error rate 0.000):

| Stratum | Fields | Review volume | Coverage | Target |
|---|---:|---:|---:|---|
| high/critical | 2834 | 72.4 % | 91.3 % | pass |
| high/non_critical | 0 | — | — | — |
| low/critical | 350 | 64.9 % | 92.6 % | pass |
| low/non_critical | 0 | — | — | — |

## 4. Online ACI: V1 single budget vs V2 per-stratum

| Version | Correctness | Epochs | Final alpha | Long-run cov. | Review vol. | Target |
|---|---|---:|---:|---:|---:|---|
| V1 | exact | 1 | 0.0010 | 89.8 % | 45.7 % | FAIL |
| V1 | exact | 5 | 0.0010 | 98.4 % | 87.0 % | pass |
| V1 | hierarchy_ancestor | 1 | 0.0010 | 89.9 % | 45.7 % | FAIL |
| V1 | hierarchy_ancestor | 5 | 0.0010 | 98.4 % | 87.0 % | pass |
| V1 | hierarchy_block3 | 1 | 0.0010 | 82.8 % | 40.1 % | FAIL |
| V1 | hierarchy_block3 | 5 | 0.0010 | 99.9 % | 86.6 % | pass |
| V2 | exact | 1 | 0.1018 | 90.4 % | 70.8 % | FAIL |
| V2 | exact | 5 | 0.1008 | 90.4 % | 70.3 % | pass |
| V2 | hierarchy_ancestor | 1 | 0.1018 | 91.5 % | 70.8 % | pass |
| V2 | hierarchy_ancestor | 5 | 0.1026 | 91.6 % | 70.2 % | pass |
| V2 | hierarchy_block3 | 1 | 0.1028 | 94.4 % | 70.6 % | pass |
| V2 | hierarchy_block3 | 5 | 0.1091 | 93.4 % | 68.3 % | pass |

V2 per-stratum ACI at one epoch (exact):

| Stratum | Fields | Review volume | Coverage | Final alpha | Target |
|---|---:|---:|---:|---:|---|
| high/critical | 2834 | 71.5 % | 89.9 % | 0.1070 | FAIL |
| high/non_critical | 0 | — | — | 0.1000 | n/a |
| low/critical | 350 | 64.9 % | 93.3 % | 0.1000 | pass |
| low/non_critical | 0 | — | — | 0.1000 | n/a |

## 5. Cost and latency per document (CodiEsp dev)

| Run | Documents | Calls (live/cache) | Cost EUR | EUR/doc | Mean call ms | ms/doc |
|---|---:|---:|---:|---:|---:|---:|
| codiesp-dev-deepseek-flash-v1-replay | 250 | 326 (308/18) | 0.1645 | 0.00066 | 2434 | 3174 |
| codiesp-rerank-dev-deepseek-flash-v1 | 250 | 250 (221/29) | 0.3728 | 0.00149 | 1068 | 1068 |
| codiesp-dev-deepseek-flash-v2 | 250 | 250 (0/250) | 0.0000 | 0.00000 | 0 | 0 |
| codiesp-rerank-dev-deepseek-deepseek-flash-v1 | 250 | 250 (38/212) | 0.0640 | 0.00026 | 228 | 228 |

## 6. Synthetic dev (V1 template vs V2 template/prose)

| Version | Variant | Documents | Macro F1 | Critical miss | Review volume | Coverage |
|---|---|---:|---:|---:|---:|---:|
| V1 Benchmark 1.0 B3 (Mondrian review) | clean | 400 | 99.8 % | 0.0 % | 1.6 % | 99.8 % |
| V1 Benchmark 1.0 B3 (Mondrian review) | degraded | 357 | 79.9 % | 16.0 % | 33.6 % | 88.1 % |
| V2 current policy (template replay) | clean | 400 | 99.8 % | 0.0 % | 3.1 % | 99.8 % |
| V2 current policy (template replay) | degraded | 357 | 79.9 % | 1.7 % | 40.8 % | 85.6 % |
| V2-08 prose renderer (V2 policy) | clean | 400 | 99.9 % | 0.0 % | 3.0 % | 99.9 % |

V2 synthetic per-stratum coverage (deployed decoupled policy):

| Variant | Stratum | Fields | Review volume | Coverage | Target |
|---|---|---:|---:|---:|---|
| template clean | high/critical | 7662 | 0.0 % | 100.0 % | pass |
| template clean | high/non_critical | 9996 | 0.0 % | 99.7 % | pass |
| template clean | low/critical | 574 | 100.0 % | 100.0 % | pass |
| template clean | low/non_critical | 574 | 0.0 % | 99.3 % | pass |
| template degraded | high/critical | 568 | 0.0 % | 69.4 % | FAIL |
| template degraded | high/non_critical | 898 | 0.0 % | 70.3 % | FAIL |
| template degraded | low/critical | 7733 | 99.9 % | 100.0 % | pass |
| template degraded | low/non_critical | 9719 | 0.0 % | 76.6 % | FAIL |
| prose clean | high/critical | 7673 | 0.0 % | 100.0 % | pass |
| prose clean | high/non_critical | 10034 | 0.0 % | 99.9 % | pass |
| prose clean | low/critical | 563 | 100.0 % | 100.0 % | pass |
| prose clean | low/non_critical | 536 | 0.0 % | 100.0 % | pass |

Synthetic cost/latency per document:

| Run | Documents | Calls (live/cache) | Cost EUR | EUR/doc | Mean call ms | ms/doc |
|---|---:|---:|---:|---:|---:|---:|
| llm-dev-deepseek-flash-v1-replay | 400 | 1069 (985/84) | 1.2411 | 0.00310 | 6307 | 16855 |
| llm-dev-deepseek-flash-v1-replay | 400 | 1069 (0/1069) | 0.0000 | 0.00000 | 0 | 0 |
| llm-dev-prose-deepseek-flash-v2 | 400 | 401 (401/0) | 0.4874 | 0.00122 | 4646 | 4658 |

## Method notes

- CodiEsp V2 uses the V2-02 250/250 extraction run, so the 27 FR-14 failed documents enter the comparison instead of being scored as empty.
- The V2-04 scorer and Mondrian thresholds are fitted only on the 150 sampled CodiEsp train notes; dev/test labels never enter the fit.
- The paired bootstrap resamples documents, never mentions. V1 and V2 draw the same document on each resample.
- The reviewer-error sensitivity rows calibrate the same V2 score at `e_r = 0.02` and `0.05`; review volume itself becomes error exposure.
- Synthetic clean/degraded predictions are the frozen V1 run replayed byte-for-byte: the extraction prompt did not change in V2. The prose row is the V2-08 declared renderer variant.
- Coded-only rows condition on mentions where the V2-01 LLM reranker emitted a code (`selected_code is not None`), separating reranker abstentions from coded-mention risk control.

