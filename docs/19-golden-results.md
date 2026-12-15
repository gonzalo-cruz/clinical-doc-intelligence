# Final golden run — FR-09 results

> Unsealed once on 2026-12-15. The protocol below was fixed before the golden
> split was extracted or scored; no tuning, alpha change or threshold edit
> follows this read.

## Pre-registered protocol (locked before unsealing)

- **Split:** `data/splits/golden` — 60 patients, 120 ES/EN documents, clean and
  degraded variants (240 note variants). Manifest SHA-256
  `2a1e58c0b61f98aacbcb857763fbea7d208115cee82c97a5690297bbe7554206`.
- **Extractor:** `deepseek/deepseek-flash`, prompt `v1`, `reasoning=off`,
  `max_retries=2`, `max_tokens=8192`, `workers=32`; the live run populates the
  replay cache once and the reported numbers come from the offline replay
  (0 live calls, byte-identical predictions).
- **Calibration:** `data/splits/calibration` (manifest SHA-256
  `cdf4ea205c61a2e51d72fab370049108524e33412f7e13832584c3ecc1e83d06`) with
  prediction run `llm-calibration-deepseek-flash-v1` (manifest SHA-256
  `0800dae5fbb40a3481250c7fddecad25f19da45ffa9ff1ce702cfe99b1934451`).
  Quality proxy `structure-damage-v1`; calibrated score `calibrated-lr-v1`
  fitted out-of-fold with 5 patient-grouped folds (seed `20260101`); Mondrian
  CRC thresholds fitted on those out-of-fold calibration samples only.
- **Prediction-path fingerprint:** `evals/gate/replay.lock`
  `bc6218dfd8235397ae282cc706ecebc2879b7ed258d90d4fad6b55656efb2701`
  (unchanged production extraction path).
- **Frozen policy:** decoupled calibrated Mondrian CRC at
  `alpha_critical = 0.0075` (critical strata) and
  `alpha_non_critical = 0.10` (non-critical strata), the F3-14/D63 operating
  point read off dev.
- **Primary endpoint:** the degraded golden variant's critical-field miss
  after the frozen policy (target ≤ 2%) and its review volume (share of
  evaluable fields and share of degraded note variants sent to review).
  Supporting rows: clean and combined variants, per-stratum coverage with
  document cluster-bootstrap 95% intervals, raw extraction quality and cost.
- **Rule:** golden is reported once and never gated; no tuning afterwards.

## Results

The live extraction ran once on the golden split (`llm-golden-deepseek-flash-v1`):
240/240 variants attempted, **225/240 schema-valid (93.8%)** — clean 118/120
(98.3%), degraded 107/120 (89.2%) — with 331 calls (319 live, 12 cached repeated
repair prompts, 0 failed calls), 698,813 prompt + 782,363 completion tokens and
**€0.9078** live cost. The 15 failed variants (2 clean, 13 degraded) are scored
as empty, never dropped. The replay run
`llm-golden-deepseek-flash-v1-replay` served **331/331 cache hits with 0 live
calls**, byte-identical `clean/` and `degraded/` predictions, and €0 live cost.

### Primary endpoint (degraded golden, frozen decoupled policy)

- **Critical-field miss after the frozen policy: 0.8% (11 / 1,427)** — inside
  the pre-registered ≤ 2% target.
- **Review volume: 39.2% of fields (2,228 / 5,682)** and **100.0% of degraded
  note variants (120 / 120)** — field review is close to dev's 37.1%; every
  degraded note needs at least one field reviewed.
- Accepted-error loss (pooled): 8.5% (482 / 5,682).

| Variant | Fields | Field review | Note variants reviewed | Critical miss | Accepted-error loss |
|---|---:|---:|---:|---:|---:|
| clean | 5,678 | 17.2% (974) | 96.7% (116/120) | 0.0% (0/1,598) | 2.3% |
| **degraded** | **5,682** | **39.2% (2,228)** | **100.0% (120/120)** | **0.8% (11/1,427)** | **8.5%** |
| combined | 11,360 | 28.2% (3,202) | 98.3% (236/240) | 0.4% (11/3,025) | 5.4% |

### Per-stratum coverage (frozen thresholds from calibration)

| Variant | Stratum | Fields | Coverage (95% doc-bootstrap CI) | Review | Threshold |
|---|---|---:|---|---:|---:|
| degraded | high/critical | 1,064 | 99.1% (98.4–99.6%) | 57.2% | 0.0379 |
| degraded | high/non_critical | 1,310 | **80.5% (71.5–87.8%)** | 0.0% | 1.0000 |
| degraded | low/critical | 1,380 | 99.1% (98.2–99.8%) | 91.7% | 0.0294 |
| degraded | low/non_critical | 1,928 | 89.5% (85.9–92.6%) | 18.3% | 0.6515 |
| clean | high/critical | 2,424 | 100.0% (99.8–100.0%) | 39.8% | 0.0379 |
| clean | high/non_critical | 3,206 | 96.0% (91.8–99.2%) | 0.0% | 1.0000 |
| clean | low/critical | 10 | 100.0% (100.0–100.0%) | 100.0% | 0.0294 |
| clean | low/non_critical | 38 | 100.0% (100.0–100.0%) | 0.0% | 0.6515 |

The degraded `high/non_critical` stratum is the honest weak point: the frozen
calibration threshold is 1.0 (accepts every high/non field; calibration had
1,491/24,179 errors under its 10% budget), and on golden's degraded variant
coverage lands at **80.5%**, below the 90% non-critical target and the 85%
Gate 3 floor. The same stratum is 96.0% clean and 91.5% combined (88.0–94.8%);
the `low/non_critical` stratum is 89.5% degraded / 89.7% combined. Golden is
never gated and this is not tuned afterwards.

### Raw extraction quality (before review)

| Variant | Docs | Macro F1 | Micro F1 | Raw critical miss | Clinical-weighted miss | Unsupported claims |
|---|---:|---:|---:|---:|---:|---:|
| clean | 118/120 | 98.8% | 98.1% | 3.4% (55/1,598) | 3.8% | 0.0% |
| degraded | 107/120 | 77.4% | 75.1% | 42.7% (610/1,427) | 32.9% | 5.3% |

The frozen calibrated score keeps the calibration OOF provenance (AUC 0.921,
Brier 0.044, log loss 0.168, 60,478 fields, 300 patients); thresholds and
weights were not refit. Generated artifacts:
`data/reports/golden-llm-golden-deepseek-flash-v1-replay/golden.{json,md}` and
`data/reports/llm-golden-deepseek-flash-v1-replay/report.{json,md}`.

### Caveats

- **Perfect reviewer assumption:** an escalated field is modelled as resolved;
  real reviewer error would lower post-review coverage.
- **Finite golden split:** 60 patients / 120 documents / 240 note variants;
  per-stratum intervals are wide (e.g. degraded high/non 71.5–87.8%) and
  descriptive, not a new guarantee.
- **Synthetic only:** this is the same synthetic benchmark; it does not
  establish real Spanish clinical-prose validity. The blind harm-weight review
  remains a non-expert LLM proxy (D83), and the weights were unchanged.
- **No tuning afterwards:** the result is the single pre-registered golden
  read; the frozen dev gate and Benchmark v0.1 are untouched.

## Reproduction

```bash
# 1. Live once (populates the replay cache).
DEEPSEEK_API_KEY=... uv run eval extract --split-dir data/splits/golden \
  --model deepseek/deepseek-flash --reasoning off \
  --workers 32 --max-tokens 8192 \
  --run-id llm-golden-deepseek-flash-v1 \
  --out data/runs/llm-golden-deepseek-flash-v1

# 2. Offline replay (0 live calls; reported numbers come from here).
uv run eval extract --split-dir data/splits/golden \
  --model deepseek/deepseek-flash --reasoning off \
  --workers 32 --max-tokens 8192 \
  --run-id llm-golden-deepseek-flash-v1-replay \
  --out data/runs/llm-golden-deepseek-flash-v1-replay

# 3. Frozen golden evaluation + harness score.
uv run eval golden \
  --split-dir data/splits/golden \
  --predictions data/runs/llm-golden-deepseek-flash-v1-replay \
  --calibration-split-dir data/splits/calibration \
  --calibration-predictions data/runs/llm-calibration-deepseek-flash-v1

uv run eval score --split-dir data/splits/golden \
  --predictions data/runs/llm-golden-deepseek-flash-v1-replay \
  --no-track --out data/reports/llm-golden-deepseek-flash-v1-replay
```
