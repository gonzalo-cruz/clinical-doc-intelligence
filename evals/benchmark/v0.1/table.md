# Baselines B1–B3 — dev

- Documents: 40 (clean and degraded twins of each)
- Calibration: `llm-calibration-deepseek-flash-v1` on `calibration`, alpha 0.10
- Intervals: 95% paired document bootstrap, 1000 resamples, seed 20260101
- A failed extraction is a failure, not a missing row; B3 does not change extraction, so its macro F1 is B2's.

## Clean

| Baseline | Adds | Macro F1 (95% CI) | Field coverage (95% CI) | Critical miss (95% CI) | Review volume | Missing |
|---|---|---|---|---|---|---|
| B1 | zero-shot LLM, one call | 99.7% (98.9–100.0) | 99.9% (99.6–100.0) | 0.0% (0.0–0.0) | 0.0% (0.0–0.0) | 0 |
| B2 | + validation and self-correction | 99.7% (98.9–100.0) | 99.9% (99.6–100.0) | 0.0% (0.0–0.0) | 0.0% (0.0–0.0) | 0 |
| B3 | + Mondrian review policy | = B2 | 99.9% (99.6–100.0) | 0.0% (0.0–0.0) | 0.5% (0.0–1.3) | 0 |

## Degraded

| Baseline | Adds | Macro F1 (95% CI) | Field coverage (95% CI) | Critical miss (95% CI) | Review volume | Missing |
|---|---|---|---|---|---|---|
| B1 | zero-shot LLM, one call | 44.1% (28.6–57.8) | 28.9% (16.1–43.0) | 78.0% (66.5–88.7) | 0.0% (0.0–0.0) | 23 |
| B2 | + validation and self-correction | 83.3% (77.0–88.1) | 75.1% (65.0–84.5) | 34.1% (24.1–44.8) | 0.0% (0.0–0.0) | 5 |
| B3 | + Mondrian review policy | = B2 | 85.7% (78.2–91.9) | 15.1% (9.6–20.5) | 30.6% (25.0–37.9) | 5 |

## Paired deltas

Positive is an improvement after the metric's direction is applied: macro F1 and coverage higher is better, critical miss lower is better. Intervals resample documents, never fields.

| Change | Metric | Clean Δ (95% CI) | Degraded Δ (95% CI) |
|---|---|---|---|
| B1 → B2 | macro_f1 | +0.0 pp (+0.0 to +0.0) | +39.2 pp (+25.3 to +55.1) |
| B1 → B2 | coverage | +0.0 pp (+0.0 to +0.0) | +46.2 pp (+30.3 to +60.0) |
| B1 → B2 | critical_miss | +0.0 pp (+0.0 to +0.0) | -44.0 pp (-56.7 to -30.0) |
| B2 → B3 | coverage | +0.0 pp (+0.0 to +0.0) | +10.6 pp (+5.4 to +18.1) |
| B2 → B3 | critical_miss | +0.0 pp (+0.0 to +0.0) | -18.9 pp (-29.1 to -11.1) |

## Method notes

- Field coverage is the share of evaluable fields correct after the row's policy: raw correctness for B1/B2, accepted-and-correct plus every escalated field for B3 (review is modelled as perfect).
- The population is the conformal one: every evaluable label, an absent label included, plus any fabricated claim as a wrong field.
- Critical miss counts stated critical labels only; an absent field is not a miss. For B3 an escalated wrong critical field is resolved by review, so the row is the miss that survives the policy.
- Review volume is escalated fields over evaluable fields.
