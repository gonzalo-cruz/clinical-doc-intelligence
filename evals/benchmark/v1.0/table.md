# Baselines B1–B3 — dev

- Documents: 400 (clean and degraded twins of each)
- Calibration: `llm-calibration-deepseek-flash-v1` on `calibration`, alpha 0.10
- Intervals: 95% paired document bootstrap, 1000 resamples, seed 20260101
- A failed extraction is a failure, not a missing row; B3 does not change extraction, so its macro F1 is B2's.

## Clean

| Baseline | Adds | Macro F1 (95% CI) | Field coverage (95% CI) | Critical miss (95% CI) | Review volume | Missing |
|---|---|---|---|---|---|---|
| B1 | zero-shot LLM, one call | 99.7% (99.5–99.8) | 99.7% (99.4–99.9) | 0.1% (0.0–0.4) | 0.0% (0.0–0.0) | 1 |
| B2 | + validation and self-correction | 99.8% (99.6–99.9) | 99.8% (99.7–99.9) | 0.0% (0.0–0.0) | 0.0% (0.0–0.0) | 0 |
| B3 | + Mondrian review policy | = B2 | 99.8% (99.7–99.9) | 0.0% (0.0–0.0) | 1.6% (1.1–2.2) | 0 |

## Degraded

| Baseline | Adds | Macro F1 (95% CI) | Field coverage (95% CI) | Critical miss (95% CI) | Review volume | Missing |
|---|---|---|---|---|---|---|
| B1 | zero-shot LLM, one call | 46.1% (41.0–50.9) | 30.1% (25.5–34.5) | 76.6% (72.7–80.7) | 0.0% (0.0–0.0) | 223 |
| B2 | + validation and self-correction | 79.9% (77.8–81.6) | 74.7% (71.3–77.6) | 36.1% (33.0–39.5) | 0.0% (0.0–0.0) | 43 |
| B3 | + Mondrian review policy | = B2 | 88.1% (86.3–89.7) | 16.0% (14.1–17.9) | 33.6% (31.1–36.5) | 43 |

## Paired deltas

Positive is an improvement after the metric's direction is applied: macro F1 and coverage higher is better, critical miss lower is better. Intervals resample documents, never fields.

| Change | Metric | Clean Δ (95% CI) | Degraded Δ (95% CI) |
|---|---|---|---|
| B1 → B2 | macro_f1 | +0.1 pp (+0.0 to +0.2) | +33.8 pp (+29.2 to +38.6) |
| B1 → B2 | coverage | +0.1 pp (+0.0 to +0.4) | +44.6 pp (+39.8 to +49.5) |
| B1 → B2 | critical_miss | -0.1 pp (-0.4 to +0.0) | -40.5 pp (-45.1 to -36.2) |
| B2 → B3 | coverage | +0.0 pp (+0.0 to +0.0) | +13.4 pp (+10.8 to +16.7) |
| B2 → B3 | critical_miss | +0.0 pp (+0.0 to +0.0) | -20.1 pp (-23.7 to -17.0) |

## Method notes

- Field coverage is the share of evaluable fields correct after the row's policy: raw correctness for B1/B2, accepted-and-correct plus every escalated field for B3 (review is modelled as perfect).
- The population is the conformal one: every evaluable label, an absent label included, plus any fabricated claim as a wrong field.
- Critical miss counts stated critical labels only; an absent field is not a miss. For B3 an escalated wrong critical field is resolved by review, so the row is the miss that survives the policy.
- Review volume is escalated fields over evaluable fields.
