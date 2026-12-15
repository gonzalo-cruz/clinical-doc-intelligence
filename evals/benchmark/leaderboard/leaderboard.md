# Leaderboard — Benchmark 1.0 (dev)

- Documents: 400 clean/degraded pairs
- Frozen policy: Mondrian CRC, alpha 0.10
- Intervals: 95% document bootstrap, 1000 resamples, seed 20260101
- Ranking: degraded critical miss (lower is better), then degraded field coverage (higher), then review volume (lower), then id.

| Rank | Entry | Kind | Predictor | Degraded macro F1 | Degraded coverage | Degraded critical miss | Degraded review | Clean macro F1 | Missing C/D |
|---:|---|---|---|---|---|---|---|---|---|
| 1 | B3 | baseline | litellm:deepseek/deepseek-flash | = B2 | 85.0% (82.7–86.9) | 21.4% (18.9–24.1) | 22.4% (19.3–26.0) | = B2 | 0 / 43 |
| 2 | B2 | baseline | litellm:deepseek/deepseek-flash | 79.9% (77.8–81.6) | 74.7% (71.3–77.6) | 36.1% (33.0–39.5) | 0.0% (0.0–0.0) | 99.8% (99.6–99.9) | 0 / 43 |
| 3 | B1 | baseline | litellm:deepseek/deepseek-flash | 46.1% (41.0–50.9) | 30.1% (25.5–34.5) | 76.6% (72.7–80.7) | 0.0% (0.0–0.0) | 99.7% (99.5–99.8) | 1 / 223 |

Scoring contract and submission instructions: [`EVALUATOR.md`](../EVALUATOR.md). Full precision and intervals: [`leaderboard.json`](leaderboard.json).
