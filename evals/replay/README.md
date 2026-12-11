# Replay telemetry fixture (FO-07)

`bundle.json` is the pipeline bundle the 50-document dashboard replay serves.
It is packaged from the committed benchmark v0.1 calibration, not hand-written:

```bash
uv run eval bundle package \
  --calibration evals/benchmark/v0.1/calibration.json \
  --model deepseek/deepseek-flash \
  --out evals/replay/bundle.json
```

The model id matches the recorded dev predictions, and the Mondrian thresholds
are the benchmark's, so a high-quality note auto-accepts its fields while a
low-quality note escalates most of them. That mix is what makes the replay
exercise both the review queue and ACI `alpha_t`.

Unlike `evals/smoke/bundle.json`, this bundle is **not** an all-escalate smoke
policy. It is also not a new benchmark release; it reuses v0.1's calibration to
give the dashboards realistic strata.

The replay cache is generated at run time under `data/replay/` (gitignored) from
the committed `fixture.json`, which carries the 50 notes, their labels and the
recorded predictions. The replay therefore needs neither the synthetic corpus
nor a provider call:

```bash
uv run python scripts/replay_telemetry.py --up --build
```

Rebuilding the fixture is a maintenance step and does need the local dev split
and the provider-recorded run (`data/runs/llm-dev-deepseek-flash-v1/degraded/`,
both gitignored):

```bash
uv run python scripts/replay_telemetry.py --refresh-fixture
```

`scripts/replay_telemetry.py --prepare-only` writes the cache without touching
Compose; the acceptance command above prepares it first and then starts the
stack.
