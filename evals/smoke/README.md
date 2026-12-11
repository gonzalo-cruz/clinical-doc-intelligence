# Compose smoke fixture (FO-05)

These files let the local Docker Compose stack exercise the human-review path
without a provider key or a live model:

- `degraded_note_es.txt` — one Spanish discharge summary from the dev split,
  after the deterministic degradation pipeline (OCR-ish damage and negation
  cues).
- `cache/llm/` — the recorded provider response for that exact note, keyed by
  model, prompt and schema. The API runs with `CDI_DEMO_MODE=replay` and a
  read-only mount of this directory, so a missing entry is a 503 and never a
  live call.
- `bundle.json` — a sealed pipeline bundle for the replay demo. Its model id is
  `deepseek/deepseek-flash` (the model the recording is keyed under) and its
  four Mondrian thresholds are `null`, so the demo **escalates every field**.
  That is intentional: the smoke test needs a review ticket even when the
  reconstructed quality proxy rates the note as high.

This is a smoke policy, not the production calibration. Real deployments seed
their bundle from `evals/benchmark/v0.1/calibration.json` (see `FO-03` and
`docs/03-decisions.md` D66). The bundle file is registered as
`@production` by `scripts/ensure_demo_bundle.py` as part of `docker compose up`.

Regenerate the cache entry only by recording a live call with the same model,
prompt and schema; hand-editing it defeats the point of the replay guarantee.
