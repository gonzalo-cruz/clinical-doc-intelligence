# Langfuse dev stack (FO-02)

A local, single-host Langfuse v4 server for verifying that the per-document
trace ledger renders as a hierarchical trace. The compose file is the upstream
one, with the AI gateway removed (this project does not use it) and every port
bound to localhost.

The repo-root `docker-compose.yml` includes this stack under the `tracing`
profile (project `cdi`, separate `cdi_langfuse_*` volumes). The `-f` commands
below run it as project `langfuse`; pick one path for a given dataset instead of
expecting the two to share state.

## Start

```bash
# 1. Generate the local settings once (secrets are generated, not committed).
cp ops/langfuse/.env.example ops/langfuse/settings.local
#    replace every change-me, or generate hex values with `openssl rand -hex 32`
#    (ENCRYPTION_KEY needs 64 hex chars; the others can be any strong string).

# 2. Start web + worker and their stores. The AI gateway is not started.
docker compose --profile tracing --env-file ops/langfuse/settings.local \
  -f ops/langfuse/docker-compose.yml up -d langfuse-web langfuse-worker

# 3. Wait for the health endpoint, then open http://localhost:3001.
curl -fsS http://localhost:3001/api/public/health
```

The first start runs migrations and can take a couple of minutes. The
`LANGFUSE_INIT_*` values create one organisation, project and login, so there
is no sign-up step. Use `LANGFUSE_INIT_USER_EMAIL` / `..._PASSWORD` from
`settings.local` to sign in.

## Point the project at it

```bash
ops/langfuse/env.sh uv run eval extract --variant clean --limit 1 --max-retries 0
```

`env.sh` reads `settings.local`, exports only `LANGFUSE_HOST`,
`LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, and runs the command with them.
The public and secret keys are the `LANGFUSE_INIT_PROJECT_*` values from
`settings.local`. The run still writes `traces.json`; the console also shows the
`document -> segment -> extract -> llm_call/validate` tree with tokens and
cost on the generation.

## Stop / inspect

```bash
docker compose --profile tracing --env-file ops/langfuse/settings.local \
  -f ops/langfuse/docker-compose.yml ps
docker compose --profile tracing --env-file ops/langfuse/settings.local \
  -f ops/langfuse/docker-compose.yml logs -f langfuse-web
docker compose --profile tracing --env-file ops/langfuse/settings.local \
  -f ops/langfuse/docker-compose.yml down
```

`down` keeps the named volumes; add `-v` only when you want a clean database.
Do not expose this stack beyond localhost: it has no TLS and holds a local
dev database.
