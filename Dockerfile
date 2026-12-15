# syntax=docker/dockerfile:1.7
# Multi-stage, non-root image for the CDI API (FO-05).
#
# The builder resolves the locked environment once; the runtime copies only the
# virtualenv and the source tree. The image carries no corpus, no calibration
# and no API keys: the bundle comes from MLflow at start-up and the replay cache
# is a read-only mount, so the same image runs the local Compose demo and CI.

FROM python:3.11.14-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first: a source edit does not invalidate the wheel cache layer.
COPY pyproject.toml uv.lock .python-version README.md ./
COPY packages/clinical-degradations ./packages/clinical-degradations
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev


FROM python:3.11.14-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    HOME=/tmp

# One unprivileged identity for the process; runtime state lives in a volume.
# The Container App entrypoint writes the bundle registry under /var/lib/cdi.
RUN groupadd --gid 10001 cdi \
    && useradd --uid 10001 --gid cdi --no-create-home --shell /usr/sbin/nologin cdi \
    && mkdir -p /var/lib/cdi/mlflow /var/lib/cdi/state /var/lib/cdi/reviews \
    && chown -R cdi:cdi /var/lib/cdi

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /uvx /bin/
COPY --from=builder /app/.venv /app/.venv
# Postgres is an optional deployment driver (CDI_DATABASE_URL). Installing it in
# the runtime stage keeps pyproject/uv.lock and the FO-06 replay fingerprint
# untouched while the self-contained image can still run multi-replica Postgres.
RUN uv pip install --python /app/.venv/bin/python --no-cache "psycopg[binary]>=3.2,<4"
COPY --from=builder /app/src /app/src
# The editable installs point at these two trees; without them the venv
# resolves .pth entries to paths that do not exist in the runtime stage.
COPY --from=builder /app/packages /app/packages
COPY pyproject.toml ./
# Self-contained deploy demo: the bundle and the two degraded notes' replay
# cache are part of the image, so Azure needs no MLflow server or corpus mount.
COPY evals/deploy ./evals/deploy
COPY scripts/ensure_demo_bundle.py scripts/start_deploy.py ./scripts/

USER cdi

EXPOSE 8000

# Readiness, not liveness: a container that cannot resolve its bundle or client
# must not be reported healthy. The command is Python so no curl/wget is needed.
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=20 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2).status == 200 else 1)"]

# Review tickets and alpha_t live in the shared transactional store
# (CDI_DATABASE_URL, or SQLite under /var/lib/cdi/state). CDI_WORKERS lets one
# container run several uvicorn workers against that store; default stays 1.
CMD ["sh", "-c", "exec uvicorn cdi.serve.app:app --host 0.0.0.0 --port 8000 --workers ${CDI_WORKERS:-1} --no-access-log"]
