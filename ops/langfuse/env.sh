#!/usr/bin/env bash
# Run a command with the local Langfuse client environment.
#
#   ops/langfuse/env.sh uv run eval extract --variant clean --limit 1
#
# The service secrets stay in ops/langfuse/settings.local; only the three client
# variables are exported. Usage: stop the server with `docker compose` as
# described in README.md.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
settings="$here/settings.local"
if [[ ! -f "$settings" ]]; then
  echo "missing $settings; copy .env.example and fill it in first" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$settings"
set +a

export LANGFUSE_HOST="http://127.0.0.1:${LANGFUSE_WEB_PORT:-3001}"
export LANGFUSE_PUBLIC_KEY="${LANGFUSE_INIT_PROJECT_PUBLIC_KEY:?settings.local has no project key}"
export LANGFUSE_SECRET_KEY="${LANGFUSE_INIT_PROJECT_SECRET_KEY:?settings.local has no project secret}"

if [[ $# -eq 0 ]]; then
  echo "usage: $0 <command> [args...]" >&2
  exit 2
fi

exec "$@"
