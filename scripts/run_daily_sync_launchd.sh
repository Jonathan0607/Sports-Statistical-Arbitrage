#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p "$REPO_ROOT/logs"

PYTHON_BIN="$REPO_ROOT/venv/bin/python"
ENV_FILE="$REPO_ROOT/.env"

# Allow macOS wake network/filesystem interfaces to settle before starting Python
sleep 3

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

# Retry briefly if macOS sleep/wake EINTR hits early Python getpath initialization
for attempt in 1 2 3; do
  if caffeinate -is "$PYTHON_BIN" "$REPO_ROOT/scripts/sync_daily_nba.py" --seasons 2026-27 --max-workers 1; then
    exit 0
  fi
  rc=$?
  echo "WARNING: sync_daily_nba attempt $attempt failed with exit code $rc" >&2
  if [[ "$attempt" -lt 3 ]]; then
    sleep 5
  else
    exit "$rc"
  fi
done
