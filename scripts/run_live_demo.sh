#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "$REPO_ROOT/logs"

PYTHON_BIN="$REPO_ROOT/venv/bin/python"
UVICORN_BIN="$REPO_ROOT/venv/bin/uvicorn"
INFERENCE_URL="${INFERENCE_URL:-http://127.0.0.1:8000}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Missing virtualenv python at $PYTHON_BIN" >&2
  exit 1
fi

MODE_FLAG="--no-dry-run"
EXTRA_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    MODE_FLAG="--dry-run"
  elif [[ "$arg" == "--no-dry-run" ]]; then
    MODE_FLAG="--no-dry-run"
  else
    EXTRA_ARGS+=("$arg")
  fi
done

_is_healthy() {
  "$PYTHON_BIN" - "$INFERENCE_URL" <<'PY' >/dev/null 2>&1
import sys, httpx
url = sys.argv[1].rstrip("/") + "/health"
r = httpx.get(url, timeout=2.0)
assert r.status_code == 200 and r.json().get("status") == "healthy"
PY
}

if ! _is_healthy; then
  echo "Inference API at $INFERENCE_URL not healthy; starting detached uvicorn on 127.0.0.1:8000..."
  ENV_FILE_ARG=()
  if [[ -f "$REPO_ROOT/.env" ]]; then
    ENV_FILE_ARG=(--env-file "$REPO_ROOT/.env")
  fi
  nohup "$UVICORN_BIN" src.serving.app:app \
    --host 127.0.0.1 \
    --port 8000 \
    "${ENV_FILE_ARG[@]}" \
    >>"$REPO_ROOT/logs/uvicorn.log" 2>&1 &
  for _ in $(seq 1 30); do
    if _is_healthy; then
      break
    fi
    sleep 0.5
  done
  if ! _is_healthy; then
    echo "ERROR: FastAPI failed health check at $INFERENCE_URL (see logs/uvicorn.log)" >&2
    exit 1
  fi
fi

echo "Running pre-deployment Go/No-Go gate (env=demo)..."
"$PYTHON_BIN" "$REPO_ROOT/scripts/preflight_deploy.py" --env demo --inference-url "$INFERENCE_URL"

echo "Starting Kalshi OMS runner (env=demo $MODE_FLAG --poll-interval 30 --max-ladders 40)..."
caffeinate -is "$PYTHON_BIN" -m src.oms.runner \
  --env demo \
  "$MODE_FLAG" \
  --inference-url "$INFERENCE_URL" \
  --poll-interval 30 \
  --max-ladders 40 \
  "${EXTRA_ARGS[@]}" &
OMS_PID=$!

_forward_signal() {
  local sig="$1"
  echo "Forwarding SIG$sig to OMS runner (pid=$OMS_PID) for graceful shutdown..."
  kill "-$sig" "$OMS_PID" 2>/dev/null || true
}

trap '_forward_signal INT' INT
trap '_forward_signal TERM' TERM

set +e
wait "$OMS_PID"
RC=$?
if [[ $RC -eq 130 || $RC -eq 143 ]]; then
  wait "$OMS_PID" 2>/dev/null || true
  RC=$?
fi
set -e
exit "$RC"
