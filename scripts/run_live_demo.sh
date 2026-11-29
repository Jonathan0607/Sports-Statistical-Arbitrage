#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p "$REPO_ROOT/logs"

PYTHON_BIN="$REPO_ROOT/venv/bin/python"
UVICORN_BIN="$REPO_ROOT/venv/bin/uvicorn"
INFERENCE_URL="${INFERENCE_URL:-http://127.0.0.1:8000}"

OMS_PID_FILE="$REPO_ROOT/logs/oms_demo.pid"
CAFFEINATE_PID_FILE="$REPO_ROOT/logs/caffeinate_demo.pid"
UVICORN_PID_FILE="$REPO_ROOT/logs/uvicorn.pid"
OMS_LOG_FILE="$REPO_ROOT/logs/oms_demo.log"
UVICORN_LOG_FILE="$REPO_ROOT/logs/uvicorn.log"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Missing virtualenv python at $PYTHON_BIN" >&2
  exit 1
fi

MODE_FLAG="--no-dry-run"
BACKGROUND=0
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run)
      MODE_FLAG="--dry-run"
      ;;
    --no-dry-run)
      MODE_FLAG="--no-dry-run"
      ;;
    --background)
      BACKGROUND=1
      ;;
    *)
      EXTRA_ARGS+=("$arg")
      ;;
  esac
done

_pid_alive() {
  local pid="$1"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

if [[ -f "$OMS_PID_FILE" ]]; then
  EXISTING_PID="$(tr -d '[:space:]' < "$OMS_PID_FILE" || true)"
  if _pid_alive "$EXISTING_PID"; then
    echo "ERROR: Live Demo OMS runner is already running (PID=$EXISTING_PID). Check ./scripts/status_live_demo.sh or stop with ./scripts/stop_live_demo.sh." >&2
    exit 1
  else
    rm -f "$OMS_PID_FILE"
  fi
fi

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
    ${ENV_FILE_ARG[@]+"${ENV_FILE_ARG[@]}"} \
    </dev/null >>"$UVICORN_LOG_FILE" 2>&1 &
  UVICORN_PID=$!
  echo "$UVICORN_PID" > "$UVICORN_PID_FILE"
  disown "$UVICORN_PID" 2>/dev/null || true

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
else
  # Record healthy :8000 listener PID if pidfile missing
  if [[ ! -f "$UVICORN_PID_FILE" ]] || ! _pid_alive "$(tr -d '[:space:]' < "$UVICORN_PID_FILE" || true)"; then
    DETECTED_UVICORN="$(pgrep -f "uvicorn src.serving.app:app.*--port 8000" | head -n 1 || true)"
    if [[ -n "$DETECTED_UVICORN" ]]; then
      echo "$DETECTED_UVICORN" > "$UVICORN_PID_FILE"
    fi
  fi
fi

echo "Running pre-deployment Go/No-Go gate (env=demo)..."
"$PYTHON_BIN" "$REPO_ROOT/scripts/preflight_deploy.py" --env demo --inference-url "$INFERENCE_URL"

if [[ "$BACKGROUND" -eq 1 ]]; then
  echo "Launching Kalshi OMS runner in background (env=demo $MODE_FLAG --poll-interval 30 --max-ladders 40)..."
  nohup "$PYTHON_BIN" -u -m src.oms.runner \
    --env demo \
    "$MODE_FLAG" \
    --inference-url "$INFERENCE_URL" \
    --poll-interval 30 \
    --max-ladders 40 \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    </dev/null >>"$OMS_LOG_FILE" 2>&1 &
  RUNNER_PID=$!
  echo "$RUNNER_PID" > "$OMS_PID_FILE"
  disown "$RUNNER_PID" 2>/dev/null || true

  nohup caffeinate -is -w "$RUNNER_PID" </dev/null >/dev/null 2>&1 &
  CAFF_PID=$!
  echo "$CAFF_PID" > "$CAFFEINATE_PID_FILE"
  disown "$CAFF_PID" 2>/dev/null || true

  sleep 1
  if ! _pid_alive "$RUNNER_PID"; then
    rm -f "$OMS_PID_FILE" "$CAFFEINATE_PID_FILE"
    echo "ERROR: Background OMS runner exited immediately (check logs/oms_demo.log)." >&2
    exit 1
  fi
  echo "Live Demo OMS started in background: runner_pid=$RUNNER_PID, caffeinate_pid=$CAFF_PID, log=$OMS_LOG_FILE"
  exit 0
fi

echo "Starting Kalshi OMS runner in foreground (env=demo $MODE_FLAG --poll-interval 30 --max-ladders 40)..."
"$PYTHON_BIN" -u -m src.oms.runner \
  --env demo \
  "$MODE_FLAG" \
  --inference-url "$INFERENCE_URL" \
  --poll-interval 30 \
  --max-ladders 40 \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} &
OMS_PID=$!
echo "$OMS_PID" > "$OMS_PID_FILE"

caffeinate -is -w "$OMS_PID" </dev/null >/dev/null 2>&1 &
CAFF_PID=$!
echo "$CAFF_PID" > "$CAFFEINATE_PID_FILE"

_cleanup_fg() {
  rm -f "$OMS_PID_FILE"
  if _pid_alive "${CAFF_PID:-}"; then
    kill "$CAFF_PID" 2>/dev/null || true
  fi
  rm -f "$CAFFEINATE_PID_FILE"
}

_forward_signal() {
  local sig="$1"
  echo "Forwarding SIG$sig to OMS runner (pid=$OMS_PID) for graceful shutdown..."
  kill "-$sig" "$OMS_PID" 2>/dev/null || true
}

trap '_forward_signal INT' INT
trap '_forward_signal TERM' TERM
trap '_cleanup_fg' EXIT

set +e
wait "$OMS_PID"
RC=$?
if [[ $RC -eq 130 || $RC -eq 143 ]]; then
  wait "$OMS_PID" 2>/dev/null || true
  RC=$?
fi
set -e
exit "$RC"
