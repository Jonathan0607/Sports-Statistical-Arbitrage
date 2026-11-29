#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="$REPO_ROOT/venv/bin/python"
INFERENCE_URL="${INFERENCE_URL:-http://127.0.0.1:8000}"

OMS_PID_FILE="$REPO_ROOT/logs/oms_demo.pid"
CAFFEINATE_PID_FILE="$REPO_ROOT/logs/caffeinate_demo.pid"
UVICORN_PID_FILE="$REPO_ROOT/logs/uvicorn.pid"
OMS_LOG_FILE="$REPO_ROOT/logs/oms_demo.log"
SCORECARD_FILE="$REPO_ROOT/docs/sandbox_performance.md"

_describe_pid() {
  local label="$1"
  local pid_file="$2"
  local fallback_pattern="${3:-}"
  local pid=""
  if [[ -f "$pid_file" ]]; then
    pid="$(tr -d '[:space:]' < "$pid_file" || true)"
  elif [[ -n "$fallback_pattern" ]]; then
    pid="$(pgrep -f "$fallback_pattern" | head -n 1 || true)"
  fi

  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    local cmd
    cmd="$(ps -p "$pid" -o command= 2>/dev/null || echo 'running')"
    echo "  $label: RUNNING (PID=$pid) | $cmd"
  elif [[ -n "$pid" ]]; then
    echo "  $label: STOPPED (stale PID=$pid in $pid_file)"
  else
    echo "  $label: NOT RUNNING"
  fi
}

echo "=== Live Demo Process Status ==="
_describe_pid "uvicorn" "$UVICORN_PID_FILE" "uvicorn src.serving.app:app.*--port 8000"
_describe_pid "oms_demo" "$OMS_PID_FILE" "src\.oms\.runner.*--env demo"
if [[ -f "$OMS_PID_FILE" ]]; then
  RUNNER_PID_VAL="$(tr -d '[:space:]' < "$OMS_PID_FILE" || true)"
  _describe_pid "caffeinate" "$CAFFEINATE_PID_FILE" "caffeinate -is -w ${RUNNER_PID_VAL}"
else
  _describe_pid "caffeinate" "$CAFFEINATE_PID_FILE" ""
fi

echo ""
echo "=== Inference API (/health & /v1/drift) ==="
"$PYTHON_BIN" - "$INFERENCE_URL" <<'PY'
import json, sys, httpx
base = sys.argv[1].rstrip("/")
for ep in ("/health", "/v1/drift"):
    try:
        r = httpx.get(base + ep, timeout=3.0)
        print(f"GET {ep} -> HTTP {r.status_code}")
        data = r.json()
        if ep == "/health":
            summary = {
                k: data.get(k)
                for k in ("status", "model_version", "redis_connected", "cpp_eigen_available", "drift_status", "fallback_active")
            }
        else:
            cov = data.get("covariate_drift") or {}
            summary = {
                "action": data.get("action"),
                "fallback_active": data.get("fallback_active"),
                "total_predictions": data.get("total_predictions"),
                "settled_predictions": data.get("settled_predictions"),
                "unique_covariate_samples": cov.get("unique_covariate_samples"),
                "max_psi": cov.get("max_psi"),
                "reasons": data.get("reasons"),
            }
        print(" ", json.dumps(summary))
    except Exception as exc:
        print(f"GET {ep} -> ERROR: {exc}")
PY

if [[ -f "$SCORECARD_FILE" ]]; then
  echo ""
  echo "=== Scorecard ($SCORECARD_FILE) ==="
  cat "$SCORECARD_FILE"
fi

echo ""
echo "=== Last 25 lines of $OMS_LOG_FILE ==="
if [[ -f "$OMS_LOG_FILE" ]]; then
  tail -n 25 "$OMS_LOG_FILE"
else
  echo "  (log file not created yet)"
fi
