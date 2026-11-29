#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="$REPO_ROOT/venv/bin/python"
OMS_PID_FILE="$REPO_ROOT/logs/oms_demo.pid"
CAFFEINATE_PID_FILE="$REPO_ROOT/logs/caffeinate_demo.pid"

if [[ -f "$REPO_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.env"
  set +a
fi

if [[ -f "$OMS_PID_FILE" ]]; then
  RUNNER_PID="$(tr -d '[:space:]' < "$OMS_PID_FILE" || true)"
  if [[ -n "$RUNNER_PID" ]] && kill -0 "$RUNNER_PID" 2>/dev/null; then
    echo "Sending SIGTERM to Kalshi Demo OMS runner (PID=$RUNNER_PID) for graceful cancel-all shutdown..."
    kill -TERM "$RUNNER_PID"
    STOPPED=0
    for _ in $(seq 1 30); do
      if ! kill -0 "$RUNNER_PID" 2>/dev/null; then
        STOPPED=1
        break
      fi
      sleep 0.5
    done
    if [[ "$STOPPED" -eq 1 ]]; then
      echo "Demo OMS runner (PID=$RUNNER_PID) exited cleanly."
    else
      echo "WARNING: Demo OMS runner (PID=$RUNNER_PID) still shutting down after 15s." >&2
    fi
  else
    echo "No live process for PID='$RUNNER_PID'; removing stale pidfile."
  fi
  rm -f "$OMS_PID_FILE"
else
  echo "No PID file found at $OMS_PID_FILE."
fi

if [[ -f "$CAFFEINATE_PID_FILE" ]]; then
  CAFF_PID="$(tr -d '[:space:]' < "$CAFFEINATE_PID_FILE" || true)"
  if [[ -n "$CAFF_PID" ]] && kill -0 "$CAFF_PID" 2>/dev/null; then
    kill "$CAFF_PID" 2>/dev/null || true
  fi
  rm -f "$CAFFEINATE_PID_FILE"
fi

echo "Verifying resting open orders on Kalshi Demo..."
"$PYTHON_BIN" - <<'PY'
import asyncio, os, sys
from src.oms.kalshi_client import KalshiClient

async def _check() -> int:
    key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH")
    if not key_path and not os.getenv("KALSHI_PRIVATE_KEY_PEM"):
        default_demo = os.path.expanduser("~/.kalshi/demo.pem")
        if os.path.exists(default_demo):
            key_path = default_demo
    async with KalshiClient(env="demo", live_armed=False, private_key_path=key_path) as kc:
        open_orders = await kc.get_open_orders()
        print(f"Resting open orders on Kalshi Demo: {len(open_orders)}")
        if open_orders:
            for o in open_orders:
                print("  resting:", o.get("order_id"), o.get("ticker"), o.get("status"))
            return 1
        return 0

sys.exit(asyncio.run(_check()))
PY
