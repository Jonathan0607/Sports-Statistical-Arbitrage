#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_PLIST="$REPO_ROOT/infrastructure/launchd/com.statarb.daily_nba_sync.plist"
LAUNCH_AGENTS_DIR="$HOME/Library/LaunchAgents"
DST_PLIST="$LAUNCH_AGENTS_DIR/com.statarb.daily_nba_sync.plist"
LABEL="com.statarb.daily_nba_sync"
DOMAIN="gui/$(id -u)"

mkdir -p "$LAUNCH_AGENTS_DIR" "$REPO_ROOT/logs"

"$REPO_ROOT/venv/bin/python" - "$SRC_PLIST" "$DST_PLIST" "$REPO_ROOT" <<'PY'
import pathlib, plistlib, sys

src_path, dst_path, repo_root = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src_path, "rb") as f:
    data = plistlib.load(f)

data["Label"] = "com.statarb.daily_nba_sync"
data["WorkingDirectory"] = repo_root
data["ProgramArguments"] = [
    str(pathlib.Path(repo_root) / "venv/bin/python"),
    str(pathlib.Path(repo_root) / "scripts/sync_daily_nba.py"),
    "--seasons",
    "2026-27",
    "--max-workers",
    "1",
]
log_file = str(pathlib.Path(repo_root) / "logs/daily_sync.log")
data["StandardOutPath"] = log_file
data["StandardErrorPath"] = log_file

with open(dst_path, "wb") as f:
    plistlib.dump(data, f, sort_keys=False)
PY

plutil -lint "$SRC_PLIST" "$DST_PLIST"

# Unload prior registration cleanly if present before re-bootstrapping
launchctl bootout "$DOMAIN/$LABEL" >/dev/null 2>&1 || launchctl unload -w "$DST_PLIST" >/dev/null 2>&1 || true

if launchctl bootstrap "$DOMAIN" "$DST_PLIST" 2>/dev/null; then
  launchctl enable "$DOMAIN/$LABEL" >/dev/null 2>&1 || true
else
  launchctl load -w "$DST_PLIST"
fi

echo "Installed and loaded LaunchAgent: $DST_PLIST"
launchctl list | grep "$LABEL" || true
