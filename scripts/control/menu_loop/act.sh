#!/bin/bash
# Usage: act.sh RUN_DIR XR1|XR2 VERSION "what and why" tap X Y
#        act.sh RUN_DIR XR1|XR2 VERSION "what and why" path MS '[[x,y],...]'
#        act.sh RUN_DIR XR1|XR2 VERSION "what and why" look
# Logs the step for the watch page, performs one gesture, waits 3 s, re-shoots.
set -euo pipefail
RUN="$1"; DEV="$2"; VER="$3"; WHY="$4"; MODE="$5"; shift 5
HELPER="${AGENT_MENU:-/private/tmp/agent_menu.py}"
log() { python3 -c 'import json,sys,time; print(json.dumps(dict(time=time.time(), kind=sys.argv[1], text=sys.argv[2])))' "$1" "$2" >> "$RUN/actions.jsonl"; }
mkdir -p "$RUN"
log action "$WHY"
if [ "$MODE" != look ]; then
  OUT=$(tailscale ssh training-server@training-server "/Users/training-server/trueskate-ai-runtime/.venv/bin/python $HELPER $MODE $DEV $(printf '%q ' "$@") 2>&1 | tail -1")
  echo "$OUT"
  case "$OUT" in GESTURE_OK*) ;; *) log action "FAILED: $OUT"; exit 1 ;; esac
  sleep 3
fi
"$(dirname "$0")/shoot.sh" "$RUN" "$DEV" "$VER" "$WHY"
