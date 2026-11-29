#!/bin/bash
# Usage: shoot.sh RUN_DIR XR1|XR2 VERSION ["note"]
# Fetch a fresh screenshot into RUN_DIR for the loop page; keep a numbered copy.
# AGENT_MENU names the rig copy of agent_menu.py (default /private/tmp/agent_menu.py).
set -euo pipefail
RUN="$1"; DEV="$2"; VER="$3"; NOTE="${4:-}"
HELPER="${AGENT_MENU:-/private/tmp/agent_menu.py}"
mkdir -p "$RUN/shots"
tailscale ssh training-server@training-server "/Users/training-server/trueskate-ai-runtime/.venv/bin/python $HELPER shot $DEV /private/tmp/agent-menu-shot.png >/dev/null && base64 -i /private/tmp/agent-menu-shot.png" | base64 -d > "$RUN/shot.tmp.png"
test -s "$RUN/shot.tmp.png"
mv "$RUN/shot.tmp.png" "$RUN/shot.png"
cp "$RUN/shot.png" "$RUN/shots/$DEV-$(printf %03d "$VER").png"
python3 -c 'import json,sys; print(json.dumps(dict(version=int(sys.argv[1]), device=sys.argv[2], note=sys.argv[3])))' "$VER" "$DEV" "$NOTE" > "$RUN/state.json"
echo "SHOT $DEV v$VER"
