#!/bin/bash
# Executable of gui_run.app: run the given command inside the rig's desktop (GUI) session.
# SSH-launched processes on the rig get macOS timer coalescing (a 5 ms sleep takes ~50 ms,
# 50 ms takes ~200 ms); processes started with `open` keep ~1-2 ms timer precision.
# usage: open -W -n gui_run.app --stdout OUT --stderr ERR --args /abs/cmd args...
cd /tmp || exit 1
set -a; . /Users/training-server/trueskate-ai-runtime/.env; set +a
exec "$@"
