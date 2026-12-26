#!/bin/bash
# storage_guard.sh — halt SLS collection + alert when storage is low.
#
# The rig collapsed once from a silently-full local disk (423GB corpus filled it to
# 0GB, which broke WDA with misleading "iOS must be installed" errors). This guard
# prevents a recurrence: it checks the local SSD (and Modal volume usage, once
# Modal is set up) and, if either is low, sends an URGENT ntfy AND stops the
# collectors so we never wedge the rig by filling the disk again.
#
# Run via launchd every few minutes (scripts/ops/com.trueskate.storageguard.plist)
# on the rig, or manually. Idempotent: re-stopping already-stopped collectors is a
# no-op; it only alerts on transitions (state file) to avoid ntfy spam.
#
# Env overrides:
#   LOCAL_MIN_GB   stop collection when local free < this (default 25)
#   LOCAL_CLEAR_GB once low, report clear only when local free >= this (default
#                  LOCAL_MIN_GB + 10), so a disk hovering at the threshold
#                  cannot alternate LOW/clear alerts
#   MODAL_MAX_GB   warn when Modal volume usage > this (default 950 of the 1024 free-tier TiB)
#   MODAL_VOLUME   Modal volume name (default trueskate-model1-good13100-20260927,
#                  the current IDM corpus; trueskate-corpus was deleted)
set -u

REPO=/Users/training-server/trueskate-ai
LOCAL_MIN_GB="${LOCAL_MIN_GB:-25}"
LOCAL_CLEAR_GB="${LOCAL_CLEAR_GB:-$((LOCAL_MIN_GB + 10))}"
MODAL_MAX_GB="${MODAL_MAX_GB:-950}"
MODAL_VOLUME="${MODAL_VOLUME:-trueskate-model1-good13100-20260927}"
STATE="$HOME/.trueskate_storage_guard.state"   # last alert state, to de-dupe ntfy
LOG="$REPO/logs/storage_guard.log"
U=$(id -u)

log(){ echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$LOG" 2>/dev/null; }
notify(){  # $1 message  $2 priority(default urgent)
  PYTHONPATH="$REPO/src" "$REPO/.venv/bin/python" -c "
from trueskate_ai.utils.notify import notify
notify('''$1''', title='TrueSkate storage guard', priority='${2:-urgent}', block=True)" 2>/dev/null || true
}
stop_collection(){ for j in collect.xr1 collect.xr2; do launchctl bootout "gui/$U/com.trueskate.$j" 2>/dev/null; done; }
set_state(){ echo "$1" > "$STATE"; }
get_state(){ cat "$STATE" 2>/dev/null || echo "OK"; }

# --- 1. LOCAL SSD (the one that killed the rig) --------------------------
FREE_GB=$(df -g / | tail -1 | awk '{print $4}')
if [ "${FREE_GB:-0}" -lt "$LOCAL_MIN_GB" ]; then
  stop_collection
  MSG="LOCAL DISK LOW: ${FREE_GB}GB free (< ${LOCAL_MIN_GB}GB). Collection STOPPED to avoid wedging the rig. Offload the corpus to Modal + free space, then restart the collectors."
  [ "$(get_state)" != "LOCAL_LOW" ] && notify "$MSG"        # alert once per transition
  set_state LOCAL_LOW
  log "LOCAL LOW ${FREE_GB}GB (<${LOCAL_MIN_GB}) -> collection stopped"
  exit 0
fi
if [ "$(get_state)" = "LOCAL_LOW" ] && [ "${FREE_GB:-0}" -lt "$LOCAL_CLEAR_GB" ]; then
  log "LOCAL RECOVERING ${FREE_GB}GB (clear at ${LOCAL_CLEAR_GB})"   # no alert either way
  exit 0
fi

# --- 2. MODAL volume usage (once Modal is set up) ------------------------
# Modal is installed in the repo venv, not on launchd's PATH; testing `command -v
# modal` silently skipped this whole check.
if [ -x "$REPO/.venv/bin/modal" ] && [ -f "$HOME/.modal.toml" ]; then
  # Sum file sizes from a recursive listing via the Python API: the CLI's JSON
  # reports human-readable sizes ("4.0 KiB") and only the top level. A failed
  # check must stay VISIBLE, not silently read as "usage is fine".
  # A single failed listing is usually a network or API blip: retry within this
  # run, and alert only when two consecutive runs (about ten minutes) both fail.
  FAILS="$HOME/.trueskate_storage_guard.modal_failures"
  for TRY in 1 2 3; do
    USED_GB=$(MODAL_VOLUME="$MODAL_VOLUME" "$REPO/.venv/bin/python" -c "import os
try:
    import modal
    v = modal.Volume.from_name(os.environ['MODAL_VOLUME'])
    files = [e for e in v.listdir('/', recursive=True) if e.type == modal.volume.FileEntryType.FILE]
    print(int(sum(e.size for e in files) / 1e9))
except Exception as e: print('ERROR', type(e).__name__, str(e).splitlines()[0][:160] if str(e) else '')" 2>/dev/null || echo ERROR)
    [[ "$USED_GB" =~ ^[0-9]+$ ]] && break
    log "MODAL CHECK TRY $TRY FAILED: $USED_GB"
    [ "$TRY" -lt 3 ] && sleep 20
  done
  if ! [[ "$USED_GB" =~ ^[0-9]+$ ]]; then
    N=$(( $(cat "$FAILS" 2>/dev/null || echo 0) + 1 )); echo "$N" > "$FAILS"
    log "MODAL CHECK FAILED (usage unknown; consecutive runs $N)"
    if [ "$N" -ge 2 ]; then
      [ "$(get_state)" != "MODAL_CHECK_FAILED" ] && notify "Modal volume usage check failed (CLI/auth/schema issue) — guard is blind to Modal usage until this is fixed." high
      set_state MODAL_CHECK_FAILED
    fi
    exit 0
  fi
  rm -f "$FAILS"
  if [ "$USED_GB" -gt "$MODAL_MAX_GB" ]; then
    MODAL_MSG="MODAL volume '$MODAL_VOLUME' near free-tier cap: ${USED_GB}GB / 1024GB. Prune old data or upgrade the plan."
    [ "$(get_state)" != "MODAL_HIGH" ] && notify "$MODAL_MSG" high
    set_state MODAL_HIGH
    log "MODAL HIGH ${USED_GB}GB"
    exit 0
  fi
fi

# --- healthy: recovery note if we were previously in an alert state -----
if [ "$(get_state)" != "OK" ]; then
  notify "Storage guard clear: local ${FREE_GB}GB free, Modal usage check OK." default
  set_state OK
fi
log "OK local=${FREE_GB}GB"
