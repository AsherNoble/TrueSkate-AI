"""One-shot, read-only rig status from the laptop. See docs/RIG_RECOVERY.md."""

import json
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys


# Ask the Mac only for bounded diagnostic fields. Never forward its raw output.
# No GUI session, collector, phone or booking operation runs in this check.
CHECK = r"""
export LC_ALL=C
printf '%s\n' 'BEGIN-CHALLENGE'
/usr/sbin/sysctl -n kern.boottime | /usr/bin/awk '{print "boot_epoch=" $4+0}'
/usr/bin/pmset -g batt | /usr/bin/awk 'NR==1 {print "power=" (/AC Power/ ? "ac" : /Battery Power/ ? "battery" : "unknown")}'
/usr/bin/pmset -g custom | /usr/bin/awk '
  /Power:/ {ac=($1=="AC")}
  ac && $1=="womp" {print "ac_wake=" $2}
  ac && $1=="sleep" {print "ac_sleep_minutes=" $2}'
/usr/bin/pmset -g assertions | /usr/bin/awk '
  $1=="PreventSystemSleep" {print "prevent_sleep=" $2}
  $1=="PreventUserIdleSystemSleep" {print "prevent_idle=" $2}'
/usr/bin/fdesetup status | /usr/bin/awk 'NR==1 {print "filevault=" (/is On/ ? "on" : /is Off/ ? "off" : "unknown")}'
if [ "$(/usr/bin/stat -f %Su /dev/console)" = training-server ]; then
    echo gui_owner=yes
else
    echo gui_owner=unconfirmed
fi
service_state() {
    if /bin/launchctl print "$1" 2>/dev/null | /usr/bin/grep -Eq '^[[:space:]]*state = running$'; then
        echo "$2=running"
    else
        echo "$2=unconfirmed"
    fi
}
service_state "gui/$(/usr/bin/id -u)/com.trueskate.keepawake" keepawake
service_state system/com.trueskate.remotexpc-tunnel recording_tunnel
if [ -e "$HOME/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording" ]; then
    echo busy_marker=present
else
    echo busy_marker=unconfirmed
fi
if [ -r "$HOME/Desktop/RIG-BOARD.json" ]; then echo board=readable; else echo board=unconfirmed; fi
printf '%s\n' 'END-CHALLENGE'
"""
FIELDS = {
    "boot_epoch": r"[1-9][0-9]{8,10}",
    "power": "ac|battery|unknown",
    "ac_wake": "0|1",
    "ac_sleep_minutes": r"[0-9]{1,6}",
    "prevent_sleep": "0|1",
    "prevent_idle": "0|1",
    "filevault": "on|off|unknown",
    "gui_owner": "yes|unconfirmed",
    "keepawake": "running|unconfirmed",
    "recording_tunnel": "running|unconfirmed",
    "busy_marker": "present|unconfirmed",
    "board": "readable|unconfirmed",
}


def bounded(command, seconds):
    """Also bound the lifetime of the ssh child started by the local CLI."""
    with subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child:
        try:
            out, _ = child.communicate(timeout=seconds)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            return None
        return out.decode("utf-8", "replace") if child.returncode == 0 else None


def parse_report(raw, token):
    lines = (raw or "").strip().splitlines()
    if not lines or lines[0] != "BEGIN-" + token or lines[-1] != "END-" + token:
        return None
    result = {}
    for line in lines[1:-1]:
        key, _, value = line.partition("=")
        if key not in FIELDS or key in result or not re.fullmatch(FIELDS[key], value):
            return None
        result[key] = value
    # Optional power settings vary by hardware. Silence is never proof of success.
    if not {"boot_epoch", "gui_owner", "busy_marker", "board"} <= result.keys():
        return None
    return {key: result.get(key, "unknown") for key in FIELDS}


def status(cli):
    data = json.loads(bounded(cli + ["status", "--json"], 6) or "{}")
    if data.get("BackendState") != "Running" or data.get("Self", {}).get("Online") is not True:
        return {"client": "unconfirmed"}
    peers = [p for p in (data.get("Peer") or {}).values()
             if p.get("DNSName", "").split(".", 1)[0] == "training-server"]
    if len(peers) != 1:
        return {"client": "online", "peer": "missing_or_ambiguous"}
    peer, = peers
    report = {"client": "online", "peer": "online" if peer.get("Online") is True else
              "offline" if peer.get("Online") is False else "unknown"}
    last = peer.get("LastSeen")
    if isinstance(last, str) and re.fullmatch(r"20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z", last):
        report["last_seen_utc"] = last
    # A cached peer flag and even a CLI exit code of zero can be misleading.
    token = secrets.token_hex(16)
    remote = bounded(cli + ["ssh", "training-server@training-server",
                             CHECK.replace("CHALLENGE", token)], 12)
    fields = parse_report(remote, token)
    report["ssh"] = "verified" if fields else "unconfirmed"
    if fields:
        report["mac"] = fields
    return report


def main():
    if sys.argv[1:] != ["status"]:
        print("Usage: rig_recovery.py status")
        return 2
    brew = "/opt/homebrew/bin/tailscale"
    sock = "/var/run/tailscaled.socket"
    cli = [brew, "--socket=" + sock] if Path(brew).is_file() and Path(sock).is_socket() else ["tailscale"]
    try:
        report = status(cli)
    except (OSError, ValueError, TypeError, AttributeError):
        report = {"client": "diagnostic_unavailable"}
    print(json.dumps(report, sort_keys=True))
    return 0 if report.get("ssh") == "verified" else 1


if __name__ == "__main__":
    sys.exit(main())
