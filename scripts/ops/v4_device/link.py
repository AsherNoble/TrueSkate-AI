"""Hold a take while the Wi-Fi link to XR2 is slow.

Idle foreground polls look the same on a good and a bad link; a file copy does
not. On 2026-12-16 the rig roamed to a distant access point and copies from
XR2 fell from 5-6.5 MB/s to 1.5-1.9 MB/s; foreground reads then timed out
mid-playback and spent takes. So before each take, time a short copy, wait
out a slow link, and stop with a clear alert if it stays slow.

A copy that fails outright, rather than running slow, can mean the tunnel
itself is gone. In run 4b4d6d20 (2026-12-16) the tunnel reported
transport-lost and ten later copies through it found no route to host, while
XR2 still answered ping. So a failed copy ends that tunnel and opens a new one.
"""

import json
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from v4_runtime import utc

MIN_DOWN_MBPS = 3.0
PROBE_BYTES = 4_000_000
PAUSE_S = 60
MAX_WAIT_S = 600
PROBE_TIMEOUT_S = 60
MARKER = "XR2 Wi-Fi link stayed slow"
PROBE = Path(__file__).resolve().parents[1] / "xr2_link_probe.py"
# Tunnels a batch may open for its link check, all inside one MAX_WAIT_S.
OPENINGS = 3


class Lost(Exception):
    """A copy failed outright; open a new tunnel before trying again."""


def probe(tunnel_python, endpoint, *, run=subprocess.run):
    """One timed copy. A failed copy counts as slow, never as a pass."""
    try:
        done = run(
            [tunnel_python, str(PROBE), str(endpoint[0]), str(endpoint[1]), str(PROBE_BYTES)],
            capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": f"copy took over {PROBE_TIMEOUT_S} s"}
    lines = done.stdout.strip().splitlines()
    if done.returncode or not lines:
        tail = (done.stderr.strip().splitlines() or ["no output"])[-1]
        return {"error": tail[-200:]}
    try:
        row = json.loads(lines[-1])
        mb = row["bytes"] / 1e6
        return dict(row, up_mbps=round(mb / row["up_s"], 2), down_mbps=round(mb / row["down_s"], 2))
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        # An unreadable or impossible measurement is a failed copy, never a pass.
        return {"error": f"unreadable copy result: {type(exc).__name__}"}


def passes(row):
    return "error" not in row and row["down_mbps"] >= MIN_DOWN_MBPS


def describe(row):
    if "error" in row:
        return "copy failed: " + row["error"]
    return f"{row['down_mbps']} MB/s from XR2, needs {MIN_DOWN_MBPS}"


def wait_for_link(measure, record, room, *, clock=time.monotonic, sleep=time.sleep,
                  began=None, rows=None, reopen=False):
    """Return the first passing copy. Retry a slow one at once, then every
    PAUSE_S, for at most MAX_WAIT_S and only while a whole take still fits
    after the next pause. Otherwise raise, and the batch records nothing.
    With reopen, a failed copy raises Lost after its pause instead."""
    began = clock() if began is None else began
    rows = [] if rows is None else rows
    while True:
        row = dict(measure(), utc=utc())
        rows.append(row)
        ok = passes(row)
        record({"status": "ok" if ok else "slow", "min_down_mbps": MIN_DOWN_MBPS,
                "measurements": rows})
        if ok:
            return row
        pause = 0 if len(rows) == 1 else PAUSE_S
        waited = clock() - began
        if waited + pause > MAX_WAIT_S or not room(pause + PROBE_TIMEOUT_S):
            record({"status": "slow", "min_down_mbps": MIN_DOWN_MBPS, "measurements": rows,
                    "gave_up_after_s": round(waited, 1)})
            raise RuntimeError(f"{MARKER}: {describe(row)} after {round(waited)} s")
        sleep(pause)
        if reopen and "error" in row:
            raise Lost(row["error"])


@contextmanager
def linked(open_tunnel, measure, record, room, *, clock=time.monotonic, sleep=time.sleep):
    """Yield the endpoint of a tunnel whose link passed. A failed copy closes
    that tunnel and opens the next, at most OPENINGS, under one wait budget."""
    began = clock()
    rows = []
    for opening in range(1, OPENINGS + 1):
        with ExitStack() as stack:
            try:
                endpoint = stack.enter_context(open_tunnel(opening))
            except Exception as error:
                if opening == 1:
                    raise  # the batch's own connection: the reviewed connection-stop routes
                # Straight after a lost tunnel a reopen can fail too. It counts as a
                # failed copy, under the same wait budget, and ends with the same alert.
                row = {"error": f"tunnel reopen failed: {type(error).__name__}",
                       "opening": opening, "utc": utc()}
                rows.append(row)
                waited = clock() - began
                last = (opening == OPENINGS or waited + PAUSE_S > MAX_WAIT_S
                        or not room(PAUSE_S + PROBE_TIMEOUT_S))
                record({"status": "slow", "min_down_mbps": MIN_DOWN_MBPS, "measurements": rows,
                        **({"gave_up_after_s": round(waited, 1)} if last else {})})
                if last:
                    raise RuntimeError(f"{MARKER}: {describe(row)} after {round(waited)} s") from error
                sleep(PAUSE_S)
                continue
            try:
                wait_for_link(lambda: dict(measure(endpoint), opening=opening), record, room,
                              clock=clock, sleep=sleep, began=began, rows=rows,
                              reopen=opening < OPENINGS)
            except Lost:
                continue
            yield endpoint
            return
