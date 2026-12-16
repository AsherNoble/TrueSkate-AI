"""Hold a take while the Wi-Fi link to XR2 is slow.

Idle foreground polls look the same on a good and a bad link; a file copy does
not. On 2026-12-16 the rig roamed to a distant access point and copies from
XR2 fell from 5-6.5 MB/s to 1.5-1.9 MB/s; foreground reads then timed out
mid-playback and spent takes. So before each take, time a short copy, wait
out a slow link, and stop with a clear alert if it stays slow.
"""

import json
import subprocess
import time
from pathlib import Path

from v4_runtime import utc

MIN_DOWN_MBPS = 3.0
PROBE_BYTES = 4_000_000
PAUSE_S = 60
MAX_WAIT_S = 600
PROBE_TIMEOUT_S = 60
MARKER = "XR2 Wi-Fi link stayed slow"
PROBE = Path(__file__).resolve().parents[1] / "xr2_link_probe.py"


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
    row = json.loads(lines[-1])
    mb = row["bytes"] / 1e6
    return dict(row, up_mbps=round(mb / row["up_s"], 2), down_mbps=round(mb / row["down_s"], 2))


def passes(row):
    return "error" not in row and row["down_mbps"] >= MIN_DOWN_MBPS


def describe(row):
    if "error" in row:
        return "copy failed: " + row["error"]
    return f"{row['down_mbps']} MB/s from XR2, needs {MIN_DOWN_MBPS}"


def wait_for_link(measure, record, room, *, clock=time.monotonic, sleep=time.sleep):
    """Return the first passing copy. Retry a slow one at once, then every
    PAUSE_S, for at most MAX_WAIT_S and only while a whole take still fits
    after the next pause. Otherwise raise, and the batch records nothing."""
    began = clock()
    rows = []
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
