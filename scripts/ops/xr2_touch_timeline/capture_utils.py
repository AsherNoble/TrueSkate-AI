"""Small boundaries used by the isolated helper recording."""
import json
import math
import time


def is_timeline_helper(bundle):
    return (bundle == "com.trueskate.research.touchtimeline"
            or bundle.lower().endswith(".touchlogger.physical20261013"))


def wda_session_id(phone, request, existing=None):
    if existing is not None:
        return existing
    return request(phone+"/session", {"capabilities":{"alwaysMatch":{}}})["value"]["sessionId"]


def wait_for_foreground(current, expected, timeout=8):
    deadline = time.monotonic() + timeout
    while current() != expected:
        if time.monotonic() >= deadline:
            raise RuntimeError("helper did not become the foreground app")
        time.sleep(.15)


class ForegroundPort:
    """Interrupt normal playback on foreground loss, allowing the player's final CANCEL."""
    def __init__(self, port, unsafe):
        self.port = port
        self.unsafe = unsafe
        self.interrupted = False

    def fileno(self):
        if self.unsafe.is_set() and not self.interrupted:
            self.interrupted = True
            raise RuntimeError("lost helper foreground")
        return self.port.fileno()

    def cancel_fileno(self):
        """Only for the final CANCEL, even if foreground was lost during cleanup."""
        return self.port.fileno()


def validate_pts(pts, minimum_duration_s):
    if len(pts) < 2 or not all(math.isfinite(t) for t in pts):
        raise ValueError("missing native timestamps")
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("nonmonotonic native timestamps")
    duration = pts[-1] - pts[0]
    if not minimum_duration_s <= duration <= 45 or len(pts) < .95 * 60 * duration:
        raise ValueError("native duration or decoded frame count failed")
    return duration


def accept_helper_log(staged, destination, run, expected_bytes):
    if expected_bytes <= 0 or staged.stat().st_size != expected_bytes:
        raise ValueError("incomplete helper log")
    with staged.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n") or json.loads(line).get("run") != run:
                raise ValueError("incomplete or unrelated helper record")
    staged.replace(destination)


def event_logger(path):
    def event(kind, **fields):
        with path.open("a") as output:
            output.write(json.dumps(dict(event=kind, host_s=time.monotonic(), **fields)) + "\n")
        print(kind, flush=True)
    return event
