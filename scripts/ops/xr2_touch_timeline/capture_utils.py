"""Small boundaries used by the isolated helper recording."""
import math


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


def validate_pts(pts, minimum_duration_s):
    if len(pts) < 2 or not all(math.isfinite(t) for t in pts):
        raise ValueError("missing native timestamps")
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("nonmonotonic native timestamps")
    duration = pts[-1] - pts[0]
    if not minimum_duration_s <= duration <= 45 or len(pts) < .95 * 60 * duration:
        raise ValueError("native duration or decoded frame count failed")
    return duration
