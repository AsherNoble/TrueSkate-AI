"""Live frames from the 60 fps USB capture (scripts/ops/ioscap stream mode) plus stuck detection.

The capture app writes each frame to a FIFO: a 16-byte little-endian header (arrival_ns
u64 on the rig's monotonic clock, index u32, width u16, height u16) then BGRA pixels.
`CaptureReader` keeps the most recent frames in a ring for the player. Start the capture
app first and the player afterwards (see scripts/ops/gui_run).

`StuckMonitor` covers what the WDA watchdog used to: True Skate must stay on screen
(live_guard), and after the player touches the screen something must change within
`response_s`. A still screen sends no frames, so silence alone is not a fault; a closed
capture (reader.closed) is.
"""
from __future__ import annotations

import collections
import os
import struct
import threading

import numpy as np

HEADER = struct.Struct('<QIHH')


def read_exact(stream, n):
    data = bytearray()
    while len(data) < n:
        chunk = stream.read(n-len(data))
        if not chunk:
            return None
        data += chunk
    return bytes(data)


class CaptureReader:
    """Background reader of the capture FIFO; frames are (arrival_s, index, RGB uint8)."""

    def __init__(self, path, keep=600, opener=open):
        self.path, self.opener = path, opener
        self.frames = collections.deque(maxlen=keep)
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            with self.opener(self.path, 'rb', buffering=0) as stream:
                while True:
                    head = read_exact(stream, HEADER.size)
                    if head is None:
                        break
                    arrival_ns, index, w, h = HEADER.unpack(head)
                    pixels = read_exact(stream, w*h*4)
                    if pixels is None:
                        break
                    bgra = np.frombuffer(pixels, np.uint8).reshape(h, w, 4)
                    with self.lock:
                        self.frames.append((arrival_ns/1e9, index, bgra[..., 2::-1].copy()))
        except Exception as exc:     # surfaced by the player through .error
            self.error = exc
        finally:
            self.closed.set()

    def latest(self):
        with self.lock:
            return self.frames[-1] if self.frames else None

    def since(self, t_s):
        """Frames that arrived after t_s, oldest first."""
        with self.lock:
            return [f for f in self.frames if f[0] > t_s]


def make_fifo(path):
    if os.path.exists(path):
        os.unlink(path)
    os.mkfifo(path)
    return path


def frame_change(a, b):
    """Mean absolute difference of two RGB frames (0-255)."""
    return float(np.abs(a.astype(np.int16)-b.astype(np.int16)).mean())


class StuckMonitor:
    """Decides, from captured frames only, whether live play must stop."""

    def __init__(self, *, gameplay_visible, response_s=.5, min_change=1.0, guard_every_s=.25):
        self.gameplay_visible = gameplay_visible
        self.response_s, self.min_change = response_s, min_change
        self.guard_every_s = guard_every_s
        self.last_guard_s = None
        self.pending = None          # (touch_s, reference frame) awaiting a visible response

    def touched(self, t_s, frame_before):
        if self.pending is None:
            self.pending = (t_s, frame_before)

    def check(self, now_s, latest, recent):
        """Return None if play may continue, else a reason. latest/recent are reader frames."""
        if latest is None:
            return 'no frames'
        _, _, rgb = latest
        if self.pending is not None:
            t, before = self.pending
            if any(frame_change(before, f[2]) >= self.min_change for f in recent if f[0] > t):
                self.pending = None
            elif now_s-t > self.response_s:
                return f'no visible response {now_s-t:.2f} s after a touch'
        if self.last_guard_s is None or now_s-self.last_guard_s >= self.guard_every_s:
            self.last_guard_s = now_s
            if not self.gameplay_visible(rgb):
                return 'True Skate not on screen'
        return None
