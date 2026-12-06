"""Bounded newest-frame reader, with receive timestamps and explicit stream failures."""
from collections import deque
import re
import socket
import threading
import time
from trueskate_ai.research.linear_speed_probe import deadline_sleep
import cv2
import numpy as np
from .observation import sample_indices, prepare

PART = re.compile(br"Content-Length:\s*(\d+)\r\n\r\n", re.I)


class Stream:
    def __init__(self, port=9100):
        self.port, self.error = port, None
        self.freshness_error = None
        self.last_gap = None
        self.monitor_since = None
        self.frames = deque(maxlen=120)
        self.lock, self.stop_event = threading.Lock(), threading.Event()
        self.changed = threading.Condition(self.lock)
        self.thread = None
        self.socket = None

    def start(self):
        if self.thread is not None: raise RuntimeError("stream already started")
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        with self.changed: self.changed.notify_all()
        if self.socket is not None:
            try: self.socket.shutdown(socket.SHUT_RDWR)
            except OSError: pass
        if self.thread: self.thread.join(timeout=2)

    def snapshot(self):
        if self.error is not None: raise RuntimeError(f"stream failed: {self.error}")
        with self.lock: frames = list(self.frames)
        if not frames: raise ValueError("no live frames")
        times = np.array([t for t, _ in frames])
        indices = sample_indices(times, times[-1])
        raw = [frames[i][1] for i in indices]
        return prepare(raw), times[indices], raw

    def wait_snapshot(self, timeout_s=1., *, fresh=False, clock=time.monotonic, sleep=deadline_sleep):
        """Acquire one valid history before prediction; never retry a prediction/touch.

        The temporal sampler and first-submission freshness limit remain strict.
        Stream transport errors abort immediately; only incomplete history waits.
        fresh=True waits for a newly received frame before preparing the one input,
        so CPU inference does not start from an already aged buffered observation.
        """
        if not 0 < timeout_s <= 5:
            raise ValueError("observation wait must be within five seconds")
        deadline = clock()+timeout_s
        after = clock() if fresh else None
        transient = ("no live frames", "insufficient 167 ms of observation history",
                     "missing recent observation frame", "gap in observation stream")
        while True:
            if fresh:
                with self.changed:
                    while not self.frames or self.frames[-1][0] <= after:
                        if self.error is not None:
                            raise RuntimeError(f"stream failed: {self.error}")
                        if self.stop_event.is_set():
                            raise RuntimeError("stream stopped during observation acquisition")
                        remaining = deadline-clock()
                        if remaining <= 0:
                            raise RuntimeError("no newly received valid observation history before deadline")
                        self.changed.wait(remaining)
            try:
                result = self.snapshot()
                if clock() > deadline:
                    raise RuntimeError("observation acquisition exceeded its deadline")
                return result
            except ValueError as exc:
                if str(exc) not in transient:
                    raise RuntimeError(f"invalid observation: {exc}") from exc
                remaining = deadline-clock()
                if remaining <= 0:
                    raise RuntimeError(f"no valid recent observation history: {exc}") from exc
                if fresh:
                    after = clock()  # next history must include another received frame
                else:
                    sleep(min(.02, remaining))

    def health_error(self):
        """Freshness now, plus every recovered gap since the actual plan input."""
        if self.error is not None: return self.error
        with self.lock:
            times=[t for t,_ in self.frames]
            since,gap=self.monitor_since,self.last_gap
        if not times or not 0 <= time.monotonic()-times[-1] <= .250:
            return 'live stream stale'
        if since is None:return None  # no accepted input yet; sampler checks history
        if gap is not None and gap[1] > since:
            return 'live stream interrupted'
        if self.freshness_error is not None and gap is None:
            return self.freshness_error  # an unattributed interruption stays unsafe
        if any(b-a > .250 and b > since for a,b in zip(times,times[1:])):
            return 'live stream interrupted'
        return None

    def begin_plan(self, received_s):
        # Do not clear gap history: an interruption during inference must survive.
        with self.lock:self.monitor_since=float(received_s)

    def end_plan(self):
        with self.lock:self.monitor_since=None

    def diagnostics(self):
        with self.lock:
            rows = list(self.frames)
        return dict(receive_times_s=[t for t, _ in rows],
                    frame_shapes=[list(frame.shape) for _, frame in rows],
                    stream_error=str(self.error) if self.error is not None else None,
                    monitor_since_s=self.monitor_since,last_gap_s=self.last_gap,
                    freshness_error=self.freshness_error)

    def _read(self):
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=2) as sock:
                self.socket = sock
                sock.sendall(b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                buffer, header = bytearray(), False
                while not self.stop_event.is_set():
                    chunk = sock.recv(65536)
                    arrived = time.monotonic()
                    if not chunk: raise ConnectionError("MJPEG stream closed")
                    buffer += chunk
                    if not header:
                        end = buffer.find(b"\r\n\r\n")
                        if end < 0:
                            if len(buffer) > 65536: raise ValueError("oversized HTTP header")
                            continue
                        if b" 200 " not in bytes(buffer[:end]).split(b"\r\n", 1)[0]+b" ":
                            raise ConnectionError("MJPEG HTTP error")
                        del buffer[:end+4]; header = True
                    latest = None
                    while (match := PART.search(buffer)):
                        length = int(match.group(1))
                        if not 0 < length <= 8_000_000: raise ValueError("invalid MJPEG part length")
                        end = match.end()+length
                        if len(buffer) < end: break
                        latest = bytes(buffer[match.end():end]); del buffer[:end]
                    # All complete backlog frames in this receive are discarded except newest.
                    if latest is not None:
                        frame = cv2.imdecode(np.frombuffer(latest,np.uint8),cv2.IMREAD_COLOR)
                        if frame is None: raise ValueError("invalid MJPEG JPEG")
                        with self.changed:
                            if self.frames and arrived-self.frames[-1][0] > .250:
                                # A recovered gap during a blocking WDA request must
                                # remain visible even after it leaves the frame buffer.
                                self.freshness_error='live stream interrupted'
                                self.last_gap=(self.frames[-1][0],arrived)
                            self.frames.append((arrived,frame))
                            self.changed.notify_all()
                    if len(buffer)>8_000_000: raise ValueError("unbounded MJPEG input")
        except Exception as exc:
            if not self.stop_event.is_set():
                with self.changed:
                    self.error=exc
                    self.changed.notify_all()
        finally:
            self.socket=None
