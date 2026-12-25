"""Serve short, upright JPEG sequences with their native recording frame order."""
from collections import OrderedDict
import re
import struct
import subprocess
import threading


BATCH_SIZE = 24
MAX_CACHE_BYTES = 32 * 1024 * 1024


def _pack_jpegs(data, count):
    # The mpjpeg muxer supplies byte lengths; JPEG payloads can contain arbitrary bytes.
    part = re.compile(rb"--ffmpeg\r\nContent-type: image/jpeg\r\nContent-length: (\d+)\r\n\r\n", re.I)
    pos = 0
    response = bytearray()
    for _ in range(count):
        header = part.match(data, pos)
        if not header:
            raise ValueError("incomplete native frame batch")
        length = int(header[1])
        first = header.end()
        end = first + length
        if (length < 4 or data[first:first+2] != b"\xff\xd8"
                or data[end-2:end+2] != b"\xff\xd9\r\n"):
            raise ValueError("invalid native JPEG payload")
        response.extend(struct.pack(">I", length))
        response.extend(memoryview(data)[first:end])
        pos = end + 2
    if data[pos:] != b"--ffmpeg\r\n":
        raise ValueError("unexpected native JPEG count")
    return bytes(response)


def _decode(video, expected, seek, *, full_size=False):
    # Select in source PTS before scaling. FFmpeg applies the movie's display matrix
    # automatically, so the width cap applies to the upright frame.
    tolerance = .000002
    start, end = expected[0] - tolerance, expected[-1] + tolerance
    filters = (f"select=between(t\\,{start:.9f}\\,{end:.9f}),"
               "showinfo=checksum=0")
    # Some recordings store squashed pixels plus a display ratio (sar), which JPEG
    # viewers ignore, so write square pixels.
    width = "iw" if full_size else "min(480,iw)"
    filters += f",scale='{width}':'round(ow*ih/iw/sar)',setsar=1"
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-v", "info",
               "-ss", str(seek), "-copyts", "-threads", "2", "-i", str(video),
               "-map", "0:v:0", "-vf", filters, "-frames:v", str(len(expected)),
               "-fps_mode", "passthrough", "-c:v", "mjpeg", "-q:v", "4",
               "-threads", "1", "-f", "mpjpeg", "pipe:1"]
    try:
        result = subprocess.run(command, capture_output=True, check=True, timeout=20)
    except subprocess.SubprocessError as error:
        raise ValueError("native frame batch decode failed") from error
    clock = re.search(rb"config in time_base:\s*(\d+)/(\d+)", result.stderr)
    pts = re.findall(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", result.stderr)
    if not clock or len(pts) != len(expected):
        raise ValueError("native frame batch count differs from timestamp index")
    tick = int(clock[1]) / int(clock[2])
    if any(abs(int(value)*tick - stamp) > tolerance for value, stamp in zip(pts, expected)):
        raise ValueError("decoded JPEGs do not match the requested native timestamps")
    return _pack_jpegs(result.stdout, len(expected))


class NativeFrameBatches:
    def __init__(self, sources, max_bytes=MAX_CACHE_BYTES):
        self.sources = sources
        self.max_bytes = max_bytes
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.lock = threading.Lock()
        self.decoders = threading.BoundedSemaphore(2)

    def _cached(self, key):
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]

    def batch(self, source, index):
        row = self.sources[source]
        times = row["times"]
        if not 0 <= index < len(times):
            raise ValueError("unknown native frame")
        key = (source, index)
        cached = self._cached(key)
        if cached is not None:
            return cached
        with self.decoders:
            cached = self._cached(key)
            if cached is not None:
                return cached
            expected = times[index:index + BATCH_SIZE]
            payload = self._read(row, expected)
            with self.lock:
                if key not in self.cache and len(payload) <= self.max_bytes:
                    self.cache[key] = payload
                    self.cache_bytes += len(payload)
                    while self.cache_bytes > self.max_bytes:
                        _, evicted = self.cache.popitem(last=False)
                        self.cache_bytes -= len(evicted)
            return payload

    @staticmethod
    def _read(row, expected, *, full_size=False):
        seek = max(0., expected[0] - row.get("first_pts", row["times"][0]) - .5)
        try:
            return _decode(row["video"], expected, seek, full_size=full_size)
        except ValueError:
            if not seek:
                raise
            # Edit lists can place a seek in a different edit.
            return _decode(row["video"], expected, 0., full_size=full_size)

    def frame(self, source, index):
        """Return one original-resolution frame for a paused inspection."""
        row = self.sources[source]
        if not 0 <= index < len(row["times"]):
            raise ValueError("unknown native frame")
        with self.decoders:
            return self._read(row, [row["times"][index]], full_size=True)[4:]
