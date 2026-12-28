"""Small training frames kept as lossless video, read like an array.

Raw 128 x 288 frames take 110 KB each; lossless H.264 RGB is about six times
smaller and gives back every pixel exactly. ``PackedFrames`` decodes only the
span asked for, so a bundle can be read straight from slow or shared storage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RATE = 60  # nominal; a recording's real times are in its pts file


def write_packed(path, frames):
    """Write (n, height, width, 3) uint8 frames losslessly. Returns the number written."""
    import av
    count = 0
    with av.open(str(path), "w", format="matroska") as out:
        stream = None
        for frame in frames:
            if stream is None:
                stream = out.add_stream("libx264rgb", rate=RATE)
                stream.height, stream.width = frame.shape[:2]
                stream.pix_fmt = "rgb24"
                stream.options = {"crf": "0", "preset": "veryfast"}
            out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            count += 1
        if stream is None:
            raise ValueError("no frames to pack")
        out.mux(stream.encode())
    return count


class PackedFrames:
    dtype = np.dtype(np.uint8)

    def __init__(self, path):
        import av
        self.path = str(Path(path))
        with av.open(self.path) as video:
            stream = video.streams.video[0]
            # From the file's header: counting packets would read all of it. A short file fails when read.
            count = round(video.duration*RATE/av.time_base)
            self.shape = (count, stream.height, stream.width, 3)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if not isinstance(key, slice):
            return self[key:key+1][0] if key >= 0 else self[len(self)+key]
        first, last, step = key.indices(len(self))
        if step != 1:
            raise ValueError("packed frames are read in order")
        out = np.empty((max(0, last-first), *self.shape[1:]), np.uint8)
        if not len(out):
            return out
        import av
        found = 0
        with av.open(self.path) as video:  # opened per read, so threads never share a decoder
            stream = video.streams.video[0]
            stream.thread_count = 1
            video.seek(int(first/RATE/stream.time_base), stream=stream)
            for frame in video.decode(stream):
                index = round(frame.pts*stream.time_base*RATE)
                if index < first:
                    continue
                if index != first+found:
                    raise ValueError("packed frames are missing or out of order")
                out[found] = frame.to_ndarray(format="rgb24")
                found += 1
                if found == len(out):
                    return out
        raise ValueError("packed frames end early")
