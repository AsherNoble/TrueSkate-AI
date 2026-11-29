"""Decode each source frame with the PTS attached by the same decoder."""
import math

import av


def native_frames(path):
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        # H.264 native recordings are frame-parallel. Keep a bounded CPU
        # count on the training Mac; ordering, PTS and corruption checks
        # remain exactly the same while FFmpeg decodes ahead internally.
        stream.thread_type = 'AUTO'
        stream.codec_context.thread_count = 4
        previous = -math.inf
        count = 0
        for frame in movie.decode(stream):
            t = frame.time
            if frame.is_corrupt or t is None or not math.isfinite(t) or t <= previous:
                raise ValueError(f"invalid native frame {count} at {t}")
            previous = t
            count += 1
            yield t, frame
        if count < 2 or (stream.frames and count != stream.frames):
            raise ValueError(f"incomplete native decode: {count} of {stream.frames}, last PTS {previous}")
