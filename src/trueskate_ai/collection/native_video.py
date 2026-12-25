"""Decode each source frame with the PTS attached by the same decoder."""
import math
import os

import av


def native_decode_threads():
    raw=os.environ.get('TRUESKATE_NATIVE_DECODE_THREADS','4')
    if raw not in ('1','2','3','4'):
        raise ValueError('TRUESKATE_NATIVE_DECODE_THREADS must be 1, 2, 3 or 4')
    return int(raw)


def _open_kwargs():
    """Optional hardware decode (TRUESKATE_NATIVE_HWACCEL=videotoolbox) for offline
    labelling of human footage; the default software path is unchanged."""
    device = os.environ.get('TRUESKATE_NATIVE_HWACCEL')
    if not device:
        return {}
    from av.codec.hwaccel import HWAccel
    return {'hwaccel': HWAccel(device_type=device)}


def native_frames(path, *, trimmed=False):
    """Yield (time, frame) for every shown frame, refusing an incomplete decode.

    `trimmed` allows a clip whose edit list hides some frames, as cutting a video
    on the phone does. The container still counts those frames, so exactly the
    hidden ones may be missing. Rig recordings are never trimmed and stay strict.
    """
    with av.open(str(path), **_open_kwargs()) as movie:
        stream = movie.streams.video[0]
        # H.264 native recordings are frame-parallel. Keep a bounded CPU
        # count on the training Mac; ordering, PTS and corruption checks
        # remain exactly the same while FFmpeg decodes ahead internally.
        stream.thread_type = 'AUTO'
        stream.codec_context.thread_count = native_decode_threads()
        previous = -math.inf
        count = 0
        hidden = 0

        def decoded():
            nonlocal hidden
            for packet in movie.demux(stream):
                hidden += trimmed and packet.is_discard
                yield from packet.decode()

        for frame in decoded():
            t = frame.time
            if frame.is_corrupt or t is None or not math.isfinite(t) or t <= previous:
                raise ValueError(f"invalid native frame {count} at {t}")
            previous = t
            count += 1
            yield t, frame
        if count < 2 or (stream.frames and count != stream.frames - hidden):
            raise ValueError(f"incomplete native decode: {count} of {stream.frames - hidden}, last PTS {previous}")


def swscale_threads():
    """Explicit optional conversion thread cap; the historical automatic path remains default."""
    raw=os.environ.get('TRUESKATE_SWSCALE_THREADS')
    if raw is None:
        return None
    if raw not in ('1','2','3','4'):
        raise ValueError('TRUESKATE_SWSCALE_THREADS must be 1, 2, 3 or 4')
    return int(raw)


def make_swscale_reformatter():
    from av.video.reformatter import VideoReformatter
    ref=VideoReformatter()
    threads=swscale_threads()
    if threads is None:
        return ref.reformat
    def reformat(frame,**kwargs):
        return ref.reformat(frame,threads=threads,**kwargs)
    return reformat
