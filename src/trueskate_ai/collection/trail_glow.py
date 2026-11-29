"""Experimental first-visible trail measurement in native frames around a known command."""
from dataclasses import dataclass

import numpy as np

from .pico_labels import DISC_PX


def patch_warmth(frame_bgr, xy):
    """Inner-disc minus surrounding-ring red/blue contrast at a normalized position.

    Supply uint8 BGR resized to the device's logical resolution. Radii use logical
    pixels. The ring is clipped to the image at screen boundaries.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
        raise ValueError('expected a logical-size uint8 BGR frame')
    h, w = frame_bgr.shape[:2]
    if len(xy) != 2 or not all(0 <= q <= 1 for q in xy):
        raise ValueError('glow point lies outside the screen')
    x, y = xy[0]*w, xy[1]*h
    left, right = max(0, int(x)-24), min(w, int(x)+25)
    top, bottom = max(0, int(y)-24), min(h, int(y)+25)
    yy, xx = np.ogrid[top:bottom, left:right]
    radius_squared = (xx-x)**2 + (yy-y)**2
    inner = radius_squared < DISC_PX**2
    ring = (radius_squared >= 16**2) & (radius_squared < 24**2)
    if not inner.any() or not ring.any():
        raise ValueError('glow patch lacks a disc or background ring')
    cut = frame_bgr[top:bottom, left:right]
    warmth = cut[:,:,2].astype(np.int16) - cut[:,:,0]
    return float(warmth[inner].mean() - warmth[ring].mean())


@dataclass(frozen=True)
class VisibleGlow:
    frame: int
    previous_pts_s: float
    first_pts_s: float
    confirmation: str


def first_visible_glow(pts_s, first, stop, times_ms, xs, ys, score_at, *, origin_xy=None):
    """Measure the earliest confirmed visual onset in the half-open native window.

    score_at(frame_index, normalized_xy) returns patch_warmth for that original
    frame. Supply 8 pre-window baseline frames and at least 2 search frames.
    For frame k+1 the alternate center follows the authored path for the actual
    native PTS interval since k. origin_xy can supply the completed USB start.
    """
    pts = np.asarray(pts_s, dtype=float)
    times = np.asarray(times_ms, dtype=float)
    coords = np.column_stack((xs, ys)).astype(float)
    if first < 8 or stop > len(pts) or stop-first < 2:
        raise ValueError('requires eight baseline and two search frames')
    window = pts[first-8:stop]
    if not np.isfinite(window).all() or np.any(np.diff(window)<=0):
        raise ValueError('native frame timestamps must increase')
    if (times.ndim != 1 or coords.shape != (len(times), 2) or len(times) < 2
            or times[0]!=0 or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0) or not np.isfinite(coords).all()):
        raise ValueError('malformed timed path')
    origin = tuple(coords[0] if origin_xy is None else origin_xy)
    if len(origin)!=2 or not all(0 <= q <= 1 for q in origin):
        raise ValueError('invalid normalized origin')
    thresholds = {}

    def threshold(xy):
        if xy not in thresholds:
            before = np.asarray([score_at(i,xy) for i in range(first-8,first)])
            if not np.isfinite(before).all():
                raise ValueError('nonfinite baseline warmth')
            median = np.median(before)
            thresholds[xy] = median + max(6., 4*1.4826*np.median(abs(before-median)))
        return thresholds[xy]

    def crosses(frame, xy):
        sample = score_at(frame, xy)
        if not np.isfinite(sample):
            raise ValueError('nonfinite frame warmth')
        return sample >= threshold(xy)

    for k in range(first,stop-1):
        if not crosses(k, origin):
            continue
        if crosses(k+1, origin):
            return VisibleGlow(k, float(pts[k-1]), float(pts[k]), 'origin')
        dt_ms = 1000*(pts[k+1]-pts[k])
        forward = tuple(origin[i]+np.interp(dt_ms,times,coords[:,i])-coords[0,i] for i in range(2))
        if all(0 <= q <= 1 for q in forward) and crosses(k+1, forward):
            return VisibleGlow(k, float(pts[k-1]), float(pts[k]), 'forward')
    return None
