"""Native-video timestamps and completed, held touch positions for the Pico teacher."""
from __future__ import annotations

import numpy as np

from trueskate_ai.control.live_touch import SPIN_POINT

SCHEMA = "pico-timed-contacts-v1"
STEP_US = 2_000
SPIN_XY = tuple(round(axis * 10000) / 10000 for axis in SPIN_POINT)


def validate_labels(labels):
    if labels.get("schema") != SCHEMA or labels.get("timebase") != "native-video-us":
        raise ValueError("unknown timed contact or clock version")
    for key, length in (("tracks_known", 3), ("roles_known", 2)):
        bits = labels.get(key)
        if not isinstance(bits, list) or len(bits) != length or any(type(b) is not bool for b in bits):
            raise ValueError(f"expected {length} boolean values for {key}")
    if not isinstance(labels.get("source"), dict) or not labels["source"].get("kind"):
        raise ValueError("missing timed contact source")
    if any(role and not known for role, known in zip(labels["roles_known"], labels["tracks_known"])):
        raise ValueError("finger role asserted on an unobserved track")
    end = [None] * 3
    for c in labels["contacts"]:
        track, down, up = c["track"], c["down_us"], c["up_us"]
        if (type(track) is not int or track not in range(3) or type(down) is not int or type(up) is not int
                or down >= up or (end[track] is not None and down <= end[track])):
            raise ValueError("invalid or unordered timed contact")
        end[track] = up
        samples = c["samples"]
        if not samples or samples[0][0] != down:
            raise ValueError("first position must coincide with contact down")
        previous = down - 1
        for stamp, x, y in samples:
            if type(stamp) is not int or not previous < stamp < up:
                raise ValueError("invalid completed sample time")
            previous = stamp
        pts = np.array([s[1:] for s in samples] + [c["lift_xy"]], dtype=float)
        if pts.shape != (len(samples) + 1, 2) or not np.isfinite(pts).all() or np.any((pts < 0) | (pts > 1)):
            raise ValueError("invalid normalized contact coordinates")
        if track == 2 and not np.allclose(pts, SPIN_XY, rtol=0, atol=.000051):
            raise ValueError("spin changed position")
    last = None
    for a, b in labels["valid_intervals_us"]:
        if type(a) is not int or type(b) is not int or a >= b or (last is not None and a <= last):
            raise ValueError("invalid supported timing interval")
        last = b
    return labels


def support_mask(times_us, labels):
    mask = np.zeros(len(times_us), dtype=bool)
    for lo, hi in labels["valid_intervals_us"]:
        mask |= (times_us >= lo) & (times_us <= hi)
    return mask


def sample_states(labels, times_us):
    """Hold the last completed position. Up is exclusive, down is inclusive."""
    times_us = np.asarray(times_us, dtype=np.int64)
    states = np.zeros((len(times_us), 7), dtype=np.float32)
    for c in labels["contacts"]:
        a = np.searchsorted(times_us, c["down_us"])
        b = np.searchsorted(times_us, c["up_us"])
        if a == b:
            continue
        track = c["track"]
        states[a:b, 3 * track] = 1
        if track != 2:
            samples = np.asarray(c["samples"], dtype=np.float64)
            index = np.searchsorted(samples[:, 0], times_us[a:b], side="right") - 1
            states[a:b, 3 * track + 1:3 * track + 3] = samples[index, 1:]
    return states


def query_targets(labels, query_us):
    """One occupancy and two independent edge/offset targets per track per 2 ms bin."""
    q = np.asarray(query_us, dtype=np.int64)
    if q.ndim != 1 or not len(q) or np.any(np.diff(q) != STEP_US):
        raise ValueError("expected consecutive 2 ms query bins")
    states = sample_states(labels, q)
    n = len(q)
    edges = np.zeros((n, 3, 2), np.float32)
    offsets = np.zeros_like(edges)
    edge_xy = np.zeros((n, 2, 2, 2), np.float32)
    for c in labels["contacts"]:
        k = c["track"]
        for kind, timestamp, xy in ((0, c["down_us"], c["samples"][0][1:]), (1, c["up_us"], c["lift_xy"])):
            index = (timestamp - int(q[0])) // STEP_US
            if 0 <= index < n:
                if edges[index, k, kind]:
                    raise ValueError("two same-kind edges in one track's 2 ms bin")
                edges[index, k, kind] = 1
                offsets[index, k, kind] = (timestamp - q[index]) / STEP_US
                if k < 2:
                    edge_xy[index, k, kind] = xy
    valid = support_mask(q, labels) & support_mask(q + STEP_US - 1, labels)
    return dict(level=states[:, [0, 3, 6]], xy=states[:, [1, 2, 4, 5]].reshape(n, 2, 2),
                edges=edges, offsets=offsets, edge_xy=edge_xy,
                known=valid[:, None] & np.array(labels["tracks_known"], dtype=bool),
                roles=np.array(labels["roles_known"], dtype=bool))
