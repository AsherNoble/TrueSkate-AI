"""Native-video timestamps and completed, held touch positions for the Pico teacher."""
from __future__ import annotations

import numpy as np

from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.data.control_hitboxes import SPIN_TAP_REGION

from .finger_labels import span_targets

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
        intervals = c.get("sample_intervals_us")
        if intervals is not None and len(intervals) != len(samples):
            raise ValueError("expected a clock interval for every completed sample")
        for i, (stamp, x, y) in enumerate(samples):
            if type(stamp) is not int or not previous < stamp < up:
                raise ValueError("invalid completed sample time")
            if intervals is not None:
                lo, hi = intervals[i]
                if type(lo) is not int or type(hi) is not int or not lo <= stamp <= hi:
                    raise ValueError("completed sample outside its clock uncertainty interval")
                if i == 0 and [lo, hi] != list(c.get("down_interval_us", (down, down))):
                    raise ValueError("first sample and press clock intervals disagree")
            previous = stamp
        pts = np.array([s[1:] for s in samples] + [c["lift_xy"]], dtype=float)
        if pts.shape != (len(samples) + 1, 2) or not np.isfinite(pts).all() or np.any((pts < 0) | (pts > 1)):
            raise ValueError("invalid normalized contact coordinates")
        if track == 2:
            # Older captures press the centre; jittered ones anywhere in the inset hitbox.
            x0, y0, x1, y1 = SPIN_TAP_REGION
            if (not np.allclose(pts, pts[0], rtol=0, atol=.000051)
                    or not (x0 - .000051 <= pts[0, 0] <= x1 + .000051 and y0 - .000051 <= pts[0, 1] <= y1 + .000051)):
                raise ValueError("spin changed position or left the spin hitbox")
        for field,stamp in (("down_interval_us",down),("up_interval_us",up)):
            lo,hi=c.get(field,(stamp,stamp))
            if type(lo) is not int or type(hi) is not int or not lo<=stamp<=hi:
                raise ValueError("reported edge outside its clock uncertainty interval")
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
    edge_lo = np.zeros_like(edges)
    edge_hi = np.zeros_like(edges)
    soft_edges = np.zeros_like(edges)
    level_known = np.ones((n,3),bool)
    moves = np.zeros((n,2,2),np.float32)
    move_offsets = np.zeros_like(moves)
    move_xy = np.zeros((n,2,2,2),np.float32)
    move_lo = np.zeros_like(moves)
    move_hi = np.zeros_like(moves)
    move_identified = np.zeros_like(moves, dtype=bool)
    certain_moves = np.zeros((n, 2), dtype=np.int32)
    possible_moves = np.zeros_like(certain_moves)
    held_xy = states[:, [1, 2, 4, 5]].reshape(n, 2, 2)
    xy_lo, xy_hi = held_xy.copy(), held_xy.copy()
    for c in labels["contacts"]:
        if (c.get("up_interval_us", (c["up_us"],)*2)[1] < q[0] or
                c.get("down_interval_us", (c["down_us"],)*2)[0] >= q[-1]+STEP_US):
            continue
        k = c["track"]
        if k < 2:
            previous=c["samples"][0][1:]
            intervals = c.get("sample_intervals_us")
            for ordinal, (stamp,x,y) in enumerate(c["samples"][1:], start=1):
                if x==previous[0] and y==previous[1]:
                    continue
                lo, hi = intervals[ordinal] if intervals is not None else (stamp, stamp)
                # At a boundary, penalize positions outside the measured path's
                # coordinate range while leaving the unresolved ordering free.
                a, b = np.searchsorted(q, [lo, hi])
                if a < b:
                    xy_lo[a:b,k]=np.minimum(xy_lo[a:b,k],np.minimum(previous,(x,y)))
                    xy_hi[a:b,k]=np.maximum(xy_hi[a:b,k],np.maximum(previous,(x,y)))
                previous=(x,y)
                first, last = (lo-int(q[0]))//STEP_US, (hi-int(q[0]))//STEP_US
                if first >= n or last < 0:
                    continue
                if first == last:
                    # A prior sample which might enter this bin can change this
                    # sample's lane even when this sample is definitely in the bin.
                    lane = certain_moves[first, k]
                    if lane == possible_moves[first, k] and lane < 2:
                        move_identified[first,k,lane] = True
                        move_lo[first,k,lane] = (lo-q[first])/STEP_US
                        move_hi[first,k,lane] = (hi-q[first])/STEP_US
                    certain_moves[first, k] += 1
                possible_moves[max(0,first):min(n,last+1),k] += 1
                index=(stamp-int(q[0]))//STEP_US
                if not 0<=index<n:
                    continue
                lane=int(moves[index,k].sum())
                if lane>=2:
                    raise ValueError("more than two position changes in a track's 2 ms bin")
                moves[index,k,lane]=1
                move_offsets[index,k,lane]=(stamp-q[index])/STEP_US
                move_xy[index,k,lane]=x,y
        for kind, timestamp, xy in ((0, c["down_us"], c["samples"][0][1:]), (1, c["up_us"], c["lift_xy"])):
            index = (timestamp - int(q[0])) // STEP_US
            field=("down_interval_us","up_interval_us")[kind]
            lo,hi=c.get(field,(timestamp,timestamp))
            if lo!=hi:
                # An interval can overlap this window even when its centre falls outside.
                overlap=np.maximum(0,np.minimum(q+STEP_US,hi+1)-np.maximum(q,lo))
                soft_edges[:,k,kind]=np.maximum(soft_edges[:,k,kind],overlap/(hi-lo+1))
                level_known[(q>=lo)&(q<hi),k]=False
            if 0 <= index < n:
                if edges[index, k, kind]:
                    raise ValueError("two same-kind edges in one track's 2 ms bin")
                edges[index, k, kind] = 1
                offsets[index, k, kind] = (timestamp - q[index]) / STEP_US
                edge_lo[index,k,kind]=(lo-q[index])/STEP_US
                edge_hi[index,k,kind]=(hi-q[index])/STEP_US
                if lo==hi:
                    soft_edges[index,k,kind]=1
                if k < 2:
                    edge_xy[index, k, kind] = xy
    valid = support_mask(q, labels) & support_mask(q + STEP_US - 1, labels)
    lanes = np.arange(2)
    move_known = (lanes < certain_moves[...,None]) | (lanes >= possible_moves[...,None])
    return dict(level=states[:, [0, 3, 6]], xy=held_xy, xy_lower=xy_lo, xy_upper=xy_hi,
                edges=edges, offsets=offsets, edge_xy=edge_xy, moves=moves,move_offsets=move_offsets,move_xy=move_xy,
                move_known=move_known, move_identified=move_identified,
                move_lower=move_lo, move_upper=move_hi,
                soft_edges=soft_edges,edge_lower=edge_lo,edge_upper=edge_hi,level_known=level_known,
                known=valid[:, None] & np.array(labels["tracks_known"], dtype=bool),
                roles=np.array(labels["roles_known"], dtype=bool),
                **(span_targets(labels, q) if "finger_spans" in labels else {}))
