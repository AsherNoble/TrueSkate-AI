"""Which finger made each board touch, kept beside the immutable execution labels.

``labels.json`` records what the Pico executed. Its track says which Pico slot
played a touch, not which finger the operator uses for that movement. A separate
finger file gives every board touch ``index``, ``middle`` or ``undefined``. Only
the operator's review makes a finger known. Random gestures stay undefined, and
so do touches proposed by an earlier IDM until the operator labels them.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from trueskate_ai.excluded_footage import why_excluded

SCHEMA = "idm-finger-labels-v1"
FINGERS = ("index", "middle")
UNDEFINED = "undefined"
REVIEWED = {"manual", "manual_pattern", "operator_rule"}
SAME_TOUCH_US = 33_000
SAME_TOUCH_XY = .1


def clusters(contacts):
    """Board touches joined by overlap: two fingers down together are different fingers."""
    groups, end = [], None
    for c in sorted((c for c in contacts if c["track"] < 2), key=lambda c: c["down_us"]):
        if end is not None and c["down_us"] <= end:
            groups[-1].append(c)
            end = max(end, c["up_us"])
        else:
            groups.append([c])
            end = c["up_us"]
    return groups


def orientation(group, finger_of):
    """True/False: tracks need swapping or not. None: unknown. Raises if labels disagree."""
    votes = {finger_of(c) != FINGERS[c["track"]] for c in group if finger_of(c) in FINGERS}
    if len(votes) > 1:
        raise ValueError("overlapping touches labelled as the same finger")
    return votes.pop() if votes else None


def trace(labels, plan):
    """Pair each executed board touch with its planned gesture and the origin of its finger."""
    gestures = {g["gesture_id"]: g for g in plan["gestures"]}
    sequences = {s["sequence_id"]: s for s in plan["sequences"]}
    for c in labels["contacts"]:
        if c["track"] == 2:
            continue
        g = gestures.get(c.get("gesture_id"))
        if g is None:
            raise ValueError(f"touch {c.get('gesture_id')} is not in the plan")
        start = c["samples"][0][1:]
        if g["finger"] != c["track"] or math.dist(start, (g["xs"][0], g["ys"][0])) > .02:
            raise ValueError(f"touch {c['gesture_id']} differs from the plan")
        s = sequences[g["sequence_id"]]
        origin = ("random" if s["origin"] == "procedural" else
                  "model" if s.get("label_origin") == "model1-prediction" else "review")
        yield c, g, s, origin


def review_index(report):
    """The operator's earlier role review: (recording, gesture file, index) -> row."""
    return {(r["source_recording"], r["gesture_sha256"], g["gesture_index"]): g
            for r in report["recordings"] for g in r["gestures"]}


def touch_index(batches):
    """(video, down, track) of every detection -> the operator's label of that physical touch.

    ``batches`` holds (catalogue, exported role report) pairs from the touch page.
    """
    found, conflicts = {}, set()
    for catalogue, report in batches:
        roles = {(r["source_recording"], r["gesture_sha256"]): r["gestures"] for r in report["recordings"]}
        for movie in catalogue["movies"]:
            rows = roles.get((movie["id"], movie["gesture_sha256"]))
            if rows is None or len(rows) != len(movie["touches"]):
                raise ValueError(f"finger export does not match its batch: {movie['id']}")
            for touch, row in zip(movie["touches"], rows):
                if row["role"] is None:
                    continue
                for m in touch["members"]:
                    key = (movie["video_sha256"], m["down_us"], m["track"])
                    row_ = dict(role=row["role"], touch=touch["id"], xy=m["xy"])
                    if key in found and found[key]["role"] != row["role"]:
                        conflicts.add(key)
                    found[key] = row_
    for key in conflicts:
        found[key] = dict(found[key], role="conflict")
    return found


def _operator_touch(found, g, s):
    """The operator's label for a replayed touch, and whether it names this exact detection."""
    key = (s["video_sha256"], g["source_down_us"], g["source_track"])
    if key in found:
        return found[key], True
    # A later IDM can find a labelled touch again with a slightly different onset.
    start = (g["xs"][0], g["ys"][0])
    near = {v["touch"]: v for (video, down, _), v in found.items()
            if video == key[0] and abs(down-key[1]) <= SAME_TOUCH_US and math.dist(v["xy"], start) <= SAME_TOUCH_XY}
    return (next(iter(near.values())) if len(near) == 1 else None), False


def resolve(labels, plan, reviewed, found):
    """One recording's touches: gesture id -> finger, reason and the distinct source touch."""
    rows, problems, nearby = {}, [], set()
    for c, g, s, origin in trace(labels, plan):
        finger, touch = UNDEFINED, None
        if origin == "random":
            reason = "random"
        elif why_excluded(sha256=s.get("video_sha256") or ""):
            reason = "excluded recording"
        elif origin == "review":
            index = g["source_gesture_index"]
            touch = f"{s['source_recording']}#{index}"
            row = reviewed.get((s["source_recording"], s["gesture_sha256"], index))
            if row is None:
                reason = "unreviewed"
                if g.get("role") in FINGERS:
                    problems.append(dict(touch=c["gesture_id"], problem="planned finger has no review row"))
            elif row["role"] in FINGERS and row["role_source"] in REVIEWED:
                finger, reason = row["role"], row["role_source"]
                if g.get("role") != finger:
                    problems.append(dict(touch=c["gesture_id"], problem="review changed since the plan",
                                         planned=g.get("role"), reviewed=finger))
            else:
                reason = row["role"] or "unreviewed"
        else:
            row, exact = _operator_touch(found, g, s)
            if row and not exact:
                nearby.add(c["gesture_id"])
            touch = row["touch"] if row else f"{s['video_sha256'][:16]}@{g['source_down_us']}/{g['source_track']}"
            if row and row["role"] in FINGERS:
                finger, reason = row["role"], "manual"
            else:
                reason = row["role"] if row else "unreviewed"
        rows[c["gesture_id"]] = dict(finger=finger, reason=reason, **({"touch": touch} if touch else {}))
    for group in clusters(labels["contacts"]):
        ids = [c["gesture_id"] for c in group]
        # An IDM can split one touch into two that meet. The label belongs to the detection it
        # names; the other fragment takes the other finger, as any overlapping touch does.
        named = {rows[i].get("touch") for i in ids if i not in nearby and rows[i]["finger"] in FINGERS}
        for i in nearby.intersection(ids):
            if rows[i]["finger"] in FINGERS and rows[i]["touch"] in named:
                rows[i].update(finger=UNDEFINED, reason="fragment")
        known = [i for i in ids if rows[i]["finger"] in FINGERS]
        try:
            orientation(group, lambda c: rows[c["gesture_id"]]["finger"])
            mixed = known and any(rows[i]["reason"] == "random" for i in ids)
            problem = "random touch overlaps a labelled one" if mixed else None
        except ValueError as error:
            problem = str(error)
        if problem:
            problems.append(dict(touch=ids, problem=problem))
            for i in known:
                rows[i].update(finger=UNDEFINED, reason="conflict")
    return rows, problems


def summarise(recordings):
    counts, distinct = Counter(), {f: set() for f in FINGERS}
    for r in recordings.values():
        for t in r["touches"].values():
            counts[t["finger"]+"/"+t["reason"]] += 1
            if t["finger"] in FINGERS:
                distinct[t["finger"]].add(t["touch"])
    return dict(touches=dict(sorted(counts.items())),
                distinct_known={f: len(v) for f, v in distinct.items()})


def read(path):
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA or not isinstance(data.get("recordings"), dict):
        raise ValueError("expected an IDM finger file")
    return data


def apply(labels, entry, labels_sha256):
    """Labels with each known finger on its own track and per-touch finger metadata.

    Undefined touches keep the executed track, but ``finger_spans`` marks their
    time as free, so training accepts either finger there. Spans meet halfway
    between neighbouring groups of touches and cover the whole recording.
    """
    if entry is None:
        raise ValueError("recording has no finger labels")
    if entry["labels_sha256"] != labels_sha256:
        raise ValueError("finger labels belong to different execution labels")
    touches = entry["touches"]
    board = [c for c in labels["contacts"] if c["track"] < 2]
    ids = [c.get("gesture_id") for c in board]
    if len(set(ids)) != len(ids) or set(ids) != set(touches):
        raise ValueError("finger labels do not cover exactly this recording's board touches")
    if any(t["finger"] not in (*FINGERS, UNDEFINED) or (t["finger"] in FINGERS and
           (t["reason"] not in REVIEWED or not t.get("touch"))) for t in touches.values()):
        raise ValueError("a known finger needs an operator review")
    moved, spans, previous = {}, [], None
    for group in clusters(board):
        swap = orientation(group, lambda c: touches[c["gesture_id"]]["finger"])
        first, last = group[0]["down_us"], max(c["up_us"] for c in group)
        spans.append([None if previous is None else (previous+first)//2, swap is not None])
        previous = last
        for c in group:
            moved[c["gesture_id"]] = 1-c["track"] if swap else c["track"]
    contacts = []
    for c in labels["contacts"]:
        if c["track"] < 2:
            c = dict(c, track=moved[c["gesture_id"]], **{k: v for k, v in touches[c["gesture_id"]].items()})
        contacts.append(c)
    everything_known = bool(spans) and all(known for _, known in spans)
    return dict(labels, contacts=contacts, finger_spans=spans, roles_known=[everything_known]*2)


def span_targets(labels, query_us):
    """Per query bin: which group of touches it belongs to, and whether its fingers are free."""
    import numpy as np
    spans = labels["finger_spans"]
    index = np.searchsorted(np.array([a for a, _ in spans[1:]], dtype=np.int64), query_us, side="right")
    known = np.array([k for _, k in spans], dtype=bool) if spans else np.zeros(1, bool)
    return dict(finger_span=index.astype(np.int64), finger_free=~known[index])


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
