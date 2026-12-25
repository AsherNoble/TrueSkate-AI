"""Re-cut admitted timed episodes so no clip opens on an earlier gesture's trail.

A gesture's trail stays on screen after the finger lifts (measured 150–233 ms
at the lift point on XR2 Inbound native video, 2026-12-07; see
research/JOURNAL.md). An admitted episode could start inside that fade: either
after a labelled contact that lifted just before the start (that contact is not
labelled in the episode), or at the head of a valid interval right after an
unlabelled (refused or calibration) contact. The re-cut keeps the existing
episode contract (``oracle_episode``/``validate_episode_spans``) and adds:

* no contact may lift within ``fade_us`` before the episode's first frame;
* the first frame must be at least ``fade_us`` after the start of the valid
  interval holding the episode (the label export starts an interval right
  after an unsupported contact's lift);
* no contact may be active at the first frame (touched down before it and
  lifted at or after it);
* no contact may be active within ``end_margin_us`` of the last frame
  (touched down at or before it and lifted later than ``last - end_margin``):
  every contact inside the clip finishes, and its trail is drawn, before the
  clip ends. The on-screen trace lags the touch, so a lift a few frames before
  the end still cuts the drawing (round-2 audit clips 01/03 lifted 4 and 29 ms
  before the last frame). Spin holds are contacts too.

The re-cut re-runs the recording's own admission selector (the overlap
stride grid with the same clip count, or disjoint clips with the same
lengths) with both rules added. An unlabelled earlier gesture cannot be
pulled into a clip, so such clips move forward past its fade; a labelled one
is either fully inside the new clip or faded before it starts. When the
original count no longer fits, a finer overlap stride, then shorter disjoint
clips, then fewer clips are used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .timed_contacts import validate_labels
from .timed_dataset import (BUNDLE_SCHEMA, DIRECT_FRAME_TRANSFORM, FRAME_SHAPE, MARKERS, OVERLAP_STRIDES,
                            choose_overlap_profile, episode_selection, episode_union, file_hash, load_bundle,
                            make_frame_transform, select_episode_options, validate_episode_spans,
                            _validate_packed_intervals)

TRAIL_FADE_US = 400_000
END_MARGIN_US = 200_000
MIN_SAME_TRACK_GAP_US = 25_000
BOARD_TRACKS = (0, 1)
RECUT_SCHEMA = "timed-episode-trail-recut-v3"


def trail_clear(t_us, labels, a, fade_us=TRAIL_FADE_US):
    """True when frame ``a`` shows no earlier contact or its trail."""
    first = int(t_us[a])
    if any(c["down_us"] < first and c["up_us"] >= first-fade_us for c in labels["contacts"]):
        return False
    lo = next((lo for lo, hi in labels["valid_intervals_us"] if lo <= first <= hi), None)
    return lo is not None and first-lo >= fade_us


def end_clear(t_us, labels, a, n, margin_us=END_MARGIN_US):
    """True when every contact touching down by the last frame lifted ``margin_us`` before it."""
    last = int(t_us[a+n-1])
    return not any(c["down_us"] <= last and c["up_us"] > last-margin_us for c in labels["contacts"])


def close_gaps(labels, min_gap_us=MIN_SAME_TRACK_GAP_US):
    """[(lift_us, next_down_us, track)] of same-board-track gaps shorter than ``min_gap_us``."""
    found, last = [], {}
    for c in sorted(labels["contacts"], key=lambda c: c["down_us"]):
        track = c["track"]
        if track in BOARD_TRACKS:
            if track in last and c["down_us"]-last[track] < min_gap_us:
                found.append((last[track], c["down_us"], track))
            last[track] = c["up_us"]
    return found


def gap_clear(t_us, labels, a, n, min_gap_us=MIN_SAME_TRACK_GAP_US, gaps=None):
    """True when no too-short same-finger gap overlaps frames ``a`` .. ``a+n-1``."""
    first, last = int(t_us[a]), int(t_us[a+n-1])
    gaps = close_gaps(labels, min_gap_us) if gaps is None else gaps
    return not any(lift <= last and down >= first for lift, down, _ in gaps)


def clip_clear(t_us, labels, a, n, fade_us=TRAIL_FADE_US, margin_us=END_MARGIN_US):
    return trail_clear(t_us, labels, a, fade_us) and end_clear(t_us, labels, a, n, margin_us)


def _quota_options(lengths):
    """Original clip-length multiset first; then the same number of clips with
    some shortened (600->300->120), then fewer clips, most frames first."""
    from collections import Counter
    from itertools import product
    full = Counter(lengths)
    total = len(lengths)
    options = []
    for k600, k300, k120 in product(range(full[600]+1), range(full[600]+full[300]+1), range(total+1)):
        # Each chosen clip replaces an original clip of the same or greater length.
        if (not 0 < k600+k300+k120 <= total or k600+k300 > full[600]+full[300]):
            continue
        options.append({600: k600, 300: k300, 120: k120})
    options.sort(key=lambda q: (-sum(q.values()), -sum(k*v for k, v in q.items())))
    return [{n: k for n, k in q.items() if k} for q in options]


def recut_episodes(pts_seconds, labels, episodes, selection=None, *, fade_us=TRAIL_FADE_US,
                   end_margin_us=END_MARGIN_US, min_gap_us=MIN_SAME_TRACK_GAP_US):
    """Re-run the admission selector on the same recording with the trail rule added.

    Returns (new_episodes, new_selection, summary). The selector, its stride
    grid and the per-recording clip count stay those of the original
    admission; a finer stride (overlap recordings) or fewer clips (disjoint
    recordings) is used only when the original count no longer fits.
    """
    validate_labels(labels)

    def admit(t_us, labels, a, n):
        return clip_clear(t_us, labels, a, n, fade_us, end_margin_us)

    if selection is not None:
        selection = episode_selection({"episode_selection": selection})
        strides = tuple(s for s in OVERLAP_STRIDES if s <= selection["stride_frames"])
        new, new_selection = choose_overlap_profile(pts_seconds, labels, len(episodes), strides, admit=admit)
        new_selection = new_selection or selection
    else:
        new_selection = None
        new = select_episode_options(pts_seconds, labels, _quota_options([n for _, n in episodes]), admit=admit)
    new = sorted(map(list, new))
    gaps = close_gaps(labels, min_gap_us) if min_gap_us else []
    t_us = np.rint(np.asarray(pts_seconds, dtype=float)*1e6).astype(np.int64)
    gap_dropped = [e for e in new if not gap_clear(t_us, labels, *e, gaps=gaps)]
    new = [e for e in new if e not in gap_dropped]
    if new:
        validate_episode_spans(dict(episodes=new, **({"episode_selection": new_selection} if new_selection else {})),
                               len(pts_seconds))
    old = {tuple(e) for e in episodes}
    summary = dict(kept=sum(tuple(e) in old for e in new), old=len(episodes), new=len(new),
                   removed=[list(e) for e in sorted(old - {tuple(e) for e in new})],
                   added=[e for e in new if tuple(e) not in old],
                   stride_changed=bool(selection and new_selection != selection),
                   gap_dropped=gap_dropped, close_gaps=len(gaps))
    return new, new_selection, summary


def admitted_inputs(folder):
    """Admission, admitted row, native PTS (seconds) and labels of one capture,
    read from its admitted-bundle copy and bound to the admission by hashes."""
    folder = Path(folder)
    admission = json.loads((folder/"admission.json").read_text())
    if admission.get("status") != "admitted":
        raise ValueError("recording is not admitted")
    manifest = folder/"admitted-bundle"/"bundle.json"
    rows = json.loads(manifest.read_text())["recordings"]
    if len(rows) != 1 or rows[0]["id"] != admission["id"] or rows[0]["episodes"] != admission["episodes"]:
        raise ValueError("admitted bundle does not match admission")
    row = rows[0]
    if file_hash(manifest.parent/row["labels"]) != admission["labels_sha256"]:
        raise ValueError("labels differ from admission")
    labels = validate_labels(json.loads((manifest.parent/row["labels"]).read_text()))
    pts = np.load(manifest.parent/row["pts"], allow_pickle=False).tolist()
    return admission, row, pts, labels


def recut_list(folders, *, fade_us=TRAIL_FADE_US, end_margin_us=END_MARGIN_US, min_gap_us=MIN_SAME_TRACK_GAP_US,
               log=print):
    """Re-cut episode spans for each admitted capture without decoding video."""
    records = []
    for folder in folders:
        folder = Path(folder)
        admission, row, pts, labels = admitted_inputs(folder)
        episodes, selection, changes = recut_episodes(pts, labels, admission["episodes"], episode_selection(row),
                                                      fade_us=fade_us, end_margin_us=end_margin_us,
                                                      min_gap_us=min_gap_us)
        records.append(dict(id=admission["id"], capture=str(folder), split=row.get("split"), park=row.get("park"),
                            admission_sha256=file_hash(folder/"admission.json"),
                            labels_sha256=admission["labels_sha256"], video_sha256=admission["video_sha256"],
                            bundle_digest=admission["bundle_digest"], old_episodes=admission["episodes"],
                            old_selection=row.get("episode_selection"), episodes=episodes,
                            episode_selection=selection, changes=changes))
        log(f"{admission['id']}: {len(admission['episodes'])} -> {len(episodes)} episodes, {changes['kept']} unchanged")
    return dict(schema=RECUT_SCHEMA, fade_us=fade_us, end_margin_us=end_margin_us, min_gap_us=min_gap_us,
                recordings=records)


def _verified_admitted_frames(folder, admission, row, pts, intervals):
    """Reuse only native indices proven present in the exact original admission."""
    root = folder/"admitted-bundle"
    if not (root/row["frames"]).is_file():
        return None  # Metadata-only copies still have their source movie.
    packed = row.get("packed_intervals", [[0, len(pts)]])
    if not all(any(a <= start and start+n <= a+size for a, size in packed)
               for start, n in intervals):
        return None
    identity, records = load_bundle(root/"bundle.json")
    if identity != admission["bundle_digest"] or len(records) != 1:
        raise ValueError("admitted frames do not match admission digest")
    if (not np.array_equal(np.load(root/row["pts"], allow_pickle=False), pts)
            or file_hash(root/row["labels"]) != admission["labels_sha256"]):
        raise ValueError("admitted frame timestamps or labels differ from capture")
    return records[0][1]


def pack_recut(sources, out, *, fade_us=TRAIL_FADE_US, end_margin_us=END_MARGIN_US, min_gap_us=MIN_SAME_TRACK_GAP_US,
               frame_transform=DIRECT_FRAME_TRANSFORM, log=print, finish=True):
    """Decode each admitted native movie and write a re-cut training bundle.

    ``sources``: list of dicts with ``folder`` (capture folder holding
    admission.json, labels.json, native_pts.json, native.mp4 and
    admitted-bundle/bundle.json) and ``campaign`` (provenance text).
    Writes ``out/bundle.json`` (one row per recording, the loader's schema)
    plus ``out/recut.json`` (old -> new spans and source hashes).
    """
    from trueskate_ai.collection.native_video import native_frames
    from trueskate_ai.collection.skateboards import CATALOGUE, condition
    out = Path(out).resolve()
    if out.exists():
        raise FileExistsError(out)
    staging = out.with_name(out.name+".partial")
    staging.mkdir(parents=True, exist_ok=True)
    transform = make_frame_transform(frame_transform)
    rows, provenance = [], []
    for source in sources:
        folder = Path(source["folder"]).resolve()
        admission = json.loads((folder/"admission.json").read_text())
        if admission.get("status") != "admitted":
            raise ValueError("recording is not admitted")
        name = admission["id"]
        if any((folder/m).exists() for m in MARKERS):
            raise ValueError("contaminated capture folder")
        old = json.loads((folder/"admitted-bundle"/"bundle.json").read_text())["recordings"]
        if len(old) != 1 or old[0]["id"] != name or old[0]["episodes"] != admission["episodes"]:
            raise ValueError("admitted bundle does not match admission")
        old = old[0]
        if old.get("frame_transform") != frame_transform:
            raise ValueError("admitted bundle used a different frame transform")
        labels_bytes = (folder/"labels.json").read_bytes()
        if file_hash(folder/"labels.json") != admission["labels_sha256"]:
            raise ValueError("labels differ from admission")
        labels = validate_labels(json.loads(labels_bytes))
        pts = json.loads((folder/"native_pts.json").read_text())
        selection = episode_selection(old)
        episodes, selection, changes = recut_episodes(pts, labels, admission["episodes"], selection, fade_us=fade_us,
                                                      end_margin_us=end_margin_us, min_gap_us=min_gap_us)
        done = folder.name
        target = staging/name
        if (target/"done.json").exists():
            prior = json.loads((target/"done.json").read_text())
            if prior["episodes"] == episodes:
                rows.append(prior["row"]); provenance.append(prior["provenance"])
                log(f"{name}: reused"); continue
        target.mkdir(exist_ok=True)
        if not episodes:
            provenance.append(dict(id=name, campaign=source.get("campaign"), episodes=[], changes=changes))
            log(f"{name}: all episodes dropped"); continue
        intervals = _validate_packed_intervals(
            episode_union(episodes, merge_adjacent=True) if selection else episodes, len(pts))
        wanted = np.zeros(len(pts), dtype=bool)
        for a, n in intervals:
            wanted[a:a+n] = True
        video = folder/"native.mp4"
        if file_hash(video) != admission["video_sha256"] or labels["source"]["video_sha256"] != admission["video_sha256"]:
            raise ValueError("native movie differs from admission")
        frames = np.lib.format.open_memmap(target/"frames.npy", mode="w+", dtype=np.uint8, shape=(len(pts), *FRAME_SHAPE))
        times = np.empty(len(pts), dtype=float)
        admitted_frames = _verified_admitted_frames(folder, admission, old, pts, intervals)
        if admitted_frames is not None:
            times[:] = pts
            for a, length in intervals:
                frames[a:a+length] = admitted_frames[a:a+length]
            del admitted_frames
        else:
            count = 0
            for i, (t, frame) in enumerate(native_frames(video)):
                if i >= len(pts) or t != pts[i]:
                    raise ValueError("decoded native PTS differ from native_pts.json")
                times[i] = t
                if wanted[i]:
                    frames[i] = transform(frame)
                count += 1
            if count != len(pts):
                raise ValueError("incomplete native decode")
        frames.flush(); del frames
        np.save(target/"pts.npy", times)
        (target/"labels.json").write_bytes(labels_bytes)
        row = {k: old[k] for k in ("id", "group", "split", "park")} | condition(old)
        row.update(episodes=episodes)
        if selection:
            row["episode_selection"] = selection
        row.update(packed_intervals=intervals, frame_transform=frame_transform,
                   frames=f"{name}/frames.npy", pts=f"{name}/pts.npy", labels=f"{name}/labels.json",
                   recut=dict(schema=RECUT_SCHEMA, fade_us=fade_us, end_margin_us=end_margin_us,
                              min_gap_us=min_gap_us, admission_sha256=file_hash(folder/"admission.json"),
                              admitted_bundle_digest=admission["bundle_digest"], admitted_episodes=admission["episodes"],
                              admitted_selection=old.get("episode_selection")))
        record = dict(id=name, campaign=source.get("campaign"), capture=done,
                      admission_sha256=row["recut"]["admission_sha256"], labels_sha256=admission["labels_sha256"],
                      video_sha256=admission["video_sha256"], old_episodes=admission["episodes"],
                      episodes=episodes, changes=changes)
        (target/"done.json").write_text(json.dumps(dict(episodes=episodes, row=row, provenance=record)))
        rows.append(row); provenance.append(record)
        log(f"{name}: {len(admission['episodes'])} -> {len(episodes)} episodes, {changes['kept']} unchanged")
    if not finish:  # resumable partial pass: decoded recordings stay in OUT.partial
        return None
    if any("skateboard" in row for row in rows):
        (staging/"skateboards.json").write_bytes(CATALOGUE.read_bytes())
    manifest = staging/"bundle.json"
    manifest.write_text(json.dumps(dict(schema=BUNDLE_SCHEMA, recordings=rows), indent=2))
    identity, _ = load_bundle(manifest)
    for row in rows:
        (staging/row["id"]/"done.json").unlink()
    (staging/"recut.json").write_text(json.dumps(dict(schema=RECUT_SCHEMA, fade_us=fade_us, end_margin_us=end_margin_us,
                                                     min_gap_us=min_gap_us, bundle_sha256=identity,
                                                     recordings=provenance), indent=1))
    staging.rename(out)
    return identity
