"""Disk reservations between bounded V4 recording batches, before opening a tunnel."""
from functools import lru_cache
import hashlib
import json
import math
import shutil

from trueskate_ai.idm.timed_dataset import FRAME_SHAPE, episode_selection, episode_union, validate_episode_spans
from trueskate_ai.idm.timed_recut import recut_episodes
from v4_runtime import FLOOR, STORAGE_RESERVE


GIB = 1024**3
SCRATCH = 2 * GIB
TAKE = 3 * GIB
SIDECARS = 16 * 1024**2
FRAME_BYTES = math.prod(FRAME_SHAPE) + 8  # RGB and float64 presentation time


@lru_cache(maxsize=32)
def _compact_bytes(rid, receipt, bundle, times, labels):
    """Repeat pack_recut's selector once per immutable set of input bytes."""
    admission = json.loads(receipt)
    row, = json.loads(bundle)["recordings"]
    if (admission["status"] != "admitted" or admission["id"] != rid or row["id"] != rid
            or row["episodes"] != admission["episodes"]
            or hashlib.sha256(labels).hexdigest() != admission["labels_sha256"]):
        raise ValueError("disk reservation disagrees with admission")
    pts = json.loads(times)
    validate_episode_spans(row, len(pts))
    episodes, selection, _ = recut_episodes(pts, json.loads(labels), row["episodes"], episode_selection(row))
    # A compact piece retains one copy of every selected native frame. Its
    # combined bundle is required to hard-link the piece at V4 closure.
    spans = episode_union(episodes, merge_adjacent=True) if selection else episodes
    return sum(n for _, n in spans) * FRAME_BYTES + len(labels) + SIDECARS


def reservation(capture):
    ledger = json.loads((capture / "campaign.json").read_bytes())
    pending = {r["id"] for r in ledger.get("pending_exports", [])}
    admitted = {rid for rid, state in ledger["recordings"].items() if state == "admitted"}
    reserved = 0
    for rid in sorted(admitted - pending):
        folder = capture / rid
        reserved += _compact_bytes(rid, (folder / "admission.json").read_bytes(),
                                   (folder / "admitted-bundle" / "bundle.json").read_bytes(),
                                   (folder / "native_pts.json").read_bytes(), (folder / "labels.json").read_bytes())
    # A pending export can still write its first full RGB array and its
    # compact piece. Do not rely on a partial selector or partially written PTS.
    return reserved + TAKE * len(pending)


def batch_room(capture):
    """Count complete new three-minute takes, subject to the outer two-take cap."""
    reserved = reservation(capture)
    # Storage must start before it can reclaim anything. Keep its reserve
    # even if the collector needs all its own scratch through handoff.
    usable = shutil.disk_usage(capture).free - FLOOR - STORAGE_RESERVE - SCRATCH - reserved
    return max(0, min(2, usable // TAKE))
