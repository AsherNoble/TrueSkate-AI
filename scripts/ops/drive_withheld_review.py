"""Prepare a withheld-only V4 review. No upload, release or deletion here."""
from fractions import Fraction
import os
from pathlib import Path

from trueskate_ai.collection import pico_training_schedule as schedule
from trueskate_ai.data import drive_archive as archive

import drive_retention as retention
import drive_tranche_queue as queue


def inspect_movie(root, capture, state, rid, *, remember=None):
    """Bind the disposition, movie, exact decoder clock and evidence to the review."""
    status = state["recordings"][rid]
    if status not in (retention.TIMING, retention.FAULT):
        raise ValueError("unknown withheld disposition")
    folder = capture / queue.segment(rid)
    if any(os.path.lexists(root / folder / n) for n in ("admitted-bundle", "labels.json")):
        raise ValueError("conflicting evidence of admission")
    if remember is None:
        remember = lambda name: archive.member(root, name)
    paths = retention.withheld_members(root, capture, state, rid, remember)
    extras = ["plan.json", "recording.json", "cleanup.json"]
    extras += ["receipts.json", "capture.json"] if status == retention.TIMING else ["events.jsonl", "scene.json"]
    paths.extend((folder / name).as_posix() for name in extras)
    files = {name: remember(name) for name in paths}

    def file(name):
        return files[(folder / name).as_posix()]

    def read(name):
        return retention.read(file(name))

    export = read("export.json")
    if (not export.get("uuid") or read("recording.json")["uuid"] != export["uuid"]
            or read("cleanup.json").get("remaining_uuids") != []):
        raise ValueError("uncertain recording ownership or incomplete cleanup")
    clock = read("native-clock.json")
    ticks, scale = clock["pts"], Fraction(clock["time_base"])
    if (not isinstance(ticks, list) or len(ticks) < 2 or scale <= 0
            or any(type(t) is not int for t in ticks) or any(a >= b for a, b in zip(ticks, ticks[1:]))
            or any(type(clock[k]) is not int or clock[k] <= 0 for k in ("width", "height"))
            or read("native_pts.json") != [float(t * scale) for t in ticks]):
        raise ValueError("inconsistent native timeline")
    plan = read("plan.json")
    profile = plan.get("timing_profile")
    duration = (ticks[-1] - ticks[0]) * scale
    if (plan.get("schema") != schedule.SCHEMA or profile not in schedule.LONG_CONTINUOUS_PROFILES
            or plan.get("duration_ms") != schedule.profile_duration_ms(profile)
            or plan.get("target") == "standalone-touch-receiver"
            or duration > schedule.recording_seconds(profile) or len(ticks) < 57 * duration):
        raise ValueError("overlength, uncertain profile or insufficient decoded frames")
    if status == retention.TIMING:
        proof = read("clock-evidence.json")
        if (duration * 1000 < plan["duration_ms"] or read("capture.json").get("status") != "captured"
                or not proof.get("reason") or proof.get("receipts_sha256") != archive.digest(file("receipts.json"))):
            raise ValueError("incomplete timing withhold")
    else:
        proof = read("retry-recovery/proof.json")
        if (proof.get("deferred_predecessor") or proof.get("events_sha256") != archive.digest(file("events.jsonl"))
                or proof.get("scene_sha256") != archive.digest(file("scene.json"))
                or os.path.lexists(root / folder / "capture.json")):
            raise ValueError("uncertain or linked fault evidence")
    hashes = {name: export["sha256"] if path.name == "native.mp4" else archive.digest(path)
              for name, path in files.items()}
    return dict(disposition=status, movie_bytes=export["bytes"], frames=len(ticks), duration_s=float(duration),
                files=hashes)


def draft(directory, pins, decisions, *, guard):
    """Under the normal exclusive booking and queue lock, inspect exactly the nominated IDs.

    The caller supplies independent closure pins and a positive per-ID dependency
    review. Any other reserved ID remains protected. The returned draft is inert.
    """
    guard()
    handoff = queue.read_handoff(directory)
    root, manifest, ledger = queue.closed_is_current(handoff)
    if handoff["remote_root"] != archive.DEFAULT_REMOTE or root != Path.home() / "trueskate-evidence":
        raise ValueError("require dedicated synthetic evidence")
    fields = {"tranche", "manifest_sha256", "ledger_sha256", "bundle_digest", "bundle_index_sha256"}
    if set(pins) != fields or not decisions:
        raise ValueError("require independent closure pins and review")
    ids = sorted(queue.segment(rid) for rid in decisions)
    reserved = [r["id"] for r in retention.read(manifest)["recordings"]]
    if len(reserved) != len(set(reserved)) or not set(ids) <= set(reserved) - set(handoff["recording_ids"]):
        raise ValueError("candidate must be a reserved non-admitted take")
    for decision in decisions.values():
        if (set(decision) != {"inactive_synthetic", "active", "human", "audit", "protected", "overlength", "uncertain"}
                or decision["inactive_synthetic"] is not True
                or any(v is not False for k, v in decision.items() if k != "inactive_synthetic")):
            raise ValueError("unconfirmed or protected take")
    review = dict(pins, inactive_withheld_ids=ids, inactive_compact_ids=[],
                  protected_ids=sorted(set(reserved) - set(ids)), dependencies_cleared=True)
    _, _, state, *_ = retention.checked_scope(directory, handoff, review)
    if state.get("pending_exports") != [] or state.get("physical_epoch"):
        raise ValueError("unsettled campaign")
    evidence = {}
    for rid in ids:
        guard()
        evidence[rid] = inspect_movie(root, ledger.parent.relative_to(root), state, rid)
    guard()
    if queue.read_handoff(directory) != handoff:
        raise ValueError("closure changed during inspection")
    return dict(review, dependencies_cleared=False, withheld_evidence=evidence)
