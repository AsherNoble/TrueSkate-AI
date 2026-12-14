"""Finish one closed V4 queue under its existing exclusive storage supervisor.

The caller owns the board, marker, verified release and canonical collector
postflight. No eviction or collection release is performed here.
"""
import copy
from contextlib import contextmanager, ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

RELEASE = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and sys.flags.isolated:
    # Use the collector's exact release, never the caller's current working tree.
    sys.path[:0] = [str(RELEASE / "scripts/ops"), str(RELEASE / "src")]
    vendor = Path.home() / "trueskate-ai-releases/pico-episodes-5f7d9feb/vendor"
    if vendor.is_dir():
        sys.path.append(str(vendor))

import drive_tranche_queue as queue
from drive_retention_evict import booking_guard, regular, require_exclusive, verified_restore
from trueskate_ai.data import drive_archive as archive, idm_archive as idm

FLOOR = 50 * 1024**3
RESERVE = 256 * 1024**2


def _reviewed_booking(current, owner, pins):
    """Only the independently reviewed deferred tmp task and free note can coexist."""
    note = current.get("now")
    rows = current["requests"]
    scheduled = [r for r in rows if r.get("status") == "scheduled"]
    if len(scheduled) != 1 or not isinstance(note, dict):
        raise RuntimeError("expected the reviewed board entries")
    row, = scheduled
    if (pins != (archive.identity(row), archive.identity(note))
            or row.get("exclusive") is not False or row.get("until") or row.get("who") == owner
            or not row.get("need", "").startswith(f"Tidy {Path.home()}/trueskate-ai-runtime/tmp:")
            or "Stops if the busy lock appears." not in row["need"]
            or "anything modified in the last 48 h" not in row["need"]
            or not note.get("until", "").startswith("free from ")
            or "busy lock released" not in note.get("what", "")
            or note.get("fine_alongside") != "anything booked below"
            or any(r.get("status") == "pending" for r in rows)):
        raise RuntimeError("conflicting or unreviewed board state")
    # The board itself is never written. Check all other reservations normally.
    require_exclusive({"requests": [r for r in rows if r is not row]}, owner)


@contextmanager
def _evidence_lease(directory, scratch, result, owner, seconds, pins):
    """Bind a read-only V4 verification window to its own queue, marker and locks."""
    home = Path.home()
    runtime = home / "trueskate-ai-runtime/tmp"
    evidence = home / "trueskate-evidence"
    handoff_path = regular(directory / "handoff.json")
    handoff_sig = archive.signature(handoff_path)
    handoff = queue.read_handoff(directory)
    match = re.fullmatch(r"round4([a-z]+)-([0-9]{8})", handoff["tranche"])
    if not match or handoff["root"] != str(evidence) or handoff["remote_root"] != archive.DEFAULT_REMOTE:
        raise ValueError("require dedicated V4 evidence")
    letter, date = match.groups()
    suffix = f"ROUND4{letter.upper()}-{date}"
    campaign = evidence / f"M1-RECURSIVE-{suffix}"
    proof = evidence / f"IDM-DRIVE-TRANCHE-{suffix}"
    captures = campaign / "captures"
    if (directory != proof / "queue" or directory.resolve(strict=True) != directory
            or evidence / handoff["ledger"] != captures / "campaign.json"
            or (evidence / handoff["manifest"]).parent != campaign
            or Path(handoff["bundle"]["root"]) != campaign / f"closed-v4{letter}/bundle"
            or RELEASE.parent != proof or RELEASE.resolve(strict=True) != RELEASE
            or not scratch.is_relative_to(home / "trueskate-ai-releases")
            or not regular(result).is_relative_to(home / "trueskate-ai-releases")
            or owner != "codex drive-" + handoff["tranche"]):
        raise ValueError("unexpected V4 verification paths or owner")
    bounded = queue.drain_guard(owner, seconds, 1, monitor_pressure=True)
    marker = runtime / "RIG-BUSY-curved-recording"
    marker_sig = archive.signature(regular(marker))
    pause = runtime / ("PAUSE-drive-round4" + letter)
    locks = []

    def check():
        bounded()
        if archive.signature(regular(handoff_path)) != handoff_sig:
            raise RuntimeError("queue handoff changed")
        if (archive.signature(regular(marker)) != marker_sig or os.path.lexists(pause)
                or not regular(captures / "PAUSE").is_file()):
            raise RuntimeError("verification marker or hold changed")
        for path, stream in locks:
            if not os.path.samestat(regular(path).stat(), os.fstat(stream.fileno())):
                raise RuntimeError("campaign lock replaced")
        board = regular(home / "Desktop/RIG-BOARD.json")
        _reviewed_booking(json.loads(board.read_bytes()), owner, pins)

    check()
    with ExitStack() as stack:
        for name in ("campaign.lock", "offline-label-worker.lock"):
            path = regular(captures / name)
            stream = stack.enter_context(path.open("rb"))
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            locks.append((path, stream))
        check()
        yield check


def _thread_setting(key):
    value = os.environ.get(key)
    return "unset" if value is None else value if value in ("1","2","3","4") else "other"


def _read_child_timing(stage, expected_index, parent_elapsed):
    # This file can never substitute for a fresh checked.json admission proof.
    path = regular(stage / "child-timing.json")
    if path.stat().st_size > 1024:
        raise ValueError("oversized child timing")
    raw = path.read_bytes()
    data = json.loads(raw)
    durations = ("members_seconds", "loader_seconds", "registered_seconds", "child_seconds")
    flags = ("native_threads", "scaler_threads")
    if (type(data) is not dict or set(data) != {*durations, *flags, "lazy", "index_sha256"}
            or data["index_sha256"] != expected_index or type(data["lazy"]) is not bool
            or any(data[key] not in ("1","2","3","4","unset","other") for key in flags)
            or any(type(data[key]) is not float or not 0 <= data[key] <= parent_elapsed for key in durations)
            or sum(data[key] for key in durations[:3]) > data["child_seconds"] + 1e-6
            or archive.canonical(data) != raw):
        raise ValueError("invalid child timing")
    return {k: data[k] for k in (*durations, *flags, "lazy")}


def _child(stage, expected_index):
    measure = os.environ.get("TRUESKATE_DRIVE_MEASURE_SAMPLE") == "1"
    if measure:
        started = time.monotonic()
        parts = {}
    index = archive.validate_index(json.loads((stage / "sample.index").read_bytes()))
    if archive.identity(index) != expected_index:
        raise ValueError("sample index changed before deep verification")
    options = {"timings": parts} if measure else {}
    proof = idm.verify_restored_recording(stage / "restore", index, deep=True, **options)
    with (stage / "checked.json").open("xb") as out:
        out.write(archive.canonical(proof))
    if measure:
        parts.update(child_seconds=time.monotonic()-started, index_sha256=expected_index,
                     native_threads=_thread_setting("TRUESKATE_NATIVE_DECODE_THREADS"),
                     scaler_threads=_thread_setting("TRUESKATE_SWSCALE_THREADS"),
                     lazy=os.environ.get("TRUESKATE_LAZY_SCOPE_GRIDS") == "1")
        with (stage / "child-timing.json").open("xb") as out:
            out.write(archive.canonical(parts))


def _start(stage, expected_index):
    env = None
    if os.environ.get("TRUESKATE_DRIVE_LAZY_SAMPLE") == "1":
        # Match the bounded collector's existing lazy scope implementation.
        # Restore verification must reproduce the raw movie, without memos.
        env = os.environ.copy()
        for key in ("TRUESKATE_NATIVE_DECODE_CACHE", "TRUESKATE_STOCK_WITNESS_CACHE",
                    "TRUESKATE_NATIVE_HWACCEL", "TRUESKATE_PRIME_DISPATCH_GRIDS",
                    "TRUESKATE_STREAM_SCENERY"):
            env.pop(key, None)
        env["TRUESKATE_LAZY_SCOPE_GRIDS"] = "1"
        for key in ("TRUESKATE_NATIVE_DECODE_THREADS", "TRUESKATE_SWSCALE_THREADS"):
            env[key] = "1" if env.get(key) == "1" else "2"
    return subprocess.Popen(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(stage), expected_index],
        cwd=stage, start_new_session=True, stdin=subprocess.DEVNULL, env=env,
    )


def _stop(child):
    if child.poll() is not None:
        child.wait()
        return
    # Only the scratch verifier runs in this new process group. On macOS
    # the group can disappear between poll and killpg, even with EPERM.
    try:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=3)
    except (PermissionError, ProcessLookupError) as exc:
        # A signal error is benign only after reaping the exact child. Never
        # retry an uncertain group ID or wait indefinitely for a live worker.
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            raise exc from None


def _check_source(directory, handoff, result, provenance, sample):
    # Imported only on the combined collector + storage release.
    from v4_handback import closed_result, check_settled

    closure = closed_result(result)
    root, manifest, ledger = queue.closed_is_current(handoff)
    check_settled(closure, manifest.read_bytes(), ledger.read_bytes())
    regular(ledger.parent / "PAUSE")
    bundle = handoff["bundle"]
    if (result["collector_release_commit"] != provenance["collector"]
            or result["status"].get("stage") != "close"
            or json.loads(regular(Path(bundle["root"]).parent / "handoff.json").read_bytes()) != closure
            or closure["manifest"] != str(manifest) or closure["capture"] != str(ledger.parent)
            or closure["bundle_root"] != bundle["root"] or closure["bundle_digest"] != bundle["digest"]
            or set(bundle["recording_ids"]) != {r["id"] for r in closure["admitted"] if r["trainable_clips"]}
            or sample not in bundle["recording_ids"] or queue.read_handoff(directory) != handoff):
        raise ValueError("sample or closed tranche disagrees with collector")
    for row in closure["admitted"]:
        admission = ledger.parent / queue.segment(row["id"]) / "admission.json"
        if archive.digest(regular(admission)) != row["admission_sha256"]:
            raise ValueError("source admission changed")
    for name, sha in provenance["collector_verifier_sha256"].items():
        if archive.digest(archive.member(RELEASE, name)) != sha:
            raise ValueError("collector verifier changed")
    return root


def finish(directory, store, scratch, *, owner, max_seconds, result_path, result_sha256,
           release_sha256, sample, index_sha256, reviewed_board=None):
    """Return a positive sample proof only after both branches have joined.

    Call outside queue_lock, after a defer_bundle drain has joined all workers.
    store.guard must supervise the current board, competing bookings and holds.
    Supply independently retained hashes. The caller must still check the Drive
    listings independently and validate this proof before cleanup or release.
    """
    if not owner or not owner.strip() or not 0 < max_seconds <= 1800:
        raise ValueError("require a bounded storage booking")
    stage_parent = Path(scratch).absolute()
    info = stage_parent.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
            or stage_parent.resolve(strict=True) != stage_parent
            or stage_parent.is_relative_to(directory.resolve())):
        raise ValueError("require private scratch outside the queue")
    with ExitStack() as stack:
        if reviewed_board is None:
            bounded = booking_guard(owner, max_seconds, monitor_pressure=True)
        else:
            bounded = stack.enter_context(_evidence_lease(
                directory, stage_parent, result_path, owner, max_seconds, reviewed_board))
        return _finish(directory, store, stage_parent, bounded, result_path, result_sha256,
                       release_sha256, sample, index_sha256)


def _finish(directory, store, stage_parent, bounded, result_path, result_sha256,
            release_sha256, sample, index_sha256):
    source_signature = archive.signature(regular(result_path))
    child = None

    def guard():
        bounded()
        store.guard()
        if archive.signature(regular(result_path)) != source_signature:
            raise RuntimeError("collector result changed during verification")
        if shutil.disk_usage(stage_parent).free < FLOOR + RESERVE:
            raise RuntimeError("insufficient restore headroom")
        if child is not None and child.poll() not in (None, 0):
            raise RuntimeError("deep sample verifier failed")

    def pinned(path, expected):
        raw = regular(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("independent input hash mismatch")
        return json.loads(raw)

    guard()
    with queue.queue_lock(directory):
        handoff = queue.read_handoff(directory)

        def preflight():
            guard()
            source = pinned(result_path, result_sha256)
            pins = pinned(RELEASE / "STORAGE-RELEASE.json", release_sha256)
            if os.getenv("TRUESKATE_PARK_PROFILE") != "round4" or pins["park_profile"] != "round4":
                raise ValueError("wrong collector park profile")
            root = _check_source(directory, handoff, source, pins, sample)
            if stage_parent.is_relative_to(root.resolve()):
                raise ValueError("restore scratch must be outside the evidence tree")
            state = queue.progress(directory, handoff)
            if state["pending"] or state["bundle_verified"]:
                raise ValueError("require all recording receipts and an unpublished bundle receipt")
            receipt = json.loads(regular(directory / "receipts" / (sample + ".json")).read_bytes())
            if receipt["index_sha256"] != index_sha256:
                raise ValueError("independent sample index differs")
            admitted = {r["id"]: r["admission_sha256"] for r in source["handoff"]["admitted"]}
            return pins, receipt, admitted[sample]

        pins, receipt, admission_sha = preflight()
        guarded = copy.copy(store)
        guarded.guard = guard
        remote = receipt["archive"]
        index = archive.load_remote_index(guarded, remote)
        if archive.identity(index) != index_sha256:
            raise ValueError("remote sample differs from independent receipt")
        admission_name = index["metadata"]["recording_path"] + "/admission.json"
        if archive.members(index, [admission_name])[0]["sha256"] != admission_sha:
            raise ValueError("sample index does not carry the closed admission")
        packed = sum(row["bytes"] for row in index.get("packs", []))
        required = packed + sum(row["bytes"] for row in index["files"])
        if shutil.disk_usage(stage_parent).free < FLOOR + RESERVE + required:
            raise ValueError("insufficient room for full sample and packed bytes")
        with tempfile.TemporaryDirectory(dir=stage_parent, prefix="verify-") as name:
            stage = Path(name)
            (stage / "sample.index").write_bytes(archive.canonical(index))
            start = time.monotonic()
            restored = archive.restore(guarded, remote, stage / "restore", expected_index=index_sha256)
            verified_restore(index, restored)
            if packed and restored["downloaded_pack_bytes"] != packed:
                raise ValueError("incomplete packed sample")
            guard()
            split = time.monotonic()
            proof = {}
            timings = {}

            def join():
                joining = time.monotonic()
                while child.poll() is None:
                    guard()
                    time.sleep(0.25)
                guard()
                timings.update(before_join_seconds=joining-split, wait_for_child_seconds=time.monotonic()-joining)
                admission = json.loads(regular(stage / "checked.json").read_bytes())
                if (admission["checked"] is not True or admission["deep"] is not True
                        or admission["recording"] != sample or admission["files"] != restored["files"]
                        or admission["bundle_digest"] != index["metadata"]["bundle_digest"]):
                    raise ValueError("deep verification identity mismatch")
                if os.environ.get("TRUESKATE_DRIVE_MEASURE_SAMPLE") == "1":
                    timings["child"] = _read_child_timing(stage, index_sha256, time.monotonic()-split)
                preflight()
                proof.update(recording=sample, restore=restored, admission=admission,
                             collector_commit=pins["collector"], verifier_sha256=pins["collector_verifier_sha256"],
                             collector_release_tar_sha256=pins["collector_release_tar_sha256"],
                             park_profile=pins["park_profile"], source_result_sha256=result_sha256,
                             storage_release_sha256=release_sha256, restore_seconds=split-start)

            child = _start(stage, index_sha256)
            try:
                queue.publish_training_bundle(directory, handoff, guarded, before_commit=join)
            finally:
                _stop(child)
            guard()
            if not proof or not queue.progress(directory, handoff)["complete"]:
                raise RuntimeError("missing positive sample proof or bundle receipt")
            proof.update(bundle_index_sha256=archive.digest(regular(directory / "training-bundle.index")),
                         publish_and_admission_seconds=time.monotonic()-split)
            if os.environ.get("TRUESKATE_DRIVE_MEASURE_SAMPLE") == "1":
                proof["sample_timings"] = timings
            return proof


if __name__ == "__main__":
    if not sys.flags.isolated or len(sys.argv) != 3:
        raise SystemExit("private verifier subprocess only")
    _child(Path(sys.argv[1]), sys.argv[2])
