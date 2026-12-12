#!/usr/bin/env python3
"""Durable enqueue/drain for one explicitly closed synthetic IDM tranche.

The collector owns admission and the physical lease. The storage operator
takes an exclusive rig booking before drain or explicitly approved eviction.
Drain copies only; eviction is a separate, dry-run-by-default operation.
"""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import time
import threading

from drive_archive import archive_recording, default_binary, rig_guard
from drive_queue import copy_group
from trueskate_ai.data import drive_archive as ar, idm_archive as idm

SCHEMA = "trueskate-drive-closed-tranche-v1"


def segment(value):
    name = ar.relative(value)
    if "/" in name:
        raise ValueError("tranche and recording IDs must be single path components")
    return name


def write_new(path, content):
    """Keep the first local commit, including after interruption."""
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"existing queue artifact differs: {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def queue_lock(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink():
        raise ValueError("queue directory may not be a symlink")
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(directory / ".lock", flags, 0o600), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def closed_ids(manifest, ledger):
    ids = idm.closed_recording_ids(manifest, ledger.parent, closed=True,
                                   limit=max(1, len(json.loads(manifest.read_bytes())["recordings"])))
    state = json.loads(ledger.read_bytes())["recordings"]
    if set(ids) != {rid for rid, status in state.items() if status == "admitted"}:
        raise ValueError("closed ledger contains admission outside the manifest")
    return ids


def closed_is_current(handoff):
    root = Path(handoff["root"])
    manifest = ar.member(root, handoff["manifest"])
    ledger = ar.member(root, handoff["ledger"])
    if ar.digest(manifest) != handoff["manifest_sha256"] or ar.digest(ledger) != handoff["ledger_sha256"]:
        raise ValueError("closed tranche manifest or ledger changed")
    ids = closed_ids(manifest, ledger)
    if ids != handoff["recording_ids"]:
        raise ValueError("closed tranche admission differs from handoff")
    return root, manifest, ledger


def bundle_handoff(handoff, bundle_root, bundle_digest):
    """Bind the compact or recut training rows back to admitted video truth."""
    if not ar._digest_ok(bundle_digest):
        raise ValueError("supply the exact load_bundle digest")
    root = Path(bundle_root).resolve(strict=True)
    manifest = ar.member(root, "bundle.json")
    records = json.loads(manifest.read_bytes())["recordings"]
    ids = []
    for row in records:
        rid = segment(row["id"])
        if rid not in handoff["recording_ids"] or rid in ids:
            raise ValueError("training bundle must contain unique admitted tranche recordings")
        admission_path = (Path(handoff["ledger"]).parent / rid / "admission.json").as_posix()
        admission = json.loads(ar.member(Path(handoff["root"]), admission_path).read_bytes())
        labels = ar.member(root, row["labels"])
        if (admission.get("status") != "admitted" or admission.get("id") != rid
                or ar.digest(labels) != admission.get("labels_sha256")
                or json.loads(labels.read_bytes())["source"]["video_sha256"] != admission.get("video_sha256")):
            raise ValueError(f"training bundle labels or source identity differs for {rid}")
        ids.append(rid)
    if not ids:
        raise ValueError("training bundle is empty")
    return dict(root=str(root), digest=bundle_digest, manifest_sha256=ar.digest(manifest), recording_ids=ids)


def enqueue(directory, root, manifest, campaign_root, tranche, recording_ids, remote_root,
            bundle_root=None, bundle_digest=None):
    root = Path(root).resolve(strict=True)
    manifest_name = idm.rooted(root, manifest)
    ledger_name = idm.rooted(root, Path(campaign_root) / "campaign.json")
    ids = [segment(value) for value in recording_ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("supply the exact nonempty set of admitted recording IDs")
    manifest_file = ar.member(root, manifest_name)
    ledger_file = ar.member(root, ledger_name)
    manifest_sha = ar.digest(manifest_file)
    ledger_sha = ar.digest(ledger_file)
    admitted = closed_ids(manifest_file, ledger_file)
    if len(admitted) != len(ids) or set(admitted) != set(ids):
        raise ValueError("handoff must include all and only the closed tranche's admitted recordings")
    tranche = segment(tranche)
    ar.remote_path(remote_root, "recordings", tranche)
    handoff = dict(schema=SCHEMA, root=str(root), manifest=manifest_name, ledger=ledger_name,
                   manifest_sha256=manifest_sha, ledger_sha256=ledger_sha, tranche=tranche,
                   remote_root=remote_root, recording_ids=admitted)
    closed_is_current(handoff)
    if (bundle_root is None) != (bundle_digest is None):
        raise ValueError("training bundle root and digest are required together")
    if bundle_root is not None:
        handoff["bundle"] = bundle_handoff(handoff, bundle_root, bundle_digest)
    write_new(directory / "handoff.json", ar.canonical(handoff))
    return handoff


def read_handoff(directory):
    data = json.loads((directory / "handoff.json").read_bytes())
    if data.get("schema") != SCHEMA:
        raise ValueError("unknown closed-tranche queue schema")
    closed_is_current(data)
    return data


def address(handoff, rid):
    return ar.remote_path(handoff["remote_root"], "recordings", segment(handoff["tranche"]), segment(rid))


def bundle_address(handoff):
    return ar.remote_path(handoff["remote_root"], "bundles", handoff["bundle"]["digest"])


def check_receipt(handoff, rid, receipt, raw):
    index = ar.validate_index(json.loads(raw))
    meta = index["metadata"]
    if (raw != ar.canonical(index) or ar.identity(index) != receipt.get("index_sha256")
            or receipt.get("archive") != address(handoff, rid) or receipt.get("verified") is not True
            or receipt.get("files") != len(index["files"])
            or receipt.get("bytes") != sum(row["bytes"] for row in index["files"])
            or index["kind"] != "recording" or meta.get("recording_id") != rid
            or meta.get("campaign_manifest") != handoff["manifest"] or meta.get("ledger") != handoff["ledger"]):
        raise ValueError(f"queue receipt or index differs for {rid}")
    for key in ("manifest", "ledger"):
        row, = ar.members(index, [handoff[key]])
        if row["sha256"] != handoff[key + "_sha256"]:
            raise ValueError(f"queue archive does not match closed {key}")


def verify_receipt(handoff, rid, receipt_dir):
    receipt_file = receipt_dir / (segment(rid) + ".json")
    if not receipt_file.exists():
        return False
    receipt = json.loads(receipt_file.read_bytes())
    raw = receipt_file.with_suffix(".index").read_bytes()
    check_receipt(handoff, rid, receipt, raw)
    return True


def check_bundle_receipt(handoff, receipt, raw):
    index = ar.validate_index(json.loads(raw))
    bundle = handoff["bundle"]
    if (raw != ar.canonical(index) or index["kind"] != "timed-bundle"
            or index["metadata"].get("bundle_digest") != bundle["digest"]
            or index["metadata"].get("recordings") != len(bundle["recording_ids"])
            or receipt.get("archive") != bundle_address(handoff) or receipt.get("verified") is not True
            or receipt.get("index_sha256") != ar.identity(index)
            or receipt.get("files") != len(index["files"])
            or receipt.get("bytes") != sum(row["bytes"] for row in index["files"])
            or ar.members(index, ["bundle.json"])[0]["sha256"] != bundle["manifest_sha256"]):
        raise ValueError("training bundle receipt does not match handoff")
    return index


def verify_bundle_receipt(directory, handoff):
    proof = directory / "training-bundle-receipt.json"
    if not proof.exists():
        return False
    check_bundle_receipt(handoff, json.loads(proof.read_bytes()), (directory / "training-bundle.index").read_bytes())
    return True


def progress(directory, handoff):
    receipts = directory / "receipts"
    done = [rid for rid in handoff["recording_ids"] if verify_receipt(handoff, rid, receipts)]
    completed = set(done)
    pending = [rid for rid in handoff["recording_ids"] if rid not in completed]
    result = dict(tranche=handoff["tranche"], verified=done, pending=pending, complete=not pending)
    if "bundle" in handoff:
        bundle = handoff["bundle"]
        verified = verify_bundle_receipt(directory, handoff)
        result.update(bundle_digest=bundle["digest"], bundle_verified=verified, complete=not pending and verified,
                      bundle_omitted_ids=[rid for rid in handoff["recording_ids"] if rid not in bundle["recording_ids"]])
    return result


def publish_training_bundle(directory, handoff, store, *, before_commit=None):
    bundle = handoff["bundle"]
    store.guard()
    if bundle_handoff(handoff, bundle["root"], bundle["digest"]) != bundle:
        raise ValueError("training bundle changed since enqueue")
    root = Path(bundle["root"])
    index, snapshot = idm.bundle_index(root)
    if index["metadata"]["bundle_digest"] != bundle["digest"]:
        raise ValueError("training bundle loader digest differs")
    target = bundle_address(handoff)
    receipt = ar.publish(store, target, root, index, snapshot, include_committed_index=True)
    raw = ar.canonical(receipt.pop("committed_index"))
    check_bundle_receipt(handoff, receipt, raw)
    if before_commit is not None:
        # The supervisor may still be checking admission in private scratch.
        # Do not let progress() signal completion if that check failed.
        before_commit()
        if not ar.unchanged(root, snapshot) or bundle_handoff(handoff, root, bundle["digest"]) != bundle:
            raise ValueError("training bundle changed while waiting for admission")
        store.guard()
    closed_is_current(handoff)
    write_new(directory / "training-bundle.index", raw)
    write_new(directory / "training-bundle-receipt.json", ar.canonical(receipt))


def drain(directory, handoff, store, *, limit, width, notify=lambda event, rid: None, defer_bundle=False):
    if limit < 1 or width not in (1, 2, 3, 4):
        raise ValueError("invalid drain limit or width")
    root, manifest, ledger = closed_is_current(handoff)
    receipts = directory / "receipts"
    receipts.mkdir(mode=0o700, exist_ok=True)
    state = progress(directory, handoff)
    todo = state["pending"][:limit]
    args = SimpleNamespace(root=root, campaign_manifest=manifest, campaign_root=ledger.parent,
                           closed_campaign=True, remote_root=handoff["remote_root"], plan=False,
                           lossless_packs=True, pack_receipts=receipts)

    def copy(rid):
        store.guard()
        closed_is_current(handoff)
        key = f"recordings/{handoff['tranche']}/{rid}"
        receipt = archive_recording(args, store, rid, key=key, include_committed_index=True)
        # The archive publisher verifies the remote index before returning it.
        # Save that readback, then commit the independent local receipt.
        raw = ar.canonical(receipt.pop("committed_index"))
        check_receipt(handoff, rid, receipt, raw)
        closed_is_current(handoff)
        write_new(receipts / (rid + ".index"), raw)
        write_new(receipts / (rid + ".json"), ar.canonical(receipt))
        verify_receipt(handoff, rid, receipts)

    errors = {}
    if todo and not state["verified"]:
        # Create and check the shared remote tranche folder before other
        # recording workers start creating children beneath it.
        errors, _ = copy_group(todo[:1], copy, notify, width=1)
        todo = todo[1:]
    if todo and not errors:
        errors, _ = copy_group(todo, copy, notify, width=width)
    closed_is_current(handoff)
    result = progress(directory, handoff)
    if not defer_bundle and not errors and not result["pending"] and "bundle" in handoff and not result["bundle_verified"]:
        notify("copying", "training-bundle")
        try:
            publish_training_bundle(directory, handoff, store)
        except Exception as exc:
            errors["training-bundle"] = exc
            notify("interrupted", "training-bundle")
        else:
            notify("verified", "training-bundle")
        result = progress(directory, handoff)
    result["errors"] = {rid: str(error) for rid, error in errors.items()}
    return result


def evict(directory, handoff, store, *, limit, apply):
    """Only takes represented in the verified training bundle are eligible."""
    if limit < 1 or "bundle" not in handoff or not progress(directory, handoff)["complete"]:
        raise ValueError("eviction requires a complete tranche and verified training bundle")
    bundle_receipt = json.loads((directory / "training-bundle-receipt.json").read_bytes())
    target = bundle_address(handoff)
    bundle_index = ar.load_remote_index(store, target)
    check_bundle_receipt(handoff, bundle_receipt, ar.canonical(bundle_index))
    ar.verify_payload(store, target, bundle_index)
    root, _, _ = closed_is_current(handoff)
    results = []
    receipts = directory / "receipts"
    for rid in handoff["bundle"]["recording_ids"]:
        store.guard()
        index = json.loads((receipts / (rid + ".index")).read_bytes())
        if not any(ar.member(root, name, missing=True).exists() for name in index["metadata"]["evictable"]):
            continue
        receipt = json.loads((receipts / (rid + ".json")).read_bytes())
        outcome = idm.eviction_plan(store, address(handoff, rid), root,
                                   expected_index=receipt["index_sha256"], closed=True, apply=apply)
        if apply:
            with (directory / "evictions.jsonl").open("a") as log:
                print(json.dumps(outcome), file=log, flush=True)
                os.fsync(log.fileno())
        results.append(outcome)
        if len(results) >= limit:
            break
    return dict(tranche=handoff["tranche"], bundle_digest=handoff["bundle"]["digest"], apply=apply,
                results=results, omitted_ids=progress(directory, handoff)["bundle_omitted_ids"])


def drain_guard(owner, max_seconds, width, *, monitor_pressure=False):
    if max_seconds <= 0:
        raise ValueError("drain must have a positive time limit")
    base = rig_guard(owner)
    runtime = Path.home() / "trueskate-ai-runtime"
    on_rig = runtime.is_dir()
    if on_rig and not owner:
        raise ValueError("a rig drain requires the archive's own exclusive lease")
    deadline = time.monotonic() + max_seconds
    pressure_lock = threading.Lock()
    last_pressure_check = 0.0

    def check():
        nonlocal last_pressure_check
        base()
        if time.monotonic() >= deadline or (runtime / "tmp/PAUSE-drive-bulk").exists():
            raise TimeoutError("archive window ended; resume from saved receipts")
        if on_rig and (width > 2 or monitor_pressure):
            with pressure_lock:
                now = time.monotonic()
                if now - last_pressure_check >= 5:
                    level = subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                                                    timeout=2).strip()
                    if level != b"1":
                        raise RuntimeError("rig memory pressure; retry archive with at most two workers")
                    last_pressure_check = now

    return check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queue", type=Path, required=True)
    sub = p.add_subparsers(dest="action", required=True)
    en = sub.add_parser("enqueue")
    en.add_argument("--root", type=Path, required=True)
    en.add_argument("--campaign-manifest", type=Path, required=True)
    en.add_argument("--campaign-root", type=Path, required=True)
    en.add_argument("--tranche", required=True)
    en.add_argument("--recording-id", action="append", required=True)
    en.add_argument("--closed-campaign", action="store_true", required=True)
    en.add_argument("--bundle-root", type=Path)
    en.add_argument("--bundle-digest")
    en.add_argument("--remote-root", default=os.environ.get("TRUESKATE_ARCHIVE_REMOTE", ar.DEFAULT_REMOTE))
    dr = sub.add_parser("drain")
    dr.add_argument("--limit", type=int, required=True)
    dr.add_argument("--max-seconds", type=int, required=True)
    dr.add_argument("--width", type=int, choices=(1, 2, 3, 4), default=1)
    dr.add_argument("--rig-lease-owner")
    dr.add_argument("--rclone", default=default_binary())
    dr.add_argument("--rclone-config", type=Path)
    ev = sub.add_parser("evict", help="dry-run verified inactive pixels after a verified training bundle")
    ev.add_argument("--limit", type=int, required=True)
    ev.add_argument("--max-seconds", type=int, required=True)
    ev.add_argument("--rig-lease-owner")
    ev.add_argument("--rclone", default=default_binary())
    ev.add_argument("--rclone-config", type=Path)
    ev.add_argument("--apply", action="store_true")
    ev.add_argument("--durable-auth-confirmed", action="store_true")
    sub.add_parser("status")
    args = p.parse_args()
    with queue_lock(args.queue):
        if args.action == "enqueue":
            handoff = enqueue(args.queue, args.root, args.campaign_manifest, args.campaign_root,
                              args.tranche, args.recording_id, args.remote_root,
                              args.bundle_root, args.bundle_digest)
            result = progress(args.queue, handoff)
        else:
            handoff = read_handoff(args.queue)
            if args.action == "status":
                result = progress(args.queue, handoff)
            elif args.action == "drain":
                guard = drain_guard(args.rig_lease_owner, args.max_seconds, args.width)
                guard()
                store = ar.Rclone(args.rclone, args.rclone_config, guard=guard)
                result = drain(args.queue, handoff, store, limit=args.limit, width=args.width,
                               notify=lambda event, rid: print(json.dumps(dict(event=event, recording_id=rid)), flush=True))
            else:
                if args.apply and not args.durable_auth_confirmed:
                    p.error("real eviction requires explicitly confirmed durable archive authorization")
                guard = drain_guard(args.rig_lease_owner, args.max_seconds, 1)
                guard()
                store = ar.Rclone(args.rclone, args.rclone_config, guard=guard)
                result = evict(args.queue, handoff, store, limit=args.limit, apply=args.apply)
    print(json.dumps(result, indent=2))
    return 1 if result.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())

