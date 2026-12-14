#!/usr/bin/env python3
"""Explicit closed-recording / training-bundle archive, restore and eviction plan.

No service is started by this CLI. No remote object is ever deleted. The
operator must declare a campaign closed; eviction is dry-run unless --apply.
Run with PYTHONPATH=src:scripts/ops in the session worktree.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

from trueskate_ai.data import drive_archive as archive, idm_archive as idm


def rig_guard(owner=None):
    runtime = Path.home() / "trueskate-ai-runtime"
    marker = runtime / "tmp" / "RIG-BUSY-curved-recording"

    def check():
        if marker.exists() or marker.is_symlink():
            if not owner or marker.is_symlink() or marker.read_text().strip() != owner:
                raise RuntimeError("rig busy: suspend archive work until the exclusive recording/transfer lease is free")
        elif owner:
            raise RuntimeError("required archive rig lease is missing")
    return check


def default_binary():
    return shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")


def archive_recording(args, store, recording_id, *, key=None, include_committed_index=False):
    index, snapshot = idm.recording_index(args.root, args.campaign_manifest, args.campaign_root,
                                         recording_id, closed=args.closed_campaign)
    target = archive.remote_path(args.remote_root, key or
                                 f"recordings/{args.campaign_manifest.resolve().parent.name}/{recording_id}")
    take = args.root.resolve() / index["metadata"]["recording_path"]
    expected = {name for name in snapshot if name.startswith(index["metadata"]["recording_path"] + "/")}
    recheck = lambda: set(archive.tree_names(args.root, take)) == expected
    if args.plan:
        return dict(archive=target, index_sha256=archive.identity(index), metadata=index["metadata"],
                    files=len(index["files"]), bytes=sum(x["bytes"] for x in index["files"]), planned=True)
    return archive.publish(store, target, args.root, index, snapshot, recheck=recheck, packed=getattr(args, "lossless_packs", False),
                           pack_receipts=getattr(args, "pack_receipts", None),
                           include_committed_index=include_committed_index)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--remote-root", default=os.environ.get("TRUESKATE_ARCHIVE_REMOTE", archive.DEFAULT_REMOTE))
    p.add_argument("--rclone", default=default_binary())
    p.add_argument("--rclone-config", type=Path)
    p.add_argument("--drive-folder-map", type=Path, help="private mapping of verified archive paths to Drive folder IDs")
    p.add_argument("--timeout", type=int, default=1800, help="wall-clock seconds per rclone operation")
    p.add_argument("--rig-lease-owner", help="exact own busy-marker text for a booked rig transfer")
    sub = p.add_subparsers(dest="action", required=True)
    record = sub.add_parser("archive-recording", help="copy a closed admitted synthetic take and its proof dependencies")
    record.add_argument("--root", type=Path, required=True, help="local evidence root")
    record.add_argument("--campaign-manifest", type=Path, required=True)
    record.add_argument("--campaign-root", type=Path, required=True, help="directory containing campaign.json and take folders")
    record.add_argument("--recording-id", required=True)
    record.add_argument("--closed-campaign", action="store_true", required=True)
    record.add_argument("--lossless-packs", action="store_true", help="store bit-exact recording members in selective ZIP packs")
    record.add_argument("--pack-receipts", type=Path, help="optional private directory of verified prior recording receipts for exact pack reuse")
    record.add_argument("--key", help="archive key; default recordings/<round>/<recording-id>")
    record.add_argument("--plan", action="store_true", help="inventory/hash locally, make no remote calls")
    batch = sub.add_parser("archive-campaign", help="bounded, resumable copies of admitted takes in one closed campaign")
    batch.add_argument("--root", type=Path, required=True)
    batch.add_argument("--campaign-manifest", type=Path, required=True)
    batch.add_argument("--campaign-root", type=Path, required=True)
    batch.add_argument("--closed-campaign", action="store_true", required=True)
    batch.add_argument("--limit", type=int, required=True)
    batch.add_argument("--start-after", help="last successfully committed recording id (manifest order)")
    batch.add_argument("--max-seconds", type=int, required=True)
    batch.add_argument("--plan", action="store_true", help="return candidate recording ids without hashing or transfer")
    bundle = sub.add_parser("archive-bundle", help="copy the exact already assembled timed IDM training bundle")
    bundle.add_argument("--bundle-root", type=Path, required=True)
    bundle.add_argument("--plan", action="store_true")
    inspect = sub.add_parser("inspect", help="read the committed index and confirm every cloud member")
    inspect.add_argument("--key", required=True)
    restore = sub.add_parser("restore", help="download and verify exact archive members into a local evidence/cache root")
    restore.add_argument("--key", required=True); restore.add_argument("--target", type=Path, required=True)
    restore.add_argument("--profile", choices=("full", "audit", "clip-audit", "training"), default="full",
                         help="clip-audit restores the native movie and timed reviewer inputs without RGB arrays")
    restore.add_argument("--member", action="append", help="exact relative archive member(s), instead of a profile")
    restore.add_argument("--expected-index")
    verify = sub.add_parser("verify-recording", help="check a fully restored take with unchanged IDM data contracts")
    verify.add_argument("--key", required=True); verify.add_argument("--target", type=Path, required=True)
    verify.add_argument("--deep", action="store_true", help="also run the ordinary independent registered-recording verifier")
    evict = sub.add_parser("evict", help="dry-run a closed take's verified big-pixel eviction, or explicitly apply")
    evict.add_argument("--root", type=Path, required=True); evict.add_argument("--key", required=True)
    evict.add_argument("--expected-index", required=True)
    evict.add_argument("--closed-campaign", action="store_true", required=True)
    evict.add_argument("--apply", action="store_true", help="DELETE only listed local native video/packed RGB after all checks")
    evict.add_argument("--durable-auth-confirmed", action="store_true", help="operator confirmed archive authorization is not a weekly Testing grant")
    args = p.parse_args(argv)
    if args.timeout <= 0:
        p.error("timeout must be positive")
    if args.action == "evict" and args.apply and not args.durable_auth_confirmed:
        p.error("real eviction requires explicitly confirmed durable archive authorization")
    base_guard = rig_guard(args.rig_lease_owner)
    deadline = None
    if args.action == "archive-campaign":
        if args.max_seconds <= 0:
            p.error("batch wall-clock limit must be positive")
        deadline = time.monotonic() + args.max_seconds
    heavy = (args.action in ("archive-recording", "archive-campaign", "archive-bundle")
             and not args.plan) or args.action == "restore" or (args.action == "evict" and args.apply) or (args.action == "verify-recording" and args.deep)
    if heavy and (Path.home()/"trueskate-ai-runtime").is_dir() and not args.rig_lease_owner:
        p.error("book the rig and pass the exact own --rig-lease-owner for heavy storage operations")
    def guard():
        base_guard()
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("bounded archive batch expired; resume after the last committed receipt")
    guard()
    folder_map = json.loads(args.drive_folder_map.read_bytes()) if args.drive_folder_map else None
    store = archive.Rclone(args.rclone, args.rclone_config, timeout=args.timeout, guard=guard, folders=folder_map)
    if args.action == "archive-recording":
        result = archive_recording(args, store, args.recording_id, key=args.key)
    elif args.action == "archive-campaign":
        ids = idm.closed_recording_ids(args.campaign_manifest, args.campaign_root,
                                      closed=args.closed_campaign, start_after=args.start_after, limit=args.limit)
        if args.plan:
            result = dict(recording_ids=ids, planned=True)
        else:
            receipts = []
            for rid in ids:
                guard()
                receipt = archive_recording(args, store, rid)
                # Each verified commit is independently resumable, even if
                # another record fails or the bounded batch is interrupted.
                print(json.dumps(dict(recording_id=rid, **receipt)), flush=True)
                receipts.append(dict(recording_id=rid, **receipt))
            result = dict(committed=len(receipts), last_recording=ids[-1] if ids else args.start_after)
    elif args.action == "archive-bundle":
        index, snapshot = idm.bundle_index(args.bundle_root)
        target = archive.remote_path(args.remote_root, "bundles", index["metadata"]["bundle_digest"])
        result = (dict(archive=target, index_sha256=archive.identity(index), metadata=index["metadata"],
                       files=len(index["files"]), bytes=sum(x["bytes"] for x in index["files"]), planned=True)
                  if args.plan else archive.publish(store, target, args.bundle_root, index, snapshot))
    else:
        target = archive.remote_path(args.remote_root, args.key)
        if args.action == "evict":
            # Even with --apply, only an explicitly booked or idle rig may
            # evict; never infer closed status from an active collector.
            result = idm.eviction_plan(store, target, args.root, expected_index=args.expected_index,
                                       closed=args.closed_campaign, apply=args.apply)
        else:
            index = archive.load_remote_index(store, target)
            if args.action == "inspect":
                archive.verify_payload(store, target, index)
                result = dict(index_sha256=archive.identity(index), **index, verified=True)
            elif args.action == "restore":
                # Bind the profile selection to the same receipt as the second read in restore.
                if args.expected_index is not None and archive.identity(index) != args.expected_index:
                    raise ValueError("archive index identity differs from requested receipt")
                chosen = idm.selection(index, args.profile, files=args.member)
                result = archive.restore(store, target, args.target, selected=chosen,
                                         expected_index=args.expected_index or archive.identity(index))
            else:
                result = idm.verify_restored_recording(args.target, index, deep=args.deep)
    guard()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
