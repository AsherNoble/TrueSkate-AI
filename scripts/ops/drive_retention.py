"""Prove reversible storage for explicitly cleared, closed V4 synthetic data.

The existing training archive supplies compact pixels, labels and timestamps.
A separate archive holds the small piece manifests and selected withheld evidence.
Only a fresh scratch restore can produce a retention receipt. No source deletion.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from drive_archive import default_binary
import drive_tranche_queue as queue
from trueskate_ai.data import drive_archive as archive
from trueskate_ai.idm.timed_dataset import load_bundle


TIMING = "withheld independent timing evidence"
FAULT = "failed capture; recovered clean; permanently withheld"
MEMBERS = {"frames": "frames.npy", "pts": "pts.npy", "labels": "labels.json"}


def read(path):
    return json.loads(path.read_bytes())


def selection(review, name):
    values = review[name]
    if not isinstance(values, list) or len(set(values)) != len(values):
        raise ValueError(f"expected a unique list for {name}")
    return {queue.segment(value) for value in values}


def checked_scope(directory, handoff, review):
    root, manifest, ledger = queue.closed_is_current(handoff)
    if not queue.progress(directory, handoff)["complete"] or "bundle" not in handoff:
        raise ValueError("requires the verified recording and training bundle receipts")
    match = re.fullmatch(r"round4([a-z]+)-([0-9]{8})", handoff["tranche"])
    if not match or review.get("dependencies_cleared") is not True:
        raise ValueError("require explicit inactive V4 synthetic dependency clearance")
    letter, date = match.groups()
    campaign = f"M1-RECURSIVE-ROUND4{letter.upper()}-{date}"
    closed = f"{campaign}/closed-v4{letter}"
    if (manifest.parent != root / campaign or ledger != root / campaign / "captures/campaign.json"
            or handoff["bundle"]["root"] != str(root / closed / "bundle")):
        raise ValueError("unexpected V4 campaign or compact bundle location")
    archive.member(root, f"{campaign}/captures/PAUSE")
    closure = read(archive.member(root, f"{closed}/handoff.json"))
    receipt = read(directory / "training-bundle-receipt.json")
    pins = {key: handoff[key] for key in ("tranche", "manifest_sha256", "ledger_sha256")}
    pins.update(bundle_digest=handoff["bundle"]["digest"], bundle_index_sha256=receipt["index_sha256"])
    if any(review.get(key) != value for key, value in pins.items()):
        raise ValueError("retention review differs from the verified tranche")
    if (any(closure.get(key) != pins[key] for key in ("manifest_sha256", "ledger_sha256", "bundle_digest"))
            or closure["bundle_root"] != handoff["bundle"]["root"]
            or closure["manifest"] != str(manifest) or closure["capture"] != str(ledger.parent)
            or sorted(closure["recording_ids"]) != sorted(handoff["recording_ids"])
            or closure["progress"].get("smoke") is not True or closure["progress"].get("stop", "missing") is not None):
        raise ValueError("closure or stop state differs from the settled handoff")
    compact = selection(review, "inactive_compact_ids")
    withheld = selection(review, "inactive_withheld_ids")
    held = selection(review, "protected_ids")
    selected = compact | withheld
    if not selected or selected & held or compact & withheld:
        raise ValueError("empty, protected or conflicting retention selection")
    if not compact <= set(handoff["bundle"]["recording_ids"]):
        raise ValueError("compact take absent from verified training bundle")
    state = read(ledger)
    manifest_ids = [row["id"] for row in read(manifest)["recordings"]]
    if any(manifest_ids.count(rid) != 1 or state["recordings"].get(rid) not in (TIMING, FAULT)
           for rid in withheld):
        raise ValueError("requires a uniquely manifested, settled withheld take")
    return root, closed, state, receipt, sorted(compact), sorted(withheld)


def map_pieces(closed, compact, bundle_index, remember):
    """Reconcile both compact names and both sidecar names against the original admission."""
    if not compact:
        return [], [], []
    prefix = f"{closed}/bundle"
    manifest = remember(f"{prefix}/bundle.json")
    rows = read(manifest)["recordings"]
    if archive.digest(manifest) != archive.members(bundle_index, ["bundle.json"])[0]["sha256"]:
        raise ValueError("local combined manifest changed")
    members = {item["path"]: item for item in bundle_index["files"]}
    links, extras, candidates = [], [], []
    for rid in compact:
        combined, = [row for row in rows if row["id"] == rid]
        piece = f"{closed}/pieces/{rid}"
        name = f"{piece}/bundle.json"
        extras.append(name)
        data = read(remember(name))
        original, = data["recordings"]
        paths = {key: f"{rid}/{filename}" for key, filename in MEMBERS.items()}
        admission = remember(f"{Path(closed).parent}/captures/{rid}/admission.json")
        if (not archive._digest_ok(data.get("compact_of")) or dict(original, **paths) != combined
                or original["recut"]["admission_sha256"] != archive.digest(admission)):
            raise ValueError("compact piece differs from the combined row or admission")
        if "skateboard" in original:
            catalogue = f"{piece}/skateboards.json"
            if archive.digest(remember(catalogue)) != members["skateboards.json"]["sha256"]:
                raise ValueError("piece skateboard catalogue changed")
            extras.append(catalogue)
        for key, filename in MEMBERS.items():
            if original[key] != f"000000/{filename}":
                raise ValueError("unexpected compact piece member")
            source = f"{prefix}/{paths[key]}"
            alias = f"{piece}/{original[key]}"
            path, other = remember(source), remember(alias)
            info = path.stat()
            expected = members[paths[key]]
            if (not path.samefile(other) or info.st_nlink != 2 or info.st_size != expected["bytes"]
                    or archive.digest(path) != expected["sha256"]):
                raise ValueError(f"compact {key} link pair or bytes differ for {rid}")
            links.append(dict(source=source, alias=alias, sha256=expected["sha256"],
                              bytes=expected["bytes"], member=key))
            if key == "frames":
                candidates.append([source, alias])
    return links, extras, candidates


def withheld_members(root, capture, state, rid, remember):
    """Only the named synthetic movie, its native clock and the terminal evidence."""
    folder = f"{capture}/{rid}"
    proof = "clock-evidence.json" if state["recordings"][rid] == TIMING else "retry-recovery/proof.json"
    files = ["native.mp4", "native-clock.json", "native_pts.json", "export.json", proof]
    paths = {name: remember(f"{folder}/{name}") for name in files}
    movie = paths["native.mp4"]
    export = read(paths["export.json"])
    evidence = read(paths[proof])
    if (movie.stat().st_nlink != 1 or movie.stat().st_size != export["bytes"] or export["bytes"] <= 0
            or archive.digest(movie) != export["sha256"]):
        raise ValueError("withheld movie differs from its original export")
    if state["recordings"][rid] == TIMING:
        if evidence.get("status") != "withheld" or evidence.get("video_sha256") != export["sha256"]:
            raise ValueError("withheld clock evidence differs from the movie")
    else:
        failure = state["capture_failures"][rid]
        if (failure["status"] != "permanently withheld" or evidence["status"] != "clean-failed-capture"
                or not export.get("uuid") or evidence["recording_uuid"] != export["uuid"]
                or archive.digest(paths[proof]) != failure["proof_sha256"]):
            raise ValueError("failed capture lacks matching recovery proof")
    return [str(path.relative_to(root)) for path in paths.values()]


def require_space(target, payload_bytes):
    reserve = 50 * 1024**3 if (Path.home() / "trueskate-ai-runtime").is_dir() else 0
    if shutil.disk_usage(target).free < payload_bytes + reserve + 256 * 1024**2:
        raise ValueError("insufficient scratch space for exact restore and reserve")


def restore_proof(store, remote, expected_index, target, *, staged=None):
    """Restore to a new empty directory using the independent supplemental receipt."""
    if target.is_symlink() or any(target.iterdir()):
        raise ValueError("retention restore requires empty scratch")
    target = target.resolve(strict=True)
    index = archive.load_remote_index(store, remote)
    if index["kind"] != "idm-retention" or archive.identity(index) != expected_index:
        raise ValueError("supplemental index differs from retention receipt")
    meta = index["metadata"]
    require_space(target, sum(row["bytes"] for row in index["files"]) +
                  (meta["compact_bytes"] if staged is None else 0))
    supplemental = archive.restore(store, remote, target, expected_index=expected_index)
    result = dict(supplemental=supplemental)
    if meta["links"]:
        closed = target / archive.relative(meta["closed"])
        if staged is None:
            bundle = closed / "bundle"
            result["compact"] = archive.restore(store, meta["bundle_archive"], bundle,
                                                 expected_index=meta["bundle_index_sha256"])
        else:
            bundle, result["compact"] = staged.verify_downloads(store, meta)
        for link in meta["links"]:
            store.guard()
            name = Path(archive.relative(link["source"])).relative_to(Path(meta["closed"]) / "bundle")
            source = archive.member(bundle, name.as_posix())
            alias = archive.member(target, link["alias"], missing=True)
            if (not source.is_relative_to(bundle) or not alias.is_relative_to(closed / "pieces")
                    or archive.digest(source) != link["sha256"]):
                raise ValueError("invalid compact restoration link")
            alias.parent.mkdir(exist_ok=True, parents=True)
            os.link(source, alias)
            if not source.samefile(alias) or alias.stat().st_nlink != 2:
                raise ValueError("restored compact piece link mismatch")
        store.guard()
        digest, records = load_bundle(bundle / "bundle.json")
        if digest != meta["bundle_digest"]:
            raise ValueError("restored training loader digest differs")
        result.update(bundle_digest=digest, recordings=len(records), restored_pairs=len(meta["links"]))
    store.guard()
    return result


def prove(directory, review_path, scratch, store, *, staged=None):
    store.guard()
    handoff = queue.read_handoff(directory)
    review = read(review_path)
    root, closed, state, receipt, compact, withheld = checked_scope(directory, handoff, review)
    signatures = {}

    def remember(name):
        store.guard()
        path = archive.member(root, name)
        signatures.setdefault(name, archive.signature(path))
        return path

    capture = Path(handoff["ledger"]).parent
    extras = [handoff["manifest"], handoff["ledger"], f"{closed}/handoff.json"]
    for name in extras:
        remember(name)
    bundle_index = read(directory / "training-bundle.index")
    links, pieces, candidates = map_pieces(closed, compact, bundle_index, remember)
    extras.extend(pieces)
    for rid in withheld:
        from drive_withheld_review import inspect_movie

        observed = inspect_movie(root, capture, state, rid, remember=remember)
        if review.get("withheld_evidence", {}).get(rid) != observed:
            raise ValueError("withheld evidence missing or changed since independent review")
        extras.extend(observed["files"])
        candidates.append([f"{capture}/{rid}/native.mp4"])

    def check_sources():
        store.guard()
        if (read(review_path) != review or read(directory / "handoff.json") != handoff
                or not archive.unchanged(root, signatures)):
            raise ValueError("retention review or source changed during proof")
        checked_scope(directory, handoff, review)
        store.guard()
        return True

    check_sources()
    review_sha = archive.identity(review)
    metadata = dict(closed=closed, links=links, review_sha256=review_sha,
                    compact_bytes=receipt["bytes"] if compact else 0,
                    bundle_archive=receipt["archive"], bundle_digest=handoff["bundle"]["digest"],
                    bundle_index_sha256=receipt["index_sha256"])
    index, snapshot = archive.build_index(root, extras, "idm-retention", metadata)
    if staged is not None:
        if not compact or withheld:
            raise ValueError("staged proof requires a compact-only review")
        staged.check(metadata)
    require_space(scratch, sum(row["bytes"] for row in index["files"]) +
                  (metadata["compact_bytes"] if staged is None else 0))
    remote = archive.remote_path(handoff["remote_root"], "retention", handoff["tranche"], review_sha)
    folder = directory / "retention" / review_sha
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    queue.write_new(folder / "review.json", archive.canonical(review))
    queue.write_new(folder / "supplemental.index", archive.canonical(index))
    published = archive.publish(store, remote, root, index, snapshot, recheck=check_sources)
    queue.write_new(folder / "supplemental-receipt.json", archive.canonical(published))
    with tempfile.TemporaryDirectory(dir=scratch, prefix="retention-restore-") as temp:
        restored = restore_proof(store, remote, published["index_sha256"], Path(temp), staged=staged)
    allocation = []
    for names in candidates:
        info = archive.member(root, names[0]).stat()
        allocation.append(dict(paths=names, device=info.st_dev, inode=info.st_ino, links=info.st_nlink,
                               mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns,
                               allocated_bytes=info.st_blocks * 512))
    check_sources()
    result = dict(tranche=handoff["tranche"], review_sha256=review_sha, archive=remote,
                  index_sha256=published["index_sha256"], bundle_index_sha256=receipt["index_sha256"],
                  restore=restored, candidate_groups=allocation,
                  candidate_allocated_bytes=sum(row["allocated_bytes"] for row in allocation))
    queue.write_new(folder / "restore-proof.json", archive.canonical(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--queue", type=Path, help="verified V4 queue for a new storage proof")
    mode.add_argument("--restore-receipt", type=Path, help="independent supplemental receipt for recovery only")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--rig-lease-owner")
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--rclone", default=default_binary())
    parser.add_argument("--rclone-config", type=Path)
    args = parser.parse_args()
    if bool(args.queue) != bool(args.review):
        parser.error("--queue and --review must be supplied together")
    guard = queue.drain_guard(args.rig_lease_owner, args.max_seconds, 1)
    guard()
    store = archive.Rclone(args.rclone, args.rclone_config, guard=guard)
    if args.restore_receipt:
        receipt = read(args.restore_receipt)
        if receipt.get("verified") is not True or not archive._digest_ok(receipt["index_sha256"]):
            raise ValueError("require a verified supplemental receipt")
        result = restore_proof(store, receipt["archive"], receipt["index_sha256"], args.scratch)
    else:
        with queue.queue_lock(args.queue):
            result = prove(args.queue, args.review, args.scratch, store)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
