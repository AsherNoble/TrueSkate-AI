"""Review or apply a bounded, verified V4 retention plan under an exclusive storage lease."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import threading
import time

from drive_archive import default_binary
import drive_retention as retention
import drive_tranche_queue as queue
from trueskate_ai.data import drive_archive as archive


def regular(path, *, missing=False):
    """Reject symlinks in every component, including queue and control files."""
    return archive.member(Path("/"), path.absolute().relative_to("/").as_posix(), missing=missing)


def read(path):
    return retention.read(regular(path))


def require_exclusive(current, owner):
    now = datetime.now(timezone.utc)
    holders = []
    for row in current["requests"]:
        if row.get("status") not in {"running", "granted", "booked", "scheduled", "approved"}:
            continue
        if row.get("until") and datetime.fromisoformat(row["until"]) <= now:
            continue
        holders.append(row)
    if len(holders) != 1:
        raise RuntimeError("missing or competing rig booking")
    row = holders[0]
    if (row["who"] != owner or row["status"] != "running" or row.get("exclusive") is not True
            or not row.get("until") or datetime.fromisoformat(row["earliest"]) > now):
        raise RuntimeError("require current exclusive storage booking")
    active = current.get("now")
    if isinstance(active, dict) and active.get("who") not in (None, owner):
        raise RuntimeError("different current board owner")


def booking_guard(owner, max_seconds, *, monitor_pressure=False):
    if not owner or not owner.strip():
        raise ValueError("require an exclusive archive lease owner")
    home = Path.home()
    marker = home / "trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording"
    board = home / "Desktop/RIG-BOARD.json"
    bounded = queue.drain_guard(owner, max_seconds, 1, monitor_pressure=monitor_pressure)

    def check():
        if regular(marker).read_text().strip() != owner:
            raise RuntimeError("lost storage marker")
        bounded()
        current = read(board)
        require_exclusive(current, owner)

    return check


def verified_restore(index, restored, *, selected=None):
    rows = index["files"] if selected is None else selected
    size = sum(row["bytes"] for row in rows)
    count = len(rows)
    if (restored.get("verified") is not True or restored["index_sha256"] != archive.identity(index)
            or restored["files"] != count or restored["downloaded_files"] != count
            or restored["bytes"] != size or restored["downloaded_bytes"] != size):
        raise ValueError("require a complete fresh restore of verified bytes")


def verified_plan(directory, review, proof_sha):
    """Derive every permissible path from the closure and compare with the pinned proof."""
    handoff = read(directory / "handoff.json")
    if (handoff["schema"] != queue.SCHEMA or handoff["remote_root"] != archive.DEFAULT_REMOTE
            or handoff["root"] != str(Path.home() / "trueskate-evidence")):
        raise ValueError("require the rig's dedicated synthetic archive")
    regular(Path(handoff["root"]) / archive.relative(handoff["manifest"]))
    for rid in handoff["recording_ids"]:
        for suffix in (".index", ".json"):
            regular(directory / "receipts" / (queue.segment(rid) + suffix))
    regular(directory / "training-bundle-receipt.json")
    bundle = read(directory / "training-bundle.index")
    root, closed, _, receipt, compact, withheld = retention.checked_scope(directory, handoff, review)
    review_sha = archive.identity(review)
    folder = directory / "retention" / review_sha
    proof_file = regular(folder / "restore-proof.json")
    proof = read(proof_file)
    if (archive.digest(proof_file) != proof_sha or archive.identity(proof) != proof_sha
            or read(folder / "review.json") != review or proof["review_sha256"] != review_sha
            or proof["tranche"] != handoff["tranche"]):
        raise ValueError("independent restore proof or review differs")
    remote = archive.remote_path(archive.DEFAULT_REMOTE, "retention", handoff["tranche"], review_sha)
    supplemental = archive.validate_index(read(folder / "supplemental.index"))
    published = read(folder / "supplemental-receipt.json")
    meta = supplemental["metadata"]
    if (supplemental["kind"] != "idm-retention" or published["verified"] is not True
            or proof["archive"] != remote or published["archive"] != remote
            or published["index_sha256"] != proof["index_sha256"]
            or archive.identity(supplemental) != proof["index_sha256"]
            or meta["closed"] != closed or meta["review_sha256"] != review_sha
            or meta["bundle_archive"] != receipt["archive"] or meta["bundle_digest"] != review["bundle_digest"]
            or meta["bundle_index_sha256"] != receipt["index_sha256"]
            or proof["bundle_index_sha256"] != receipt["index_sha256"]):
        raise ValueError("archive receipts differ from the approved closure")
    restored = proof["restore"]
    verified_restore(supplemental, restored["supplemental"])
    archives = [(remote, supplemental)]
    if compact:
        verified_restore(bundle, restored["compact"])
        if (restored["bundle_digest"] != review["bundle_digest"]
                or restored["recordings"] != len(handoff["bundle"]["recording_ids"])
                or restored["restored_pairs"] != 3 * len(compact)):
            raise ValueError("ordinary loader or restored link proof differs")
        archives.append((receipt["archive"], bundle))

    groups, links = [], []
    for rid in compact:
        for key, filename in retention.MEMBERS.items():
            name = f"{rid}/{filename}"
            source = f"{closed}/bundle/{name}"
            alias = f"{closed}/pieces/{rid}/000000/{filename}"
            row, = archive.members(bundle, [name])
            links.append(dict(source=source, alias=alias, member=key, sha256=row["sha256"], bytes=row["bytes"]))
            if key == "frames":
                groups.append(dict(id=rid, paths=[source, alias], sha256=row["sha256"], bytes=row["bytes"]))
    if links != meta["links"]:
        raise ValueError("unexpected compact link map")
    for rid in withheld:
        name = f"{Path(handoff['ledger']).parent}/{rid}/native.mp4"
        row, = archive.members(supplemental, [name])
        reviewed = review.get("withheld_evidence", {}).get(rid, {}).get("files", {})
        if (reviewed.get(name) != row["sha256"]
                or any(item["sha256"] != reviewed[item["path"]]
                       for item in archive.members(supplemental, list(reviewed)))):
            raise ValueError("withheld evidence differs from independent review")
        groups.append(dict(id=rid, paths=[name], sha256=row["sha256"], bytes=row["bytes"]))
    for group, recorded in zip(groups, proof["candidate_groups"], strict=True):
        if group["paths"] != recorded["paths"] or len(group["paths"]) != recorded["links"]:
            raise ValueError("unexpected pixel group in proof")
        group.update(device=recorded["device"], inode=recorded["inode"],
                     mtime_ns=recorded["mtime_ns"], ctime_ns=recorded["ctime_ns"])
    plan = dict(tranche=handoff["tranche"], proof_sha256=proof_sha, groups=groups)
    return root, folder, plan, archives


def check_metadata(root, archives, plan):
    """Keep all preserved proof files and linked sidecars bound to the same restored bytes."""
    supplemental = archives[0][1]
    pixels = {name for group in plan["groups"] for name in group["paths"]}
    for row in supplemental["files"]:
        if row["path"] not in pixels and not archive.match_file(root, row):
            raise ValueError("retained supplemental metadata changed")
    if len(archives) == 1:
        return
    meta = supplemental["metadata"]
    closed = meta["closed"]
    bundle = archives[1][1]
    for row in bundle["files"]:
        if row["path"] in ("bundle.json", "skateboards.json"):
            if not archive.match_file(root, dict(row, path=f"{closed}/bundle/{row['path']}")):
                raise ValueError("retained combined manifest or catalogue changed")
    manifest = read(root / closed / "bundle/bundle.json")
    rows = {row["id"]: row for row in manifest["recordings"]}
    for link in meta["links"]:
        if link["member"] == "frames":
            rid = Path(link["source"]).parent.name
            admission = root / Path(closed).parent / "captures" / rid / "admission.json"
            if archive.digest(regular(admission)) != rows[rid]["recut"]["admission_sha256"]:
                raise ValueError("original admission changed")
            continue
        first = archive.member(root, link["source"])
        second = archive.member(root, link["alias"])
        if not first.samefile(second) or first.stat().st_nlink != 2 or archive.digest(first) != link["sha256"]:
            raise ValueError("retained sidecar changed")


def _check_archive(store, remote, index, preflight):
    """Read the actual index at preflight and include it in every fresh listing."""
    store.guard()
    if index["schema"] != archive.SCHEMA or index["kind"] not in {"timed-bundle", "idm-retention"}:
        raise ValueError("expected a plain verified retention or training archive")
    timing = dict(kind=index["kind"])
    if preflight:
        start = time.monotonic()
        if archive.load_remote_index(store, remote) != index:
            raise ValueError("Drive index changed since restore")
        timing["index_read_seconds"] = time.monotonic() - start
    raw = archive.canonical(index)
    prefix = archive.PAYLOAD + "/"
    commit = []
    payload = []
    start = time.monotonic()
    listing = store.list(remote)
    timing["listing_seconds"] = time.monotonic() - start
    for item in listing:
        path = archive.relative(item["Path"])
        if path == archive.INDEX:
            commit.append(item)
        elif path.startswith(prefix):
            payload.append(dict(item, Path=path[len(prefix):]))
        else:
            raise ValueError("unexpected object in Drive archive")
    if (len(commit) != 1 or commit[0].get("IsDir") or commit[0].get("Size") != len(raw)
            or commit[0].get("Hashes", {}).get("sha256") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("missing, ambiguous or changed Drive index")
    archive.verify_listing(index, payload)
    store.guard()
    return timing


def check_cloud(store, archives, *, preflight=False, paired_reads=False):
    """Join both read-only checks inside this one preflight or one name check."""
    start = time.monotonic()
    if paired_reads:
        if len(archives) != 2 or {i["kind"] for _, i in archives} != {"timed-bundle", "idm-retention"}:
            raise ValueError("paired reads require the compact and supplemental archives")
        # The supervisor can keep mutable state, e.g. time of the last reader scan.
        # Protect its callback even during the subprocess guard polls.
        lock = threading.Lock()

        def guard():
            with lock:
                store.guard()

        def verify(pair):
            reader = copy.copy(store)
            reader.guard = guard
            return _check_archive(reader, *pair, preflight)

        store.guard()
        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(verify, archives))
        store.guard()
    else:
        results = [_check_archive(store, remote, index, preflight) for remote, index in archives]
    return dict(paired_reads=paired_reads, wall_seconds=time.monotonic() - start, archives=results)


@contextmanager
def parent_directory(path):
    """Pin the containing directory without following a swapped ancestor."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.absolute().parent.parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def check_pixel(parent, name, group, links):
    """Hash the exact inode, then check it still owns the selected name."""
    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    expected = group["device"], group["inode"], group["bytes"], links
    # Unlinking the piece changes ctime on the surviving frame link.
    if (not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino, info.st_size, info.st_nlink) != expected
            or info.st_mtime_ns != group["mtime_ns"]
            or (links == len(group["paths"]) and info.st_ctime_ns != group["ctime_ns"])):
        raise ValueError("pixel identity or link count changed")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    with os.fdopen(fd, "rb") as stream:
        if not os.path.samestat(info, os.fstat(fd)) or hashlib.file_digest(stream, "sha256").hexdigest() != group["sha256"]:
            raise ValueError("pixel bytes changed")
    return info


def check_name(parent, name, before):
    current = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if (not os.path.samestat(before, current) or before.st_nlink != current.st_nlink
            or before.st_ctime_ns != current.st_ctime_ns or before.st_mtime_ns != current.st_mtime_ns):
        raise ValueError("pixel changed before removal")


def save_record(path, record):
    regular(path, missing=True)
    queue.write_new(path, archive.canonical(record))
    with parent_directory(path) as parent:
        os.fsync(parent)


def group_state(root, folder, plan_sha, group):
    """An absent name is recoverable only after durable intent for that exact name."""
    pending, interrupted = [], []
    for name in reversed(group["paths"]):
        path = archive.member(root, name, missing=True)
        token = dict(plan_sha256=plan_sha, path=name, sha256=group["sha256"],
                     device=group["device"], inode=group["inode"])
        key = archive.identity(token)
        intent = regular(folder / f"{key}.intent.json", missing=True)
        done = regular(folder / f"{key}.done.json", missing=True)
        if intent.exists() and read(intent) != token:
            raise ValueError("conflicting eviction intent")
        if done.exists() and (not intent.exists() or read(done) != token or path.exists()):
            raise ValueError("conflicting eviction completion")
        if path.exists():
            pending.append((path, token, intent, done))
        elif not intent.exists():
            raise ValueError("unexplained missing pixel")
        elif not done.exists():
            interrupted.append((done, token))
    return pending, interrupted


def _run(directory, review_path, proof_sha, store, *, limit, apply=False, approved_plan=None,
         paired_reads=False, measure_reads=False):
    if limit < 1 or not archive._digest_ok(proof_sha):
        raise ValueError("require a positive group limit and independent restore-proof SHA-256")
    store.guard()
    review = read(review_path)
    root, folder, plan, archives = verified_plan(directory, review, proof_sha)
    if paired_reads and (limit != 1 or review["inactive_withheld_ids"] or not review["inactive_compact_ids"]):
        raise ValueError("paired reads require a single compact-only step")
    timings = []

    def cloud(phase, *, path=None):
        timing = check_cloud(store, archives, preflight=phase == "preflight", paired_reads=paired_reads)
        if measure_reads or paired_reads:
            timings.append(dict(phase=phase, path=path, **timing))

    def result(**fields):
        if timings:
            fields["cloud_checks"] = timings
        return fields

    plan_sha = archive.identity(plan)
    preflight = folder / "eviction-plan.json"
    if apply and (approved_plan != plan_sha or read(preflight) != plan):
        raise ValueError("apply requires the reviewed dry-run plan SHA-256")
    pause = Path.home() / "trueskate-ai-runtime/tmp" / ("PAUSE-drive-" + plan["tranche"].split("-")[0])

    def guard():
        store.guard()
        if os.path.lexists(pause):
            raise TimeoutError("tranche storage paused")

    def recheck():
        guard()
        if apply and read(preflight) != plan:
            raise ValueError("reviewed plan changed")
        if read(review_path) != review or verified_plan(directory, review, proof_sha)[2] != plan:
            raise ValueError("review or retention plan changed")
        check_metadata(root, archives, plan)
        guard()

    guard()
    cloud("preflight")
    recheck()
    for group in plan["groups"]:
        pending, _ = group_state(root, folder, plan_sha, group)
        for path, *_ in pending:
            guard()
            with parent_directory(path) as parent:
                info = check_pixel(parent, path.name, group, len(pending))
                check_name(parent, path.name, info)
    recheck()
    if not apply:
        save_record(preflight, plan)
        return result(apply=False, plan_sha256=plan_sha, plan=plan)

    processed, removed = 0, []
    for group in plan["groups"]:
        pending, interrupted = group_state(root, folder, plan_sha, group)
        if not pending and not interrupted:
            continue
        if processed >= limit:
            break
        if interrupted:
            cloud("interrupted")
            recheck()
        for done, token in interrupted:
            if os.path.lexists(root / token["path"]):
                raise ValueError("an interrupted pixel reappeared")
            save_record(done, token)
        for offset, (path, token, intent, done) in enumerate(pending):
            guard()
            with parent_directory(path) as parent:
                before = check_pixel(parent, path.name, group, len(pending) - offset)
                cloud("before_unlink", path=token["path"])
                recheck()
                save_record(intent, token)
                guard()
                if read(review_path) != review or read(preflight) != plan:
                    raise ValueError("review changed before removal")
                if not os.path.samestat(os.fstat(parent), regular(path).parent.stat()):
                    raise ValueError("pixel parent changed before removal")
                guard()
                check_name(parent, path.name, before)
                os.unlink(path.name, dir_fd=parent)
                os.fsync(parent)
            save_record(done, token)
            removed.append(token["path"])
        processed += 1
    recheck()
    remaining = sum(any(group_state(root, folder, plan_sha, group)) for group in plan["groups"])
    return result(apply=True, plan_sha256=plan_sha, removed=removed, pending_groups=remaining,
                  complete=remaining == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--expected-proof-sha256", required=True)
    parser.add_argument("--rig-lease-owner", required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--limit", type=int, default=1, help="maximum pixel groups per application")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--approved-plan-sha256")
    parser.add_argument("--durable-auth-confirmed", action="store_true")
    parser.add_argument("--rclone", default=default_binary())
    parser.add_argument("--rclone-config", type=Path)
    args = parser.parse_args()
    if args.apply and not (args.durable_auth_confirmed and archive._digest_ok(args.approved_plan_sha256)):
        parser.error("apply requires the reviewed plan SHA-256 and durable archive authorization")
    guard = booking_guard(args.rig_lease_owner, args.max_seconds)
    guard()
    regular(args.queue / "handoff.json")
    regular(args.queue / ".lock", missing=True)
    store = archive.Rclone(args.rclone, args.rclone_config, guard=guard)
    with queue.queue_lock(args.queue):
        result = _run(args.queue, args.review, args.expected_proof_sha256, store, limit=args.limit,
                      apply=args.apply, approved_plan=args.approved_plan_sha256)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
