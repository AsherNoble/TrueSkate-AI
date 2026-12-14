"""Download one cleared compact bundle in bounded parts, then prove recovery.

Run in private disposable scratch under the storage booking. Only the finish step
can issue a restore proof. Neither step applies an eviction or releases the rig.
"""
import argparse
import json
import os
from pathlib import Path
import stat

from drive_archive import default_binary
import drive_retention as retention
import drive_retention_evict as eviction
import drive_tranche_queue as queue
from trueskate_ai.data import drive_archive as archive


class Stage:
    def __init__(self, directory, review_path, scratch, expected_index, previous):
        handoff = queue.read_handoff(directory)
        review = eviction.read(review_path)
        self.directory, self.handoff = directory, handoff
        self.review_path, self.review = review_path, review
        root, closed, _, receipt, compact, withheld = retention.checked_scope(directory, handoff, review)
        if not compact or withheld or expected_index != receipt["index_sha256"]:
            raise ValueError("require compact-only clearance and an independent bundle index")
        self.index = archive.validate_index(eviction.read(directory / "training-bundle.index"))
        if archive.identity(self.index) != expected_index:
            raise ValueError("local training index changed")
        self.rows = self.index["files"]
        self.pins = dict(tranche=handoff["tranche"], review_sha256=archive.identity(review),
                         bundle_index_sha256=expected_index, bundle_archive=receipt["archive"],
                         bundle_digest=review["bundle_digest"], compact_bytes=receipt["bytes"], closed=closed)
        self.scratch = scratch.absolute()
        info = self.scratch.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                or self.scratch.resolve(strict=True) != self.scratch
                or self.scratch.is_relative_to(root.resolve()) or self.scratch.is_relative_to(directory.resolve())):
            raise ValueError("require private scratch outside the evidence tree and queue")
        self.bundle = self.scratch / closed / "bundle"
        eviction.regular(self.bundle / "bundle.json", missing=True)
        self.parts = []
        if previous is None:
            if any(self.scratch.iterdir()):
                raise ValueError("require empty scratch for a new stage")
        else:
            if not archive._digest_ok(previous):
                raise ValueError("invalid previous stage hash")
            path = eviction.regular(self.scratch / (previous + ".json"))
            record = eviction.read(path)
            if (archive.digest(path) != previous or archive.identity(record) != previous
                    or record["pins"] != self.pins or not record["parts"]):
                raise ValueError("stage receipt or closure differs")
            self.parts = record["parts"]
        self.count = self.validate_parts()

    def validate_parts(self):
        offset = 0
        for part in self.parts:
            n = part["files"]
            if type(n) is not int or n < 1 or offset + n > len(self.rows):
                raise ValueError("invalid stage range")
            rows = self.rows[offset:offset+n]
            eviction.verified_restore(self.index, part, selected=rows)
            if part["offset"] != offset or part["members_sha256"] != archive.identity(dict(files=rows)):
                raise ValueError("stage part belongs to another range")
            offset += n
        return offset

    def local(self, store, *, check_bytes=True):
        if self.count:
            eviction.regular(self.bundle / self.rows[0]["path"])
            if archive.tree_names(self.bundle, self.bundle) != [row["path"] for row in self.rows[:self.count]]:
                raise ValueError("staged member set changed")
        for row in self.rows[:self.count]:
            store.guard()
            path = archive.member(self.bundle, row["path"])
            if path.stat().st_nlink != 1 or (check_bytes and not archive.match_file(self.bundle, row)):
                raise ValueError("staged member changed or shared")

    def download(self, store, budget):
        """Take a deterministic prefix of the remaining index. Never count a cache hit."""
        self.local(store)
        selected = []
        for row in self.rows[self.count:]:
            if row["bytes"] > budget:
                break
            budget -= row["bytes"]
            selected.append(row)
        if not selected:
            raise ValueError("bundle complete or byte budget smaller than the next member")
        size = sum(row["bytes"] for row in selected)
        retention.require_space(self.scratch, size)
        store.guard()
        part = archive.restore(store, self.pins["bundle_archive"], self.bundle,
                               selected=[row["path"] for row in selected],
                               expected_index=self.pins["bundle_index_sha256"])
        self.parts.append(dict(part, offset=self.count, members_sha256=archive.identity(dict(files=selected))))
        self.count = self.validate_parts()
        # archive.restore just hashed the new bytes against the independent index.
        self.local(store, check_bytes=False)
        if (eviction.read(self.review_path) != self.review or
                queue.read_handoff(self.directory) != self.handoff):
            raise ValueError("staging review or closure changed")
        retention.checked_scope(self.directory, self.handoff, self.review)
        record = dict(pins=self.pins, parts=self.parts)
        digest = archive.identity(record)
        store.guard()
        eviction.save_record(self.scratch / (digest + ".json"), record)
        return dict(stage_sha256=digest, downloaded_bytes=size, staged_files=self.count,
                    remaining_bytes=sum(row["bytes"] for row in self.rows[self.count:]),
                    complete=self.count == len(self.rows))

    def check(self, metadata):
        if (self.count != len(self.rows) or self.validate_parts() != self.count
                or any(metadata[k] != v for k, v in self.pins.items() if k != "tranche")):
            raise ValueError("incomplete or different staged bundle")

    def verify_downloads(self, store, metadata):
        self.check(metadata)
        self.local(store, check_bytes=False)
        # A fresh remote index, full cloud listing and local SHA-256 verification.
        # Every byte must already be accounted for by an actual staged download.
        final = archive.restore(store, self.pins["bundle_archive"], self.bundle,
                                expected_index=self.pins["bundle_index_sha256"])
        if final["downloaded_files"] or final["downloaded_bytes"]:
            raise ValueError("staged bytes missing during final verification")
        result = dict(final, parts=self.parts,
                      downloaded_files=sum(part["downloaded_files"] for part in self.parts),
                      downloaded_bytes=sum(part["downloaded_bytes"] for part in self.parts))
        eviction.verified_restore(self.index, result)
        return self.bundle, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("queue", "review", "scratch"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--expected-bundle-index-sha256", required=True)
    parser.add_argument("--previous-stage-sha256")
    parser.add_argument("--rig-lease-owner", required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("--rclone", default=default_binary())
    parser.add_argument("--rclone-config", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--download-bytes", type=int, help="maximum additional bytes this window")
    action.add_argument("--finish", action="store_true", help="publish and restore supplemental evidence, then run loader")
    args = parser.parse_args()
    if args.finish and not args.previous_stage_sha256:
        parser.error("finish requires the last stage SHA-256")
    booking = eviction.booking_guard(args.rig_lease_owner, args.max_seconds)
    booking()
    tranche = queue.segment(eviction.read(args.queue / "handoff.json")["tranche"])
    pause = Path.home() / "trueskate-ai-runtime/tmp" / ("PAUSE-drive-" + tranche.split("-")[0])

    def guard():
        booking()
        if os.path.lexists(pause):
            raise TimeoutError("tranche storage paused")

    guard()
    store = archive.Rclone(args.rclone, args.rclone_config, guard=guard)
    eviction.regular(args.queue / ".lock", missing=True)
    with queue.queue_lock(args.queue):
        stage = Stage(args.queue, args.review, args.scratch, args.expected_bundle_index_sha256,
                      args.previous_stage_sha256)
        if args.finish:
            stage.local(store, check_bytes=False)
            result = retention.prove(args.queue, args.review, args.scratch, store, staged=stage)
        else:
            result = stage.download(store, args.download_bytes)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
