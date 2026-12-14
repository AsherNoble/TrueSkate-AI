"""Verify a V4 handback and optionally reclaim the admitted originals.

The recording's compact frames, metadata, withheld evidence, and anything
outside the current closed tranche are never cleanup candidates here.
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__" and sys.flags.isolated:
    release = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(release / "scripts/ops"), str(release / "src")]
    sys.path.append(
        str(Path.home() / "trueskate-ai-releases/pico-episodes-5f7d9feb/vendor")
    )

import drive_tranche_queue as queue
from trueskate_ai.data import drive_archive as archive
from v4_handback import check_release
from v4_inventory import inventory
from v4_runtime import Rig, locked, read, regular, require, sha, utc, write
from v4_storage import RELEASE, Storage, check_closed


def durable_auth(home):
    config = regular(home / ".config/rclone/rclone.conf")
    require(
        config.stat().st_mode & 0o077 == 0 and config.stat().st_uid == os.getuid(),
        "insecure Drive config",
    )
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(config)
    remote = parser[archive.DEFAULT_REMOTE.split(":", 1)[0]]
    require(
        remote["type"] == "drive"
        and remote["scope"] == "drive.file"
        and json.loads(remote["token"]).get("refresh_token"),
        "durable Drive access unavailable",
    )


def inactive(campaign, paths):
    if paths:
        result = subprocess.run(
            ["/usr/sbin/lsof", "-nP", "-t", "--", *map(str, paths)],
            timeout=20,
            capture_output=True,
            check=False,
        )
        require(
            result.returncode == 1
            and not result.stdout.strip()
            and not result.stderr.strip(),
            "open files or uncertain reader state",
        )
    tasks = subprocess.check_output(
        ["/bin/ps", "-axo", "pid=,command="], text=True, timeout=10
    )
    names = (
        str(campaign),
        "run_v4_collection.py",
        "run_timed_pico_campaign.py",
        "drive_retention_stage.py",
        "timed_review.py",
        "v4_review.py",
    )
    require(
        tasks.strip()
        and not any(
            any(name in line for name in names)
            for line in tasks.splitlines()
            if line.strip() and line.split()[0] != str(os.getpid())
        ),
        "campaign in use or review active",
    )


def pixels(stage, cloud):
    """Limit even a well-formed queue to exactly the approved pair per take."""
    rows = {}
    for rid in stage.closed["recording_ids"]:
        prefix = (
            (stage.capture / queue.segment(rid))
            .relative_to(stage.rig.evidence)
            .as_posix()
        )
        names = [
            prefix + "/native.mp4",
            prefix + "/admitted-bundle/" + rid + "/frames.npy",
        ]
        index = read(
            stage.work / "receipts" / (rid + ".index"),
            cloud["recording_index_sha256"][rid],
        )
        expected = archive.members(index, names)
        require(
            sorted(index["metadata"]["evictable"]) == sorted(names)
            and sorted(cloud["pixels"][rid], key=lambda r: r["path"])
            == sorted(expected, key=lambda r: r["path"]),
            "unapproved pixel scope",
        )
        rows[rid] = {e["path"]: e for e in expected}
    return rows


def remaining(root, rows):
    paths = {}
    for name in rows:
        path = archive.member(root, name, missing=True)
        if os.path.lexists(path):
            require(regular(path).stat().st_nlink == 1, "linked original")
            paths[name] = list(archive.signature(path))
    return paths


def check_no_reclamation(stage):
    # A preview may create the empty directory. Once any intent is durable,
    # only a resumed reclaim can account for the originals and seal the gate.
    folder = stage.proof / "originals"
    require(
        not os.path.lexists(stage.work / "evictions.jsonl")
        and (
            not os.path.lexists(folder)
            or (
                folder.resolve(strict=True) == folder
                and folder.is_dir()
                and not any(folder.iterdir())
            )
        ),
        "cannot retain after reclamation started",
    )


def check_pair(report, cloud, rid, current, apply):
    require(
        report["apply"] is apply
        and report["recording"] == rid
        and report["index_sha256"] == cloud["recording_index_sha256"][rid]
        and sorted(report["files"]) == sorted(current)
        and report["bytes"]
        == sum(r["bytes"] for r in cloud["pixels"][rid] if r["path"] in current),
        "wrong queue eviction or preview",
    )


def reclaim(stage, store, cloud, *, apply):
    """Persist the authorized intent before each pair. Never infer it from absence."""
    root, proof = stage.rig.evidence, stage.proof
    rows = pixels(stage, cloud)
    handoff = queue.read_handoff(stage.work)
    state = queue.progress(stage.work, handoff)
    ordered = handoff["bundle"]["recording_ids"]
    require(
        state["complete"]
        and not state["bundle_omitted_ids"]
        and sorted(ordered) == sorted(rows)
        and handoff["root"] == str(root)
        and handoff["remote_root"] == archive.DEFAULT_REMOTE
        and handoff["tranche"] == stage.slug,
        "unbound reclamation",
    )
    ledger = stage.work / "evictions.jsonl"
    intent_dir = proof / "originals"
    intent_dir.mkdir(exist_ok=True, mode=0o700)
    require(intent_dir.resolve(strict=True) == intent_dir, "aliased intent log")
    entries = (
        [json.loads(line) for line in regular(ledger).read_bytes().splitlines()]
        if os.path.lexists(ledger)
        else []
    )
    calls = {r["recording"]: r for r in entries}
    require(
        len(calls) == len(entries) and calls.keys() <= rows.keys(),
        "conflicting eviction log",
    )
    pending = {}
    pins = {
        "plan": cloud["plan_sha256"],
        "storage": cloud["storage_result_sha256"],
        "bundle": cloud["bundle_index_sha256"],
    }
    for rid in ordered:
        current = remaining(root, rows[rid])
        intent = intent_dir / (rid + ".intent")
        done = intent_dir / (rid + ".done")
        if os.path.lexists(intent):
            prior = read(intent)
            require(
                prior["pins"] == pins
                and prior["files"] == rows[rid]
                and prior["signatures"].keys() == rows[rid].keys()
                and all(
                    prior["signatures"][name] == sig for name, sig in current.items()
                ),
                "intent or pixel replaced",
            )
        else:
            require(
                current.keys() == rows[rid].keys()
                and rid not in calls
                and not os.path.lexists(done),
                "missing pixels without preceding verification",
            )
        if rid in calls:
            require(
                not current and set(calls[rid]["files"]) <= rows[rid].keys(),
                "reappearing originals",
            )
            check_pair(calls[rid], cloud, rid, calls[rid]["files"], True)
        if current:
            require(not os.path.lexists(done), "completed pair reappeared")
            pending[rid] = current
        else:
            finish = {
                "intent": sha(intent),
                "observed_absent": True,
                "queue_receipt": calls.get(rid),
            }
            if os.path.lexists(done):
                require(read(done) == finish, "changed completion")
            elif apply:
                write(done, finish)
    all_paths = [root / name for pair in pending.values() for name in pair]
    inactive(stage.capture.parent, all_paths)
    check_closed(stage.closed)
    job = queue.evict(stage.work, handoff, store, limit=len(ordered), apply=False)
    require(
        not job["omitted_ids"] and len(job["results"]) == len(pending),
        "incomplete preview",
    )
    for item, (rid, current) in zip(job["results"], pending.items(), strict=True):
        check_pair(item, cloud, rid, current, False)
    write(stage.lease.directory / "originals-preflight.json", job)
    stage.event("preflight", files=len(all_paths), apply=apply)
    if not apply:
        return {
            "files": len(all_paths),
            "logical_bytes": sum(r["bytes"] for r in job["results"]),
        }
    inactive(stage.capture.parent, all_paths)
    for rid, current in pending.items():
        intent = intent_dir / (rid + ".intent")
        targets = [root / name for name in current]
        check_closed(stage.closed)
        inactive(stage.capture.parent, targets)
        require(remaining(root, rows[rid]) == current, "pixel changed since preflight")
        stage.guard()
        if not os.path.lexists(intent):
            write(intent, {"pins": pins, "files": rows[rid], "signatures": current})
        completed = queue.evict(stage.work, handoff, store, limit=1, apply=True)
        (item,) = completed["results"]
        check_pair(item, cloud, rid, current, True)
        require(not remaining(root, rows[rid]), "partial pair")
        write(
            intent_dir / (rid + ".done"),
            {"intent": sha(intent), "observed_absent": True, "queue_receipt": item},
        )
        stage.event(
            "reclaimed", recording=rid, files=len(current), logical_bytes=item["bytes"]
        )
    require(
        all(not remaining(root, rows[rid]) for rid in ordered),
        "originals still present",
    )
    return {
        "files_absent": 2 * len(ordered),
        "logical_bytes": sum(
            r["bytes"] for pair in rows.values() for r in pair.values()
        ),
        "removed_this_attempt": len(all_paths),
    }


def finish(stage, key, mode, *, independent=None):
    result = read(stage.proof / "storage-result.json")
    require(stage.run_copy() == result, "missing or changed copy proof")
    target = stage.proof / "storage-handback.json"
    if os.path.lexists(target):
        gate = read(target)
        check_release(stage.result, gate, stage.slug)
        from v4_runtime import released

        require(
            gate["mode"] == mode
            and gate["plan_sha256"] == key
            and gate["released_at"]
            == released(
                stage.rig,
                stage.proof / queue.segment(gate["lease"]),
                stage.owner,
                gate["token"],
            ),
            "handback conflicts",
        )
        if mode == "retain":
            check_no_reclamation(stage)
        return gate

    def verify(store):
        stage.guard()
        with queue.queue_lock(stage.work):
            cloud = inventory(stage.proof, stage.control, RELEASE, key, store)
            if independent is not None:
                require(
                    {k: v for k, v in independent.items() if k != "verified_at"}
                    == cloud,
                    "independent cloud receipt differs",
                )
            proof_hash = write(
                stage.lease.directory / "inventory.json", dict(cloud, verified_at=utc())
            )
            stage.event(
                "inventory",
                objects=cloud["recording_objects"] + cloud["bundle_objects"],
            )
            before = stage.rig.free()
            cleanup = None
            if mode in ("reclaim", "preview"):
                durable_auth(stage.rig.home)
                cleanup = reclaim(stage, store, cloud, apply=mode == "reclaim")
            else:
                check_no_reclamation(stage)
                root = stage.rig.evidence
                for pair in pixels(stage, cloud).values():
                    stage.guard()
                    current = remaining(root, pair)
                    require(
                        current.keys() == pair.keys()
                        and all(archive.match_file(root, row) for row in pair.values())
                        and remaining(root, pair) == current,
                        "missing or changed retained originals",
                    )
            return {
                "mode": mode,
                "tranche": stage.slug,
                "plan_sha256": key,
                "cloud_sha256": proof_hash,
                "before_free_bytes": before,
                "originals": cleanup,
                "manifest_sha256": cloud["manifest_sha256"],
                "ledger_sha256": cloud["ledger_sha256"],
                "bundle_digest": cloud["bundle_digest"],
                "bundle_index_sha256": cloud["bundle_index_sha256"],
                "trainable_clips": cloud["trainable_clips"],
                "recordings_verified": result["recordings_verified"],
                "source_result_sha256": cloud["source_result_sha256"],
            }

    require(mode in ("retain", "preview", "reclaim"), "unknown handback request")
    gate = stage.execute(verify, 35)
    gate.update(free_gib=gate["free_bytes"] / 2**30)
    check_release(stage.result, gate, stage.slug)
    write(target if mode != "preview" else stage.lease.directory / "preview.json", gate)
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--independent-sha256")
    parser.add_argument("--durable-auth-confirmed", action="store_true")
    parser.add_argument("mode", choices=("retain", "preview", "reclaim"))
    args = parser.parse_args()
    require(
        sys.flags.isolated and __debug__ and sys.dont_write_bytecode,
        "use isolated Python -IB",
    )
    require(
        args.mode != "reclaim" or args.durable_auth_confirmed,
        "confirm durable access before reclamation",
    )
    os.umask(0o077)
    with locked(args.control / ".storage.lock"):
        stage = Storage(Rig(), args.control, args.plan_sha256)
        independent = None
        if args.independent_sha256:
            independent = read(
                args.control / "independent-cloud-verification.json",
                args.independent_sha256,
            )
        print(
            json.dumps(
                finish(stage, args.plan_sha256, args.mode, independent=independent)
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
