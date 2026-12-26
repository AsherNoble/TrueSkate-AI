"""Independently compare a sealed V4 receipt set with two fresh Drive listings.

This also runs on a laptop copy of the small receipts, away from the collector.
No access to local pixels, live ledger, or any cloud mutation is needed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and sys.flags.isolated:
    release = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(release / "scripts/ops"), str(release / "src")]

import drive_tranche_queue as queue
from trueskate_ai.data import drive_archive as archive
from trueskate_ai.data import drive_stage
from v4_handback import check_release
from v4_names import dated_name
from v4_runtime import digest, read, regular, require, sha, utc, write
from v4_storage import proof_matches


def objects(index, raw):
    if "packs" in index:
        rows = {"packs/" + r["name"]: (r["bytes"], r["sha256"]) for r in index["packs"]}
    else:
        rows = {"files/" + r["path"]: (r["bytes"], r["sha256"]) for r in index["files"]}
    return {**rows, archive.INDEX: (len(raw), digest(raw))}


def compare(expected, listing):
    found = {}
    for row in listing:
        name = archive.relative(row["Path"])
        require(
            name not in found and not row.get("IsDir") and type(row["Size"]) is int,
            "duplicate or malformed Drive object",
        )
        found[name] = row["Size"], row["Hashes"]["sha256"]
    require(found == expected, "Drive listing differs in names, lengths or SHA-256")


def inventory(proof, control, version, key, store):
    plan = read(control / "storage-plan.json", key)
    slug = plan["tranche"]
    dated_name(slug)
    pins = read(version / "STORAGE-RELEASE.json", plan["release_sha256"])
    collector = read(control / "collector-result.json", plan["result_sha256"])
    result = read(proof / "storage-result.json")
    closed = check_release(collector, result, slug)
    work = proof / "queue"
    handoff = read(work / "handoff.json")
    ids = closed["recording_ids"]
    trainable = sum(a["trainable_clips"] for a in closed["admitted"])
    require(
        ids == result["recording_ids"] == plan["recording_ids"]
        and trainable == result["trainable_clips"] > 0
        and result["source_result_sha256"] == plan["result_sha256"]
        and result["copy_only"] is True
        and result["sample_restore"] == read(proof / "sample-restore.json")
        and pins["collector"] == collector["collector_release_commit"]
        and pins["park_profile"] == "round4",
        "collector and copy receipts differ",
    )
    proof_matches(result["sample_restore"], plan, closed, work, pins)
    root = Path(handoff["root"])
    require(
        handoff["tranche"] == slug
        and handoff["schema"] == queue.SCHEMA
        and handoff["remote_root"] == archive.DEFAULT_REMOTE
        and str(root / handoff["manifest"]) == closed["manifest"]
        and str(root / handoff["ledger"])
        == str(Path(closed["capture"]) / "campaign.json")
        and all(handoff[k] == closed[k] for k in ("manifest_sha256", "ledger_sha256"))
        and handoff["bundle"]["digest"] == closed["bundle_digest"]
        and handoff["bundle"]["root"] == closed["bundle_root"]
        and sorted(ids)
        == sorted(handoff["recording_ids"])
        == sorted(handoff["bundle"]["recording_ids"]),
        "queue differs from closed collector",
    )
    expected, sizes, indexes, pixels = {}, {}, {}, {}
    for row in closed["admitted"]:
        rid = queue.segment(row["id"])
        receipt = read(work / "receipts" / (rid + ".json"))
        raw = regular(work / "receipts" / (rid + ".index")).read_bytes()
        queue.check_receipt(handoff, rid, receipt, raw)
        index = json.loads(raw)
        prefix = (Path(handoff["ledger"]).parent / rid).as_posix()
        (admission,) = archive.members(index, [prefix + "/admission.json"])
        require(
            index["metadata"]["recording_path"] == prefix
            and row["admission_sha256"] == admission["sha256"],
            "unexpected archived admission",
        )
        rows = objects(index, raw)
        expected.update({rid + "/" + name: size for name, size in rows.items()})
        sizes[rid] = sum(value[0] for value in rows.values())
        indexes[rid] = receipt["index_sha256"]
        pixels[rid] = archive.members(index, index["metadata"]["evictable"])
    bundle_receipt = read(work / "training-bundle-receipt.json")
    data = regular(work / "training-bundle.index").read_bytes()
    bundle = queue.check_bundle_receipt(handoff, bundle_receipt, data)
    require(
        bundle["metadata"]["episodes"] == trainable
        and bundle_receipt["index_sha256"] == result["bundle_index_sha256"],
        "wrong compact input",
    )
    bundle_objects = objects(bundle, data)
    recording_root = archive.remote_path(archive.DEFAULT_REMOTE, "recordings", slug)
    compare(expected, store.list(recording_root))
    listing = store.list(bundle_receipt["archive"])
    compare(bundle_objects, listing)
    paths = [
        dict(r, Path=r["Path"][6:]) for r in listing if r["Path"].startswith("files/")
    ]
    staged = drive_stage.download_plan(bundle, paths)
    return {
        "verified": True,
        "tranche": slug,
        "manifest_sha256": closed["manifest_sha256"],
        "ledger_sha256": closed["ledger_sha256"],
        "source_result_sha256": plan["result_sha256"],
        "storage_result_sha256": sha(proof / "storage-result.json"),
        "sample_sha256": sha(proof / "sample-restore.json"),
        "plan_sha256": key,
        "recording_objects": len(expected),
        "recording_stored_bytes": sizes,
        "recording_index_sha256": indexes,
        "bundle_objects": len(bundle_objects),
        "bundle_stored_bytes": sum(size for size, _ in bundle_objects.values()),
        "direct_stage_files": len(staged),
        "direct_stage_bytes": sum(item["bytes"] for item in staged),
        "bundle_digest": closed["bundle_digest"],
        "bundle_index_sha256": digest(data),
        "trainable_clips": trainable,
        "pixels": pixels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("proof", "control", "version", "out", "rclone"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    report = inventory(
        args.proof,
        args.control,
        args.version,
        args.plan_sha256,
        archive.Rclone(args.rclone, timeout=480),
    )
    signature = write(args.out, dict(report, verified_at=utc()))
    print(
        json.dumps(
            {
                "sha256": signature,
                "clips": report["trainable_clips"],
                "recording_objects": report["recording_objects"],
                "bundle_objects": report["bundle_objects"],
                "training_files": report["direct_stage_files"],
            }
        )
    )


if __name__ == "__main__":
    main()
