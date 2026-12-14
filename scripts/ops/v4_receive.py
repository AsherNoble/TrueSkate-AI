"""Pull completed V4 receipts to the laptop and independently recheck Drive.

Nothing runs on the rig except a read-only, standard-library receipt exporter.
Only a checked, released cycle can extend the laptop schedule history.
"""

from __future__ import annotations

import argparse
import base64
import inspect
import json
import os
import shlex
import subprocess
from pathlib import Path

from v4_handback import check_release, check_settled
from v4_inventory import archive, inventory
from v4_names import dated_name, position
from v4_prepare import previous
from v4_release import campaign, safe_relative
from v4_runtime import encode, locked, read, regular, require, sha, utc, write
from v4_timing import campaign_performance, timeline


def export(home, key, run, commit, slug):
    """Sent over SSH. Read only fixed names under the pinned private installation."""
    import hashlib
    import itertools
    import json
    import math
    import re

    def check(condition):
        if not condition:
            raise ValueError("missing, unsafe or inconsistent campaign evidence")

    def raw(path):
        check(
            path.resolve(strict=True) == path
            and path.is_file()
            and path.stat().st_size < 16 * 2**20
        )
        return path.read_bytes()

    def lines(path):
        return [json.loads(s) for s in raw(path).splitlines() if s]

    def encode(data):
        return (
            json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode()

    check(
        re.fullmatch("[0-9a-f]{32}", run)
        and re.fullmatch("[0-9a-f]{40}", commit)
        and re.fullmatch("round4[a-z]{1,2}-[0-9]{8}", slug)
    )
    pkg = (
        home / "trueskate-ai-releases" / ("v4-campaign-" + commit[:10] + "-" + run[:10])
    )
    data = raw(pkg / "campaign.json")
    check(hashlib.sha256(data).hexdigest() == key)
    spec = json.loads(data)
    check(
        spec["run"] == run
        and spec["commit"] == commit
        and slug in [c["tranche"] for c in spec["cycles"]]
    )
    tag = slug.split("-")[0]
    evidence = home / "trueskate-evidence"
    run_dir = evidence / ("V4-RUN-" + run)
    cycle = run_dir / tag
    root = evidence / ("M1-RECURSIVE-" + slug.upper())
    batch = root / "batch-01"
    proof = evidence / ("IDM-DRIVE-TRANCHE-" + slug.upper())
    ctl = pkg / ("storage-" + tag)
    gate = json.loads(raw(proof / "storage-handback.json"))
    check(
        gate["rig_released"] is True
        and gate["tranche"] == slug
        and re.fullmatch("verify-[a-z0-9_]+", gate["lease"])
    )
    output = {
        "storage-handback.json": raw(proof / "storage-handback.json"),
        "inventory.json": raw(proof / gate["lease"] / "inventory.json"),
        "version/STORAGE-RELEASE.json": raw(
            proof / ("verifier-" + commit[:10]) / "STORAGE-RELEASE.json"
        ),
        "manifest.json": raw(root / "manifest.json"),
        "ledger.json": raw(root / "captures/campaign.json"),
        "controller.jsonl": raw(root / "controller/events.jsonl"),
        "transaction.jsonl": raw(batch / "restore-transaction/events.jsonl"),
        "started.json": raw(run_dir / "started.json"),
    }
    for name in (
        "storage-result.json",
        "storage-events.jsonl",
        "sample-restore.json",
        "queue/handoff.json",
        "queue/training-bundle.index",
        "queue/training-bundle-receipt.json",
    ):
        output[name] = raw(proof / name)
    for name in ("storage-plan.json", "collector-result.json"):
        output["control/" + name] = raw(ctl / name)
    for name in ("verified.json", "start.json", "estimate.json", "accuracy.json"):
        output[name] = raw(cycle / name)
    if (cycle / "projection.json").exists():
        output["projection.json"] = raw(cycle / "projection.json")
    record = json.loads(output["verified.json"])
    check(
        record["storage"] == gate
        and record["tranche"] == slug
        and record["collector"] == json.loads(output["control/collector-result.json"])
    )
    # Capture only immutable events up to this handback. Later status reads
    # and a subsequent tranche cannot change the evidence on a replay.
    emitted = []
    from datetime import datetime

    for item in lines(run_dir / "events.jsonl"):
        if item["tranche"] == slug and datetime.fromisoformat(
            item["utc"]
        ) <= datetime.fromisoformat(gate["released_at"]):
            emitted.append(
                encode(
                    {
                        k: item[k]
                        for k in (
                            "utc",
                            "event",
                            "phase",
                            "action",
                            "attempt",
                            "returncode",
                            "code",
                            "kind",
                            "stage",
                        )
                        if k in item
                    }
                )
            )
    output["runner.jsonl"] = b"".join(emitted)
    old = run_dir / "setup-without-recording"
    link = spec.get("previous_setup") if slug == spec["cycles"][0]["tranche"] else None
    guards = sorted(run_dir.glob(tag + "-guard-*"))
    if guards or link:
        link = link or {}
        scene = link.get("scene_retry") == "newark-current"
        if "scene_retry" in link:
            check(
                scene and spec.get("rolling_pair") is True
                and set(link) == {"key", "package", "scene_retry"}
            )
        if guards:
            check(len(guards) <= 2 and (not link or scene or link.get("guard")))
            ids = [json.loads(raw(p / "intent.json"))["withheld"] for p in guards]
            check(not link or scene or link["guard"] == ids[0])
        else:
            check(not link.get("guard"))
            ids = link.get("withheld_ids", [])
        if "withhold_first" in link:
            check(not ids)
            ids = [link["withhold_first"]]
        check(len(ids) <= 2 and len(set(ids)) == len(ids))
        # Only the opening cycle owns the setup. Its replacement can later
        # incur an automatic stop without changing the running packet.
        if link and (scene or not ids or old.exists()):
            output["setup.jsonl"] = raw(old / "collector/controller/events.jsonl")
            output["setup-preserved.json"] = raw(old / "preserved.json")
            if scene:
                body = raw(old / "intent.json")
                saved = json.loads(output["setup-preserved.json"])
                setup = json.loads(body)
                check(
                    saved["physical_attempts"] == 0
                    and saved["intent"] == hashlib.sha256(body).hexdigest()
                    and setup["key"] == link["key"]
                    and setup["replacement"] == key
                    and not {"withheld", "earlier", "recorded"}.intersection(setup)
                    and setup["deadline"] == json.loads(output["started.json"])["deadline"]
                    and setup["files"]["controller/events.jsonl"]
                    == hashlib.sha256(output["setup.jsonl"]).hexdigest()
                )
        expected = key
        for i in reversed(range(len(ids))):
            spent = ids[i]
            label_suffix = f"-{i + 1:02d}" if i else ""
            archived = run_dir / ("stopped-calibration" + label_suffix)
            prefix = "calibration" + label_suffix
            if guards:
                prefix = f"guard-{i + 1:02d}"
                archived = run_dir / (tag + "-" + prefix)
                check(archived == guards[i])
            saved = json.loads(raw(archived / "preserved.json"))
            body = raw(archived / "intent.json")
            check(
                saved["physical_attempts"] == 1
                and hashlib.sha256(body).hexdigest() == saved["intent"]
            )
            intent = json.loads(body)
            check(
                intent["replacement"] == expected
                and (not guards or (i == 0 and link.get("guard")) or intent["key"] == key)
                and intent["withheld"] == spent
                and intent.get("earlier", []) == ids[:i]
            )
            if i:
                expected = intent["key"]
            for label, path in {
                "controller": "controller/events.jsonl",
                "transaction": "batch-01/restore-transaction/events.jsonl",
            }.items():
                body = raw(archived / "collector" / path)
                check(hashlib.sha256(body).hexdigest() == intent["files"][path])
                output[prefix + "-" + label + ".jsonl"] = body
            ledger = json.loads(output["ledger.json"])
            check(
                re.fullmatch(r"recursive-(?:v[23]-)?3m155-[0-9]{5,6}", spent)
                and spent in record["collector"]["handoff"]["reserved_ids"]
                and spent in ledger["capture_failures"]
                and spent not in record["collector"]["handoff"]["recording_ids"]
            )
            body = raw(root / "captures" / spent / "retry-recovery/proof.json")
            check(
                hashlib.sha256(body).hexdigest()
                == ledger["capture_failures"][spent]["proof_sha256"]
                and (
                    not guards
                    or (
                        intent["recorded"] is True
                        and json.loads(body)["recording_uuid"]
                        and body
                        == raw(
                            archived
                            / "collector/captures"
                            / spent
                            / "retry-recovery/proof.json"
                        )
                    )
                )
                and (guards or json.loads(body)["reviewed_stop"] == saved["intent"])
            )
            output[prefix + ".json"] = encode(
                {"id": spent, "attempts": 1, "recording_starts": int(bool(guards))}
            )
    h = record["collector"]["handoff"]
    check(
        0 < len(h["reserved_ids"]) <= 180
        and set(h["recording_ids"]) <= set(h["reserved_ids"])
    )
    for rid in h["reserved_ids"]:
        check(re.fullmatch(r"recursive-(?:v[23]-)?3m155-[0-9]{5,6}", rid))
        if rid in h["recording_ids"]:
            for ext in (".index", ".json"):
                name = "queue/receipts/" + rid + ext
                output[name] = raw(proof / name)
            if gate["mode"] == "reclaim":
                for ext in (".intent", ".done"):
                    name = "originals/" + rid + ext
                    output[name] = raw(proof / name)
        choices = [
            p
            for p in (root / "captures" / rid, batch / "never-dispatched" / rid)
            if p.exists()
        ]
        check(len(choices) < 2)
        if not choices:
            continue
        path = choices[0]
        measured = {}
        rows = []
        if (path / "events.jsonl").is_file():
            for event in lines(path / "events.jsonl"):
                rows.append({"event": event["event"], "host_s": event["host_s"]})
                if event["event"] == "foreground-read-counts":
                    measured["foreground"] = {
                        k: event[k]
                        for k in (
                            "polls",
                            "connections",
                            "completed",
                            "max_completed_ms",
                            "poll_host_monotonic_s",
                            "poll_http_host_monotonic_s",
                            "poll_socket_host_monotonic_s",
                            "poll_tcp_counters",
                            "omitted_poll_times",
                        )
                        if k in event
                    }
                    for field, width in (
                        ("poll_http_host_monotonic_s", 3),
                        ("poll_socket_host_monotonic_s", 2),
                    ):
                        stages = measured["foreground"].get(field)
                        if stages is None:
                            continue
                        check(
                            isinstance(stages, list)
                            and len(stages) <= 360
                            and len(stages) == len(event["poll_host_monotonic_s"])
                            and all(
                                isinstance(row, list)
                                and len(row) == width
                                and all(
                                    t is None or (type(t) in (int, float) and math.isfinite(t))
                                    for t in row
                                )
                                for row in stages
                            )
                        )
                    counters = measured["foreground"].get("poll_tcp_counters")
                    if counters is not None:
                        check(
                            isinstance(counters, list)
                            and len(counters) <= 360
                            and len(counters) == len(event["poll_host_monotonic_s"])
                            and all(
                                row is None or (
                                    isinstance(row, list) and len(row) == 5
                                    and all(
                                        x is None or (type(x) is int and 0 <= x < 2**64)
                                        for x in row
                                    )
                                )
                                for row in counters
                            )
                        )
        # The observer can stay open during export on an interrupted take.
        # Keep actual media span distinct from that wall clock, without
        # transferring frame indices, movie bytes, app names or phone IDs.
        pts_path = path / "native_pts.json"
        if pts_path.is_file():
            pts = json.loads(raw(pts_path))
            check(
                isinstance(pts, list)
                and len(pts) >= 2
                and all(type(x) in (int, float) and math.isfinite(x) for x in pts)
                and all(a < b for a, b in itertools.pairwise(pts))
            )
            measured["media"] = {
                "frames": len(pts),
                "first_to_last_seconds": round(pts[-1] - pts[0], 6),
            }
        if (path / "recorder-timing.jsonl").is_file():
            measured["recorder"] = [
                {
                    k: r[k]
                    for k in (
                        "host_s",
                        "step",
                        "seconds",
                        "bytes",
                        "reply_s",
                        "reply_bytes",
                    )
                    if k in r
                }
                for r in lines(path / "recorder-timing.jsonl")
            ]
        output["takes/" + rid + ".json"] = encode(
            {"events": rows, "measured": measured}
        )
    check(sum(map(len, output.values())) < 64 * 2**20)
    return output


def fetch(spec, key, slug, host=None):
    from v4_launch import transport

    script = (
        inspect.getsource(export)
        + """
import sys,json,base64
from pathlib import Path
items=export(Path.home(),*sys.argv[1:])
sys.stdout.write(json.dumps({k:base64.b64encode(v).decode() for k,v in items.items()}))
"""
    )
    command = shlex.join(
        [
            "/Users/training-server/trueskate-ai-runtime/.venv/bin/python",
            "-IB",
            "-",
            key,
            spec["run"],
            spec["commit"],
            slug,
        ]
    )
    result = subprocess.run(
        [*transport(host), command],
        input=script.encode(),
        stdout=subprocess.PIPE,
        timeout=150,
        check=True,
    )
    data = json.loads(result.stdout)
    return {name: base64.b64decode(body, validate=True) for name, body in data.items()}


def stage(folder, data):
    require(
        folder.resolve() == folder
        and len(data) < 1000
        and sum(map(len, data.values())) < 64 * 2**20,
        "unsafe receipt mirror",
    )
    folder.mkdir(mode=0o700, exist_ok=True)
    require(
        folder.stat().st_uid == os.getuid() and not folder.stat().st_mode & 0o077,
        "private receipt mirror required",
    )
    for name, body in data.items():
        path = folder / safe_relative(name)
        require(
            path.suffix in (".json", ".jsonl", ".index", ".done", ".intent")
            and path.resolve() == path
            and not path.is_symlink(),
            "unexpected receipt path",
        )
        path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
        write(path, body)


def verify(folder, spec, key, slug, store):
    """Fresh, read-only inventory. Never trust the controller's progress snapshot."""
    plan = folder / "control/storage-plan.json"
    record = read(folder / "verified.json")
    collector = read(folder / "control/collector-result.json")
    gate = read(folder / "storage-handback.json")
    start = read(folder / "start.json")
    pointer = read(folder / "started.json")
    require(
        record
        == {
            "tranche": slug,
            "started": start["utc"],
            "collector": collector,
            "storage": gate,
        }
        and start["key"] == key == pointer["key"]
        and start["tranche"] == slug
        and pointer["run"] == spec["run"]
        and pointer["commit"] == spec["commit"]
        and collector["collector_release_commit"] == spec["commit"]
        and gate["mode"] == spec["reclamation"]
        and gate["plan_sha256"] == sha(regular(plan))
        and read(plan)["supervisor"]
        == {
            "run": spec["run"],
            "started_sha256": sha(regular(folder / "started.json")),
        },
        "unbound laptop handback",
    )
    h = check_release(collector, gate, slug)
    check_settled(
        h,
        regular(folder / "manifest.json").read_bytes(),
        regular(folder / "ledger.json").read_bytes(),
    )
    manifest = read(folder / "manifest.json")
    if spec.get("failures"):
        from v4_exclusions import check_selection, exclusions, validation

        index = next(i for i, c in enumerate(spec["cycles"]) if c["tranche"] == slug)
        check_selection(
            manifest, validation(spec)[index], exclusions(spec["failures"], set())
        )
    versions = read(folder / "version/STORAGE-RELEASE.json")
    require(
        versions["collector"] == versions["storage"] == spec["commit"]
        and versions["collector_release_tar_sha256"] == spec["archive_sha256"]
        and versions["collector_verifier_sha256"] == spec["files"]
        and (slug != spec["cycles"][0]["tranche"] or manifest == spec["preview"])
        and all(rid + ".json" in spec["indexes"] for rid in h["reserved_ids"]),
        "unrecognized campaign build or reservation",
    )
    remote = read(folder / "inventory.json", gate["cloud_sha256"])
    cloud = inventory(
        folder, folder / "control", folder / "version", gate["plan_sha256"], store
    )
    require(
        {k: v for k, v in remote.items() if k != "verified_at"} == cloud
        and gate["bundle_index_sha256"] == cloud["bundle_index_sha256"]
        and gate["source_result_sha256"] == cloud["source_result_sha256"]
        and gate["trainable_clips"] == cloud["trainable_clips"],
        "independent Drive verification differs",
    )
    if gate["mode"] == "reclaim":
        require(
            gate["originals"]["files_absent"] == 2 * len(h["recording_ids"]),
            "partial reclamation",
        )
        for rid in h["recording_ids"]:
            intent = folder / "originals" / (rid + ".intent")
            done = read(folder / "originals" / (rid + ".done"))
            require(
                done["intent"] == sha(regular(intent))
                and done["observed_absent"] is True
                and read(intent)["files"]
                == {r["path"]: r for r in cloud["pixels"][rid]}
                and read(intent)["pins"]
                == {
                    "plan": gate["plan_sha256"],
                    "storage": cloud["storage_result_sha256"],
                    "bundle": cloud["bundle_index_sha256"],
                },
                "missing reclamation proof",
            )
    stamp = folder / "independent-cloud-verification.json"
    if not os.path.lexists(stamp):
        write(stamp, dict(cloud, verified_at=utc()))
    require(
        {k: v for k, v in read(stamp).items() if k != "verified_at"} == cloud,
        "local verification differs",
    )
    write(folder / "timing.json", timeline(folder))
    return record


def publish(pool, spec, record):
    tag = dated_name(record["tranche"])
    idx = position(tag) - len(spec["prior"])
    require(
        0 <= idx < len(spec["cycles"])
        and spec["cycles"][idx]["tranche"] == record["tranche"],
        "tranche outside packet",
    )
    with locked(pool / "v4-receive.lock"):
        prior = previous(pool, tag)
        require(
            prior[: len(spec["prior"])] == spec["prior"]
            and len(prior) == position(tag),
            "laptop schedule history changed",
        )
        h = check_release(record["collector"], record["storage"], record["tranche"])
        previous_ids = {
            rid for r in prior for rid in r["collector"]["handoff"]["reserved_ids"]
        }
        from v4_exclusions import exclusions, from_pool

        failures = from_pool(pool)
        require(failures == spec.get("failures", []), "laptop exclusion ledger changed")
        previous_ids.update(exclusions(failures, previous_ids))
        require(
            not previous_ids.intersection(h["reserved_ids"]),
            "release reused a reservation",
        )
        if idx:
            require(
                all(
                    r["collector"]["collector_release_commit"] == spec["commit"]
                    for r in prior[-idx:]
                ),
                "inconsistent intervening release",
            )
        target = spec["cycles"][idx]["limit"]
        require(h["progress"]["clips"] <= target, "unexpected yield")
        rows = {
            "started": {
                "token": record["started"],
                "root": str(Path(h["capture"]).parent),
                "release_commit": spec["commit"],
                "stage": "verified",
                "target": target,
            },
            "result": record["collector"],
            "storage-handback": record["storage"],
        }
        for flag in ("fixed_storage", "exclude_h_pause"):
            if spec.get(flag):
                rows["started"][flag] = True
        for name, value in rows.items():
            p = pool / (tag + "-" + name + ".json")
            require(
                not os.path.lexists(p) or regular(p).read_bytes() == encode(value),
                "conflicting history",
            )
        for name, value in rows.items():
            write(pool / (tag + "-" + name + ".json"), value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "pool", "evidence", "rclone"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--ssh-host")
    parser.add_argument(
        "--through", required=True, help="last completed tranche, such as round4i"
    )
    args = parser.parse_args()
    os.umask(0o077)
    spec = campaign(args.packet, args.key)
    last = position(args.through) - len(spec["prior"])
    require(0 <= last < len(spec["cycles"]), "unknown endpoint")
    mirrors = []
    for cycle in spec["cycles"][: last + 1]:
        slug = cycle["tranche"]
        folder = args.evidence / (dated_name(slug) + "-archive")
        stage(folder, fetch(spec, args.key, slug, args.ssh_host))
        record = verify(
            folder, spec, args.key, slug, archive.Rclone(args.rclone, timeout=480)
        )
        publish(args.pool, spec, record)
        mirrors.append(folder)
        row = read(folder / "timing.json")
        print(
            json.dumps(
                {
                    k: row[k]
                    for k in (
                        "tranche",
                        "clips",
                        "trainable",
                        "seconds",
                        "clips_per_hour",
                    )
                }
            )
        )

    if len(mirrors) == len(spec["cycles"]):
        report = campaign_performance(spec, mirrors)
        write(args.evidence / ("v4-run-" + spec["run"] + "-performance.json"), report)
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "seconds",
                        "verified",
                        "shortfall",
                        "before_deadline",
                        "closure",
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
