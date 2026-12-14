"""Preserve a stopped setup without repeating an action or renewing a deadline.

A connection-only failure spends no attempt. Each reviewed opening calibration
spends its ID and a fault. No route permits replaying a consumed ID, an
ambiguous recorder start or a restart at the fault cap.
"""

from __future__ import annotations

import os
import re

from v4_cycle import Cycle, quiet
from v4_eta import when
from v4_release import campaign
from v4_runtime import (
    digest,
    encode,
    locked,
    read,
    regular,
    released,
    replace,
    require,
    sha,
    sync_dir,
    utc,
    write,
)

WDA = "RuntimeError('bounded XR2 WDA launch failed, see wda.log')"


# Reviewed setup. The menu showed Newark as the current location and
# five checks returned the unchanged, moved view. Bind the refusal, selector
# state and all seven original images before permitting the alternate route.
NEWARK_SCENE = "ef93927e6eb4424e2a23eba5cabf4abd2eae034350eaae47c43856c0a8ccf297"
SCENERY = "ValueError('fixed park route did not reach verified scenery')"


def withheld_ids(spec):
    link = spec.get("previous_setup") or {}
    if "withhold_first" in link:
        require("withheld_ids" not in link, "ambiguous exclusions")
        return (link["withhold_first"],)
    return tuple(link.get("withheld_ids", ()))


def audit_name(count):
    if not count:
        return "setup-without-recording"
    return "stopped-calibration" if count == 1 else f"stopped-calibration-{count:02d}"


def compatible(old, new):
    change = {
        "commit",
        "files",
        "prepared",
        "launch_before",
        "archive_sha256",
        "previous_setup",
    }

    def scope(spec):
        return {k: v for k, v in spec.items() if k not in change}

    before, after = withheld_ids(old), withheld_ids(new)
    link = new.get("previous_setup") or {}
    guard = link.get("guard")
    if old.get("rolling_pair") or "scene_retry" in link:
        require(
            old.get("rolling_pair") is True
            and link.get("scene_retry") == "newark-current"
            and set(link) == {"key", "package", "scene_retry"}
            and not before and not after,
            "not the reviewed scene-only replacement",
        )
    require(
        not (old.get("previous_setup") or {}).get("guard")
        and (
            not guard
            or (not before and after == (guard,) and old["cycles"][0]["limit"] == 73)
        ),
        "guard recovery requires one verified opening fault",
    )
    if after:
        from v4_predispatch import RID

        rows = old["preview"]["recordings"]
        require(
            len(after) == len(before) + 1
            and after[:-1] == before
            and len(after) < min(3, len(rows))
            and len(set(after)) == len(after)
            and all(RID.fullmatch(rid) for rid in after)
            and tuple(r["id"] for r in rows[: len(after)]) == after
            and len({(r["park"], r["skateboard"]) for r in rows[: len(after)]}) == 1,
            "must consume the next inspected calibration below the fault and plan caps",
        )
    require(
        (after or not old.get("previous_setup"))
        and scope(old) == scope(new)
        and old["commit"] != new["commit"],
        "setup already retried or changed scope",
    )


def tree(folder):
    require(
        folder.resolve(strict=True) == folder and folder.is_dir(), "unsafe setup root"
    )
    return {
        p.relative_to(folder).as_posix(): sha(regular(p))
        for p in sorted(folder.rglob("*"))
        if p.is_symlink() or not p.is_dir()
    }


def names(path):
    return {p.name for p in path.iterdir()}


def never_started(root, cycle, owner, token, *, spent=None, earlier=(), scene_retry=False):
    """No recorder or gameplay dispatch. A calibrated ID is always consumed."""
    desk = root / "controller"
    cap = root / "captures"
    scene = root / "heals/before-batch"
    require(not scene_retry or not (spent or earlier), "unexpected prior attempt")
    batch = root / "batch-01"
    require(
        names(root)
        == {
            "batch-01",
            "captures",
            "controller",
            "decode-threads",
            "heals",
            "jitter-candidate",
            "logs",
            "manifest.json",
            "plans",
            "release",
            "release.tar.gz",
            "v4-owner.json",
        }
        | ({"selector-state.json"} if spent or scene_retry else set())
        and names(desk)
        == {
            "booking.json",
            "events.jsonl",
            "gui-started.json",
            "owner",
            "park-inputs.json",
            "previous-result.json",
            "released-marker",
            "result.json",
            "rig-lease.json",
            "status.json",
            "storage-handback.json",
            "supervision.json",
            "teachers.json",
        }
        and names(cap)
        == {".round-binding-memo", "PAUSE", "campaign.json", "campaign.lock"}
        | (
            {spent, *earlier, ".plan-preflight-cache", "offline-label-worker.lock"}
            if spent
            else set()
        )
        and names(batch)
        == {"bind.log", "heal.log"}
        | (
            {
                "wrapper.log",
                "restore.json",
                "restore-clock.json",
                "restore-clock.bin",
                "restore-transaction",
            }
            if spent
            else set()
        )
        | ({"inspection"} if earlier else set())
        and names(root / "heals") == {"before-batch"}
        and names(scene)
        == {"connection", "heal.json"} | ({"selector"} if spent or scene_retry else set())
        and names(scene / "connection") == ({"tunnel.log"} if scene_retry else {"tunnel.log", "wda.log"})
        and names(root / "logs") == {"controller.stdout", "controller.stderr"}
        and names(cycle) - {"projection.json"}
        == {"dispatch.json", "estimate.json", "gui-exit.json", "gui.log", "start.json"},
        "unexpected files, preserve this attempt for review",
    )
    require(
        regular(cap / "PAUSE").stat().st_size == 0
        and all(
            re.fullmatch(r"[0-9a-f]{64}\.json", p.name) and regular(p)
            for p in (cap / ".round-binding-memo").iterdir()
        ),
        "changed staging pause or cached binding",
    )
    event = read(cycle / "dispatch.json")
    booking = read(desk / "booking.json", event["booking"])
    result = read(desk / "result.json")
    state = read(cap / "campaign.json")
    manifest = read(root / "manifest.json", booking["manifest_sha256"])
    expected = manifest["recordings"][0]
    failure = read(scene / "heal.json")
    require(
        event["token"]
        == booking["token"]
        == token
        == result["token"]
        == read(desk / "gui-started.json")["token"]
        and token == read(desk / "rig-lease.json")["v4_token"]
        and booking["owner"] == owner
        and result["collector_release_commit"] == booking["release_commit"]
        and result["safe_to_release"] is True
        and result["handoff"] is None
        and result["error"]
        == (
            "ValueError('unexpected physical stop requires inspection')"
            if spent
            else "RuntimeError('scene selection failed')"
        )
        and not result.get("pack_error")
        and not result.get("operator_hold")
        and result["status"] == read(desk / "status.json")
        and result["status"]["stage"] == ("verify-stop" if spent else "heal")
        and result["status"]["status"] == "blocked"
        and not result["status"].get("operator_hold")
        and (spent or result["status"]["restoration"] is None)
        and read(cycle / "gui-exit.json")["returncode"] == 0,
        "not a stopped setup",
    )
    if spent:
        from v4_device.withheld import interrupted

        interrupted(root, booking, manifest, state, result["status"], spent, earlier)
        return booking
    require(
        set(state)
        == {
            "capture_failures",
            "manifest_sha256",
            "recordings",
            "retry_clean_faults",
            "round_epoch",
        }
        and state["manifest_sha256"] == booking["manifest_sha256"]
        and state["retry_clean_faults"] == 3
        and state["recordings"] == {}
        and state["capture_failures"] == {},
        "unconfirmed WDA refusal or evidence of a physical action",
    )
    if scene_retry:
        material = [
            sha(regular(scene / "heal.json")),
            sha(regular(root / "selector-state.json")),
            tree(scene / "selector"),
        ]
        require(
            booking.get("rolling_pair") is True
            and booking.get("target") == 73
            and failure["rid"] == expected["id"]
            and failure["park"] == expected["park"] == "SLS 2025 Paris"
            and failure["skateboard"] == expected["skateboard"] == 2
            and failure["status"] == "failed" and failure["error"] == SCENERY
            and regular(batch / "heal.log").read_text().strip() == "failed " + SCENERY
            and digest(encode(material)) == NEWARK_SCENE,
            "unverified Newark scene refusal",
        )
        return booking
    require(
        failure
        == {
            "rid": expected["id"],
            "park": expected["park"],
            "skateboard": expected["skateboard"],
            "steps": [],
            "status": "failed",
            "error": WDA,
        }
        and b"Request to launch" in regular(scene / "connection/wda.log").read_bytes()
        and regular(batch / "heal.log").read_text().strip() == "failed " + WDA,
        "unconfirmed WDA refusal or evidence of a physical action",
    )
    return booking


def move_once(src, dst):
    require(
        os.path.lexists(src) != os.path.lexists(dst), "ambiguous preflight location"
    )
    if not os.path.lexists(dst):
        src.rename(dst)
        sync_dir(src.parent)
        sync_dir(dst.parent)


def reconcile_setup(runner, *, apply, automatic=None):
    from v4_guard_stop import guard_folder

    spec = runner.spec
    folder = runner.folder
    if automatic is None:
        link = spec["previous_setup"]
        prior = runner.rig.releases / link["package"]
        require(
            prior.parent == runner.rig.releases and prior.name != runner.package.name,
            "unexpected prior packet path",
        )
        old = campaign(prior, link["key"])
        compatible(old, spec)
        require(
            prior.name == "v4-campaign-" + old["commit"][:10] + "-" + old["run"][:10],
            "prior packet path mismatch",
        )
        c = Cycle(runner.rig, prior, old, 0, runner.cycle.directory)
        ids = withheld_ids(spec)
        recorded = bool(link.get("guard"))
    else:
        c = runner.cycle
        link = {"key": runner.key}
        old = spec
        ids = tuple(automatic)
        require(
            c.index == runner.index and 1 <= len(ids) <= 2 and c.item["limit"] == 73,
            "invalid automatic guard recovery",
        )
        recorded = True
    runner.rig.idle(c.holds + runner.cycle.holds)
    spent = ids[-1] if ids else None
    audit = guard_folder(c, len(ids)) if recorded else folder / audit_name(len(ids))
    start = read(folder / "started.json")
    require(
        start["key"] == link["key"]
        and start["run"] == spec["run"]
        and start["commit"] == old["commit"]
        and when(utc()) < when(start["deadline"])
        and (when(start["deadline"]) - when(start["started"])).total_seconds()
        == spec["hours"] * 3600
        and not os.path.lexists(c.proof)
        and not os.path.lexists(c.control)
        and not os.path.lexists(folder / "finished.json"),
        "setup release expired or already advanced",
    )
    state = read(folder / "state.json")
    require(
        state["run"] == spec["run"]
        and state["completed"] == c.index
        and state["tranche"] == c.slug
        and (
            (
                automatic is not None
                and state["status"] == "running"
                and state["incident"] is None
            )
            or (
                automatic is None
                and state["status"] == "blocked"
                and state["incident"]
                in (("capture", "scene") if spent else ("scene", "wda"))
            )
        ),
        "wrong incident",
    )
    root = audit / "collector" if os.path.lexists(audit / "collector") else c.root
    seq = audit / "cycle" if os.path.lexists(audit / "cycle") else c.directory
    require(
        root.resolve(strict=True) == root and seq.resolve(strict=True) == seq,
        "prior capture path is not canonical",
    )
    quiet(c.root)
    if root != c.root:
        quiet(root)
    desk = root / "controller"
    event = read(seq / "dispatch.json")
    token = event["token"]
    opened = read(seq / "start.json")
    require(
        opened["key"] == link["key"]
        and opened["tranche"] == c.slug
        and read(root / "v4-owner.json") == c.identity
        and sha(regular(root / "release.tar.gz")) == old["archive_sha256"],
        "unverified setup source",
    )
    require(
        when(start["started"])
        <= when(opened["utc"])
        <= when(event["utc"])
        <= when(state["utc"]),
        "prior cycle clock mismatch",
    )
    with locked(root / "captures/campaign.lock", existing=True):
        if recorded:
            from v4_guard_stop import inspect

            booking = inspect(c, root, seq, ids)
        else:
            booking = never_started(
                root, seq, c.owner, token, spent=spent, earlier=ids[:-1],
                scene_retry=link.get("scene_retry") == "newark-current",
            )
            if ids[:-1]:
                from v4_device.withheld import verify_charged

                verify_charged(root, booking, folder, ids[:-1], link["key"])
        actual, _, pins, _ = runner.cycle.candidate(runner.records)
        require(
            actual == read(root / "manifest.json")
            and (c.index or actual == old["preview"])
            and pins == booking["plans"]
            and names(root / "plans") == {rid + ".json" for rid in pins}
            and all(
                sha(regular(root / "plans" / (rid + ".json"))) == pin
                for rid, pin in pins.items()
            )
            and booking["release_commit"] == old["commit"],
            "changed setup plan",
        )
        done = released(runner.rig, desk, c.owner, token)
        proof = {
            "key": link["key"],
            "replacement": runner.key,
            "cycle_start": opened["utc"],
            "deadline": start["deadline"],
            "released_at": done,
            "manifest": booking["manifest_sha256"],
            "files": tree(root),
            "control": tree(seq),
        }
        if spent:
            import time

            require(
                time.time() + 600
                < booking["physical_deadline"]
                <= when(start["deadline"]).timestamp(),
                "original physical window is too short",
            )
            proof.update(
                withheld=spent,
                earlier=list(ids[:-1]),
                physical_deadline=booking["physical_deadline"],
            )
        if recorded:
            proof["recorded"] = True
        if os.path.lexists(audit / "intent.json"):
            require(
                read(audit / "intent.json") == proof,
                "setup evidence changed during preservation",
            )
        if not apply:
            return proof
        require(
            automatic is not None
            or when(spec["prepared"]) <= when(utc()) < when(spec["launch_before"]),
            "replacement launch window expired",
        )
        audit.mkdir(mode=0o700, exist_ok=True)
        require(audit.resolve(strict=True) == audit, "aliased setup evidence")
        write(audit / "started.json", start)
        write(audit / "blocked.json", state)
        intent = write(audit / "intent.json", proof)
        runner.rig.idle(c.holds + runner.cycle.holds)
        move_once(c.root, audit / "collector")
        if (audit / "cycle").exists() and c.directory.exists():
            require(
                names(c.directory) <= {"start.json", "estimate.json", "projection.json"}
                and (audit / "preserved.json").is_file(),
                "unexpected files while restoring a setup reservation",
            )
        else:
            move_once(c.directory, audit / "cycle")
        require(
            tree(audit / "collector") == proof["files"]
            and tree(audit / "cycle") == proof["control"],
            "preserved setup failed readback",
        )
        write(
            audit / "preserved.json",
            {"intent": intent, "physical_attempts": int(bool(spent))},
        )
        c.directory.mkdir(mode=0o700, exist_ok=True)
        restored = dict(opened, key=runner.key)
        if recorded:
            restored["guard_intent"] = intent
        write(c.directory / "start.json", restored)
        write(c.directory / "estimate.json", read(audit / "cycle/estimate.json"))
        if automatic is not None:
            write(
                c.directory / "projection.json", read(audit / "cycle/projection.json")
            )
        else:
            replace(
                folder / "started.json",
                dict(
                    start, commit=spec["commit"], key=runner.key, previous=link["key"]
                ),
            )
        return proof
