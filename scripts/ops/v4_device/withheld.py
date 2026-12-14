"""Reconcile a reviewed foreground interruption before recorder start.

Keep the original tree intact. The original ID never reaches capture again.
Only a clean live inspection and a fresh disarm can charge it to the ordinary
failure ledger. There are no taps, recovery commands or recording calls here.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

from v4_predispatch import RID, STOPPED
from v4_runtime import locked, read, regular, require, sha, write

from v4_device.context import QUAL

ERROR = "helper did not become the foreground app"


def events(path, key):
    return [json.loads(row)[key] for row in regular(path).read_bytes().splitlines()]


def evidence(folder, row, selector):
    from recover_timed_capture_retry import failed_capture_evidence
    from v4_preflight import names, tree

    files = tree(folder)
    require(RID.fullmatch(row["id"]) and folder.name == row["id"], "wrong stopped ID")
    connections = {p for p in names(folder) if re.fullmatch("connection-[0-9]+", p)}
    require(
        len(connections) == 1
        and not names(folder / next(iter(connections)))
        and names(folder)
        == connections
        | {
            "before.png",
            "scene-selection.json",
            "scene-selection",
            "scene.json",
            "park-reference.png",
            "skateboard-reference.png",
            "plan.json",
            "clock-menu-preflight.bin",
            "clock-menu-preflight.json",
            "clock-preflight.bin",
            "clock-preflight.json",
            "attachments-before.json",
            "delete_phone_recordings.py.log",
            "events.jsonl",
            "anchors-before",
            "anchors-before-plan.json",
            "retry-recovery",
        }
        and not names(folder / "retry-recovery")
        and all(
            re.fullmatch(r"[0-9]{5}-[a-z0-9-]+\.png", name)
            for name in names(folder / "scene-selection")
        ),
        "unexpected capture files or prior recovery",
    )
    anchor = folder / "anchors-before"
    require(
        names(anchor)
        == {
            "anchor-check.json",
            "clock-postflight.bin",
            "clock-postflight.json",
            "clock-preflight.bin",
            "clock-preflight.json",
            "events.jsonl",
            "phone-clock.jsonl",
            "phone.jsonl",
            "plan.json",
            "player.json",
            "pull_phone_file.py.log",
            "receipts.json",
        }
        and events(anchor / "events.jsonl", "event")
        == [
            "board-preflight",
            "playback-start",
            "playback-finished",
            "board-postflight",
            "complete",
            "session-ended",
        ]
        and read(anchor / "plan.json") == read(folder / "anchors-before-plan.json")
        and read(anchor / "player.json")["status"] == "passed"
        and read(anchor / "anchor-check.json")["observations"],
        "incomplete opening calibration",
    )
    before = read(folder / "attachments-before.json")
    event = read(folder / "events.jsonl")
    require(
        event["event"] == "stopped"
        and event["error"] == ERROR
        and before["remaining_uuids"] == []
        and before["locations"] == ["tmp/Attachments"],
        "uncertain recorder state or a different failure",
    )
    disarmed(folder / "clock-preflight.json")
    identity = failed_capture_evidence(
        folder,
        row["park"],
        row["skateboard"],
        selector / "release/config/xr2_fixed_selector_round4.json",
        selector / "qualification/qualification.json",
    )
    require(
        identity["recording_uuid"] is None,
        "a recorder start requires exact UUID recovery",
    )
    return identity, files


def disarmed(path):
    summary = read(path)["summary"]
    require(
        summary["status"] == "passed"
        and summary["armed"] is False
        and summary["received"] == 8,
        "missing disarmed probe",
    )


def interrupted(root, booking, manifest, state, status, spent):
    """Require the original stopped transaction and both independent stop records."""
    from supervise_recursive_bulk import restore_verified

    batch = root / "batch-01"
    txn = batch / "restore-transaction"
    tunnel = txn / "tunnel-batch-001"
    row = manifest["recordings"][0]
    require(
        row["id"] == spent
        and len(manifest["recordings"]) >= 2
        and state["manifest_sha256"] == booking["manifest_sha256"]
        and state["retry_clean_faults"] == 3
        and state["recordings"] == {}
        and state["capture_failures"] == {}
        and state["pending_exports"] == []
        and not state.get("physical_epoch")
        and not state.get("software_predispatch_failures")
        and read(root / "selector-state.json")["ready"] is False
        and read(root / "heals/before-batch/heal.json")["status"] == "healed"
        and status["wrapper_returncode"] == 1
        and status["restoration"]
        == restore_verified(batch / "restore.json", batch / "restore-clock.json")
        and read(txn / "persistent-label-worker/worker-status.json")["status"]
        == "stopped"
        and list(txn.glob("tunnel-batch-*")) == [tunnel]
        and events(txn / "events.jsonl", "phase")
        == [
            "install",
            "usb",
            "tunnel",
            "capture",
            "restore",
            "join-label-worker",
            "restored",
        ],
        "unexpected attempt, ledger or missing restoration",
    )
    disarmed(batch / "restore-clock.json")
    result = read(tunnel / "result.json")
    supervisor = read(tunnel / "capture-ahead/supervisor.json")
    forward = supervisor["config"]["forward"]
    require(
        result["returncode"] == 1
        and len(supervisor["invocations"]) == 1
        and supervisor["config"]["manifest_sha256"] == state["manifest_sha256"]
        and all(
            x["status"] == "blocked"
            and x["attempts"] == 0
            and x["reason"] == STOPPED + spent
            for x in (supervisor, result)
        )
        and forward.count("--rig-owner") == 1
        and forward[forward.index("--rig-owner") + 1] == booking["owner"]
        and b"retry recovery requires idle, unlocked gameplay"
        in regular(tunnel / "capture-ahead/campaign-0001.log").read_bytes(),
        "ambiguous previous dispatch",
    )
    folder = root / "captures" / spent
    require(
        read(folder / "plan.json") == read(root / "plans" / (spent + ".json")),
        "changed opening plan",
    )
    evidence(folder, row, Path(booking["selector_root"]))


def reference(cycle):
    from v4_preflight import tree

    link = cycle.spec["previous_setup"]
    audit = cycle.directory.parent / "stopped-calibration"
    preserved = read(audit / "preserved.json")
    intent = read(audit / "intent.json", preserved["intent"])
    require(
        preserved["physical_attempts"] == 1
        and intent["key"] == link["key"]
        and intent["replacement"] == cycle.identity["campaign"]
        and intent["withheld"] == link["withhold_first"]
        and intent["files"] == tree(audit / "collector")
        and intent["control"] == tree(audit / "cycle"),
        "changed preservation receipt",
    )
    return dict(
        id=intent["withheld"],
        audit=str(audit),
        intent=preserved["intent"],
        physical_deadline=intent["physical_deadline"],
    )


def source(root, book):
    from v4_preflight import tree

    info = book["withheld"]
    rid = info["id"]
    audit = Path(info["audit"])
    proof = read(audit / "intent.json", info["intent"])
    row = read(root / "manifest.json", book["manifest_sha256"])["recordings"][0]
    old = audit / "collector"
    require(
        rid == row["id"] == proof["withheld"]
        and book["manifest_sha256"] == proof["manifest"]
        and proof["physical_deadline"] >= book["physical_deadline"]
        and proof["files"] == tree(old),
        "changed calibration source",
    )
    return old / "captures" / rid, row


def inspect_idle(root, book, shot, endpoint, opt, guard):
    """Check the same independently validated scene before the first menu action."""
    from collect_timed_pico_capture import (
        checked_attachments,
        service_for,
        validate_scene,
    )

    guard()
    previous, row = source(root, book)
    folder = root / "batch-01/inspection"
    folder.mkdir(mode=0o700)
    args = SimpleNamespace(
        out=folder,
        tunnel_python=opt("--tunnel-python"),
        cleanup_python=opt("--cleanup-python"),
        attachment_directory=opt("--attachment-directory"),
    )
    require(
        args.attachment_directory == "tmp/Attachments", "unexpected recording directory"
    )
    service = service_for(args, endpoint)
    checked_attachments(args, service)
    guard()
    scene = validate_scene(
        regular(shot),
        previous / "park-reference.png",
        row["park"],
        None,
        None,
        skateboard=row["skateboard"],
        skateboard_reference=previous / "skateboard-reference.png",
    )
    checked_attachments(args, service)
    guard()
    write(
        folder / "checked.json",
        dict(
            id=row["id"],
            scene=scene,
            shot=sha(shot),
            listings=sha(regular(folder / "delete_phone_recordings.py.log")),
            token=book["token"],
        ),
    )


def charge(root, book, txn, guard):
    """Before installing firmware, copy the stopped evidence and debit the real fault cap."""
    from run_timed_pico_campaign import record_clean_failure
    from v4_preflight import tree

    guard()
    previous, row = source(root, book)
    rid = row["id"]
    capture = root / "captures"
    folder = capture / rid
    inspection = txn.parent / "inspection"
    checked = read(inspection / "checked.json")
    heal = read(root / "heals/before-batch/heal.json")
    require(
        checked["token"] == book["token"]
        and checked["id"] == rid == heal["rid"]
        and heal["status"] == "healed"
        and checked["shot"] == heal["steps"][0]["before"]["sha256"]
        and checked["listings"]
        == sha(regular(inspection / "delete_phone_recordings.py.log")),
        "no confirmed foreground restoration",
    )
    disarmed(txn / "original-preflight.json")
    with locked(capture / "campaign.lock", existing=True):
        ledger = capture / "campaign.json"
        pin = sha(regular(ledger))
        state = read(ledger, pin)
        require(
            state["manifest_sha256"] == book["manifest_sha256"]
            and state["retry_clean_faults"] == 3
            and not state["recordings"]
            and not state["capture_failures"]
            and not state.get("pending_exports")
            and not os.path.lexists(folder),
            "changed bound campaign or ID already charged",
        )
        shutil.copytree(previous, folder, symlinks=True)
        identity, files = evidence(folder, row, root.parent / QUAL)
        require(files == tree(previous), "incomplete calibration copy")
        guard()
        path = folder / "retry-recovery/proof.json"
        write(
            path,
            dict(
                status="clean-failed-capture",
                scene=checked["scene"],
                **identity,
                inspection=sha(regular(inspection / "checked.json")),
                reviewed_stop=book["withheld"]["intent"],
                disarmed=sha(regular(txn / "original-preflight.json")),
            ),
        )
        record_clean_failure(state, rid, path)
        write(ledger, state, previous=pin)
        require(read(ledger) == state, "failed to carry forward stopped attempt")
        return state
