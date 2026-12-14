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
import time
from contextlib import suppress
from copy import copy
from pathlib import Path
from types import SimpleNamespace

from v4_predispatch import RID, STOPPED
from v4_runtime import Blocked, locked, read, regular, require, sha, write

from v4_device.context import QUAL

ERROR = "helper did not become the foreground app"
# Same value as the timeout of each foreground poll during playback. The poll in
# collect_timed_pico_capture.motion_guard_failure has no named constant, so a
# test ties this one to it.
PLAYBACK_POLL_S = 2


def events(path, key):
    return [json.loads(row)[key] for row in regular(path).read_bytes().splitlines()]


def evidence(folder, row, selector):
    from recover_timed_capture_retry import failed_capture_evidence
    from v4_preflight import names, tree

    files = tree(folder)
    require(RID.fullmatch(row["id"]) and folder.name == row["id"], "wrong stopped ID")
    anchor = folder / "anchors-before"
    ended = os.path.lexists(anchor / "anchor-check.json")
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
            "attachments-before.json",
            "delete_phone_recordings.py.log",
            "events.jsonl",
            "anchors-before",
            "anchors-before-plan.json",
            "retry-recovery",
        }
        | ({"clock-preflight.bin", "clock-preflight.json"} if ended else set())
        and not names(folder / "retry-recovery")
        and all(
            re.fullmatch(r"[0-9]{5}-[a-z0-9-]+\.png", name)
            for name in names(folder / "scene-selection")
        ),
        "unexpected capture files or prior recovery",
    )
    require(
        names(anchor)
        == {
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
        | ({"anchor-check.json"} if ended else set())
        and events(anchor / "events.jsonl", "event")
        == [
            "board-preflight",
            "playback-start",
            "playback-finished",
            "board-postflight",
            "complete",
        ]
        + (["session-ended"] if ended else [])
        and read(anchor / "plan.json") == read(folder / "anchors-before-plan.json")
        and read(anchor / "player.json")["status"] == "passed"
        and (not ended or read(anchor / "anchor-check.json")["observations"]),
        "incomplete opening calibration",
    )
    before = read(folder / "attachments-before.json")
    event = read(folder / "events.jsonl")
    require(
        event["event"] == "stopped"
        and (event["error"] == ERROR if ended else activation_error(event["error"]))
        and before["remaining_uuids"] == []
        and before["locations"] == ["tmp/Attachments"],
        "uncertain recorder state or a different failure",
    )
    if ended:
        disarmed(folder / "clock-preflight.json")
    else:
        validate_anchors(anchor)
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


def activation_error(message):
    """The helper exited after writing its data but before returning to the game."""
    return (
        message.startswith("Command '[")
        and "/xr2_touch_timeline/run_helper_pilot.py'" in message
        and "'--phase-anchors'" in message
        and "'anchors-before-" in message
        and message.endswith("returned non-zero exit status 1.")
    )


def validate_anchors(anchor):
    # The parent never got to validate the completed helper data. Run the
    # same four independent checks offline. Do not fabricate a success event.
    from xr2_timed_paths.analyze import analyze_trace
    from xr2_timed_paths.clock_envelope import usb_exchanges

    check = analyze_trace(anchor)
    require(
        all(
            check[k]
            for k in (
                "usb_matches_schedule",
                "raw_lifts_match",
                "phone_endpoints_within_tolerance",
                "all_usb_positions_resolved",
            )
        )
        and len(check["observations"]) == 4,
        "opening calibration did not validate",
    )
    probes = [anchor / f"clock-{stage}.json" for stage in ("preflight", "postflight")]
    for probe in probes:
        disarmed(probe)
    usb_exchanges(
        probes, expected_boot=read(anchor / "player.json")["board_boot_challenge"]
    )


def disarmed(path):
    summary = read(path)["summary"]
    require(
        summary["status"] == "passed"
        and summary["armed"] is False
        and summary["received"] == 8,
        "missing disarmed probe",
    )


def interrupted(root, booking, manifest, state, status, spent, earlier):
    """Require the original stopped transaction and both independent stop records."""
    from supervise_recursive_bulk import restore_verified

    batch = root / "batch-01"
    txn = batch / "restore-transaction"
    tunnel = txn / "tunnel-batch-001"
    row = manifest["recordings"][len(earlier)]
    require(
        row["id"] == spent
        and len(manifest["recordings"]) > len(earlier) + 1
        and state["manifest_sha256"] == booking["manifest_sha256"]
        and state["retry_clean_faults"] == 3
        and set(state["recordings"]) == set(earlier)
        and set(state["capture_failures"]) == set(earlier)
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
    if not (folder / "anchors-before/anchor-check.json").exists():
        log = regular(tunnel / "capture-ahead/campaign-0001.log").read_bytes()
        require(
            b'http(base+"/wda/apps/activate",{"bundleId":original})' in log
            and b"urllib.error.HTTPError: HTTP Error 400" in log,
            "unconfirmed game activation error",
        )


def verify_charged(root, booking, run, earlier, previous_key):
    """Check the existing failure debit against its separate preserved original."""
    from v4_preflight import audit_name, tree

    # With a three-fault cap at most one debit can precede a recoverable stop.
    (rid,) = earlier
    archive = run / audit_name(len(earlier))
    prior = booking["withheld"]
    saved = read(archive / "preserved.json")
    intent = read(archive / "intent.json", saved["intent"])
    expected = archive / "collector"
    state = read(root / "captures/campaign.json")
    folder = root / "captures" / rid
    proof = read(
        folder / "retry-recovery/proof.json",
        state["capture_failures"][rid]["proof_sha256"],
    )
    material = tree(folder)
    del material["retry-recovery/proof.json"]
    require(
        str(archive) == prior["audit"]
        and saved["physical_attempts"] == 1
        and intent["withheld"] == prior["id"] == rid
        and prior["intent"] == saved["intent"] == proof["reviewed_stop"]
        and intent["replacement"] == previous_key
        and intent["manifest"] == booking["manifest_sha256"]
        and intent["physical_deadline"]
        == prior["physical_deadline"]
        >= booking["physical_deadline"]
        and intent["files"] == tree(expected)
        and intent["control"] == tree(archive / "cycle")
        and material == tree(expected / "captures" / rid)
        and state["recordings"][rid]
        == "failed capture; recovered clean; permanently withheld"
        and state["capture_failures"][rid]["status"] == "permanently withheld"
        and proof["status"] == "clean-failed-capture"
        and proof["recording_uuid"] is None
        and proof["inspection"]
        == sha(regular(root / "batch-01/inspection/checked.json"))
        and proof["disarmed"]
        == sha(regular(root / "batch-01/restore-transaction/original-preflight.json")),
        "the previous fault or its original evidence changed",
    )


def reference(cycle):
    from v4_preflight import audit_name, tree, withheld_ids

    link = cycle.spec["previous_setup"]
    ids = withheld_ids(cycle.spec)
    audit = cycle.directory.parent / audit_name(len(ids))
    preserved = read(audit / "preserved.json")
    intent = read(audit / "intent.json", preserved["intent"])
    require(
        preserved["physical_attempts"] == 1
        and intent["key"] == link["key"]
        and intent["replacement"] == cycle.identity["campaign"]
        and intent["withheld"] == ids[-1]
        and tuple(intent.get("earlier", [])) == ids[:-1]
        and intent["files"] == tree(audit / "collector")
        and intent["control"] == tree(audit / "cycle"),
        "changed preservation receipt",
    )
    return {
        "id": intent["withheld"],
        "earlier": list(ids[:-1]),
        "audit": str(audit),
        "intent": preserved["intent"],
        "physical_deadline": intent["physical_deadline"],
    }


def source(root, book):
    from v4_preflight import tree

    info = book["withheld"]
    rid = info["id"]
    audit = Path(info["audit"])
    proof = read(audit / "intent.json", info["intent"])
    row = read(root / "manifest.json", book["manifest_sha256"])["recordings"][
        len(info["earlier"])
    ]
    old = audit / "collector"
    require(
        rid == row["id"] == proof["withheld"]
        and info["earlier"] == proof["earlier"]
        and book["manifest_sha256"] == proof["manifest"]
        and proof["physical_deadline"] >= book["physical_deadline"]
        and proof["files"] == tree(old),
        "changed calibration source",
    )
    return old / "captures" / rid, row


def timed_guard(selector, stage, rows):
    """Run one selector.check_idle. Refuse if its foreground reply was slow.

    Playback polls only the foreground app, so only that reply is judged. The
    total, with the lease and two other requests, is diagnostic. A call that
    raises keeps its own exception, however long it took.

    Time the request from here. The qualified profile digest covers the bytes of
    fixed_scene_selector.py, so any edit there voids the park qualification.
    """
    foreground = None
    outcome = "passed"

    def timed(url, *args, **kw):
        nonlocal foreground
        if url != selector.phone + "/wda/activeAppInfo":
            return selector.request(url, *args, **kw)
        sent = time.monotonic()
        reply = selector.request(url, *args, **kw)
        foreground = time.monotonic() - sent
        return reply

    # Observe one read-only check without changing the live menu client.
    probe = copy(selector)
    probe.request = timed
    start = time.monotonic()
    try:
        probe.check_idle()
        if foreground is None:
            outcome = "untimed"
        elif foreground > PLAYBACK_POLL_S:
            outcome = "slow"
    except BaseException as exc:
        outcome = type(exc).__name__[:80]
        raise
    finally:
        rows.append(
            {
                "stage": stage,
                "elapsed_s": round(time.monotonic() - start, 6),
                "foreground_s": None if foreground is None else round(foreground, 6),
                "outcome": outcome,
            }
        )
    require(foreground is not None, f"idle check {stage} never timed the foreground")
    require(
        outcome == "passed",
        f"foreground reply {stage} took {foreground:.3f} s, over the {PLAYBACK_POLL_S} s playback limit",
    )


def inspect_idle(root, book, shot, endpoint, opt, selector):
    """Check the same independently validated scene before the first menu action."""
    folder = root / "batch-01/inspection"
    rows = []
    try:
        _inspect_idle(
            root,
            book,
            shot,
            endpoint,
            opt,
            lambda stage: timed_guard(selector, stage, rows),
            folder,
        )
    finally:
        # Diagnostic only. At most three rows. Losing this file must never hide
        # the original refusal, whose message already carries a slow time.
        with suppress(OSError, Blocked):
            folder.mkdir(mode=0o700, exist_ok=True)
            write(
                folder / "guard-timing.json",
                {"token": book["token"], "limit_s": PLAYBACK_POLL_S, "guards": rows},
            )


def _inspect_idle(root, book, shot, endpoint, opt, guard, folder):
    from collect_timed_pico_capture import (
        checked_attachments,
        service_for,
        validate_scene,
    )

    guard("before-source")
    previous, row = source(root, book)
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
    guard("before-scene")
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
    guard("before-menu")
    write(
        folder / "checked.json",
        {
            "id": row["id"],
            "scene": scene,
            "shot": sha(shot),
            "listings": sha(regular(folder / "delete_phone_recordings.py.log")),
            "token": book["token"],
        },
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
        for prior in book["withheld"]["earlier"]:
            other = capture / prior
            original = previous.parent / prior
            shutil.copytree(original, other, symlinks=True)
            require(tree(other) == tree(original), "previous withheld evidence changed")
            record_clean_failure(state, prior, other / "retry-recovery/proof.json")
        shutil.copytree(previous, folder, symlinks=True)
        path = folder / "retry-recovery/proof.json"
        if book["withheld"].get("recorded"):
            from supervise_recursive_bulk import exact_cleanup
            from v4_guard_stop import timeout

            ledger_before = read(previous.parent / "campaign.json")
            require(
                tree(folder) == tree(previous)
                and timeout(folder)
                and exact_cleanup(folder)["kind"] == "exact-owned-export-clean"
                and read(path, ledger_before["capture_failures"][rid]["proof_sha256"])[
                    "recording_uuid"
                ],
                "original timeout evidence changed",
            )
            guard()
        else:
            identity, files = evidence(folder, row, root.parent / QUAL)
            require(files == tree(previous), "incomplete calibration copy")
            guard()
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
