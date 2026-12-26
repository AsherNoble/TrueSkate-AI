"""Preserve an operator-reviewed, exhausted opening block without a handback.

The laptop verifies a full pre-move backup. The rig takes the campaign lock,
checks the original receipts and preserves the collector, including its PAUSE.
No admission, recording, recovery, firmware or storage command runs here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

# When delivered over SSH, validate the pinned installation before importing it.
if __name__ == "__main__" and sys.flags.isolated and sys.argv[0] == "-":
    launch = json.loads(sys.argv[1])
    src = Path.home() / "trueskate-ai-releases" / launch["package"]

    def pinned(path, key):
        if (
            path.resolve(strict=True) != path
            or hashlib.sha256(path.read_bytes()).hexdigest() != key
        ):
            raise RuntimeError("release changed")

    pinned(src / "campaign.json", launch["key"])
    deployed = json.loads((src / "campaign.json").read_bytes())
    for item, pin in deployed["files"].items():
        pinned(src / "release" / item, pin)
    os.environ["TRUESKATE_PARK_PROFILE"] = "round4"
    sys.path[:0] = [str(src / "release/scripts/ops"), str(src / "release/src")]

import itertools

from v4_eta import when
from v4_predispatch import REFUSAL, RID, STOPPED
from v4_runtime import (
    Blocked,
    digest,
    encode,
    locked,
    read,
    regular,
    released,
    require,
    sha,
    write,
)
from v4_timing import events, spans


def backup(path, campaign_root, run_folder):
    """Hash every file, including the released owner's second hard link."""
    pins = {campaign_root: {}, run_folder: {}}
    with tarfile.open(regular(path), "r:gz") as archive:
        for item in archive:
            target = Path(item.name)
            require(
                target.parts and target.parts[0] in pins and ".." not in target.parts,
                "unexpected backup member",
            )
            if item.isdir():
                continue
            prefix = target.parts[0]
            key = target.relative_to(prefix).as_posix()
            require(key not in pins[prefix], "duplicate backup member")
            if item.islnk():
                require(
                    key.endswith("controller/released-marker")
                    and item.linkname == str(target.with_name("owner")),
                    "unexpected backup link",
                )
                pin = pins[prefix][str(Path(key).with_name("owner"))]
            else:
                require(item.isfile(), "unexpected backup entry")
                pin = hashlib.file_digest(
                    archive.extractfile(item), "sha256"
                ).hexdigest()
            pins[prefix][key] = pin
    require(all(pins.values()), "incomplete backup")
    return {name: digest(encode(items)) for name, items in pins.items()}


def rejected(folder):
    from supervise_recursive_bulk import exact_cleanup

    rows = events(folder / "events.jsonl")
    actions = [e["event"] for e in rows]
    checks = [e for e in rows if e["event"] == "dispatch-scene"]
    require(
        actions.count("start-intent") == actions.count("start-confirmed") == 1
        and actions.count("verified-export") == 1
        and actions[-1] == "stopped"
        and "player-started" not in actions
        and not any(
            (folder / p).exists()
            for p in ("player.json", "receipts.json", "admission.json")
        )
        # The deadline error below proves the full window ran; how many
        # screenshots fit in it depends on reply speed (9 to 12 seen).
        and len(checks) >= 1
        and all(
            e["verified"] is False
            and e["error"] == "visible deck differs from the supplied deck reference"
            for e in checks
        )
        and rows[-1]["error"]
        == "settled stock scene did not match before the motion dispatch deadline",
        "different rejection or possible gameplay",
    )
    require(
        exact_cleanup(folder)["kind"] == "exact-owned-export-clean",
        "missing exported recording or cleanup",
    )
    pts = read(folder / "native-clock.json")["pts"]
    require(
        len(pts) == len(read(folder / "native_pts.json")) > 0
        and all(a < b for a, b in itertools.pairwise(pts)),
        "inconsistent movie index",
    )
    return {
        "checks": len(checks),
        "frames": len(pts),
        "export_sha256": sha(regular(folder / "native.mp4")),
        "steps": [
            {"event": x["event"], "seconds": round(y["host_s"] - x["host_s"], 6)}
            for x, y in itertools.pairwise(rows)
        ],
    }


def timing(folder, root, opened, blocked, *, cycle=None):
    from v4_preflight import audit_name

    moves = []
    attempts = []
    for row in events(folder / "events.jsonl"):
        if (cycle is None or row["tranche"] == cycle.slug) and row["event"] in (
            "phase", "resuming", "blocked"
        ):
            moves.append(
                (
                    row["utc"],
                    {"resuming": "recovery", "blocked": "interrupted"}.get(
                        row["event"], row["phase"]
                    ),
                )
            )
    # A scene-only replacement belongs to Paris. Its setup has no recorder
    # transaction and can never be a Newark debit on the second arm.
    previous = [] if cycle else [folder / audit_name(i) / "collector" for i in range(3)]
    if cycle and not cycle.index and cycle.spec.get("previous_setup"):
        previous.append(folder / audit_name(0) / "collector")
    tag = cycle.name if cycle else "round4*"
    previous.extend(p / "collector" for p in sorted(folder.glob(tag + "-guard-*")))
    for attempt in [*previous, root]:
        if not attempt.exists():
            continue
        controller = events(attempt / "controller/events.jsonl")
        moves.extend((e["utc"], e["phase"]) for e in controller)
        txn = attempt / "batch-01/restore-transaction/events.jsonl"
        if txn.is_file():
            start = next(e["utc"] for e in controller if e["phase"] == "collect")
            # A successful physical wrapper proceeds directly to settlement,
            # even when every captured movie is later withheld.
            # A monitor stop ends at the controller's last event instead.
            end = next(
                (e["utc"] for e in controller if e["phase"] in ("verify-stop", "settle")),
                controller[-1]["utc"],
            )
            parts, totals = spans(
                start, end, [(e["utc"], e["phase"]) for e in events(txn)], "pre-install"
            )
            attempts.append({"partitions": parts, "phase_seconds": totals})
    parts, totals = spans(opened, blocked, moves, "prepare")
    return {"partitions": parts, "phase_seconds": totals, "attempts": attempts}


def reviewed(c):
    """Re-derive the cells approved by the packet. The pinned release supplies these rules."""
    from v4_exclusions import PAIR, validation

    cells = validation(c.spec)
    require(
        cells in (PAIR, PAIR[1:]) and c.index == 0 and c.item["limit"] == 73,
        "not a reviewed validation block",
    )
    return cells


def exhausted(c, book, reserved):
    """Bind every consumed plan to its parent. This receipt cannot start another run."""
    ref = c.spec["validation_after"]
    prior = next(row for row in c.spec["failures"] if row["run"] == ref)
    require(
        set(reserved) == set(book["plans"])
        and (
            prior["reason"] == "deck-rejected"
            or book["plans"] == prior["remaining_plans"]
        ),
        "not the entire remaining allocation",
    )
    return {
        "validation_after": ref,
        "spent_plans": book["plans"],
        "mode": c.spec["reclamation"],
    }


def rejected_validation(c, book, reserved):
    """A rejected deck closes its whole approval, including any cell that never ran."""
    if "validation_after" not in c.spec:
        return {}
    from v4_exclusions import check_selection

    cells = reviewed(c)
    check_selection(c.spec["preview"], cells[0], set(book["reserved_ids"]))
    require(
        [row["id"] for row in c.spec["preview"]["recordings"]] == reserved
        and all(
            c.spec["indexes"].get(rid + ".json") == pin
            for rid, pin in book["plans"].items()
        ),
        "rejected plans are outside the approved packet",
    )
    return exhausted(c, book, reserved)


def remaining_validation(c, book, reserved, progress):
    """Return unused plans or close out the exact final allocation, with no new authority."""
    from build_v4_tranche import RECIPES
    from v4_exclusions import PAIR, check_selection
    from v4_schedule import choose, history

    if reviewed(c) == PAIR[1:]:
        return exhausted(c, book, reserved)
    closed, _ = history(c.spec["prior"], c.rig.evidence)
    held = set(book["reserved_ids"])
    check_selection(c.spec["preview"], PAIR[0], held)
    # allocation consumes reservation and admission lists. This block has
    # spent schedules but no admissions and never enters the archive history.
    spent = {
        "manifest_sha256": book["manifest_sha256"],
        "reserved_ids": reserved,
        "admitted": [],
        "progress": progress,
    }
    manifest, _, pins = choose(
        c.root,
        [*closed, spent],
        {k: c.package / "inputs" / (k + ".json") for k in RECIPES},
        c.spec["parks"],
        c.spec["teachers"],
        73,
        cell=PAIR[1],
    )
    check_selection(manifest, PAIR[1], held | set(reserved))
    require(
        1 <= len(pins) <= 3
        and all(c.spec["indexes"][rid + ".json"] == pin for rid, pin in pins.items()),
        "next plans are outside the approved packet",
    )
    return {
        "validation_after": c.spec["validation_after"],
        "remaining_plans": pins,
        "mode": c.spec["reclamation"],
    }


def timing_withheld(take):
    """A complete physical take can still fail its independent display clock."""
    from finalize_deferred_native import verify_deferred_finalization

    media = verify_deferred_finalization(take)
    proof = read(take / "clock-evidence.json")
    pts = read(take / "native_pts.json")
    export = read(take / "export.json")
    require(
        media["capture"]["status"] == "captured"
        and read(take / "cleanup.json")["remaining_uuids"] == []
        and proof["schema"] == "pico-independent-video-clock-v1"
        and proof["status"] == "withheld"
        and proof["max_time_us"] == 5000
        and proof["max_position_error"] == 0.02
        and proof["video_sha256"]
        == export["sha256"]
        == sha(regular(take / "native.mp4"))
        and proof["receipts_sha256"] == sha(regular(take / "receipts.json"))
        and not any(
            os.path.lexists(take / name)
            for name in ("admission.json", "labels.json", "worker-registration.json")
        )
        and len(pts) > 1
        and all(a < b for a, b in itertools.pairwise(pts))
        and 0 < pts[-1] - pts[0] <= 180,
        "unverified independent timing rejection",
    )
    return {
        "frames": len(pts),
        "first_to_last_seconds": round(pts[-1] - pts[0], 6),
        "export_sha256": export["sha256"],
        "timing_sha256": sha(regular(take / "clock-evidence.json")),
    }


DISK_CLOSE = "Disk guard: closing before the next batch to reserve the free-space floor and training bundle"


def disk_closed(batch, local):
    """The collector itself closed the block for disk space after its last recording."""
    log = batch / "wrapper.log"
    if not log.exists():
        return False
    lines = regular(log).read_text().splitlines()
    free = local["status"].get("free_gib")
    return (
        lines.count(DISK_CLOSE) == 1
        and not any("Disk guard" in line for line in lines if line != DISK_CLOSE)
        and lines.index(DISK_CLOSE) > max(
            (i for i, line in enumerate(lines) if line.startswith("Finalized stopped recording")),
            default=len(lines),
        )
        and isinstance(free, (int, float))
        and free > 0
    )


def settled_block(c, root, book, local, ledger, reserved, recorded=None):
    from run_timed_pico_capture_ahead import (
        HANDOFF,
        consecutive_fault_cap,
        rows_for,
        snapshot,
    )
    from supervise_recursive_bulk import campaign_progress, exact_cleanup, quotas
    from v4_guard_stop import active, guard_folder, timeout
    from v4_preflight import tree

    cap = root / "captures"
    mf = root / "manifest.json"
    txn = root / "batch-01/restore-transaction"
    progress = local["status"]["progress"]
    # Every guard stop closed a wrapper. All later movie rejections belong
    # to one wrapper with one independent transfer and cleanup per tunnel.
    debit = active(c)
    prior = [*debit["earlier"], debit["id"]] if debit else []
    # A disk-guard close records only a leading part of the block.
    taken = reserved if recorded is None else recorded
    finished = taken[len(prior) :]
    tunnels = [txn / f"tunnel-batch-{n:03d}" for n in range(1, len(finished) + 1)]
    require(
        book["target"] == 73
        and debit == book.get("withheld")
        and prior == reserved[: len(prior)]
        and finished
        and local["status"]["wrapper_returncode"] == 0
        and local["error"] == "RuntimeError('no admitted clips for handoff')"
        and not local.get("physical_stop")
        and progress
        == {
            "clips": 0,
            "complete": False,
            "recordings": len(taken),
            "smoke": True,
            "stop": None,
        }
        and set(ledger["recordings"]) == set(taken)
        and set(ledger["capture_failures"]) == set(prior)
        and all(
            ledger["recordings"][rid] == "withheld independent timing evidence"
            for rid in finished
        )
        and sorted(txn.glob("tunnel-batch-*")) == tunnels
        and all(
            read(path / "result.json")
            == {"status": "stopped", "reason": HANDOFF, "attempts": 1, "returncode": 0}
            for path in tunnels
        ),
        "unexpected or unreviewed settlement",
    )
    require(
        not consecutive_fault_cap(cap, read(mf)["recordings"], ledger),
        "reached fault cap",
    )
    if root == c.root:
        # These two checks reopen plans by their original absolute paths.
        # On replay after rename, the preservation intent and the before-move
        # backup must both match every byte in the moved collector instead.
        rows = rows_for(mf)
        view = snapshot(mf, cap, rows, max_pending=24)
        require(
            view["state"] == ledger
            and not view["pending"]
            and len(view["faults"]) == len(prior)
            and progress == campaign_progress(mf, cap, quotas(read(mf)["quotas"])),
            "unresolved work or different progress",
        )
    faults = []
    for i, spent in enumerate(prior, 1):
        take = cap / spent
        old = guard_folder(c, i) / "collector"
        failure = ledger["capture_failures"][spent]
        proof = read(take / "retry-recovery/proof.json", failure["proof_sha256"])
        require(
            failure["status"] == "permanently withheld"
            and ledger["recordings"][spent]
            == "failed capture; recovered clean; permanently withheld"
            and proof["status"] == "clean-failed-capture"
            and proof["recording_uuid"] == read(take / "export.json")["uuid"]
            and proof["events_sha256"] == sha(regular(take / "events.jsonl"))
            and timeout(take)
            and exact_cleanup(take)["kind"] == "exact-owned-export-clean"
            and tree(take) == tree(old / "captures" / spent),
            "unbound guard debit",
        )
        pts = read(take / "native_pts.json")
        faults.append(
            {
                "id": spent,
                "frames": len(pts),
                "first_to_last_seconds": round(pts[-1] - pts[0], 6),
            }
        )
    checked = {rid: timing_withheld(cap / rid) for rid in finished}
    report = dict(checked[finished[-1]], guards=faults)
    if len(checked) > 1:
        report["timing_rejections"] = checked
    if getattr(c, "spec", {}).get("rolling_pair"):
        # An exhausted pilot never delegates an unused allowance to a new run.
        return report, {}
    return report, remaining_validation(c, book, reserved, progress)


CAP = "predispatch-timeout-cap"


RECOVERED = "operator-recovery"


def recovered_timeout(take):
    """A foreground timeout whose XR2 link was lost before the collector could
    export the stopped movie (run c12b4927 cycle P). The operator later pulled
    that exact movie, decoded it and deleted it from the phone by its UUID."""
    if not os.path.isdir(take / RECOVERED):
        return False
    rows = events(take / "events.jsonl")
    tags = [e.get("event") for e in rows]
    return (
        tags.count("player-started") == 1
        and "player-finished" not in tags
        and "verified-export" not in tags
        and tags[-1] == "stopped"
        and [e.get("reason") for e in rows if e["event"] == "motion-guard-stopped"]
        == ["guard-read-timeout"]
        and any(e["event"] == "cleanup-failed" and e.get("stage") == "native export and validation"
                for e in rows)
        and not any(os.path.lexists(take / p)
                    for p in ("capture.json", "admission.json", "raw-acquisition.json",
                              "native.mp4", "export.json", "cleanup.json"))
    )


def decoded_frames(movie):
    """Strictly decode every video frame of a movie, as the collector does, and count them."""
    import shutil

    from collect_timed_pico_capture import native_timeline

    ffprobe = shutil.which("ffprobe") or next(
        (p for p in ("/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe") if os.path.isfile(p)), None)
    require(ffprobe is not None, "no ffprobe to decode the operator export")
    try:
        _, pts = native_timeline(movie, ffprobe)
    except (subprocess.SubprocessError, ValueError) as error:
        raise Blocked(f"operator export does not decode: {error}") from error
    return len(pts)


def recovered_export(take, uid):
    """The operator's exact export and deletion of one stopped movie. Its frame
    count is never taken on trust: the movie is fully decoded here again."""
    folder = take / RECOVERED
    export = read(folder / "export.json")
    cleanup = read(folder / "cleanup.json")
    movie = regular(folder / "native.mp4")
    require(
        export["uuid"] == uid.upper()
        and type(export["frames"]) is int and export["frames"] > 0
        and movie.stat().st_size == export["bytes"] > 0
        and sha(movie) == export["sha256"]
        and read(folder / "cleanup-intent.json")
        == {"uuid": export["uuid"], "directory": "tmp/Attachments", "sha256": export["sha256"]}
        and cleanup["asked"] == 1 and cleanup["after"] == 0 and cleanup["remaining_uuids"] == [],
        "unverified operator export",
    )
    require(decoded_frames(movie) == export["frames"], "operator export frame count differs from its decode")
    return {"uuid": export["uuid"], "frames": export["frames"]}


def timeout_trace(take):
    """The last GET supplied no completed headers, body or parsed reply. It either
    connected and went silent, or (a Wi-Fi drop, run 15a9f326 cycle M) never connected."""
    from v4_guard_stop import timeout

    recovered = os.path.isdir(take / RECOVERED)
    rows = events(take / "events.jsonl")
    tags = [row["event"] for row in rows]
    order = ["start-intent", "start-confirmed", "player-started",
             "motion-guard-stopped", "foreground-read-counts",
             *([] if recovered else ["verified-export"]), "stopped"]
    error = "lost helper foreground"
    result = read(take / "receipts.json")["summary"]
    dispatch = [row for row in rows if row["event"] == "dispatch-scene"]
    require(
        (recovered_timeout(take) if recovered else timeout(take))
        and [tag for tag in tags if tag in order] == order
        and dispatch and dispatch[-1]["verified"] is True
        and dispatch[-1]["host_s"] <= rows[tags.index("player-started")]["host_s"]
        and rows[-1]["error"] == result["error"] == error
        and result["error_type"] == "RuntimeError"
        and not any(os.path.lexists(take / path) for path in (
            "player.json", "clock-evidence.json", "labels.json",
            "worker-registration.json", "admitted-bundle",
        )),
        "not a single interrupted foreground read",
    )
    _, began, played, stopped, summary, *_ = (rows[tags.index(t)] for t in order)
    exported = (recovered_export(take, began["uuid"]) if recovered
                else rows[tags.index("verified-export")])
    polls = summary["poll_host_monotonic_s"]
    http = summary["poll_http_host_monotonic_s"]
    require(
        1 <= len(polls) == len(http) == summary["polls"] <= 360
        and summary["completed"] == len(polls) - 1
        and summary["omitted_poll_times"] == 0
        and began["uuid"].upper() == exported["uuid"]
        and stopped["host_s"] <= summary["host_s"]
        <= exported.get("host_s", summary["host_s"]) <= rows[-1]["host_s"],
        "missing or contradictory foreground evidence",
    )
    prior = played["host_s"]
    longest = 0
    for (start, end), (connect, headers, body) in zip(polls[:-1], http[:-1], strict=True):
        require(
            None not in (start, end, connect, headers, body)
            and prior <= start <= connect <= headers <= body <= end and end - start <= 2,
            "earlier foreground read incomplete or late",
        )
        prior = end
        longest = max(longest, round(1000 * (end - start)))
    start, end = polls[-1]
    connect, headers, body = http[-1]
    require(
        end is headers is body is None
        and start is not None
        and prior <= start <= start + 2 <= stopped["host_s"]
        and (connect is None or start <= connect <= start + 2)
        and summary["max_completed_ms"] == longest,
        "not the reviewed foreground timeout",
    )
    return exported


def predispatch_timeout(take, callback, park):
    """A single acknowledged reset followed by a failed read before any gameplay."""
    rows = events(take / "events.jsonl")
    tags = [row["event"] for row in rows]
    order = ["start-intent", "start-confirmed", "game-reentry-foreground", "cadence-reset-intent",
             "cadence-reset-acknowledged", "verified-export", "stopped"]
    log, failure, _ = regular(callback).read_bytes().partition(b"TimeoutError: timed out")
    stack = re.findall(rb'File "[^"\n]+", line [0-9]+, in (\w+)', log)
    expected_stack = (
        b"main run_capture _run_capture verify_dispatched_scene http urlopen open "
        b"_open _call_chain http_open do_open getresponse begin _read_status readinto"
    ).split()
    require(
        [tag for tag in tags if tag in order] == order
        and not set(tags).intersection({
            "cadence-reset-not-needed", "cadence-reset-reply-lost", "dispatch-scene",
            "player-started", "player-finished", "motion-guard-stopped",
            "board-disarmed", "foreground-read-counts", "closing-witness-finished",
        })
        and tags[-1] == "stopped" and rows[-1]["error"] == "timed out"
        and failure and stack[-len(expected_stack):] == expected_stack
        and b"encoded = http(phone+'/screenshot',timeout=min(2.,remaining))" in log
        and not any(take.glob("before-dispatch*"))
        and not any(os.path.lexists(take / name) for name in (
            "player.json", "receipts.json", "raw-acquisition.json", "capture.json",
            "admission.json", "labels.json", "clock-evidence.json", "worker-registration.json",
            "admitted-bundle", "cadence-reset-after.png",
        )),
        "not the reviewed predispatch screenshot timeout",
    )
    _, began, _, intent, ack, exported, _ = (rows[tags.index(t)] for t in order)
    uid = read(take / "recording.json")["uuid"]
    expected = dict(recording_uuid=uid, park=park, unlabelled=True,
                    coordinate=[207, 50], duration_s=.05,
                    reference_sha256=sha(regular(take / "park-reference.png")),
                    screenshot_sha256=sha(regular(take / "cadence-reset-before.png")))
    require(
        began["uuid"] == ack["recording_uuid"] == uid and uid.upper() == exported["uuid"]
        and read(take / "cadence-reset-intent.json") == expected
        and intent == dict(expected, event="cadence-reset-intent", host_s=intent["host_s"])
        and intent["host_s"] < ack["host_s"] < exported["host_s"] <= rows[-1]["host_s"]
        and "before_dispatch" not in read(take / "scene.json"),
        "changed or ambiguous reset",
    )
    return exported


def capped_block(c, root, book, local, ledger, reserved):
    """Archive only. Neither the recovery gate nor its consecutive cap can be bypassed."""
    from collect_timed_pico_capture import native_decode_material
    from recover_timed_capture_retry import failed_capture_evidence
    from run_timed_pico_capture_ahead import (
        consecutive_fault_cap, independently_recovered_predispatch, snapshot
    )
    from supervise_recursive_bulk import exact_cleanup
    from v4_device.withheld import disarmed
    from v4_guard_stop import active, guard_folder
    from v4_preflight import tree

    mf, cap = root / "manifest.json", root / "captures"
    manifest = read(mf, book["manifest_sha256"])
    rows = manifest["recordings"]
    debit = active(c)
    audits = [guard_folder(c, i) for i in (1, 2)]
    txn = root / "batch-01/restore-transaction"
    batch = txn / "tunnel-batch-001"
    worker = read(batch / "capture-ahead/supervisor.json")
    terminal = events(c.directory.parent / "events.jsonl")[-1]
    config = worker["config"]
    command = config["forward"]
    def option(name):
        require(command.count(name) == 1, "ambiguous callback")
        return command[command.index(name) + 1]

    require(
        c.index == 0 and book["target"] == 73 and local["status"]["wrapper_returncode"] == 1
        and terminal["event"] == "blocked" and terminal["code"] == "stop"
        and terminal["reason"] == "physical safety check requires inspection"
        and terminal["tranche"] == c.slug
        and local["status"]["progress"] is None and not local.get("physical_stop")
        and local["error"] == "ValueError('unexpected physical stop requires inspection')"
        and book["token"] == read(root / "controller/gui-started.json")["token"]
        and debit and debit == book["withheld"] and [*debit["earlier"], debit["id"]] == reserved[:2]
        and book["physical_deadline"] <= debit["physical_deadline"]
        and sorted(c.directory.parent.glob(c.name + "-guard-*")) == audits
        and list(txn.glob("tunnel-batch-*")) == [batch]
        and read(batch / "result.json") == dict(status="blocked", reason="consecutive hardware fault cap",
                                               attempts=1, returncode=2)
        and worker["status"] == "blocked" and worker["reason"] == "consecutive hardware fault cap"
        and worker["attempts"] == len(worker["invocations"]) == 1
        and config["manifest_sha256"] == book["manifest_sha256"]
        and option("--rig-owner") == c.owner and option("--retry-clean-faults") == "3"
        and set(ledger["recordings"]) == set(ledger["capture_failures"]) == set(reserved)
        and independently_recovered_predispatch(cap, ledger, reserved[2:])
        and consecutive_fault_cap(cap, rows, ledger),
        "not the reviewed terminal guard cap",
    )
    last, = worker["invocations"]
    view = snapshot(mf, cap, rows, max_pending=24)
    require(
        last["status"] == "returned" and last["returncode"] == 0
        and last["new_capture_ids"] == reserved[2:]
        and last["after_clips"] == last["before_clips"] == 0
        and view["state"] == ledger and not view["pending"] and not view["clips"]
        and view["faults"] == set(reserved) and not view["native_pending"],
        "unverified terminal callback",
    )
    profile = c.selector / "release/config/xr2_fixed_selector_round4.json"
    qualification = c.selector / "qualification/qualification.json"
    require(
        option("--selector-profile") == str(profile)
        and option("--selector-qualification") == str(qualification)
        and option("--attachment-directory") == "tmp/Attachments"
        and sha(regular(qualification)) == book["selector_qualification_sha256"],
        "changed terminal selector",
    )
    previous = None
    launch = when(read(c.directory / "dispatch.json")["utc"])
    for index, path in enumerate(audits, 1):
        old = path / "collector"
        intent = read(path / "intent.json", read(path / "preserved.json")["intent"])
        old_desk = old / "controller"
        done = when(intent["released_at"])
        require(
            intent["key"] == c.identity["campaign"] and intent["manifest"] == book["manifest_sha256"]
            and book["physical_deadline"] <= intent["physical_deadline"]
            and (previous is None or previous < done) and done <= launch
            and intent["released_at"] == released(c.rig, old_desk, c.owner,
                                                  read(old_desk / "booking.json")["token"])
            and all(tree(cap / rid) == tree(old / "captures" / rid) for rid in reserved[:index]),
            "prior released guard changed",
        )
        previous = done
    reports, uuids = [], set()
    for row in rows:
        rid = row["id"]
        take = cap / rid
        failure = ledger["capture_failures"][rid]
        proof = read(take / "retry-recovery/proof.json", failure["proof_sha256"])
        exported = (
            predispatch_timeout(take, batch / "capture-ahead/campaign-0001.log", row["park"])
            if rid == reserved[-1] else timeout_trace(take)
        )
        identity = failed_capture_evidence(
            take, row["park"], row["skateboard"], profile, qualification,
            rig_owner=c.owner, attachment_directory=option("--attachment-directory"),
        )
        movie = native_decode_material(take, exported["uuid"])
        pts = read(take / "native_pts.json")
        disarmed(take / "clock-postflight.json")
        disarmed(take / "retry-recovery/clock-retry.json")
        require(
            ledger["recordings"][rid] == "failed capture; recovered clean; permanently withheld"
            and failure["status"] == "permanently withheld"
            and proof["status"] == "clean-failed-capture"
            and proof["recording_uuid"] == exported["uuid"]
            and exported["uuid"] not in uuids
            and read(take / "stop.json") == dict(uuid=exported["uuid"], confirmed=True)
            and read(take / "start-intent.json")["attachment_directory"] == "tmp/Attachments"
            and not read(take / "recording.json").get("recovered_start")
            and all(proof[k] == v for k, v in identity.items())
            and exact_cleanup(take)["kind"] == "exact-owned-export-clean"
            and movie["frames"] == exported["frames"] and 0 < pts[-1] - pts[0] <= 180,
            "unverified terminal export or recovery",
        )
        uuids.add(exported["uuid"])
        reports.append(dict(id=rid, frames=movie["frames"], export_sha256=movie["movie_sha256"]))
    require(len({item["export_sha256"] for item in reports}) == 3, "repeated guard movie")
    return dict(**reports[-1], guards=reports[:-1])


def rolling_plan(spec, package, published):
    """Rebuild the selected cell from the packet and any published first handback."""
    from build_v4_tranche import RECIPES
    from v4_exclusions import check_selection, exclusions, validation
    from v4_schedule import choose, history

    index = int(published is not None)
    cell = validation(spec)[index]
    prior = list(spec["prior"])
    if published is not None:
        expected = {r["id"] for r in spec["preview"]["recordings"]}
        handoff = published["collector"]["handoff"]
        require(
            published["tranche"] == spec["cycles"][0]["tranche"]
            and published["collector"]["collector_release_commit"] == spec["commit"]
            and published["storage"]["mode"] == spec["reclamation"]
            and handoff["manifest_sha256"] == digest(encode(spec["preview"]))
            and set(handoff["reserved_ids"]) == expected,
            "different first pilot handback",
        )
        prior.append(published)
    evidence = Path(prior[0]["collector"]["handoff"]["capture"]).parent.parent
    sources, reserved = history(prior, evidence)
    reserved.update(exclusions(spec["failures"], reserved))
    slug = spec["cycles"][index]["tranche"]
    manifest, _, pins = choose(
        evidence / ("M1-RECURSIVE-" + slug.upper()),
        sources,
        {k: package / "inputs" / (k + ".json") for k in RECIPES},
        spec["parks"],
        spec["teachers"],
        73,
        cell=cell,
    )
    check_selection(manifest, cell, reserved)
    require(
        (index or manifest == spec["preview"])
        and len(pins) == 3
        and all(spec["indexes"][rid + ".json"] == pin for rid, pin in pins.items()),
        "unrecognized rolling pilot allocation",
    )
    return manifest, pins, sorted(reserved)


def rolling_shot(take, *, before_reset=False):
    """Require this recording's one guarded sample before its physical dispatch."""
    folder = take / "cadence-prelude"
    proof = read(folder / "rolling-shot.json")
    rows = events(take / "events.jsonl")
    entered = [r for r in rows if r["event"] == "game-reentry-foreground"]
    boundary = "cadence-reset-intent" if before_reset else "player-started"
    played = [r for r in rows if r["event"] == boundary]
    began, sent, replied, checked = (
        proof[name + "_host_s"]
        for name in ("guard_start", "request_start", "reply_end", "guard_end")
    )
    require(
        len(entered) == len(played) == 1
        and entered[0]["recording_uuid"] == proof["recording_uuid"]
        == read(take / "recording.json")["uuid"]
        and proof["screenshot"] == "rolling-shot.png"
        and regular(folder / "rolling-shot.png").stat().st_size > 0
        and proof["screenshot_sha256"] == sha(folder / "rolling-shot.png")
        and entered[0]["host_s"] <= began <= sent <= replied <= checked
        <= played[0]["host_s"]
        and replied - sent <= 2 and checked - began < 3,
        "unverified rolling screenshot or dispatch clock",
    )


def original_packet(spec, path):
    """A setup-only replacement inherits the original launch window and stop."""
    from v4_preflight import compatible
    from v4_release import campaign

    link = spec.get("previous_setup")
    if link is None:
        require(path is None, "unexpected prior packet")
        return spec
    require(path is not None, "provide the original scene-only packet")
    old = campaign(path, link["key"])
    compatible(old, spec)
    require(
        link["package"] == "v4-campaign-" + old["commit"][:10] + "-" + old["run"][:10],
        "wrong original pilot packet",
    )
    return old


def rolling_origin(c, start):
    from v4_names import dated_name
    from v4_preflight import audit_name, tree

    link = c.spec.get("previous_setup")
    if not link:
        require("previous" not in start, "missing original setup packet")
        return c.spec
    path = c.rig.releases / link["package"]
    require(path.parent == c.rig.releases, "invalid setup path")
    old = original_packet(c.spec, path)
    folder = c.directory.parent / audit_name(0)
    saved = read(folder / "preserved.json")
    proof = read(folder / "intent.json", saved["intent"])
    before = read(folder / "started.json")
    first = dated_name(old["cycles"][0]["tranche"])
    opening = read(c.directory.parent / first / "start.json")
    original = read(folder / "cycle/start.json")
    require(
        saved["physical_attempts"] == 0
        and before["key"] == proof["key"] == link["key"]
        and before["commit"] == old["commit"]
        and proof["replacement"] == start["key"] == opening["key"]
        and original["key"] == link["key"]
        and proof["cycle_start"] == original["utc"] == opening["utc"]
        and when(before["started"]) <= when(original["utc"])
        <= when(proof["released_at"]) <= when(c.spec["prepared"])
        and start == dict(
            before, key=proof["replacement"], previous=link["key"], commit=c.spec["commit"]
        )
        and proof["deadline"] == start["deadline"]
        and proof["manifest"] == digest(encode(old["preview"]))
        and proof["files"] == tree(folder / "collector")
        and proof["control"] == tree(folder / "cycle"),
        "changed scene retry or original pilot clock",
    )
    return old


def rolling_proof(c, root, folder, key, book, start, state, launch, published_pin, *, capped=False, recorded=None, incident=None):
    """The scheduler and recorder must agree on the same exhausted pilot arm."""
    from v4_cycle import sealed
    from v4_eta import observation
    from v4_names import dated_name

    spec = c.spec
    origin = rolling_origin(c, start)
    began = when(start["started"])
    deadline = when(start["deadline"])
    opened = read(c.directory / "start.json")
    published = None
    observed = []
    if c.index:
        slug = spec["cycles"][0]["tranche"]
        phase = folder / dated_name(slug)
        require(published_pin, "publish the verified first arm before preservation")
        published = read(phase / "verified.json", published_pin)
        first = read(phase / "start.json")
        proof = c.rig.evidence / ("IDM-DRIVE-TRANCHE-" + slug.upper())
        require(
            first["key"] == key and first["tranche"] == slug
            and first["utc"] == published["started"]
            and published["collector"] == read(phase / "collector-result.json")
            and published["storage"] == read(proof / "storage-handback.json")
            and began <= when(first["utc"]) < when(published["storage"]["released_at"])
            <= when(opened["utc"]),
            "missing or changed first pilot release",
        )
        sealed(published)
        observed.append(observation(published))
    manifest, pins, reserved = rolling_plan(spec, c.package, published)
    require(
        type(c.index) is int and c.index in (0, 1)
        and type(state["completed"]) is int
        and bool(c.index) == (published_pin is not None)
        and state["observed"] == observed
        and state["incident"] == (incident or ("stop" if capped else "capture"))
        and start["commit"] == spec["commit"]
        and opened["tranche"] == c.slug
        and when(origin["prepared"]) <= began < when(origin["launch_before"])
        and when(spec["prepared"]) <= when(launch["utc"])
        and deadline == began + timedelta(hours=spec["hours"])
        and began <= when(opened["utc"]) <= when(launch["utc"]) < deadline
        and when(launch["utc"]).timestamp() < book["physical_deadline"]
        <= deadline.timestamp() - 600
        and book["rolling_pair"] is True
        and book["release_tar_sha256"] == spec["archive_sha256"]
        and book["prior_tranche"] == (published or spec["prior"][-1])["tranche"]
        and book["reserved_ids"] == reserved and book["plans"] == pins
        and book["manifest_sha256"] == digest(encode(manifest))
        and read(root / "manifest.json") == manifest,
        "different pilot, clock, booking or plans",
    )
    for rid in pins:
        if recorded is not None and rid not in recorded:
            continue
        if capped and rid == manifest["recordings"][-1]["id"]:
            rolling_shot(root / "captures" / rid, before_reset=True)
        else:
            rolling_shot(root / "captures" / rid)
    return {
        "schema": "v4-rolling-failed-1",
        "rolling_cycle": c.index,
        "campaign_started": start["started"],
        "started": opened["utc"] if c.index else start["started"],
        "spent_plans": pins,
        "mode": "reclaim",
        **({"previous_verified": published_pin} if c.index else {}),
    }


def inspect_stop(c, root, folder, key, published_pin=None):
    from supervise_recursive_bulk import restore_verified
    from v4_device.withheld import disarmed, reference
    from v4_preflight import withheld_ids

    desk = root / "controller"
    batch = root / "batch-01"
    txn = batch / "restore-transaction"
    cap = root / "captures"
    start = read(folder / "started.json")
    state = read(folder / "state.json")
    launch = read(c.directory / "dispatch.json")
    book = read(desk / "booking.json", launch["booking"])
    local = read(desk / "result.json")
    st = read(desk / "status.json")
    manifest = read(root / "manifest.json", book["manifest_sha256"])
    reserved = [row["id"] for row in manifest["recordings"]]
    prior = withheld_ids(c.spec)
    settled = st["stage"] == "settle"
    pilot = c.spec.get("rolling_pair")
    # A later ordinary cycle books from the packet's plans, not its preview;
    # only a stop after kept takes can close one here.
    later = not pilot and c.index > 0
    capped = (
        pilot is True and st["stage"] == "verify-stop" and state["incident"] == "stop"
        and state.get("incident_detail") is None and state["phase"] == "capture"
    )
    require(
        start["key"] == key
        and start["run"] == c.spec["run"] == state["run"]
        and state["completed"] == c.index
        and (not pilot or settled or capped)
        and state["status"] == "blocked"
        and state["tranche"] == c.slug
        and state["incident"] in ("capture", "scene", "stop")
        and read(c.directory / "start.json")["key"] == key
        and read(c.directory / "gui-exit.json")["returncode"] == 0
        and read(root / "v4-owner.json") == c.identity
        and book["release_commit"]
        == local["collector_release_commit"]
        == c.spec["commit"]
        and book["owner"] == c.owner
        and book["token"]
        == launch["token"]
        == local["token"]
        == read(desk / "rig-lease.json")["v4_token"]
        and local["safe_to_release"] is True
        and local["handoff"] is None
        and local["error"]
        and not local.get("pack_error")
        and not local.get("operator_hold")
        and st == local["status"]
        and not st.get("operator_hold")
        and st["status"] == "blocked"
        and regular(cap / "PAUSE").stat().st_size == 0
        and st["restoration"]
        == restore_verified(batch / "restore.json", batch / "restore-clock.json")
        and read(txn / "persistent-label-worker/worker-status.json")["status"]
        == "stopped",
        "unsafe or uncertain terminal stop",
    )
    disarmed(batch / "restore-clock.json")
    done = released(c.rig, desk, c.owner, book["token"])
    require(
        when(start["started"])
        <= when(launch["utc"])
        <= when(done)
        <= when(state["utc"])
        and (pilot or later or manifest == c.spec["preview"])
        and len(reserved) == len(set(reserved))
        and (len(reserved) == 3 or not (pilot or "validation_after" in c.spec))
        and 3 <= len(reserved) <= SETUP_IDS
        and all(RID.fullmatch(rid) for rid in reserved)
        and set(reserved) == set(book["plans"])
        and not (set(reserved) & set(book["reserved_ids"])),
        "changed block or previous debits",
    )
    recorded = [rid for rid in reserved if (cap / rid).is_dir()]
    ordinary = (not pilot and not settled and not capped and not prior
                and "validation_after" not in c.spec)
    exported = ordinary and bool(recorded) and export_stopped(cap / recorded[-1])
    # An ordinary first cycle whose first take was refused for its deck.
    first = (
        not pilot and not later and not settled and not capped and not prior
        and "validation_after" not in c.spec and recorded == reserved[:1] and not exported
    )
    closed = (
        settled and pilot is True
        and 0 < len(recorded) < len(reserved)
        and recorded == reserved[: len(recorded)]
        and disk_closed(batch, local)
    )
    # An ordinary first cycle that kept earlier takes, then refused one for its deck.
    ledger = read(cap / "campaign.json")
    partial = (
        not pilot and not settled and not capped and not prior and not first
        and "validation_after" not in c.spec
        and (exported or (len(recorded) >= 2
                          and bool({KEPT, WAITING, TIMING} & set(ledger["recordings"].values()))))
    )
    require(partial or not later, "later cycle without kept takes")
    taken = recorded if closed or first or partial else reserved
    pending = [row["id"] for row in ledger["pending_exports"]] if partial else []
    require(
        ledger["manifest_sha256"] == book["manifest_sha256"]
        and ledger["retry_clean_faults"] == 3
        and (ledger["pending_exports"] == [] or partial)
        and not ledger.get("physical_epoch")
        and not ledger.get("software_predispatch_failures")
        and {p.name for p in cap.iterdir() if RID.fullmatch(p.name)} == set(taken),
        "different attempt ledger",
    )
    for rid in taken:
        if partial and ledger["recordings"].get(rid) == REFUSAL:
            continue  # stopped selecting its park; preflight_stop allows no plan copy
        require(
            read(cap / rid / "plan.json")
            == read(root / "plans" / (rid + ".json"), book["plans"][rid]),
            "changed capture plan",
        )
    if capped:
        last = capped_block(c, root, book, local, ledger, reserved)
        continuation = rolling_proof(
            c, root, folder, key, book, start, state, launch, published_pin, capped=True
        )
        continuation["failure_proofs"] = {
            rid: ledger["capture_failures"][rid]["proof_sha256"] for rid in reserved
        }
    elif settled:
        last, continuation = settled_block(
            c, root, book, local, ledger, reserved, recorded=taken if closed else None
        )
        if pilot:
            continuation = rolling_proof(
                c, root, folder, key, book, start, state, launch, published_pin,
                recorded=taken if closed else None,
            )
            if closed:
                continuation["unrecorded_ids"] = reserved[len(taken) :]
    elif first:
        rid = reserved[0]
        require(
            st["stage"] == "verify-stop"
            and st["wrapper_returncode"] == 1
            and not st["progress"]
            and not book.get("withheld")
            and ledger["recordings"] == {} == ledger["capture_failures"],
            "different first-take deck rejection",
        )
        result = read(txn / "tunnel-batch-001/result.json")
        require(
            result["status"] == "blocked"
            and result["reason"] == STOPPED + rid
            and result["returncode"] == 1
            and result["attempts"] == 0,
            "unknown physical stop",
        )
        last = rejected(cap / rid)
        require(
            all(book["plans"][x] == c.spec["indexes"][x + ".json"] for x in reserved),
            "rejected plans are outside the packet",
        )
        continuation = {"spent_plans": dict(book["plans"]), "unrecorded_ids": reserved[1:],
                        "mode": c.spec["reclamation"]}
    elif partial:
        last, continuation = partial_block(c, st, book, ledger, cap, txn, reserved, recorded, pending)
        if later:
            # Start at this cycle's own opening, after the verified cycles' releases.
            continuation["started"] = read(c.directory / "start.json")["utc"]
    else:
        require(
            st["stage"] == "verify-stop"
            and st["wrapper_returncode"] == 1
            and not st["progress"]
            and tuple(reserved[:-1]) == prior
            and book["withheld"] == reference(c)
            and set(ledger["recordings"])
            == set(ledger["capture_failures"])
            == set(prior),
            "different opening calibration debits",
        )
        for rid in prior:
            proof = read(
                cap / rid / "retry-recovery/proof.json",
                ledger["capture_failures"][rid]["proof_sha256"],
            )
            require(
                proof["status"] == "clean-failed-capture"
                and proof["recording_uuid"] is None
                and ledger["capture_failures"][rid]["status"] == "permanently withheld"
                and ledger["recordings"][rid]
                == "failed capture; recovered clean; permanently withheld"
                and not (cap / rid / "start-intent.json").exists(),
                "unverified calibration debit",
            )
        rid = reserved[-1]
        result = read(txn / "tunnel-batch-001/result.json")
        require(
            result["status"] == "blocked"
            and result["reason"] == STOPPED + rid
            and result["returncode"] == 1
            and result["attempts"] == 0,
            "unknown physical stop",
        )
        last = rejected(cap / rid)
        continuation = rejected_validation(c, book, reserved)
    times = timing(
        folder, root, continuation.get("started", start["started"]), state["utc"],
        **({"cycle": c} if pilot or later else {}),
    )
    wrappers = len(reserved) if capped else 1 + (len(last["guards"]) if settled else len(prior))
    require(len(times["attempts"]) == wrappers, "missing attempt timing")
    receipt = {
        "schema": "v4-failed-1",
        "run": start["run"],
        "key": key,
        "tranche": c.slug,
        "started": start["started"],
        "deadline": start["deadline"],
        "blocked": state["utc"],
        "released_at": done,
        "reserved_ids": reserved,
        "clips": 0,
        "reason": CAP if capped else "disk-closed" if closed else "timing-withheld" if settled
        else PREFLIGHT if "stopped_id" in continuation
        else GUARD if "guard_id" in continuation
        else EXPORT if "export_id" in continuation
        else LINK if last.get("error") == LINK_ERROR else "deck-rejected",
        "manifest_sha256": book["manifest_sha256"],
        "recorders": len(taken) - ("stopped_id" in continuation) if settled or capped or partial else 1,
        "gameplay": 2 if capped else len(taken)
        if settled or "guard_id" in continuation or "export_id" in continuation
        or last.get("error") == LINK_ERROR
        else len(taken) - 1 if partial else 0,
        **continuation,
    }
    return receipt, dict(**times, rejection=last)


KEPT = "admitted"
# A take stopped while selecting its scene, before any recorder started.
PREFLIGHT = "preflight-stopped"
GUARD = "guard-timeout"
# A take that played and exported its verified movie, then stopped finishing
# its marker export, before any admission (run 8f194e51 cycle AM, 2026-12-18:
# WDA answered HTTP 400 to the activation that returns True Skate to the front).
EXPORT = "export-stopped"
EXPORT_LOG = "workshop_bookends.py"


def export_stopped(take):
    """The whole take played and its movie was exported; the stop came after."""
    if not (take / "events.jsonl").is_file():
        return False
    rows = events(take / "events.jsonl")
    tags = [e.get("event") for e in rows]
    return (
        all(tags.count(t) == 1 for t in ("start-intent", "start-confirmed", "player-started",
                                          "player-finished", "verified-export"))
        and tags[-2:] == ["verified-export", "stopped"]
        and "motion-guard-stopped" not in tags
        and str(rows[-1].get("error", "")).startswith("HTTP Error ")
        and not any(os.path.lexists(take / p) for p in (
            "capture.json", "admission.json", "raw-acquisition.json", "labels.json",
            "clock-evidence.json", "marker-bookends.json", "admitted-bundle", RECOVERED))
    )


def export_stop(take, tunnel):
    """Its exact movie was exported, decoded and deleted from the phone by its UUID;
    it is withheld, never admitted. The collector's log places the error in the
    marker export's return to the game."""
    from supervise_recursive_bulk import exact_cleanup

    require(export_stopped(take), "different export stop")
    clean = exact_cleanup(take)
    rows = events(take / "events.jsonl")
    stop = read(take / "stop.json")
    pts = read(take / "native-clock.json")["pts"]
    frames = rows[-2]["frames"]
    logs = sorted((tunnel / "capture-ahead").glob("campaign-*.log"))
    text = regular(logs[-1]).read_text() if len(logs) == 1 else ""
    trace = text[text.rfind("Traceback"):] if "Traceback" in text else ""
    require(
        clean["kind"] == "exact-owned-export-clean"
        and stop == {"uuid": stop["uuid"], "confirmed": True}
        and stop["uuid"].upper() == clean["recording_uuid"].upper()
        == str(rows[-2]["uuid"]).upper()
        and read(take / "cleanup.json")["after"] == 0
        and type(frames) is int and frames == len(pts) == len(read(take / "native_pts.json")) > 0
        and all(a < b for a, b in itertools.pairwise(pts))
        and f'{EXPORT_LOG}", line' in text and "in export" in text
        and "self.activate(GAME)" in text
        and "urllib.error.HTTPError: " + rows[-1]["error"] in text
        and bool(trace),
        "unverified export stop",
    )
    return {"error": rows[-1]["error"], "frames": frames, "uuid": clean["recording_uuid"].upper(),
            "export_sha256": sha(regular(take / "native.mp4")),
            "log_sha256": sha(logs[-1])}
WAITING = "awaiting ordered independent admission"
TIMING = "withheld independent timing evidence"
FILLED = "quota filled"


def preflight_stop(folder):
    """A take that stopped selecting its park: selector screenshots and logs, never a recorder."""
    files = {}
    for p in sorted(folder.rglob("*")):
        name = p.relative_to(folder).as_posix()
        require(not p.is_symlink(), "linked preflight evidence")
        if p.is_dir():
            require(name == "scene-selection" or re.fullmatch(r"connection-[0-9]+", name),
                    "unexpected preflight evidence")
            continue
        require(
            name in ("clock-menu-preflight.bin", "clock-menu-preflight.json", "events.jsonl")
            or re.fullmatch(r"scene-selection/[a-z0-9-]+\.png", name)
            or re.fullmatch(r"connection-[0-9]+/(tunnel|wda)\.log", name),
            "unexpected preflight evidence",
        )
        files[name] = sha(regular(p))
    require(
        {"clock-menu-preflight.bin", "clock-menu-preflight.json", "events.jsonl"} <= files.keys(),
        "incomplete preflight evidence",
    )
    lines = (folder / "events.jsonl").read_bytes().splitlines()
    require(len(lines) == 1, "activity before preflight stop")
    event = read(folder / "events.jsonl")
    require(
        event["event"] == "stopped"
        and isinstance(event.get("error"), str) and event["error"],
        "activity before preflight stop",
    )
    return {"error": event["error"], "files": files}


def guard_timeout(take):
    """A take whose foreground read went unanswered mid-playback. Its movie was
    exported and deleted from the phone; it is withheld, never admitted."""
    exported = timeout_trace(take)
    recovered = os.path.isdir(take / RECOVERED)
    cleanup = read(take / (RECOVERED + "/cleanup.json" if recovered else "cleanup.json"))
    stop = read(take / "stop.json")
    require(
        stop == {"uuid": stop["uuid"], "confirmed": True}
        and stop["uuid"].upper() == exported["uuid"]
        and read(take / "recording.json")["uuid"].upper() == exported["uuid"]
        and cleanup["remaining_uuids"] == [] and cleanup["after"] == 0
        and not os.path.lexists(take / "admission.json"),
        "unverified foreground-timeout take",
    )
    return {"frames": int(exported["frames"]), "uuid": exported["uuid"],
            "error": "guard-read-timeout", **({"export": "operator"} if recovered else {})}


def verify_takes(cap, kept, pending, timed):
    """Admitted takes keep their bundles; the others were cleaned up, never admitted."""
    require(
        all(os.path.isfile(cap / x / name) for x in kept for name in ("admission.json", "cleanup.json"))
        and all(os.path.isfile(cap / x / name) for x in pending
                for name in ("clock-evidence.json", "cleanup.json")),
        "unverified kept take",
    )
    kept_clips = {}
    for x in kept:
        admission = read(cap / x / "admission.json")
        require(
            admission.get("id") == x and admission["episodes"]
            and (cap / x / "admitted-bundle").is_dir()
            and read(cap / x / "cleanup.json")["remaining_uuids"] == [],
            "unverified kept take",
        )
        kept_clips[x] = {"clips": len(admission["episodes"]),
                         "admission_sha256": sha(regular(cap / x / "admission.json"))}
    # A take awaiting admission either passed display timing (it has labels)
    # or was withheld by it (none); the stop came before the worker recorded which.
    pending_clock = {}
    for x in pending:
        clock = read(cap / x / "clock-evidence.json")
        require(
            clock["status"] in ("passed", "withheld")
            and clock["max_time_us"] == 5000
            and not os.path.lexists(cap / x / "admission.json")
            and read(cap / x / "cleanup.json")["remaining_uuids"] == []
            and (cap / x / "labels.json").is_file() == (clock["status"] == "passed"),
            "unverified take awaiting admission",
        )
        pending_clock[x] = clock["status"]
    for x in timed:
        clock = read(cap / x / "clock-evidence.json")
        require(
            clock["status"] == "withheld" and clock["max_time_us"] == 5000
            and not any(os.path.lexists(cap / x / n) for n in ("admission.json", "labels.json", "admitted-bundle"))
            and read(cap / x / "cleanup.json")["remaining_uuids"] == [],
            "unverified timing-withheld take",
        )
    return kept_clips, pending_clock


LINK = "link-stopped"
LINK_ERROR = "link-slow"
LINK_LOG = "RuntimeError: XR2 Wi-Fi link stayed slow: "


def link_block(c, st, book, ledger, cap, txn, reserved, recorded, pending, tunnels):
    """Every take of this cycle finished; the next batch's link check gave up
    before any recorder (run 4b4d6d20, 2026-12-16: its tunnel was lost).
    Admitted takes keep their bundles; the rest are withheld, never admitted."""
    last = tunnels[-1]
    check = read(last / "link-check.json")
    files = {p.relative_to(last).as_posix() for p in last.rglob("*")}
    log = regular(txn.parent / "wrapper.log").read_text().rstrip().splitlines()
    kept = [x for x in recorded if ledger["recordings"].get(x) == KEPT]
    timed = [x for x in recorded if ledger["recordings"].get(x) == TIMING]
    require(
        st["stage"] == "verify-stop"
        and st["wrapper_returncode"] == 1
        and not st["progress"]
        and not book.get("withheld")
        and ledger["capture_failures"] == {}
        # A plan skipped because its park's clips were already filled is never recorded.
        and recorded
        and all(ledger["recordings"].get(x) == FILLED
                for x in reserved[: reserved.index(recorded[-1])] if x not in recorded)
        and tunnels == [txn / f"tunnel-batch-{n:03d}" for n in range(1, len(recorded) + 2)]
        and all(
            read(t / "result.json")["status"] == "stopped"
            and read(t / "result.json")["returncode"] == 0
            and read(t / "result.json")["attempts"] == 1
            for t in tunnels[:-1]
        )
        and all(
            name == "link-check.json"
            or re.fullmatch(r"connection(-[23])?(/(tunnel|wda)\.log)?", name)
            for name in files
        )
        and not any(p.is_symlink() for p in last.rglob("*"))
        and check["status"] == "slow"
        and type(check.get("gave_up_after_s")) in (int, float)
        and check["measurements"]
        and all("error" in r or r["down_mbps"] < check["min_down_mbps"]
                for r in check["measurements"])
        and bool(log) and log[-1].startswith(LINK_LOG)
        and set(recorded) == {x for x, v in ledger["recordings"].items() if v != FILLED}
        and all(ledger["recordings"][x] == WAITING for x in pending)
        # Every take may still read waiting: the ledger records admissions at the
        # next batch, which never ran. The worker's own records settle them below.
        and sorted([*kept, *pending, *timed]) == sorted(recorded),
        "different link-stopped cycle",
    )
    # The ledger records an admission at the next batch, which never ran; the
    # stopped label worker's own record, receipt and bundle settle these takes.
    worker = read(txn / "persistent-label-worker/worker-status.json")
    done = [x for x in pending if worker["processed"].get(x) == "admitted"
            and os.path.isfile(cap / x / "admission.json")]
    require(worker["status"] == "stopped"
            and all(worker["processed"].get(x) in (None, "admitted") for x in pending),
            "unsettled label worker")
    kept = [x for x in recorded if x in kept or x in done]
    pending = [x for x in pending if x not in done]
    kept_clips, pending_clock = verify_takes(cap, kept, pending, timed)
    require(
        all(book["plans"][x] == c.spec["indexes"][x + ".json"] for x in reserved),
        "plans are outside the packet",
    )
    return {"error": LINK_ERROR, "frames": None,
            "link_check_sha256": sha(regular(last / "link-check.json"))}, {
        "spent_plans": dict(book["plans"]),
        "unrecorded_ids": [x for x in reserved if x not in recorded],
        "kept": kept_clips,
        "pending_ids": pending,
        "pending_clock": pending_clock,
        **({"timing_withheld_ids": timed} if timed else {}),
        "mode": c.spec["reclamation"],
    }


def partial_block(c, st, book, ledger, cap, txn, reserved, recorded, pending):
    """Earlier takes of this cycle were admitted, await admission or failed timing;
    the last was refused for its deck, stopped selecting its park before any
    recorder, or timed out its foreground read mid-playback.

    Every booked plan stays spent and the run contributes zero clips. Admitted
    takes keep their bundles (operator, 2026-12-16) and are listed with their
    admission receipts; a take awaiting admission keeps its verified movie.
    """
    tunnels = sorted(txn.glob("tunnel-batch-*"))
    require(tunnels, "no physical attempt")
    from v4_guard_stop import timeout

    if not (tunnels[-1] / "result.json").exists():
        return link_block(c, st, book, ledger, cap, txn, reserved, recorded, pending, tunnels)
    reason = read(tunnels[-1] / "result.json")["reason"]
    rid = reason.removeprefix(STOPPED)
    # The next batch refused to record because this take's foreground read went
    # unanswered mid-playback (same refusal as for a deck or park stop).
    export = rid not in ledger["recordings"] and export_stopped(cap / rid)
    guard = (not export and rid not in ledger["recordings"] and (cap / rid / "events.jsonl").is_file()
             and (timeout(cap / rid) or recovered_timeout(cap / rid)))
    kept = [x for x in recorded if ledger["recordings"].get(x) == KEPT]
    # A full take whose display timing failed: played, cleaned up, never admitted.
    timed = [x for x in recorded if ledger["recordings"].get(x) == TIMING]
    stopped = ledger["recordings"].get(rid) == REFUSAL
    require(
        st["stage"] == "verify-stop"
        and st["wrapper_returncode"] == 1
        and not st["progress"]
        and not book.get("withheld")
        and ledger["capture_failures"] == {}
        and rid in recorded
        and tunnels == [txn / f"tunnel-batch-{n:03d}" for n in range(1, len(recorded) + 1)]
        and set(ledger["recordings"]) <= set(reserved)
        and set(recorded) - {rid}
        == {x for x, v in ledger["recordings"].items() if v != FILLED and x != rid}
        and (stopped or rid not in ledger["recordings"])
        and all(ledger["recordings"][x] == WAITING for x in pending)
        and set(kept) | set(pending) | set(timed) == set(recorded) - {rid}
        and not set(kept) & set(pending)
        and (kept or pending or timed or export),
        "different partial cycle",
    )
    result = read(tunnels[-1] / "result.json")
    worker = read(tunnels[-1] / "capture-ahead/supervisor.json") if guard else None
    require(
        result == {"status": "blocked", "reason": STOPPED + rid, "attempts": 0, "returncode": 1}
        and (not guard or (worker["status"] == "blocked" and worker["reason"] == reason))
        and all(
            read(t / "result.json")["status"] == "stopped"
            and read(t / "result.json")["returncode"] == 0
            and read(t / "result.json")["attempts"] == 1
            for t in tunnels[:-1]
        ),
        "unknown physical stop",
    )
    last = (guard_timeout(cap / rid) if guard else export_stop(cap / rid, tunnels[-1]) if export
            else preflight_stop(cap / rid) if stopped else rejected(cap / rid))
    kept_clips, pending_clock = verify_takes(cap, kept, pending, timed)
    require(
        all(book["plans"][x] == c.spec["indexes"][x + ".json"] for x in reserved),
        "rejected plans are outside the packet",
    )
    return last, {
        "spent_plans": dict(book["plans"]),
        "unrecorded_ids": [x for x in reserved if x not in recorded],
        "kept": kept_clips,
        "pending_ids": pending,
        "pending_clock": pending_clock,
        **({"timing_withheld_ids": timed} if timed else {}),
        ("guard_id" if guard else "export_id" if export else "stopped_id" if stopped
         else "rejected_id"): rid,
        "mode": c.spec["reclamation"],
    }


MONITOR = "monitor-stopped"


def monitor_stop(c, root, folder, key, published_pin=None):
    """A cycle whose runner stopped on a heartbeat fault between finished takes.

    Every take ended normally; the collector restored the phone and its lease
    was released by --release-lost-supervisor. Every booked plan stays spent.
    Admitted takes keep their bundles; the rest are withheld, never admitted.
    """
    from supervise_recursive_bulk import restore_verified
    from v4_device.withheld import disarmed

    require(not c.spec.get("rolling_pair") and published_pin is None, "not an ordinary cycle")
    desk, batch, cap = root / "controller", root / "batch-01", root / "captures"
    txn = batch / "restore-transaction"
    start = read(folder / "started.json")
    state = read(folder / "state.json")
    launch = read(c.directory / "dispatch.json")
    book = read(desk / "booking.json", launch["booking"])
    local = read(desk / "result.json")
    st = read(desk / "status.json")
    manifest = read(root / "manifest.json", book["manifest_sha256"])
    reserved = [row["id"] for row in manifest["recordings"]]
    require(
        start["key"] == key == read(c.directory / "start.json")["key"]
        and start["run"] == c.spec["run"] == state["run"]
        and state["completed"] == c.index
        and state["status"] == "blocked"
        and state["incident"] == "monitor"
        and state["tranche"] == c.slug
        and read(root / "v4-owner.json") == c.identity
        and book["release_commit"] == local["collector_release_commit"] == c.spec["commit"]
        and book["owner"] == c.owner
        and book["token"] == launch["token"] == local["token"]
        == read(desk / "rig-lease.json")["v4_token"]
        and local["safe_to_release"] is False
        and local["error"] == LOST
        and local["handoff"] is None
        and not local.get("pack_error")
        and st == local["status"]
        and st["status"] == "blocked"
        and st["stage"] == "collect"
        and type(st["wrapper_returncode"]) is int
        and not st.get("operator_hold")
        and regular(cap / "PAUSE").stat().st_size == 0
        and st["restoration"]
        == restore_verified(batch / "restore.json", batch / "restore-clock.json")
        and read(txn / "persistent-label-worker/worker-status.json")["status"] == "stopped",
        "unsafe or uncertain monitor stop",
    )
    disarmed(batch / "restore-clock.json")
    done = released(c.rig, desk, c.owner, book["token"])
    ledger = read(cap / "campaign.json")
    recorded = [rid for rid in reserved if (cap / rid).is_dir()]
    statuses = {x: ledger["recordings"].get(x) for x in recorded}
    kept = [x for x in recorded if statuses[x] == KEPT]
    pending = [row["id"] for row in ledger["pending_exports"]]
    timed = [x for x in recorded if statuses[x] == TIMING]
    tunnels = sorted(txn.glob("tunnel-batch-*"))
    require(
        # The runner blocked first; the lease was released afterwards, on review.
        when(start["started"]) <= when(launch["utc"]) <= when(state["utc"]) < when(done)
        and len(reserved) == len(set(reserved))
        and 3 <= len(reserved) <= SETUP_IDS
        and all(RID.fullmatch(rid) for rid in reserved)
        and set(reserved) == set(book["plans"])
        and not (set(reserved) & set(book["reserved_ids"]))
        and recorded == reserved[: len(recorded)]
        and ledger["manifest_sha256"] == book["manifest_sha256"]
        and ledger["retry_clean_faults"] == 3
        and ledger["capture_failures"] == {}
        and not ledger.get("physical_epoch")
        and not ledger.get("software_predispatch_failures")
        and not book.get("withheld")
        and {p.name for p in cap.iterdir() if RID.fullmatch(p.name)} == set(recorded)
        and {x for x, v in ledger["recordings"].items() if v != FILLED} == set(recorded)
        and all(statuses[x] == WAITING for x in pending)
        and sorted([*kept, *pending, *timed]) == sorted(recorded)
        and tunnels == [txn / f"tunnel-batch-{n:03d}" for n in range(1, len(recorded) + 1)]
        and all(
            read(t / "result.json")["status"] == "stopped"
            and read(t / "result.json")["returncode"] == 0
            and read(t / "result.json")["attempts"] == 1
            for t in tunnels
        ),
        "different monitor-stopped cycle",
    )
    for rid in recorded:
        require(
            read(cap / rid / "plan.json")
            == read(root / "plans" / (rid + ".json"), book["plans"][rid]),
            "changed capture plan",
        )
    require(
        all(book["plans"][x] == c.spec["indexes"][x + ".json"] for x in reserved),
        "plans are outside the packet",
    )
    kept_clips, pending_clock = verify_takes(cap, kept, pending, timed)
    started = read(c.directory / "start.json")["utc"] if c.index else start["started"]
    times = timing(folder, root, started, state["utc"], cycle=c)
    require(len(times["attempts"]) == 1, "missing attempt timing")
    receipt = {
        "schema": "v4-failed-1",
        "run": start["run"],
        "key": key,
        "tranche": c.slug,
        "started": started,
        "deadline": start["deadline"],
        "blocked": state["utc"],
        "released_at": done,
        "reserved_ids": reserved,
        "clips": 0,
        "reason": MONITOR,
        "manifest_sha256": book["manifest_sha256"],
        "recorders": len(recorded),
        "gameplay": len(recorded),
        "spent_plans": dict(book["plans"]),
        "unrecorded_ids": reserved[len(recorded):],
        "kept": kept_clips,
        "pending_ids": pending,
        "pending_clock": pending_clock,
        **({"timing_withheld_ids": timed} if timed else {}),
        "mode": c.spec["reclamation"],
    }
    return receipt, dict(**times, rejection={"error": "monitor"})


SETUP = "setup-stopped"
SETUP_ERROR = "RuntimeError('scene selection failed')"
SETUP_CAPTURE = {"PAUSE", "campaign.json", "campaign.lock", ".round-binding-memo"}
# A first cycle books at most this many plans (365 clips at 73 per take, plus spares).
SETUP_IDS = 15


def setup_stop(c, root, folder, key, published_pin=None):
    """A first pilot arm, or any ordinary cycle, that stopped selecting its park before any recorder.

    Nothing was recorded, but the three plans stay spent: a reserved ID is
    never reissued. Any sign of a recorder, take or later stage refuses.
    """
    desk = root / "controller"
    cap = root / "captures"
    start = read(folder / "started.json")
    state = read(folder / "state.json")
    launch = read(c.directory / "dispatch.json")
    book = read(desk / "booking.json", launch["booking"])
    local = read(desk / "result.json")
    st = read(desk / "status.json")
    manifest = read(root / "manifest.json", book["manifest_sha256"])
    reserved = [row["id"] for row in manifest["recordings"]]
    ledger = read(cap / "campaign.json")
    pilot = c.spec.get("rolling_pair") is True
    require(
        (c.index == 0 or not pilot) and published_pin is None
        and start["key"] == key
        and start["run"] == c.spec["run"] == state["run"]
        and state["completed"] == c.index
        and state["status"] == "blocked"
        and state["tranche"] == c.slug
        and state["incident"] == "scene"
        and state["phase"] == "capture"
        and state.get("incident_detail") is None
        and read(c.directory / "start.json")["key"] == key
        and read(c.directory / "gui-exit.json")["returncode"] == 0
        and read(root / "v4-owner.json") == c.identity
        and book["release_commit"] == local["collector_release_commit"] == c.spec["commit"]
        and book["owner"] == c.owner
        and book["token"] == launch["token"] == local["token"]
        == read(desk / "rig-lease.json")["v4_token"]
        and local["safe_to_release"] is True
        and local["handoff"] is None
        and local["error"] == SETUP_ERROR
        and not local.get("pack_error")
        and not local.get("operator_hold")
        and st == local["status"]
        and not st.get("operator_hold")
        and st["status"] == "blocked"
        and st["stage"] == "heal"
        and st["progress"] is None
        and st["restoration"] is None
        and regular(cap / "PAUSE").stat().st_size == 0
        and {p.name for p in cap.iterdir()} <= SETUP_CAPTURE
        and {p.name for p in (root / "batch-01").iterdir()} <= {"bind.log", "heal.log"}
        and ledger["manifest_sha256"] == book["manifest_sha256"]
        and ledger["retry_clean_faults"] == 3
        and ledger["recordings"] == {}
        and ledger["capture_failures"] == {}
        and not ledger.get("pending_exports")
        and not ledger.get("physical_epoch")
        and not ledger.get("software_predispatch_failures"),
        "not a setup stop before any recording",
    )
    done = released(c.rig, desk, c.owner, book["token"])
    require(
        when(start["started"]) <= when(launch["utc"]) <= when(done) <= when(state["utc"])
        and len(reserved) == len(set(reserved)) and (len(reserved) == 3 or not pilot)
        and 3 <= len(reserved) <= SETUP_IDS
        and all(RID.fullmatch(rid) for rid in reserved)
        and set(reserved) == set(book["plans"])
        and not (set(reserved) & set(book["reserved_ids"])),
        "changed block or previous debits",
    )
    if pilot:
        continuation = rolling_proof(
            c, root, folder, key, book, start, state, launch, None, recorded=[], incident="scene"
        )
    else:
        # A later cycle books from the packet's plans; the first books the preview.
        require(
            (c.index or reserved == [x["id"] for x in c.spec["preview"]["recordings"]])
            and not c.spec.get("validation_after")
            and all(book["plans"][rid] == c.spec["indexes"][rid + ".json"] for rid in reserved),
            "setup stop outside the packet's first cycle",
        )
        continuation = {"schema": "v4-failed-1", "spent_plans": dict(book["plans"]),
                        "mode": c.spec["reclamation"]}
    # A later cycle's stop starts at its own opening, after the verified cycles'
    # releases, so the service clock never counts the same time twice.
    started = read(c.directory / "start.json")["utc"] if c.index else start["started"]
    times = timing(folder, root, started, state["utc"], cycle=c)
    require(not times["attempts"], "setup stop with a recorder attempt")
    receipt = {
        "run": start["run"],
        "key": key,
        "tranche": c.slug,
        "started": started,
        "deadline": start["deadline"],
        "blocked": state["utc"],
        "released_at": done,
        "reserved_ids": reserved,
        "unrecorded_ids": reserved,
        "clips": 0,
        "reason": SETUP,
        "manifest_sha256": book["manifest_sha256"],
        "recorders": 0,
        "gameplay": 0,
        **continuation,
    }
    return receipt, dict(**times, rejection={"frames": None, "error": local["error"]})


def setup_stopped(source):
    """Select the setup closure only from the collector's own stage record."""
    path = source / "controller/status.json"
    return path.is_file() and read(path)["stage"] == "heal"


CONNECT_ERROR = "ValueError('no physical batch to reconcile')"
CONNECT_BATCH = {"bind.log", "heal.log", "restore-clock.bin", "restore-clock.json",
                 "restore-transaction", "restore.json", "wrapper.log"}
CONNECT_TXN = {"events.jsonl", "install.log", "original-before-install.log",
               "original-preflight.bin", "original-preflight.json", "phone", "restore.log"}


# A reviewed software fault in the batch loop: the first tunnel opened and its
# link check passed, then the loop failed before any capture command
# (run 733889bf, 2026-12-16: a helper shadowed the disk-room count).
BEFORE_TAKE_LOG = "TypeError: '<' not supported between instances of 'function' and 'int'"
BEFORE_TAKE_ERROR = "FileNotFoundError(2, 'No such file or directory')"
BEFORE_TAKE_FILES = {"connection", "connection/tunnel.log", "connection/wda.log",
                     "link-check.json", "timing.json"}
BEFORE_TAKE_TXN = {"tunnel-batch-001", "command-base.json", "persistent-label-worker",
                   "timed-preflight.bin", "timed-preflight.json"}


def before_take(source):
    """One tunnel batch that holds only its connection logs, link check and timing."""
    txn = source / "batch-01/restore-transaction"
    batches = list(txn.glob("tunnel-batch-*"))
    return batches == [txn / "tunnel-batch-001"] and {
        p.relative_to(batches[0]).as_posix() for p in batches[0].rglob("*")
    } <= BEFORE_TAKE_FILES


def connection_stopped(source):
    """No take began: the wrapper could not open the XR2 connection, or the
    reviewed batch-loop fault stopped it after the link check."""
    path = source / "controller/result.json"
    if not path.is_file():
        return False
    if list((source / "batch-01/restore-transaction").glob("tunnel-batch-*")):
        return read(path).get("error") == BEFORE_TAKE_ERROR and before_take(source)
    return read(path).get("error") == CONNECT_ERROR


def connection_stop(c, root, folder, key, published_pin=None):
    """Any ordinary cycle whose wrapper failed to open the XR2 tunnel, before any take.

    The Pico image was installed and restored; no tunnel batch, take, recorder
    or ledger entry exists. Every booked plan stays spent, as for a setup stop.
    """
    from supervise_recursive_bulk import restore_verified
    from v4_device.withheld import disarmed

    desk = root / "controller"
    cap = root / "captures"
    batch = root / "batch-01"
    txn = batch / "restore-transaction"
    start = read(folder / "started.json")
    state = read(folder / "state.json")
    launch = read(c.directory / "dispatch.json")
    book = read(desk / "booking.json", launch["booking"])
    local = read(desk / "result.json")
    st = read(desk / "status.json")
    manifest = read(root / "manifest.json", book["manifest_sha256"])
    reserved = [row["id"] for row in manifest["recordings"]]
    ledger = read(cap / "campaign.json")
    log = regular(batch / "wrapper.log").read_text().rstrip().splitlines()
    phone = txn / "phone"
    late = bool(list(txn.glob("tunnel-batch-*")))
    require(
        not late or (
            before_take(root)
            and read(txn / "tunnel-batch-001/link-check.json")["status"] == "ok"
            and read(txn / "persistent-label-worker/worker-status.json")["status"] == "stopped"
            and bool(log) and log[-1] == BEFORE_TAKE_LOG
        ),
        "not the reviewed fault before any take",
    )
    require(
        not c.spec.get("rolling_pair") and published_pin is None
        and start["key"] == key
        and start["run"] == c.spec["run"] == state["run"]
        and state["completed"] == c.index
        and state["status"] == "blocked"
        and state["tranche"] == c.slug
        and state["incident"] == "stop"
        and state["phase"] == "capture"
        and state.get("incident_detail") is None
        and read(c.directory / "start.json")["key"] == key
        and read(c.directory / "gui-exit.json")["returncode"] == 0
        and read(root / "v4-owner.json") == c.identity
        and book["release_commit"] == local["collector_release_commit"] == c.spec["commit"]
        and book["owner"] == c.owner
        and book["token"] == launch["token"] == local["token"]
        == read(desk / "rig-lease.json")["v4_token"]
        and local["safe_to_release"] is True
        and local["handoff"] is None
        and local["error"] == (BEFORE_TAKE_ERROR if late else CONNECT_ERROR)
        and not local.get("pack_error")
        and not local.get("operator_hold")
        and st == local["status"]
        and not st.get("operator_hold")
        and st["status"] == "blocked"
        and st["stage"] == "verify-stop"
        and st["progress"] is None
        and st["restoration"] == restore_verified(batch / "restore.json", batch / "restore-clock.json")
        and regular(cap / "PAUSE").stat().st_size == 0
        and {p.name for p in cap.iterdir()}
        <= SETUP_CAPTURE | ({"offline-label-worker.lock"} if late else set())
        and {p.name for p in batch.iterdir()} <= CONNECT_BATCH
        and {p.name for p in txn.iterdir()} <= CONNECT_TXN | (BEFORE_TAKE_TXN if late else set())
        and {p.relative_to(phone).as_posix() for p in phone.rglob("*")}
        <= {"connection", "connection/tunnel.log", "connection/wda.log"}
        | ({"named-usb.json"} if late else set())
        and bool(log)
        and (late or (log[-1].startswith("RuntimeError:")
                      and any("in connection" in line for line in log)))
        and ledger["manifest_sha256"] == book["manifest_sha256"]
        and ledger["retry_clean_faults"] == 3
        and ledger["recordings"] == {}
        and ledger["capture_failures"] == {}
        and not ledger.get("pending_exports")
        and not ledger.get("physical_epoch")
        and not ledger.get("software_predispatch_failures"),
        "not a connection stop before any take",
    )
    disarmed(batch / "restore-clock.json")
    done = released(c.rig, desk, c.owner, book["token"])
    require(
        when(start["started"]) <= when(launch["utc"]) <= when(done) <= when(state["utc"])
        and len(reserved) == len(set(reserved))
        and 3 <= len(reserved) <= SETUP_IDS
        and all(RID.fullmatch(rid) for rid in reserved)
        and set(reserved) == set(book["plans"])
        and not (set(reserved) & set(book["reserved_ids"]))
        and not c.spec.get("validation_after")
        and (c.index or reserved == [x["id"] for x in c.spec["preview"]["recordings"]])
        and all(book["plans"][rid] == c.spec["indexes"][rid + ".json"] for rid in reserved),
        "changed block or previous debits",
    )
    # A later cycle's stop starts at its own opening, after the verified cycles'
    # releases, so the service clock never counts the same time twice.
    opened = read(c.directory / "start.json")["utc"] if c.index else start["started"]
    times = timing(folder, root, opened, state["utc"], cycle=c)
    # The one wrapper installed the Pico image and restored it; it never reached capture.
    phases = {row["phase"] for row in events(txn / "events.jsonl")}
    require(
        len(times["attempts"]) == 1
        and phases <= {"install", "usb", "restore", "join-label-worker", "restored"}
        | ({"tunnel"} if late else set()),
        "connection stop with a recorder attempt",
    )
    receipt = {
        "schema": "v4-failed-1",
        "run": start["run"],
        "key": key,
        "tranche": c.slug,
        "started": opened,
        "deadline": start["deadline"],
        "blocked": state["utc"],
        "released_at": done,
        "reserved_ids": reserved,
        "unrecorded_ids": reserved,
        "clips": 0,
        "reason": SETUP,
        "setup": "before-take" if late else "connection",
        "manifest_sha256": book["manifest_sha256"],
        "recorders": 0,
        "gameplay": 0,
        "spent_plans": dict(book["plans"]),
        "mode": c.spec["reclamation"],
    }
    return receipt, dict(**times, rejection={"frames": None, "error": log[-1]})


CALIBRATION_ERROR = "ValueError('unexpected physical stop requires inspection')"


def calibration_stopped(source):
    """An ordinary cycle whose first take stopped after its opening calibration,
    when the helper did not return to the foreground, before any recorder."""
    from v4_device.withheld import ERROR

    result = source / "controller/result.json"
    cap = source / "captures"
    if not result.is_file() or read(result).get("error") != CALIBRATION_ERROR:
        return False
    takes = [p for p in cap.iterdir() if RID.fullmatch(p.name)]
    if len(takes) != 1 or read(cap / "campaign.json")["recordings"] != {}:
        return False
    lines = (takes[0] / "events.jsonl").read_bytes().splitlines()
    return len(lines) == 1 and json.loads(lines[0]).get("error") == ERROR


def calibration_stop(c, root, folder, key, published_pin=None):
    """An ordinary cycle whose first take selected its scene and finished its
    opening calibration, then stopped because the helper did not return to the
    foreground (run 4b887fa1, 2026-12-18: a Wi-Fi drop on the phone's leg).

    The reviewed withheld-calibration check proves no recorder started and the
    phone holds no recording. Nothing played; every booked plan stays spent, as
    for a setup stop.
    """
    from supervise_recursive_bulk import restore_verified
    from v4_device.withheld import disarmed, evidence

    desk = root / "controller"
    cap = root / "captures"
    batch = root / "batch-01"
    txn = batch / "restore-transaction"
    start = read(folder / "started.json")
    state = read(folder / "state.json")
    launch = read(c.directory / "dispatch.json")
    book = read(desk / "booking.json", launch["booking"])
    local = read(desk / "result.json")
    st = read(desk / "status.json")
    manifest = read(root / "manifest.json", book["manifest_sha256"])
    reserved = [row["id"] for row in manifest["recordings"]]
    ledger = read(cap / "campaign.json")
    rid = reserved[0] if reserved else None
    tunnels = sorted(txn.glob("tunnel-batch-*"))
    require(
        not c.spec.get("rolling_pair") and published_pin is None
        and not c.spec.get("validation_after")
        and not book.get("withheld")
        and start["key"] == key
        and start["run"] == c.spec["run"] == state["run"]
        and state["completed"] == c.index
        and state["status"] == "blocked"
        and state["tranche"] == c.slug
        and state["incident"] == "scene"
        and state.get("incident_detail") == "scene return after calibration"
        and read(c.directory / "start.json")["key"] == key
        and read(c.directory / "gui-exit.json")["returncode"] == 0
        and read(root / "v4-owner.json") == c.identity
        and book["release_commit"] == local["collector_release_commit"] == c.spec["commit"]
        and book["owner"] == c.owner
        and book["token"] == launch["token"] == local["token"]
        == read(desk / "rig-lease.json")["v4_token"]
        and local["safe_to_release"] is True
        and local["handoff"] is None
        and local["error"] == CALIBRATION_ERROR
        and not local.get("pack_error")
        and not local.get("operator_hold")
        and st == local["status"]
        and not st.get("operator_hold")
        and st["status"] == "blocked"
        and st["stage"] == "verify-stop"
        and st["wrapper_returncode"] == 1
        and not st["progress"]
        and st["restoration"] == restore_verified(batch / "restore.json", batch / "restore-clock.json")
        and regular(cap / "PAUSE").stat().st_size == 0
        and read(txn / "persistent-label-worker/worker-status.json")["status"] == "stopped"
        and tunnels == [txn / "tunnel-batch-001"]
        and read(tunnels[0] / "result.json")
        == {"status": "blocked", "reason": STOPPED + rid, "attempts": 0, "returncode": 1}
        and {p.name for p in cap.iterdir() if RID.fullmatch(p.name)} == {rid}
        and not os.path.lexists(cap / "attachment-transition.lock")
        and ledger["manifest_sha256"] == book["manifest_sha256"]
        and ledger["retry_clean_faults"] == 3
        and ledger["recordings"] == {}
        and ledger["capture_failures"] == {}
        and not ledger.get("pending_exports")
        and not ledger.get("physical_epoch")
        and not ledger.get("software_predispatch_failures"),
        "not a calibration stop before any recorder",
    )
    require(
        read(cap / rid / "plan.json") == read(root / "plans" / (rid + ".json"), book["plans"][rid]),
        "changed capture plan",
    )
    identity, files = evidence(cap / rid, manifest["recordings"][0], Path(book["selector_root"]))
    disarmed(batch / "restore-clock.json")
    done = released(c.rig, desk, c.owner, book["token"])
    require(
        when(start["started"]) <= when(launch["utc"]) <= when(done) <= when(state["utc"])
        and len(reserved) == len(set(reserved))
        and 3 <= len(reserved) <= SETUP_IDS
        and all(RID.fullmatch(x) for x in reserved)
        and set(reserved) == set(book["plans"])
        and not (set(reserved) & set(book["reserved_ids"]))
        and (c.index or reserved == [x["id"] for x in c.spec["preview"]["recordings"]])
        and all(book["plans"][x] == c.spec["indexes"][x + ".json"] for x in reserved),
        "changed block or previous debits",
    )
    opened = read(c.directory / "start.json")["utc"] if c.index else start["started"]
    times = timing(folder, root, opened, state["utc"], cycle=c)
    require(len(times["attempts"]) == 1, "missing attempt timing")
    receipt = {
        "schema": "v4-failed-1",
        "run": start["run"],
        "key": key,
        "tranche": c.slug,
        "started": opened,
        "deadline": start["deadline"],
        "blocked": state["utc"],
        "released_at": done,
        "reserved_ids": reserved,
        "unrecorded_ids": reserved,
        "clips": 0,
        "reason": SETUP,
        "setup": "calibration",
        "stopped_id": rid,
        "manifest_sha256": book["manifest_sha256"],
        "recorders": 0,
        "gameplay": 0,
        "spent_plans": dict(book["plans"]),
        "mode": c.spec["reclamation"],
    }
    return receipt, dict(**times, rejection={
        "frames": None, "error": read(cap / rid / "events.jsonl")["error"],
        "recording_uuid": identity["recording_uuid"], "files": files})


def cap_delivery(state, audit, run, cycle):
    """A lost finish reply may replay only a previously confirmed stop alert."""
    sent = read(audit / "incident.json") if state["closed"] else state
    require(
        sent["run"] == state["run"] == run and sent["cycle"] == state["cycle"] == cycle
        and sent["closed"] is False and sent["next"] is state["next"] is None
        and sent["incident"] and sent["incident"]["reason"] == "stop"
        and sent["incident"]["sent"] is True
        and sent["delivered"] == state["delivered"] > 0
        and (not state["closed"] or (
            state["phase"] == "done" and state["incident"] is None
            and state["seq"] > sent["seq"]
        )),
        "missing delivered fault-cap alert",
    )


def settle_monitor(watch, folder, cycle, audit, apply, *, capped=False):
    state = watch.call()
    require(
        state["run"] == watch.run
        and state["cycle"] == cycle
        and state["next"] is None
        and watch.phone.pending() is None,
        "another campaign or pending alert",
    )
    if capped:
        cap_delivery(state, audit, watch.run, cycle)
    if not state["closed"]:
        phone = watch.phone.state()
        incident = state["incident"]
        require(
            incident
            and incident["sent"] is True
            and state["delivered"] > 0
            and incident["id"] == phone["sequence"]
            # The provider may deliver the original reservation after
            # a lost POST reply or local expiry. Only the Worker's exact
            # delivery confirmation and empty pending list can settle it.
            and phone["status"] in ("sent", "closed", "notifying", "expired"),
            "unresolved phone delivery",
        )
        if apply:
            write(audit / "incident.json", state)
            watch.report("finish", "done", cycle)
            state = watch.call()
    if apply:
        sent = read(audit / "incident.json")
        if capped:
            cap_delivery(state, audit, watch.run, cycle)
        require(
            state["run"] == watch.run == sent["run"]
            and state["closed"]
            and state["seq"] > sent["seq"]
            and state["next"] is None
            and state["delivered"] == sent["delivered"]
            and watch.phone.pending() is None,
            "could not verify closed monitor",
        )
        write(audit / "watch-closed.json", state)
    return state["delivered"]


LOST = "Blocked('lost supervisor')"


def lost_supervisor(rig, package, key, apply):
    """Release a collector lease held only because the runner left first.

    A heartbeat fault during capture makes the runner withdraw its permit and
    exit once the worker joins. The collector then restores the phone, but its
    final supervisor check fails, so it keeps safe_to_release false and the
    lease stays held. Release it only for that exact exit, re-checking what the
    runner would have checked. Run before the backup: release adds a link.
    """
    from supervise_recursive_bulk import restore_verified
    from v4_cycle import Cycle, quiet
    from v4_release import campaign
    from v4_runtime import Lease

    spec = campaign(package, key)
    folder = rig.evidence / ("V4-RUN-" + spec["run"])
    state = read(folder / "state.json")
    index = state.get("completed", 0)
    require(
        not spec.get("rolling_pair") and type(index) is int
        and 0 <= index < len(spec["cycles"])
        and state["status"] == "blocked" and state["incident"] == "monitor",
        "not a runner stopped by its monitor",
    )
    c = Cycle(rig, package, spec, index, folder / spec["cycles"][index]["tranche"].split("-")[0])
    quiet(c.root)
    desk, batch = c.desk, c.root / "batch-01"
    if os.path.lexists(desk / "released-marker"):
        return {"released": "earlier", "tranche": c.slug}
    local = read(desk / "result.json")
    status = local["status"]
    book = read(desk / "booking.json")
    worker = batch / "restore-transaction/persistent-label-worker/worker-status.json"
    require(
        local["safe_to_release"] is False
        and local.get("error") == LOST
        and local.get("handoff") is None
        and status.get("stage") == "collect"
        and type(status.get("wrapper_returncode")) is int
        and not status.get("operator_hold")
        and read(desk / "status.json") == status
        and local["token"] == book["token"] == read(desk / "gui-started.json")["token"]
        and local["collector_release_commit"] == book["release_commit"] == spec["commit"]
        and book["owner"] == c.owner
        and regular(c.capture / "PAUSE")
        and (not os.path.lexists(worker) or read(worker)["status"] == "stopped"),
        "not a lost supervisor after the wrapper returned",
    )
    require(
        restore_verified(batch / "restore.json", batch / "restore-clock.json")
        == status["restoration"],
        "stock firmware or disarm unconfirmed",
    )
    events = [json.loads(x) for x in (folder / "events.jsonl").read_text().splitlines()]
    blocked = [i for i, e in enumerate(events) if e["event"] == "blocked"]
    require(
        len(blocked) == 1 and events[blocked[0]]["code"] == "monitor"
        and events[-1]["event"] == "joined-worker"
        and blocked[0] < len(events) - 1,
        "runner did not withdraw and then join the worker",
    )
    lease = Lease(rig, desk)
    lease.row = read(lease.record)
    require(
        lease.row["v4_token"] == book["token"] and lease.row["who"] == c.owner,
        "foreign collector",
    )
    lease.signature = regular(lease.owner_file).stat()
    lease._identity()
    if not apply:
        return {"released": False, "tranche": c.slug}
    lease.release("Runner left on a monitor fault; restore and disarm re-verified")
    return {"released": True, "tranche": c.slug}


def preserve(rig, package, key, watch, backed, apply, *, published_pin=None):
    from v4_cycle import Cycle, quiet
    from v4_preflight import move_once, tree
    from v4_release import campaign

    spec = campaign(package, key)
    folder = rig.evidence / ("V4-RUN-" + spec["run"])
    if spec.get("rolling_pair"):
        index = int(published_pin is not None)
    else:
        # An ordinary campaign stops in the cycle after its verified ones.
        require(published_pin is None, "unexpected prior handback")
        index = read(folder / "state.json").get("completed", 0)
        require(
            type(index) is int and 0 <= index < len(spec["cycles"])
            and all(
                (folder / x["tranche"].split("-")[0] / "verified.json").is_file()
                for x in spec["cycles"][:index]
            ),
            "unverified earlier cycle",
        )
    tag = spec["cycles"][index]["tranche"].split("-")[0]
    c = Cycle(rig, package, spec, index, folder / tag)
    audit = folder / "failed-cycle"
    source = audit / "collector" if (audit / "collector").exists() else c.root
    receipt_path = folder / "failed.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
        if spec.get("rolling_pair"):
            saved = read(audit / "intent.json", receipt["intent"])
            monitor = read(audit / "watch-closed.json")
            require(
                receipt == dict(saved["receipt"], intent=receipt["intent"],
                                delivered=monitor["delivered"])
                and saved["backup"] == backed and monitor["run"] == spec["run"]
                and monitor["next"] is None and monitor["cycle"] == tag
                and receipt["rolling_cycle"] == index
                and receipt.get("previous_verified") == published_pin,
                "different pilot disposition",
            )
            if index:
                prior = spec["cycles"][0]["tranche"].split("-")[0]
                read(folder / prior / "verified.json", published_pin)
            if receipt.get("reason") == CAP:
                cap_delivery(monitor, audit, spec["run"], tag)
                reviewed, detail = inspect_stop(c, source, folder, key, published_pin)
                require(
                    reviewed == saved["receipt"] and detail == read(audit / "timing.json"),
                    "changed terminal guard archive",
                )
        require(
            receipt["run"] == spec["run"]
            and receipt["key"] == key
            and read(folder / "STOP") == backed
            and read(audit / "watch-closed.json")["closed"]
            and source == audit / "collector"
            and digest(encode(tree(source))) == backed[c.root.name],
            "previous disposition changed",
        )
        return receipt, read(audit / "timing.json")
    holds = tuple(p for p in c.holds if p != folder / "STOP")
    rig.idle(holds)
    require(
        not any(
            os.path.lexists(p)
            for p in (
                c.proof,
                c.control,
                folder / "finished.json",
                c.directory / "collector-result.json",
                c.directory / "verified.json",
            )
        )
        and not any(
            os.path.lexists(folder / x["tranche"].split("-")[0])
            for x in spec["cycles"][index + 1:]
        ),
        "campaign advanced",
    )
    quiet(c.root)
    if source != c.root:
        quiet(source)
        require(
            not os.path.lexists(c.root)
            and read(audit / "intent.json")["backup"] == backed
            and read(folder / "STOP") == backed,
            "unverified collector move",
        )
    monitor = read(folder / "state.json").get("incident") == "monitor"
    connect = not monitor and connection_stopped(source)
    setup = connect or (not monitor and setup_stopped(source))
    # No recorder ever started, so the attachment lock was never created.
    calibrate = not (monitor or setup) and calibration_stopped(source)
    with ExitStack() as locks:
        for name in ("campaign.lock",) if setup else (
            "campaign.lock", "offline-label-worker.lock") if calibrate else (
            "campaign.lock",
            "offline-label-worker.lock",
            "attachment-transition.lock",
        ):
            locks.enter_context(locked(source / "captures" / name, existing=True))
        proof, detail = (monitor_stop if monitor else connection_stop if connect
                         else setup_stop if setup else calibration_stop if calibrate
                         else inspect_stop)(
            c, source, folder, key, published_pin
        )
        require(
            digest(encode(tree(source))) == backed[c.root.name],
            "backup differs from collector",
        )
        if not (audit / "intent.json").exists():
            existing = tree(folder)
            if "STOP" in existing:
                require(read(folder / "STOP") == backed, "operator stop")
                existing.pop("STOP")
            require(
                digest(encode(existing)) == backed[folder.name],
                "backup differs from run",
            )
        else:
            require(
                read(audit / "intent.json") == {"backup": backed, "receipt": proof}
                and read(folder / "STOP") == backed,
                "different preservation in progress",
            )
        options = {"capped": True} if proof.get("reason") == CAP else {}
        if not apply:
            settle_monitor(watch, folder, tag, audit, False, **options)
            return proof, detail
        if spec.get("rolling_pair") and not (audit / "intent.json").exists():
            settle_monitor(watch, folder, tag, audit, False, **options)
        rig.idle(holds)
        write(folder / "STOP", backed)
        audit.mkdir(mode=0o700, exist_ok=True)
        intent = write(audit / "intent.json", {"backup": backed, "receipt": proof})
        write(audit / "timing.json", detail)
        move_once(c.root, audit / "collector")
        require(
            digest(encode(tree(audit / "collector"))) == backed[c.root.name],
            "preserved collector differs",
        )
        sent = settle_monitor(watch, folder, tag, audit, True, **options)
        result = dict(**proof, intent=intent, delivered=sent)
        write(receipt_path, result)
        return result, detail


def remote(launch):
    from v4_device.context import PILOT
    from v4_heartbeat import Watch
    from v4_runtime import Rig

    rig = Rig()
    # The installed independent clock checker uses the same PyAV build as
    # the pinned collector. Reopen its smoke proof without a new installation.
    sys.path.append(str(rig.evidence / PILOT / "inbound-load-and-pilot-01/deps"))
    folder = rig.evidence / ("V4-RUN-" + launch["run"])
    config = rig.releases / launch["watch"] / "watch.json"
    if launch.get("release_lost_supervisor"):
        with locked(rig.runtime / "tmp/v4-campaign.lock", existing=True):
            out = lost_supervisor(
                rig, rig.releases / launch["package"], launch["key"], launch["apply"]
            )
        print(json.dumps(out))
        return
    watch = Watch(config, folder, launch["run"]).protect()
    with locked(rig.runtime / "tmp/v4-campaign.lock", existing=True):
        result, detail = preserve(
            rig,
            rig.releases / launch["package"],
            launch["key"],
            watch,
            launch["backup"],
            launch["apply"],
            published_pin=launch.get("published_pin"),
        )
    print(json.dumps({"receipt": result, "timing": detail}))


def check_receipt(receipt, spec, key, *, package=None, published=None, original=None):
    """Match a rig receipt to the packet, including the approval it consumed."""
    if spec.get("rolling_pair"):
        from v4_exclusions import rolling_stop

        manifest, pins, _ = rolling_plan(spec, package, published)
        origin = original_packet(spec, original)
        index = int(published is not None)
        began = when(receipt["campaign_started"])
        require(
            rolling_stop(receipt)
            and receipt["run"] == spec["run"] and receipt["key"] == key
            and receipt["tranche"] == spec["cycles"][index]["tranche"]
            and receipt["rolling_cycle"] == index
            and receipt["reserved_ids"] == [x["id"] for x in manifest["recordings"]]
            and receipt["spent_plans"] == pins
            and receipt["manifest_sha256"] == digest(encode(manifest))
            and when(origin["prepared"]) <= began < when(origin["launch_before"])
            and when(receipt["deadline"]) == began + timedelta(hours=spec["hours"])
            and (not index or (
                receipt["previous_verified"] == digest(encode(published))
                and began <= when(published["started"])
                < when(published["storage"]["released_at"]) <= when(receipt["started"])
            )),
            "wrong rolling stop receipt",
        )
        return
    later = receipt["tranche"] != spec["cycles"][0]["tranche"]
    require(
        receipt["schema"] == "v4-failed-1"
        and receipt["run"] == spec["run"]
        and receipt["key"] == key
        and receipt["tranche"] in [x["tranche"] for x in spec["cycles"]]
        and receipt["clips"] == 0
        and (receipt["reserved_ids"] == [x["id"] for x in spec["preview"]["recordings"]]
             # A later cycle books from the packet's plans; only these stops close one.
             or (later and (receipt.get("setup") in ("connection", "before-take", "calibration")
                            or receipt["reason"] in (GUARD, EXPORT, MONITOR, SETUP, LINK, PREFLIGHT))
                 and set(receipt["reserved_ids"]) == set(receipt.get("spent_plans", {}))))
        and receipt.get("validation_after") == spec.get("validation_after")
        and all(
            spec["indexes"].get(rid + ".json") == pin
            for rid, pin in receipt.get("spent_plans", {}).items()
        ),
        "wrong failure receipt",
    )


def published_first(pool, spec, tag):
    """The first handback must already be verified and published before a second stop."""
    from v4_exclusions import from_pool
    from v4_names import dated_name
    from v4_prepare import previous

    names = [dated_name(c["tranche"]) for c in spec["cycles"]]
    require(tag in names, "unknown stopped pilot arm")
    prior = previous(pool, tag)
    require(
        prior[:len(spec["prior"])] == spec["prior"]
        and len(prior) == len(spec["prior"]) + names.index(tag)
        and not any((pool / (tag + "-" + name + ".json")).exists()
                    for name in ("started", "result", "storage-handback"))
        and [f for f in from_pool(pool) if f["run"] != spec["run"]] == spec["failures"],
        "publish the verified first arm and retain the original exclusion ledger",
    )
    return prior[-1] if tag != names[0] else None


def main():
    from v4_exclusions import exclusions
    from v4_launch import transport
    from v4_release import campaign

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("packet", "backup", "pool"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--watch-directory", required=True)
    parser.add_argument("--ssh-host")
    parser.add_argument("--stopped-tranche", help="Second rolling arm, or the stopped cycle of an ordinary campaign, e.g. round4l")
    parser.add_argument("--original-packet", type=Path, help="Original pilot before a scene-only retry")
    parser.add_argument("--apply-reviewed", action="store_true")
    parser.add_argument(
        "--release-lost-supervisor", action="store_true",
        help="First step after a monitor stop mid-capture; then back up and close",
    )
    args = parser.parse_args()
    spec = campaign(args.packet, args.key)
    run = spec["run"]
    slug = spec["cycles"][0]["tranche"]
    published = None
    if spec.get("rolling_pair"):
        original_packet(spec, args.original_packet)
        tag = args.stopped_tranche or slug.split("-")[0]
        published = published_first(args.pool, spec, tag)
        rolling_plan(spec, args.packet, published)
        slug = spec["cycles"][int(published is not None)]["tranche"]
    else:
        require(args.original_packet is None, "not a rolling pilot")
        if args.stopped_tranche:
            slug = next((x["tranche"] for x in spec["cycles"]
                         if x["tranche"].split("-")[0] == args.stopped_tranche), None)
            require(slug is not None, "unknown stopped cycle")
    name = "M1-RECURSIVE-" + slug.upper()
    if args.release_lost_supervisor:
        saved = None
        require(not os.path.lexists(args.backup), "release before the backup")
    else:
        saved = backup(args.backup, name, "V4-RUN-" + run)
    require(
        re.fullmatch("v4-watch-[A-Za-z0-9-]+", args.watch_directory),
        "invalid watch path",
    )
    launch = {
        "package": "v4-campaign-" + spec["commit"][:10] + "-" + run[:10],
        "key": args.key,
        "run": run,
        "watch": args.watch_directory,
        "backup": saved,
        "apply": args.apply_reviewed,
        "published_pin": digest(encode(published)) if published else None,
        "release_lost_supervisor": args.release_lost_supervisor,
    }
    path = Path(__file__).resolve()
    code = subprocess.check_output(
        ["git", "show", "HEAD:scripts/ops/v4_failed.py"], cwd=path.parent
    )
    require(
        code == regular(path).read_bytes(),
        "commit the tested preservation procedure first",
    )
    cmd = shlex.join(
        [
            "/Users/training-server/trueskate-ai-runtime/.venv/bin/python",
            "-IB",
            "-",
            json.dumps(launch),
        ]
    )
    out = subprocess.run(
        [*transport(args.ssh_host), cmd],
        input=code,
        stdout=subprocess.PIPE,
        timeout=420,
        check=True,
    )
    require(out.stdout.strip(), "no preservation receipt, check the remote error")
    response = json.loads(out.stdout)
    if args.release_lost_supervisor:
        require(response.get("tranche") == slug, "released a different cycle")
        print(json.dumps(response))
        return
    receipt = response["receipt"]
    check_receipt(receipt, spec, args.key, package=args.packet, published=published,
                  original=args.original_packet)
    if args.apply_reviewed:
        unsigned = {
            k: v for k, v in receipt.items() if k not in ("intent", "delivered")
        }
        require(
            receipt["intent"] == digest(encode({"backup": saved, "receipt": unsigned})),
            "failure not tied to verified backup",
        )
        # Reject an unusable receipt before it can enter the laptop ledger.
        exclusions([*spec.get("failures", []), receipt], set())
        write(args.backup.parent / "failed.json", receipt)
        write(args.backup.parent / "timing.json", response["timing"])
        with locked(args.pool / "v4-receive.lock"):
            if spec.get("rolling_pair"):
                require(published_first(args.pool, spec, tag) == published, "pool changed")
            write(args.pool / ("withheld-" + run + ".json"), receipt)
    print(
        json.dumps(
            {
                "applied": args.apply_reviewed,
                "held": receipt["reserved_ids"],
                "frames": response["timing"]["rejection"].get("frames"),  # none for a park-selection stop
                "phases": response["timing"]["phase_seconds"],
                "delivered": receipt.get("delivered"),
            }
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    os.environ["TRUESKATE_PARK_PROFILE"] = "round4"
    if sys.flags.isolated and sys.argv[0] == "-":
        remote(launch)
    else:
        main()
