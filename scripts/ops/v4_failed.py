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
from v4_predispatch import RID, STOPPED
from v4_runtime import (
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
        and len(checks) == 10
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


def timing(folder, root, opened, blocked):
    from v4_preflight import audit_name

    moves = []
    attempts = []
    for row in events(folder / "events.jsonl"):
        if row["event"] in ("phase", "resuming", "blocked"):
            moves.append(
                (
                    row["utc"],
                    {"resuming": "recovery", "blocked": "interrupted"}.get(
                        row["event"], row["phase"]
                    ),
                )
            )
    previous = [folder / audit_name(i) / "collector" for i in range(3)]
    previous.extend(p / "collector" for p in sorted(folder.glob("round4*-guard-*")))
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
            end = next(
                e["utc"] for e in controller if e["phase"] in ("verify-stop", "settle")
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


def settled_block(c, root, book, local, ledger, reserved):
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
    finished = reserved[len(prior) :]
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
            "recordings": len(reserved),
            "smoke": True,
            "stop": None,
        }
        and set(ledger["recordings"]) == set(reserved)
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
    return report, remaining_validation(c, book, reserved, progress)


def inspect_stop(c, root, folder, key):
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
    require(
        start["key"] == key
        and start["run"] == c.spec["run"] == state["run"]
        and state["completed"] == 0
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
        and manifest == c.spec["preview"]
        and len(reserved) == len(set(reserved)) == 3
        and all(RID.fullmatch(rid) for rid in reserved)
        and set(reserved) == set(book["plans"])
        and not (set(reserved) & set(book["reserved_ids"])),
        "changed block or previous debits",
    )
    ledger = read(cap / "campaign.json")
    require(
        ledger["manifest_sha256"] == book["manifest_sha256"]
        and ledger["retry_clean_faults"] == 3
        and ledger["pending_exports"] == []
        and not ledger.get("physical_epoch")
        and not ledger.get("software_predispatch_failures")
        and {p.name for p in cap.iterdir() if RID.fullmatch(p.name)} == set(reserved),
        "different attempt ledger",
    )
    for rid in reserved:
        require(
            read(cap / rid / "plan.json")
            == read(root / "plans" / (rid + ".json"), book["plans"][rid]),
            "changed capture plan",
        )
    if settled:
        last, continuation = settled_block(c, root, book, local, ledger, reserved)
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
    times = timing(folder, root, start["started"], state["utc"])
    wrappers = 1 + (len(last["guards"]) if settled else len(prior))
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
        "reason": "timing-withheld" if settled else "deck-rejected",
        "manifest_sha256": book["manifest_sha256"],
        "recorders": len(reserved) if settled else 1,
        "gameplay": len(reserved) if settled else 0,
        **continuation,
    }
    return receipt, dict(**times, rejection=last)


def settle_monitor(watch, folder, cycle, audit, apply):
    state = watch.call()
    require(
        state["run"] == watch.run
        and state["cycle"] == cycle
        and state["next"] is None
        and watch.phone.pending() is None,
        "another campaign or pending alert",
    )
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


def preserve(rig, package, key, watch, backed, apply):
    from v4_cycle import Cycle, quiet
    from v4_preflight import move_once, tree
    from v4_release import campaign

    spec = campaign(package, key)
    folder = rig.evidence / ("V4-RUN-" + spec["run"])
    tag = spec["cycles"][0]["tranche"].split("-")[0]
    c = Cycle(rig, package, spec, 0, folder / tag)
    audit = folder / "failed-cycle"
    source = audit / "collector" if (audit / "collector").exists() else c.root
    receipt_path = folder / "failed.json"
    if receipt_path.exists():
        receipt = read(receipt_path)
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
            (folder / x["tranche"].split("-")[0]).exists() for x in spec["cycles"][1:]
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
    with ExitStack() as locks:
        for name in (
            "campaign.lock",
            "offline-label-worker.lock",
            "attachment-transition.lock",
        ):
            locks.enter_context(locked(source / "captures" / name, existing=True))
        proof, detail = inspect_stop(c, source, folder, key)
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
        if not apply:
            settle_monitor(watch, folder, tag, audit, False)
            return proof, detail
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
        sent = settle_monitor(watch, folder, tag, audit, True)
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
    watch = Watch(config, folder, launch["run"]).protect()
    with locked(rig.runtime / "tmp/v4-campaign.lock", existing=True):
        result, detail = preserve(
            rig,
            rig.releases / launch["package"],
            launch["key"],
            watch,
            launch["backup"],
            launch["apply"],
        )
    print(json.dumps({"receipt": result, "timing": detail}))


def check_receipt(receipt, spec, key):
    """Match a rig receipt to the packet, including the approval it consumed."""
    require(
        receipt["run"] == spec["run"]
        and receipt["key"] == key
        and receipt["tranche"] == spec["cycles"][0]["tranche"]
        and receipt["clips"] == 0
        and receipt["reserved_ids"] == [x["id"] for x in spec["preview"]["recordings"]]
        and receipt.get("validation_after") == spec.get("validation_after")
        and all(
            spec["indexes"].get(rid + ".json") == pin
            for rid, pin in receipt.get("spent_plans", {}).items()
        ),
        "wrong failure receipt",
    )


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
    parser.add_argument("--apply-reviewed", action="store_true")
    args = parser.parse_args()
    spec = campaign(args.packet, args.key)
    run = spec["run"]
    slug = spec["cycles"][0]["tranche"]
    name = "M1-RECURSIVE-" + slug.upper()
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
    receipt = response["receipt"]
    check_receipt(receipt, spec, args.key)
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
        write(args.pool / ("withheld-" + run + ".json"), receipt)
    print(
        json.dumps(
            {
                "applied": args.apply_reviewed,
                "held": receipt["reserved_ids"],
                "frames": response["timing"]["rejection"]["frames"],
                "phases": response["timing"]["phase_seconds"],
                "delivered": receipt.get("delivered"),
            }
        )
    )


if __name__ == "__main__":
    os.umask(0o077)
    if sys.flags.isolated and sys.argv[0] == "-":
        remote(launch)
    else:
        main()
