"""V4's storage phase. Operates only on a released collector's sealed result.

Run in a private verifier assembled from that collector plus the Drive code.
The release directory, source receipt, and scratch are separate from the queue.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

RELEASE = Path(__file__).resolve().parents[2]
if __name__ == "__main__" and sys.flags.isolated:
    sys.path[:0] = [str(RELEASE / "scripts/ops"), str(RELEASE / "src")]
    sys.path.append(
        str(Path.home() / "trueskate-ai-releases/pico-episodes-5f7d9feb/vendor")
    )

import drive_tranche_queue as queue
import drive_tranche_verify as verifier
from drive_retention_evict import verified_restore
from trueskate_ai.data import drive_archive as archive
from trueskate_ai.data import idm_archive as idm
from v4_eta import when
from v4_handback import check_settled, closed_result
from v4_names import dated_name
from v4_release import check_files
from v4_runtime import (
    REVIEWED_BOARD,
    STORAGE_RESERVE,
    Blocked,
    Lease,
    Rig,
    append,
    locked,
    read,
    regular,
    released,
    replace,
    require,
    sha,
    utc,
    write,
)
from v4_timing import events

EXIT_NOTE = "Storage worker exited, see "


def source(rig, slug, result, pins):
    """Bind the published collector bytes to the exact closed tree and physical release."""
    name = dated_name(slug)
    root = rig.evidence / ("M1-RECURSIVE-" + slug.upper())
    output = root / ("closed-v" + name.removeprefix("round"))
    capture = root / "captures"
    handoff = closed_result(result)
    path = Path(result["collector_evidence"])
    require(
        path.parent == root
        and path.resolve(strict=True) == path
        and (path.name == "controller" or path.name.startswith("controller-")),
        "wrong collector path",
    )
    local = read(path / "result.json")
    require(
        dict(
            local,
            collector_evidence=str(path),
            collector_released_at=result["collector_released_at"],
        )
        == result
        and not {"collector_released_at", "collector_evidence"}.intersection(local),
        "collector postflight differs",
    )
    book = read(path / "booking.json")
    require(
        book["owner"] == "codex " + slug
        and book["token"] == result["token"]
        and book["release_commit"]
        == pins["collector"]
        == result["collector_release_commit"]
        and book["release_tar_sha256"]
        == pins["collector_release_tar_sha256"]
        == sha(regular(root / "release.tar.gz"))
        and pins["park_profile"] == "round4"
        and result["status"]["stage"] == "close",
        "collector version, owner or final stage changed",
    )
    require(
        released(rig, path, book["owner"], result["token"])
        == result["collector_released_at"],
        "collector release time differs",
    )
    require(
        handoff["manifest"] == str(root / "manifest.json")
        and handoff["capture"] == str(capture)
        and handoff["bundle_root"] == str(output / "bundle")
        and read(output / "handoff.json") == handoff,
        "unexpected closure",
    )
    require(
        handoff["recording_ids"] == [r["id"] for r in handoff["admitted"]]
        and all(r["trainable_clips"] > 0 for r in handoff["admitted"]),
        "unrepresented admission",
    )
    history = result.get("never_dispatched")
    if history:
        batch = (
            "batch-01"
            if path.name == "controller"
            else "batch-" + path.name.split("-")[-1]
        )
        retained = root / batch / "never-dispatched" / queue.segment(history["id"])
        require(
            history["dispatch"] is False
            and history["retry"] is False
            and history["preserved"] == str(retained)
            and history["sha256"]
            and all(
                sha(archive.member(retained, k)) == v
                for k, v in history["sha256"].items()
            ),
            "preflight evidence changed",
        )
        require(
            read(capture / "campaign.json")["recordings"][history["id"]]
            == history["disposition"],
            "menu refusal changed",
        )
    restoration = handoff["restoration"]
    from supervise_recursive_bulk import restore_verified

    require(
        any(
            (batch / "restore.json").is_file()
            and (batch / "restore-clock.json").is_file()
            and sha(regular(batch / "restore.json")) == restoration["receipt_sha256"]
            and sha(regular(batch / "restore-clock.json"))
            == restoration["clock_sha256"]
            and restore_verified(batch / "restore.json", batch / "restore-clock.json")
            == restoration
            for batch in root.glob("batch-*")
        ),
        "no matching disarm and restoration receipts",
    )
    return handoff


def check_closed(handoff):
    capture = Path(handoff["capture"])
    manifest = regular(Path(handoff["manifest"]))
    regular(capture / "PAUSE")
    check_settled(
        handoff, manifest.read_bytes(), regular(capture / "campaign.json").read_bytes()
    )
    require(
        read(Path(handoff["bundle_root"]).parent / "handoff.json") == handoff,
        "handoff moved",
    )
    for row in handoff["admitted"]:
        take = capture / queue.segment(row["id"])
        receipt = read(take / "admission.json", row["admission_sha256"])
        require(
            receipt["status"] == "admitted"
            and receipt["id"] == row["id"]
            and len(receipt["episodes"]) == row["clips"],
            "admission changed",
        )


def proof_matches(proof, plan, handoff, work, pins):
    sample = plan["sample"]
    require(
        sample in handoff["recording_ids"]
        and proof["recording"] == sample
        and proof["collector_commit"] == pins["collector"]
        and proof["collector_release_tar_sha256"]
        == pins["collector_release_tar_sha256"]
        and proof["verifier_sha256"] == pins["collector_verifier_sha256"]
        and proof["source_result_sha256"] == plan["result_sha256"]
        and proof["storage_release_sha256"] == plan["release_sha256"]
        and proof["bundle_index_sha256"]
        == sha(regular(work / "training-bundle.index")),
        "unbound archive proof",
    )
    receipt = read(work / "receipts" / (sample + ".json"))
    index = read(work / "receipts" / (sample + ".index"), receipt["index_sha256"])
    verified_restore(index, proof["restore"])
    adm = proof["admission"]
    require(
        adm["recording"] == sample
        and adm["files"] == len(index["files"])
        and adm["bundle_digest"] == index["metadata"]["bundle_digest"]
        and adm["checked"] is True
        and adm["deep"] is True,
        "sample did not pass deep admission",
    )
    return receipt["index_sha256"]


def serial_restore(work, store, scratch, plan, pins):
    """Close the interruption gap between publishing the bundle and saving its sample proof."""
    sample = plan["sample"]
    receipt = read(work / "receipts" / (sample + ".json"))
    index = archive.load_remote_index(store, receipt["archive"])
    require(archive.identity(index) == receipt["index_sha256"], "remote index changed")
    required = sum(f["bytes"] for f in index["files"] + index.get("packs", []))
    Rig().free(required + verifier.RESERVE)
    # The verifier's control scratch can be on a different volume from evidence.
    require(
        shutil.disk_usage(scratch).free >= verifier.FLOOR + verifier.RESERVE + required,
        "insufficient disk space for serial restore scratch",
    )
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        restored = archive.restore(
            store,
            receipt["archive"],
            Path(folder),
            expected_index=receipt["index_sha256"],
        )
        verified_restore(index, restored)
        store.guard()
        admission = idm.verify_restored_recording(Path(folder), index, deep=True)
        store.guard()
    return {
        "recording": sample,
        "restore": restored,
        "admission": admission,
        "collector_commit": pins["collector"],
        "verifier_sha256": pins["collector_verifier_sha256"],
        "park_profile": "round4",
        "collector_release_tar_sha256": pins["collector_release_tar_sha256"],
        "source_result_sha256": plan["result_sha256"],
        "storage_release_sha256": plan["release_sha256"],
        "bundle_index_sha256": sha(regular(work / "training-bundle.index")),
    }


# rclone exits 1 before any transfer when it cannot reach Drive to open the
# remote at all, as in the 2026-12-16 rig DNS outage.
DIAL = (
    r"dial tcp(?:: lookup \S+(?: on \S+)?: (?:no such host|i/o timeout)"
    r"| \S+: connect: (?:network is unreachable|no route to host))"
)
DATE = r"\d{4}/\d\d/\d\d \d\d:\d\d:\d\d "
STAMP = DATE + r"(?:NOTICE|ERROR|CRITICAL) ?: "
OPEN_FAILED = r"CRITICAL: Failed to create file system for \"[^\"\n]*\": .*"
# drive_archive keeps only the last 500 characters of rclone's stderr.
STDERR_TAIL = 500


def unreached(message):
    """Every line rclone printed is a failure to dial Drive, ending in the fatal
    CRITICAL line that it could not open the remote. Only the first line of a
    tail cut at STDERR_TAIL characters may have lost its start."""
    whole = re.fullmatch(r"rclone [a-z0-9-]+ failed \(exit 1\): (.*)", message, re.DOTALL)
    if not whole:
        return False
    tail = whole.group(1)
    lines = tail.split("\n")
    if lines[-1] == "":
        lines.pop()
    if not lines or not all(line and re.search(DIAL + "$", line) for line in lines):
        return False
    cut = len(tail) >= STDERR_TAIL
    complete = lines[1:] if cut else lines
    if not all(re.fullmatch(STAMP + ".*", line) for line in complete):
        return False
    if complete:
        return bool(re.fullmatch(DATE + OPEN_FAILED, complete[-1]))
    # A single fatal line longer than the tail: what is left must still be it.
    return bool(re.search(r"(?:Failed to create file system for \"[^\"\n]*\"|[^\"\n]*\")"
                          r": couldn't find root directory ID: ", lines[0]))


def transient_upload(message):
    # Only a positive transport failure merits automatic retry. Never retry a
    # failed identity, duplicate, space, permission, admission or receipt check.
    return isinstance(message, str) and bool(
        re.fullmatch(
            r"rclone [a-z0-9-]+ (?:exceeded its wall-clock limit|failed \(exit 5\): .*)",
            message,
            re.DOTALL,
        )
        or unreached(message)
    )


def _attempt(cycle, phase, intent):
    """Bind one interrupted attempt to its own worker, even on a later replay."""
    item = read(intent)
    n = item["attempt"]
    require(
        phase in ("copy", "verify")
        and type(n) is int
        and n > 0
        and isinstance(item["key"], str)
        and intent == cycle.directory / f"{phase}-{n}.json"
        and not os.path.lexists(intent.with_suffix(".exit")),
        "unexpected Drive intent",
    )
    plan = read(cycle.control / "storage-plan.json", item["key"])
    start = when(item["started"])
    following = cycle.directory / f"{phase}-{n + 1}.json"
    end = when(read(following)["started"]) if os.path.lexists(following) else None
    require(end is None or end > start, "overlapping Drive attempts")

    def current(value):
        stamp = when(value)
        return stamp >= start and (end is None or stamp < end)

    # Append precedes status replacement. A failure in the log is binding
    # even if power was lost before the status snapshot caught up.
    log = cycle.proof / "storage-events.jsonl"
    rows = [r for r in events(log) if current(r["utc"])] if os.path.lexists(log) else []
    status = cycle.proof / "storage-status.json"
    if os.path.lexists(status):
        last = read(status)
        require(not current(last["utc"]) or last in rows, "unlogged Drive status")
    if not rows:
        require(
            not any(
                current(read(path)["earliest"])
                for path in cycle.proof.glob(phase + "-*/rig-lease.json")
            ),
            "missing Drive worker log",
        )
        return plan, None, None  # controller may have stopped before launch
    first = rows[0]
    name = first["lease"]
    require(
        first["phase"] == "started"
        and first["action"] == phase
        and re.fullmatch(phase + r"-[a-z0-9_]+", name)
        and all(
            r.get("action", phase) == phase and r.get("lease", name) == name
            for r in rows
        )
        and all(r["phase"] != "started" for r in rows[1:])
        and all(r["phase"] not in ("failed", "released") for r in rows[:-1]),
        "ambiguous Drive worker",
    )
    lease = Lease(cycle.rig, cycle.proof / name, cycle.holds)
    lease.row = read(lease.record)
    token = lease.row["v4_token"]
    bookings = [
        row for row in read(cycle.rig.board)["requests"] if row.get("v4_token") == token
    ]
    require(
        lease.row["who"] == "codex drive-" + cycle.slug
        and lease.row["need"] == "Closed V4 " + phase
        and token == lease.row["earliest"]
        and start <= when(token) <= when(first["utc"])
        and len(bookings) == 1
        and bookings[0]["status"] == "done"
        and bookings[0]["done_note"] == EXIT_NOTE + name
        and all(
            when(token) <= when(row["utc"]) <= when(bookings[0]["done_at"])
            for row in rows
            if row["phase"] != "released"
        ),
        "wrong Drive booking",
    )
    return plan, lease, rows[-1]


def check_interrupted(cycle, phase, intent):
    """A missing controller exit never overrides a worker's durable failure."""
    try:
        with locked(cycle.control / ".storage.lock"):
            cycle.rig.idle(cycle.holds)
            _, lease, last = _attempt(cycle, phase, intent)
            if lease:
                released(
                    cycle.rig, lease.directory, lease.row["who"], lease.row["v4_token"]
                )
                if last["phase"] == "failed":
                    require(
                        last["retryable"] is True
                        and last["action"] == phase
                        and last["lease"] == lease.directory.name,
                        "unresolved Drive failure",
                    )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise Blocked("unproven interrupted Drive attempt") from error


def reconcile_release(cycle):
    """Complete only a joined Drive worker's pending rename. Never infer success."""
    marker = cycle.rig.marker
    try:
        if not os.path.lexists(marker) or regular(marker).read_bytes() != (
            "codex drive-" + cycle.slug + "\n"
        ).encode():
            return False
        with ExitStack() as stack:
            for path in (
                cycle.control / ".storage.lock",
                cycle.proof / "queue/.lock",
                cycle.capture / "campaign.lock",
                cycle.capture / "offline-label-worker.lock",
                cycle.capture / "attachment-transition.lock",
            ):
                stack.enter_context(locked(path, existing=True))
            copied = os.path.lexists(cycle.proof / "storage-result.json")
            phase = "verify" if copied else "copy"
            intents = sorted(cycle.directory.glob(phase + "-*.json"))
            require(
                intents
                and intents[-1].name == f"{phase}-{len(intents)}.json"
                and not os.path.lexists(cycle.directory / "verified.json")
                and not os.path.lexists(cycle.proof / "storage-handback.json")
                and all(
                    read(p / "v4-owner.json") == cycle.identity
                    for p in (cycle.root, cycle.proof, cycle.control)
                ),
                "unbound Drive release",
            )
            plan, lease, last = _attempt(cycle, phase, intents[-1])
            require(
                lease
                and last["phase"] != "released"
                and isinstance(plan["result_sha256"], str)
                and isinstance(plan["supervisor"]["started_sha256"], str),
                "missing Drive worker or plan pins",
            )
            result = read(
                cycle.control / "collector-result.json", plan["result_sha256"]
            )
            started = read(
                cycle.directory.parent / "started.json",
                plan["supervisor"]["started_sha256"],
            )
            h = closed_result(result)
            require(
                result == read(cycle.directory / "collector-result.json")
                and plan["tranche"] == cycle.slug
                and plan["recording_ids"] == h["recording_ids"]
                and plan["sample"] == h["recording_ids"][0]
                and h["capture"] == str(cycle.capture)
                and plan["supervisor"]["run"] == started["run"] == cycle.spec["run"]
                and started["key"] == cycle.identity["campaign"],
                "unbound Drive plan",
            )
            check_files(
                cycle.verifier,
                {**cycle.spec["files"], "STORAGE-RELEASE.json": plan["release_sha256"]},
            )
            check_closed(h)
            lease.signature = regular(lease.owner_file).stat()
            lease.release(EXIT_NOTE + lease.directory.name, completed_only=True)
            return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise Blocked("unproven Drive release") from error


class Storage:
    def __init__(self, rig, control, plan_sha256):
        self.rig = rig
        self.control = control
        require(
            control.is_relative_to(rig.releases)
            and control.resolve(strict=True) == control
            and control.stat().st_uid == os.getuid()
            and control.stat().st_mode & 0o077 == 0,
            "need private per-tranche control folder",
        )
        self.plan = read(control / "storage-plan.json", plan_sha256)
        self.slug = self.plan["tranche"]
        self.name = dated_name(self.slug)
        self.proof = rig.evidence / ("IDM-DRIVE-TRANCHE-" + self.slug.upper())
        require(
            RELEASE.parent == self.proof
            and RELEASE.resolve(strict=True) == RELEASE
            and os.getenv("TRUESKATE_PARK_PROFILE") == "round4",
            "wrong verifier installation",
        )
        self.work = self.proof / "queue"
        self.pins = read(RELEASE / "STORAGE-RELEASE.json", self.plan["release_sha256"])
        for name, pin in self.pins["collector_verifier_sha256"].items():
            require(
                sha(archive.member(RELEASE, name)) == pin, "changed verifier source"
            )
        self.owner = "codex drive-" + self.slug
        self.result_path = control / "collector-result.json"
        self.result = read(self.result_path, self.plan["result_sha256"])
        self.closed = source(rig, self.slug, self.result, self.pins)
        self.capture = Path(self.closed["capture"])
        self.holds = (
            self.capture / "STOP",
            self.capture.parent / "STOP",
            self.capture.parent / "PAUSE",
            rig.runtime / "tmp/PAUSE-drive-bulk",
            rig.runtime / ("tmp/PAUSE-drive-" + self.name),
            self.proof / "STOP",
            self.proof / "PAUSE",
            control / "STOP",
            control / "PAUSE",
        )
        if "supervisor" in self.plan:
            scope = self.plan["supervisor"]
            folder = rig.evidence / ("V4-RUN-" + scope["run"])
            require(
                re.fullmatch("[0-9a-f]{32}", scope["run"])
                and read(folder / "started.json", scope["started_sha256"])["run"]
                == scope["run"],
                "unbound controller inputs",
            )
            self.holds += tuple(
                p / k
                for p in (folder, folder / self.name, control.parent)
                for k in ("STOP", "PAUSE")
            )
        self.idle()
        require(
            self.closed["recording_ids"] == self.plan["recording_ids"]
            and self.plan["sample"] in self.closed["recording_ids"]
            and 1 <= len(self.closed["recording_ids"]) <= 40,
            "unreviewed or unbounded roster",
        )
        self.pause = regular(self.capture / "PAUSE").stat()
        self.events = self.proof / "storage-events.jsonl"
        self.lease = None

    def idle(self):
        self.rig.idle(self.holds)
        check_closed(self.closed)

    def event(self, phase, **fields):
        item = dict(utc=utc(), phase=phase, **fields)
        append(self.events, item)
        replace(self.proof / "storage-status.json", item)
        print(json.dumps(item), flush=True)

    def guard(self):
        self.lease.guard()
        require(
            os.path.samestat(regular(self.capture / "PAUSE").stat(), self.pause),
            "pause replaced",
        )
        self.rig.free(2**28)
        self.bounded()

    def locks(self, stack):
        for name in (
            "campaign.lock",
            "offline-label-worker.lock",
            "attachment-transition.lock",
        ):
            stack.enter_context(locked(self.capture / name, shared=True, existing=True))
        check_closed(self.closed)

    def execute(self, action, minutes, width=1):
        self.idle()
        location = Path(tempfile.mkdtemp(prefix=action.__name__ + "-", dir=self.proof))
        lease = self.lease = Lease(self.rig, location, self.holds)
        self.bounded = queue.drain_guard(
            self.owner, minutes * 60, width, monitor_pressure=True
        )
        row = lease.acquire(self.owner, "Closed V4 " + action.__name__, minutes)
        started = time.monotonic()
        self.event("started", action=action.__name__, lease=location.name)
        try:
            with ExitStack() as stack:
                self.locks(stack)
                self.guard()
                store = archive.Rclone(
                    str(self.rig.home / ".local/bin/rclone"),
                    timeout=1740,
                    guard=self.guard,
                )
                result = action(store)
                self.guard()
                check_closed(self.closed)
        except BaseException as error:
            details = lease.directory / "failures.json"
            messages = (
                list(read(details).values()) if details.exists() else [str(error)]
            )
            self.event(
                "failed",
                action=action.__name__,
                reason=type(error).__name__,
                lease=location.name,
                retryable=bool(messages) and all(map(transient_upload, messages)),
                elapsed=time.monotonic() - started,
            )
            raise
        finally:
            # The queue has joined its workers, verifier and remote commands at this point.
            done = lease.release(EXIT_NOTE + location.name)
        self.idle()
        self.event(
            "released", action=action.__name__, elapsed=time.monotonic() - started
        )
        return dict(
            result,
            lease=location.name,
            token=row["v4_token"],
            rig_released=True,
            released_at=done,
            free_bytes=self.rig.free(),
            elapsed_seconds=time.monotonic() - started,
        )

    def copy(self, store):
        h = self.closed
        with queue.queue_lock(self.work):
            ticket = queue.enqueue(
                self.work,
                self.rig.evidence,
                Path(h["manifest"]),
                self.capture,
                self.slug,
                h["recording_ids"],
                archive.DEFAULT_REMOTE,
                h["bundle_root"],
                h["bundle_digest"],
            )
            require(
                set(ticket["bundle"]["recording_ids"]) == set(h["recording_ids"]),
                "unrepresented recordings",
            )
            pending = queue.progress(self.work, ticket)["pending"]
            if pending:
                self.rig.free(STORAGE_RESERVE)
                self.event("recordings", pending=len(pending))
                state = queue.drain(
                    self.work,
                    ticket,
                    store,
                    limit=len(pending),
                    width=2,
                    defer_bundle=True,
                    notify=lambda kind, rid: self.event(kind, recording=rid),
                )
                if state["errors"]:
                    write(self.lease.directory / "failures.json", state["errors"])
                    raise Blocked("incomplete recording upload")
            state = queue.progress(self.work, ticket)
            require(
                not state["pending"] and not state["bundle_omitted_ids"],
                "partial upload",
            )
            sample = self.plan["sample"]
            index = sha(regular(self.work / "receipts" / (sample + ".index")))
            write(
                self.proof / "sample-selection.json",
                {"recording": sample, "index_sha256": index},
            )
        self.guard()
        self.rig.free(4 * 2**30)
        self.event("sample-and-bundle", recording=sample)
        path = self.proof / "sample-restore.json"
        if not state["bundle_verified"]:
            require(not os.path.lexists(path), "sample proof without bundle receipt")
            proof = verifier.finish(
                self.work,
                store,
                self.control,
                owner=self.owner,
                max_seconds=min(1800, int(self.lease.end - time.monotonic() - 30)),
                result_path=self.result_path,
                result_sha256=self.plan["result_sha256"],
                release_sha256=self.plan["release_sha256"],
                sample=sample,
                index_sha256=index,
                reviewed_board=REVIEWED_BOARD,
            )
        elif not os.path.lexists(path):
            proof = serial_restore(self.work, store, self.control, self.plan, self.pins)
        else:
            proof = read(path)
        with queue.queue_lock(self.work):
            require(queue.progress(self.work, ticket)["complete"], "unfinished archive")
            require(
                proof_matches(proof, self.plan, h, self.work, self.pins) == index,
                "sample drift",
            )
            write(path, proof)
            return {
                "tranche": self.slug,
                "manifest_sha256": h["manifest_sha256"],
                "ledger_sha256": h["ledger_sha256"],
                "sample_restore": proof,
                "source_result_sha256": self.plan["result_sha256"],
                "copy_only": True,
                "recording_ids": h["recording_ids"],
                "recordings_verified": len(h["recording_ids"]),
                "bundle_digest": h["bundle_digest"],
                "bundle_index_sha256": proof["bundle_index_sha256"],
                "trainable_clips": sum(r["trainable_clips"] for r in h["admitted"]),
            }

    def run_copy(self):
        path = self.proof / "storage-result.json"
        if not os.path.lexists(path):
            self.rig.free(STORAGE_RESERVE)
            write(path, self.execute(self.copy, 75, width=2))
        receipt = read(path)
        require(
            receipt["rig_released"] is True
            and receipt["source_result_sha256"] == self.plan["result_sha256"]
            and receipt["recording_ids"] == self.closed["recording_ids"]
            and receipt["sample_restore"] == read(self.proof / "sample-restore.json")
            and receipt["released_at"]
            == released(
                self.rig,
                self.proof / queue.segment(receipt["lease"]),
                self.owner,
                receipt["token"],
            ),
            "unproven storage release",
        )
        proof_matches(
            receipt["sample_restore"], self.plan, self.closed, self.work, self.pins
        )
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("action", choices=("check", "copy"))
    args = parser.parse_args()
    require(
        sys.flags.isolated and __debug__ and sys.dont_write_bytecode,
        "run the pinned Python with -IB",
    )
    os.umask(0o077)
    with locked(args.control / ".storage.lock"):
        stage = Storage(Rig(), args.control, args.plan_sha256)
        if args.action == "copy":
            receipt = stage.run_copy()
            print(
                "Verified sample",
                receipt["sample_restore"]["admission"]["files"],
                flush=True,
            )
        else:
            print(
                "Eligible for storage",
                stage.slug,
                len(stage.closed["admitted"]),
                stage.rig.free(STORAGE_RESERVE),
            )


if __name__ == "__main__":
    main()
