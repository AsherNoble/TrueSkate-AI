"""Carry a fully exported, settled foreground timeout into the next fresh take.

A concurrent fault always stops the wrapper first. Only a released, zero-yield
opening block can qualify. Retain the original rejected movie and fault proof.
"""

from __future__ import annotations

import os
from contextlib import ExitStack

from v4_predispatch import RID
from v4_runtime import Blocked, locked, read, regular, require, sha
from v4_timing import events


class ForegroundStop(Blocked):
    """Candidate only. Preservation rechecks the whole physical transaction."""

    def __init__(self, rid):
        super().__init__("foreground read timed out before closure")
        self.rid = rid


def guard_folder(cycle, n):
    require(1 <= n <= 2, "no guard recovery at the fault cap")
    return cycle.directory.parent / f"{cycle.name}-guard-{n:02d}"


def active(cycle):
    """Require a continuous, immutable chain of original attempts, bound to this packet."""
    from v4_preflight import tree

    latest = None
    previous = []
    for i in (1, 2):
        path = guard_folder(cycle, i)
        if not os.path.lexists(path):
            continue
        saved = read(path / "preserved.json")
        intent = read(path / "intent.json", saved["intent"])
        rid = intent["withheld"]
        require(
            len(previous) == i - 1
            and previous == intent["earlier"]
            and saved["physical_attempts"] == 1
            and intent["recorded"] is True
            and RID.fullmatch(rid)
            and rid not in previous
            and intent["replacement"] == cycle.identity["campaign"]
            and intent["control"] == tree(path / "cycle")
            and intent["files"] == tree(path / "collector"),
            "changed guard stop or gap in prior failures",
        )
        latest = {
            "id": rid,
            "audit": str(path),
            "earlier": list(previous),
            "recorded": True,
            "intent": saved["intent"],
            "physical_deadline": intent["physical_deadline"],
        }
        previous.append(rid)
    start = read(cycle.directory / "start.json")
    require(
        start.get("guard_intent") == (latest["intent"] if latest else None),
        "missing or unbound foreground debit",
    )
    link = cycle.spec.get("previous_setup", {})
    if cycle.index == 0 and link.get("guard"):
        require(previous and previous[0] == link["guard"], "guard proof unavailable")
    return latest


def next_ids(cycle, rid):
    latest = active(cycle)
    previous = [*latest["earlier"], latest["id"]] if latest else []
    require(
        len(previous) < 2 and rid not in previous,
        "consecutive hardware fault cap",
    )
    return [*previous, rid]


def resume_preservation(runner):
    """Complete an interrupted move before a new reservation or monitor activation.

    Only a running campaign with its original receipts can reach automatic
    reconciliation. This path cannot turn a blocked incident into another take.
    """
    from v4_preflight import names, reconcile_setup

    c = runner.cycle
    for n in (2, 1):
        audit = guard_folder(c, n)
        if not os.path.lexists(audit):
            continue
        if (audit / "preserved.json").is_file() and all(
            (c.directory / name).is_file()
            for name in ("start.json", "estimate.json", "projection.json")
        ):
            return
        require(
            audit.resolve(strict=True) == audit
            and names(audit)
            <= {
                "started.json",
                "blocked.json",
                "intent.json",
                "collector",
                "cycle",
                "preserved.json",
            },
            "unrecognized interrupted guard audit",
        )
        if os.path.lexists(audit / "intent.json"):
            intent = read(audit / "intent.json")
            require(
                intent["key"] == intent["replacement"] == runner.key
                and intent["recorded"] is True,
                "not an automatic guard preservation",
            )
            ids = [*intent["earlier"], intent["withheld"]]
        else:
            require(
                not names(audit) - {"started.json", "blocked.json"},
                "guard move without intent",
            )
            stop = read(c.desk / "result.json")["physical_stop"]
            ids = [
                row["id"] for row in read(c.root / "manifest.json")["recordings"][:n]
            ]
            require(ids[-1] == stop["recording"], "wrong interrupted stop")
        require(len(ids) == n, "wrong number of prior guard failures")
        reconcile_setup(runner, apply=True, automatic=ids)
        active(c)
        return


def timeout(take):
    """A late answer cannot be retried during playback. Other guard failures stay stopped."""
    rows = events(take / "events.jsonl")
    tags = [e["event"] for e in rows]
    return (
        tags.count("player-started") == 1
        and "player-finished" not in tags
        and tags[-1] == "stopped"
        and tags.count("verified-export") == 1
        and [e.get("reason") for e in rows if e["event"] == "motion-guard-stopped"]
        == ["guard-read-timeout"]
        and tags.index("player-started")
        < tags.index("motion-guard-stopped")
        < tags.index("verified-export")
        and not any(
            os.path.lexists(take / p)
            for p in ("capture.json", "admission.json", "raw-acquisition.json")
        )
    )


def candidate(cycle, result):
    stop = result.get("physical_stop") or {}
    rid = stop.get("recording", "")
    progress = result["status"].get("progress") or {}
    return (
        rid
        if cycle.item["limit"] == 73
        and RID.fullmatch(rid)
        and not result.get("handoff")
        and not result.get("operator_hold")
        and result["status"].get("stage") == "settle"
        and not result["status"].get("operator_hold")
        and result.get("error") == "RuntimeError('no admitted clips for handoff')"
        and progress.get("smoke") is True
        and progress.get("stop", "missing") is None
        and progress.get("clips") == 0
        and progress.get("recordings") in (1, 2)
        and timeout(cycle.capture / rid)
        else None
    )


def inspect(cycle, root, seq, ids):
    """Recheck durable evidence after the live lease was released by the collector."""
    from settle_v4_tranche import recovered_stop_evidence
    from supervise_recursive_bulk import exact_cleanup, restore_verified
    from v4_device.withheld import disarmed
    from v4_preflight import names, tree

    desk = root / "controller"
    cap = root / "captures"
    batch = root / "batch-01"
    txn = batch / "restore-transaction"
    event = read(seq / "dispatch.json")
    book = read(desk / "booking.json", event["booking"])
    result = read(desk / "result.json")
    status = read(desk / "status.json")
    state = read(cap / "campaign.json")
    manifest = read(root / "manifest.json", book["manifest_sha256"])
    rows = manifest["recordings"]
    require(
        len(ids) in (1, 2)
        and len(ids) < len(rows) <= 3
        and len(ids) == len(set(ids))
        and all(RID.fullmatch(rid) for rid in ids)
        and list(ids) == [r["id"] for r in rows[: len(ids)]]
        and len({(r["park"], r["skateboard"]) for r in rows}) == 1
        and book["target"] == 73
        and set(book["plans"]) == {r["id"] for r in rows}
        and not set(ids).intersection(book["reserved_ids"])
        and set(state["recordings"]) == set(state["capture_failures"]) == set(ids)
        and set(ids) == {name for name in names(cap) if RID.fullmatch(name)}
        and state["manifest_sha256"] == book["manifest_sha256"]
        and state["retry_clean_faults"] == 3
        and state["pending_exports"] == []
        and not state.get("physical_epoch")
        and not state.get("software_predispatch_failures")
        and regular(cap / "PAUSE").stat().st_size == 0,
        "wrong opening block, cap reached or unfinished work",
    )
    require(
        book["owner"] == cycle.owner
        and book["token"]
        == event["token"]
        == result["token"]
        == read(desk / "gui-started.json")["token"]
        == read(desk / "rig-lease.json")["v4_token"]
        and read(seq / "gui-exit.json")["returncode"] == 0
        and result["safe_to_release"] is True
        and not result.get("pack_error")
        and result["collector_release_commit"] == book["release_commit"]
        and status == result["status"]
        and status["wrapper_returncode"] == 1
        and status["status"] == "blocked"
        and status["progress"]["recordings"] == len(ids)
        and status["restoration"]
        == restore_verified(batch / "restore.json", batch / "restore-clock.json")
        and read(txn / "persistent-label-worker/worker-status.json")["status"]
        == "stopped"
        and list(txn.glob("tunnel-batch-*")) == [txn / "tunnel-batch-001"]
        and names(seq) - {"projection.json"}
        == {"dispatch.json", "estimate.json", "gui-exit.json", "gui.log", "start.json"},
        "uncertain exit, restoration or worker state",
    )
    disarmed(batch / "restore-clock.json")
    if len(ids) > 1:
        prev = guard_folder(cycle, 1)
        saved = read(prev / "preserved.json")
        intent = read(prev / "intent.json", saved["intent"])
        require(
            book["withheld"]["intent"] == saved["intent"]
            and intent["withheld"] == ids[0]
            and intent["manifest"] == book["manifest_sha256"]
            and tree(cap / ids[0]) == tree(prev / "collector/captures" / ids[0])
            and book["physical_deadline"] <= intent["physical_deadline"],
            "earlier guard failure changed",
        )
    else:
        require(not book.get("withheld"), "prior fault not carried")
    from types import SimpleNamespace

    view = SimpleNamespace(item=cycle.item, capture=cap)
    require(candidate(view, result) == ids[-1], "unexpected physical failure")
    with ExitStack() as stack:
        for name in ("offline-label-worker.lock", "attachment-transition.lock"):
            stack.enter_context(locked(cap / name, existing=True))
        require(
            recovered_stop_evidence(root / "manifest.json", cap, txn, cycle.owner)
            == result["physical_stop"],
            "inconsistent recovery or unresolved exports",
        )
        for rid in ids:
            take = cap / rid
            proof = read(
                take / "retry-recovery/proof.json",
                state["capture_failures"][rid]["proof_sha256"],
            )
            require(
                timeout(take)
                and proof["status"] == "clean-failed-capture"
                and state["recordings"][rid]
                == "failed capture; recovered clean; permanently withheld"
                and proof["events_sha256"] == sha(regular(take / "events.jsonl"))
                and proof["recording_uuid"] is not None
                and read(take / "plan.json")
                == read(root / "plans" / (rid + ".json"), book["plans"][rid])
                and exact_cleanup(take)["kind"] == "exact-owned-export-clean",
                "unproven exact recording cleanup or changed take",
            )
    return book
