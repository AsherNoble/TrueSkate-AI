"""A fresh take may follow a fully settled timeout, never an unknown stop."""

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
import v4_guard_stop as guard
import v4_preflight as setup
from v4_device import withheld
from v4_runner import Runner
from test_v4_preflight import make_stopped
from test_v4_runtime import rig as rig

RID = "recursive-3m155-00001"
SAVED = "failed capture; recovered clean; permanently withheld"
DISARM = {"summary": {"received": 8, "armed": False, "status": "passed"}}


def put(path, data=b""):
    path.parent.mkdir(exist_ok=True, parents=True)
    return rt.replace(path, data)


@pytest.fixture
def halted(rig, monkeypatch):
    import supervise_recursive_bulk as bulk
    import settle_v4_tranche as settle

    runner, old = make_stopped(rig, monkeypatch, spent=RID)
    runner.spec["previous_setup"]["guard"] = RID
    runner.key = rt.replace(runner.package / "campaign.json", runner.spec)
    runner.cycle.identity["campaign"] = runner.key
    state = runner.folder / "state.json"
    put(state, dict(rt.read(state), incident="capture"))
    desk, cap = old.desk, old.capture
    book = rt.read(desk / "booking.json")
    booking = put(desk / "booking.json", dict(book, target=73, reserved_ids=[]))
    event = old.directory / "dispatch.json"
    put(event, dict(rt.read(event), booking=booking))
    put(old.directory / "projection.json", {"estimate": "original"})
    for item in ("offline-label-worker.lock", "attachment-transition.lock"):
        put(cap / item)
    folder = cap / RID
    put(folder / "plan.json", rt.read(old.root / "plans" / (RID + ".json")))
    steps = [
        {"event": "player-started"},
        {"event": "motion-guard-stopped", "reason": "guard-read-timeout"},
        {"event": "verified-export"},
        {"event": "stopped"},
    ]
    pin = put(folder / "events.jsonl", b"".join(map(rt.encode, steps)))
    put(folder / "native.mp4", b"protected original")
    proof = put(
        folder / "retry-recovery/proof.json",
        {
            "status": "clean-failed-capture",
            "events_sha256": pin,
            "recording_uuid": "take",
        },
    )
    ledger = rt.read(cap / "campaign.json")
    ledger.update(
        pending_exports=[],
        recordings={RID: SAVED},
        capture_failures={RID: {"proof_sha256": proof}},
    )
    put(cap / "campaign.json", ledger)
    batch = old.root / "batch-01"
    put(batch / "restore-clock.json", DISARM)
    txn = batch / "restore-transaction"
    put(txn / "persistent-label-worker/worker-status.json", {"status": "stopped"})
    (txn / "tunnel-batch-001").mkdir()
    st = {
        "stage": "settle",
        "status": "blocked",
        "progress": {"clips": 0, "stop": None, "smoke": True, "recordings": 1},
        "wrapper_returncode": 1,
        "restoration": {"clock": "ok"},
    }
    put(desk / "status.json", st)
    result = rt.read(desk / "result.json")
    result.update(
        status=st,
        error="RuntimeError('no admitted clips for handoff')",
        physical_stop={"recording": RID},
    )
    put(desk / "result.json", result)
    monkeypatch.setattr(
        bulk, "exact_cleanup", lambda folder: {"kind": "exact-owned-export-clean"}
    )
    monkeypatch.setattr(bulk, "restore_verified", lambda *a: {"clock": "ok"})
    monkeypatch.setattr(
        settle, "recovered_stop_evidence", lambda *a: {"recording": RID}
    )
    return runner, old, folder


@pytest.mark.parametrize(
    "bad",
    [
        "hold",
        "other-foreground",
        "wrong_guard",
        "cleanup",
        "worker",
        "more",
        "pending",
        "no smoke",
        "cap",
        "changed",
        "admitted",
    ],
)
def test_unverified_guard_never_moves(halted, bad, monkeypatch):
    import supervise_recursive_bulk as bulk

    runner, c, take = halted
    if bad == "hold":
        put(runner.rig.stop)
    if bad in ("other-foreground", "wrong_guard"):
        p = take / "events.jsonl"
        put(p, p.read_bytes().replace(b"guard-read-timeout", bad.encode()))
    if bad == "cleanup":
        monkeypatch.setattr(
            bulk, "exact_cleanup", lambda folder: {"kind": "no-start-intent"}
        )
    if bad == "worker":
        put(
            c.root
            / "batch-01/restore-transaction/persistent-label-worker/worker-status.json",
            {"status": "running"},
        )
    if bad == "more":
        put(c.capture / "recursive-3m155-00002/other")
    if bad == "pending":
        p = c.capture / "campaign.json"
        put(p, dict(rt.read(p), pending_exports=[{"id": RID}]))
    if bad in ("cap", "no smoke"):
        p = c.desk / "result.json"
        local = rt.read(p)
        local["status"]["progress"].update(
            smoke=bad != "no smoke", stop="cap" if bad == "cap" else None
        )
        put(c.desk / "status.json", local["status"])
        put(p, local)
    if bad == "changed":
        put(take / "plan.json", {"other": "plan"})
    if bad == "admitted":
        put(take / "admission.json", {})
    with pytest.raises((rt.Blocked, ValueError)):
        setup.reconcile_setup(runner, apply=True)
    assert take.exists() and not guard.guard_folder(c, 1).exists()


def test_preservation_rechecks_disarm_and_carries_original_debit(halted):
    runner, c, take = halted
    original = setup.tree(take)
    before = rt.read(runner.folder / "started.json")
    proof = setup.reconcile_setup(runner, apply=False)
    assert proof["recorded"] and take.is_dir()
    assert setup.reconcile_setup(runner, apply=True) == proof
    info = guard.active(runner.cycle)
    assert info["id"] == RID and info["earlier"] == [] and info["recorded"]
    original_root = Path(info["audit"]) / "collector"
    assert setup.tree(original_root / "captures" / RID) == original
    start = rt.read(runner.folder / "started.json")
    assert (
        start["deadline"] == before["deadline"]
        and start["started"] == before["started"]
    )
    put(c.root / "manifest.json", (original_root / "manifest.json").read_bytes())
    book = {
        "token": "fresh",
        "manifest_sha256": proof["manifest"],
        "withheld": info,
        "physical_deadline": info["physical_deadline"],
    }
    put(c.capture / "campaign.lock")
    put(
        c.capture / "campaign.json",
        {
            "recordings": {},
            "capture_failures": {},
            "manifest_sha256": proof["manifest"],
            "retry_clean_faults": 3,
        },
    )
    batch = c.root / "batch-01"
    txn = batch / "restore-transaction"
    put(txn / "original-preflight.json", DISARM)
    listing = put(batch / "inspection/delete_phone_recordings.py.log")
    put(
        batch / "inspection/checked.json",
        {"token": "fresh", "id": RID, "shot": "hash", "listings": listing},
    )
    put(
        c.root / "heals/before-batch/heal.json",
        {"rid": RID, "status": "healed", "steps": [{"before": {"sha256": "hash"}}]},
    )
    ledger = withheld.charge(c.root, book, txn, lambda: None)
    assert ledger["recordings"] == {RID: SAVED} and setup.tree(take) == original
    assert (
        ledger["capture_failures"][RID]["proof_sha256"]
        == original["retry-recovery/proof.json"]
    )
    with pytest.raises(rt.Blocked):
        withheld.charge(c.root, book, txn, lambda: None)
    put(original_root / "captures" / RID / "native.mp4", b"different")
    with pytest.raises(rt.Blocked):
        guard.active(runner.cycle)


def test_automatic_restart_stays_within_permanent_failure_cap(monkeypatch):
    records = []

    def stop():
        raise guard.ForegroundStop("r" + str(len(records)))

    def saved(c):
        return {"earlier": records[:-1], "id": records[-1]} if records else None

    def reconcile(runner, *, apply, automatic):
        assert apply and automatic[:-1] == records
        records.append(automatic[-1])

    monkeypatch.setattr(guard, "active", saved)
    monkeypatch.setattr(setup, "reconcile_setup", reconcile)
    runner = SimpleNamespace(
        collect_once=stop,
        allowed=lambda: None,
        cycle=object(),
        step=lambda *a, **kw: None,
    )
    with pytest.raises(rt.Blocked, match="fault cap"):
        Runner.collect(runner)
    assert records == ["r0", "r1"]
