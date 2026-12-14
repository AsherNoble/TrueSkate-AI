"""No phone, USB, Drive or training data."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
import v4_predispatch as p
from v4_device import context, transaction, navigation
from test_v4_runtime import rig

RID = "recursive-v2-3m155-123456"


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    rt.write(path, value)
    return path


@pytest.fixture
def live(rig, monkeypatch):
    root = rig.evidence / "M1-RECURSIVE-ROUND4I-20261214"
    m = put(root / "manifest.json", dict(recordings=[dict(id=RID)]))
    control = root / "controller"
    control.mkdir()
    lease = rt.Lease(rig, control)
    row = lease.acquire("codex round4i-20261214", "fixture", 120)
    owner = row["who"]
    book = dict(owner=owner, manifest_sha256=rt.sha(m), token=row["v4_token"], until=row["until"],
                physical_deadline=time.time()+3600)
    put(control / "booking.json", book)
    put(control / "supervision.json", dict(booking=rt.sha(control/"booking.json"), time=time.time(),
                                           token=row["v4_token"]))
    put(root / "decode-threads", b"2\n")
    put(root / "captures/PAUSE", b"")
    monkeypatch.setattr(context, "Rig", lambda: rig)
    monkeypatch.setattr(rig, "free", lambda: 80 * 2**30)
    return root, book, lease


def test_controller_permit_does_not_replace_marker_or_pause(live):
    root, book, lease = live
    assert context.guard(root, paused=True) == book
    with pytest.raises(rt.Blocked):
        context.guard(root)
    (root / "captures/PAUSE").unlink()
    assert context.guard(root) == book
    permit = root / "controller/supervision.json"
    rt.replace(permit, dict(rt.read(permit), time=time.time()-71))
    with pytest.raises(rt.Blocked, match="supervisor"):
        context.guard(root)
    assert context.marker(root) == book["owner"]  # Restore can still run.
    lease.release("done")
    with pytest.raises(FileNotFoundError):
        context.marker(root)


def test_first_transport_trial_bound_once(live, monkeypatch):
    root, book, _ = live
    monkeypatch.setenv("TRUESKATE_WDA_FOREGROUND_TAKE", "untrusted")
    state = dict(manifest_sha256=book["manifest_sha256"], recordings={}, capture_failures={})
    def get(number):
        return transaction.capture_env(number, root, root / "manifest.json", root / "batch-01/restore.json", state)
    assert get(1)["TRUESKATE_WDA_FOREGROUND_TAKE"] == get(1)["TRUESKATE_WDA_FOREGROUND_TIMING_TAKE"] == RID
    assert "TRUESKATE_WDA_FOREGROUND_TAKE" not in get(2)
    state["recordings"][RID] = "withheld"
    assert "TRUESKATE_WDA_FOREGROUND_TAKE" not in get(1)


@pytest.fixture
def refusal(live, monkeypatch):
    import fixed_scene_selector
    import supervise_recursive_bulk
    import run_timed_pico_capture_ahead as ahead

    root, book, lease = live
    cap = root / "captures"
    ledger = put(cap / "campaign.json", dict(manifest_sha256=book["manifest_sha256"],
                 retry_clean_faults=3, recordings={RID: p.REFUSAL}, capture_failures={}, pending_exports=[]))
    put(root / "selector-state.json", {"ready": False})
    txn = root / "batch-01/restore-transaction"
    put(txn / "persistent-label-worker/worker-status.json", {"status": "stopped"})
    last = txn / "tunnel-batch-001"
    stopped = dict(status="blocked", reason=p.STOPPED+RID, attempts=0)
    put(last / "result.json", dict(stopped, returncode=1))
    put(last / "capture-ahead/supervisor.json", dict(stopped, config={
        "manifest_sha256": book["manifest_sha256"], "forward": ["--rig-owner", book["owner"]]}))
    for name in ("campaign.lock", "offline-label-worker.lock", "attachment-transition.lock"):
        put(cap / name, b"")
    for name in ("clock-menu-preflight.bin", "clock-menu-preflight.json", "scene-selection/00008-session-marker-menu.png"):
        put(cap / RID / name, b"evidence")
    put(cap / RID / "events.jsonl", dict(event="stopped", error=p.MENU))
    monkeypatch.setattr(fixed_scene_selector, "LEASE", lease.rig.marker)
    monkeypatch.setattr(supervise_recursive_bulk, "restore_verified", lambda *a: {"restored": True})
    monkeypatch.setattr(ahead, "rows_for", lambda path: rt.read(path)["recordings"])
    def withhold():
        return p.withhold(root/"manifest.json", cap, txn, book["owner"], lambda: context.guard(root, paused=True))
    return cap, ledger, withhold


def test_exact_refusal_preserves_tree_and_ledger_and_never_retries(refusal):
    cap, ledger, withhold = refusal
    before = rt.sha(ledger)
    inode = (cap/RID).stat().st_ino
    proof = withhold()
    saved = Path(proof["preserved"])
    assert proof["dispatch"] is proof["retry"] is False
    assert rt.sha(ledger) == before and not (cap/RID).exists() and saved.stat().st_ino == inode
    assert withhold() == proof
    (saved/"clock-menu-preflight.bin").write_bytes(b"changed")
    with pytest.raises(rt.Blocked):
        withhold()


@pytest.mark.parametrize("name", ["native.mp4", "receipts.json", "player.log", "start-intent.json", "recording.json",
                                 "scene.json", "scene-selection/unknown.dat", "events.jsonl"])
def test_never_dispatch_refuses_other_evidence(refusal, name):
    cap, ledger, withhold = refusal
    before = rt.sha(ledger)
    (cap/RID/name).write_bytes(rt.encode(dict(event="player-started")))
    with pytest.raises(rt.Blocked):
        withhold()
    assert rt.sha(ledger) == before and (cap/RID).exists()


def test_still_running_worker_refuses(refusal):
    cap, _, withhold = refusal
    rt.replace(cap.parent/"batch-01/restore-transaction/persistent-label-worker/worker-status.json",
               {"status":"running"})
    with pytest.raises(rt.Blocked):
        withhold()


def test_never_dispatch_does_not_move_locked_evidence(refusal):
    cap, _, withhold = refusal
    with rt.locked(cap/"offline-label-worker.lock"):
        with pytest.raises(BlockingIOError):
            withhold()
    assert (cap/RID).exists()


def test_no_blind_close_of_reset_overlay(tmp_path, monkeypatch):
    from trueskate_ai.collection import reset_menu
    out = tmp_path / "heals/before-batch"
    img = put(out / "selector/menu.png", b"fixture")
    shot = {"path": "selector/menu.png", "sha256": rt.sha(img)}
    monkeypatch.setattr(reset_menu, "is_reset_menu", lambda path: True)
    with pytest.raises((FileNotFoundError,ValueError)):
        navigation.reviewed_reset_exit(SimpleNamespace(),tmp_path,out,{},shot)
