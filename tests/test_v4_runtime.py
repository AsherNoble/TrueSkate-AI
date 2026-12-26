import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
from v4_cycle import Cycle


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    r = rt.Rig(tmp_path)
    for folder in (r.marker.parent, r.board.parent, r.evidence):
        folder.mkdir(parents=True)
    note = {"until": "free"}
    row = {"status": "scheduled", "exclusive": False, "need": "reviewed"}
    monkeypatch.setattr(
        rt, "REVIEWED_BOARD", tuple(rt.digest(rt.encode(x)) for x in (row, note))
    )
    rt.write(r.board, {"now": note, "requests": [row]})
    return r


def test_positive_lease_and_immutable_publication(rig):
    lease = rt.Lease(rig, rig.evidence)
    row = lease.acquire("storage", "verify", 20)
    assert row["exclusive"] and lease.owner_file.samefile(rig.marker)
    lease.guard()
    with pytest.raises(rt.Blocked):
        rt.Lease(rig, rig.home).acquire("another", "other", 4)
    at = lease.release("checked")
    assert rt.released(rig, rig.evidence, "storage", row["v4_token"]) == at
    assert not rig.marker.exists()
    with pytest.raises(rt.Blocked):
        lease.acquire("storage", "repeat", 20)
    with pytest.raises(rt.Blocked):
        rt.released(rig, rig.evidence, "storage", "wrong")
    with pytest.raises(rt.Blocked):
        rt.write(lease.record, {})


@pytest.mark.parametrize(
    "status", ["pending", "scheduled", "granted", "running", "approved", "other"]
)
def test_no_takeover_of_old_or_foreign_request(rig, status):
    data = rt.read(rig.board)
    data["requests"].append({"status": status, "until": "2020-01-01T00:00:00+00:00"})
    rt.replace(rig.board, data)
    with pytest.raises(rt.Blocked):
        rt.Lease(rig, rig.evidence).acquire("test", "purpose", 30)
    assert not rig.marker.exists()


def test_hold_expiry_and_marker_swap(rig):
    lease = rt.Lease(rig, rig.evidence)
    lease.acquire("test", "purpose", 1)
    rig.stop.touch()
    with pytest.raises(rt.Blocked):
        lease.guard()
    rig.stop.unlink()
    lease.end = 0
    with pytest.raises(rt.Blocked):
        lease.guard()
    rig.marker.unlink()
    rig.marker.write_bytes(lease.owner_file.read_bytes())
    with pytest.raises(rt.Blocked):
        lease.release("must not remove")
    assert rig.marker.exists()


@pytest.fixture()
def interrupted_release(rig, monkeypatch):
    lease = rt.Lease(rig, rig.evidence)
    token = lease.acquire("collector", "record", 20)["v4_token"]
    cycle = SimpleNamespace(rig=rig, desk=rig.evidence, owner="collector", holds=())

    def crash(source, target):
        assert source == rig.marker and target == lease.released
        raise SystemExit("before rename")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", crash)
        with pytest.raises(SystemExit, match="before rename"):
            Cycle.release_collector(cycle, token)
    assert rt.read(rig.board)["requests"][-1]["status"] == "done"
    assert rig.marker.samefile(lease.owner_file) and not lease.released.exists()
    return cycle, token


def test_resume_release_without_rewriting_completion(rig, interrupted_release):
    cycle, token = interrupted_release
    board = rig.board.stat()
    done = rt.read(rig.board)["requests"][-1]["done_at"]
    assert Cycle.release_collector(cycle, token) == done
    assert not rig.marker.exists()
    assert (cycle.desk / "released-marker").samefile(cycle.desk / "owner")
    assert Cycle.release_collector(cycle, token) == done
    assert rig.board.stat().st_ino == board.st_ino


@pytest.mark.parametrize(
    "change",
    [
        "note",
        "duration",
        "duplicate",
        "competing",
        "early",
        "future",
        "invalid",
        "hold",
        "marker",
    ],
)
def test_resume_release_rejects_conflicts(rig, interrupted_release, change):
    cycle, token = interrupted_release
    board = rt.read(rig.board)
    row = board["requests"][-1]
    if change == "note":
        row["done_note"] = "another reason"
    elif change == "duration":
        row["minutes"] += 1
    elif change == "duplicate":
        board["requests"].append(row.copy())
    elif change == "competing":
        board["requests"].append({"status": "running", "v4_token": "other"})
    elif change == "early":
        row["done_at"] = "2000-01-01T00:00:00+00:00"
    elif change == "future":
        row["done_at"] = "2999-01-01T00:00:00+00:00"
    elif change == "invalid":
        row["done_at"] = "unknown"
    elif change == "hold":
        rig.stop.touch()
    elif change == "marker":
        rig.marker.unlink()
        rig.marker.write_bytes((cycle.desk / "owner").read_bytes())
    rt.replace(rig.board, board)
    with pytest.raises(rt.Blocked):
        Cycle.release_collector(cycle, token)
    assert rt.read(rig.board) == board
    assert rig.marker.exists() and not (cycle.desk / "released-marker").exists()


def test_file_guards(tmp_path):
    p = tmp_path / "document"
    pin = rt.write(p, {"total": 2})
    assert pin == rt.write(p, {"total": 2})
    assert rt.read(p, pin)["total"] == 2
    with pytest.raises(rt.Blocked):
        rt.write(p, b"abc", previous="wrong")
    p.write_bytes(b'{"a":1,"a":2}')
    with pytest.raises(rt.Blocked):
        rt.read(p)
    link = tmp_path / "link"
    link.symlink_to(p)
    with pytest.raises(rt.Blocked):
        rt.read(link)
    with rt.locked(p), pytest.raises(BlockingIOError), rt.locked(p):
        pytest.fail("concurrent worker")
