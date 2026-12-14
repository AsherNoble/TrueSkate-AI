from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    r = rt.Rig(tmp_path)
    for folder in (r.marker.parent, r.board.parent, r.evidence):
        folder.mkdir(parents=True)
    note = {"until": "free"}
    row = {"status": "scheduled", "exclusive": False, "need": "reviewed"}
    monkeypatch.setattr(rt, "REVIEWED_BOARD", tuple(rt.digest(rt.encode(x)) for x in (row, note)))
    rt.write(r.board, dict(now=note, requests=[row]))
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


@pytest.mark.parametrize("status", ["pending", "scheduled", "granted", "running", "approved", "other"])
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
    with rt.locked(p):
        with pytest.raises(BlockingIOError):
            with rt.locked(p):
                pytest.fail("concurrent worker")
