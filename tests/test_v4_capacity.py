"""Offline preflight for setup retries, lease markers and interrupted restores."""

import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_preflight
import v4_runtime as rt
import v4_services
import v4_storage as storage
from test_v4_runtime import rig
from v4_capture_space import GIB, SCRATCH, TAKE
from v4_runner import Runner

__all__ = ["rig"]


def test_setup_checks_capacity_before_readiness_and_again_before_moving(rig, monkeypatch):
    package = rig.releases / "new"
    package.mkdir(parents=True)
    spec = {
        "run": "a" * 32,
        "commit": "c" * 40,
        "prior": [],
        "cycles": [{"tranche": "round4i-20261214", "limit": 73}],
        "previous_setup": {"key": "prior"},
    }
    key = rt.write(package / "campaign.json", spec)
    watch = Mock()
    watch.call.return_value = {"run": spec["run"], "closed": False, "incident": True}
    watch.phone.budget.return_value = 300
    runner = Runner(rig, package, key, spec, watch)
    runner.folder.mkdir()
    deadline = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    original = {"key": "prior", "run": spec["run"], "deadline": deadline}
    rt.write(runner.folder / "started.json", original)
    reconcile = Mock(
        return_value=dict(deadline=deadline, cycle_start=rt.utc(), released_at=rt.utc(), files={})
    )
    monkeypatch.setattr(v4_preflight, "reconcile_setup", reconcile)
    monkeypatch.setattr(v4_services, "ready", lambda *a: True)
    entry = rt.FLOOR + rt.STORAGE_RESERVE + SCRATCH + TAKE
    assert entry == 63 * GIB
    disk = SimpleNamespace(free=entry - 1)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: disk)
    with pytest.raises(rt.Blocked, match="scratch"):
        runner.readiness()
    assert not reconcile.called and not watch.mock_calls
    disk.free = entry
    result = runner.readiness()
    assert result["ready"] and result["free_gib"] == 63
    reconcile.assert_called_once_with(runner, apply=False)
    disk.free -= 1
    watch.reset_mock()
    with pytest.raises(rt.Blocked, match="scratch"):
        runner.run(resume=True)
    reconcile.assert_called_once_with(runner, apply=False)
    assert not watch.mock_calls and not rig.marker.exists()
    assert rt.read(runner.folder / "started.json") == original
    # Simulate a lost resume after publishing the new key. A released
    # capture still needs receipt reconciliation when space is low.
    rt.replace(runner.folder / "started.json", dict(original, key=key))
    with pytest.raises(rt.Blocked, match="scratch"):
        runner.run(resume=True)
    assert not watch.mock_calls
    runner.cycle.directory.mkdir()
    rt.write(runner.cycle.directory / "dispatch.json", {})
    monkeypatch.setattr(runner, "reconcile", Mock(side_effect=rt.Blocked("check receipts")))
    with pytest.raises(rt.Blocked, match="check receipts"):
        runner.run(resume=True)


def test_cross_device_marker_leaves_no_partial_booking(rig, monkeypatch):
    board = rig.board.read_bytes()
    lease = rt.Lease(rig, rig.evidence)
    original = Path.stat
    device = rig.evidence.stat().st_dev

    def device_stat(path, *args, **kwargs):
        if path == rig.marker.parent:
            return SimpleNamespace(st_dev=device + 1)
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", device_stat)
        with pytest.raises(rt.Blocked, match="same filesystem"):
            lease.acquire("collector", "capture", 15)
    assert not lease.owner_file.exists() and not lease.record.exists()
    assert not rig.marker.exists() and rig.board.read_bytes() == board
    # Once the mount is fixed, the original destination is still usable.
    lease.acquire("collector", "capture", 15)
    assert rig.marker.samefile(lease.owner_file)
    lease.release("done")


@pytest.mark.parametrize("short", ["scratch", "evidence", None])
def test_serial_restore_reserves_both_packs_and_payload_on_scratch(rig, short, monkeypatch):
    work = rig.evidence / "queue"
    (work / "receipts").mkdir(parents=True)
    scratch = rig.releases / "control"
    scratch.mkdir(parents=True)
    rt.write(work / "receipts/sample.json", dict(archive="one", index_sha256="pin"))
    rt.write(work / "training-bundle.index", b"bundle")
    index = {"files": [{"bytes": 127}], "packs": [{"bytes": 83}]}
    entry = rt.FLOOR + 256 * 2**20 + 127 + 83
    free = {
        rig.evidence: entry - (short == "evidence"),
        scratch: entry - (short == "scratch"),
    }
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free[path]))
    monkeypatch.setattr(storage, "Rig", lambda: rig)
    monkeypatch.setattr(storage.archive, "load_remote_index", lambda *a: index)
    monkeypatch.setattr(storage.archive, "identity", lambda data: "pin")
    download = Mock(return_value={"verified": True})
    deep = Mock(return_value={"checked": True})
    monkeypatch.setattr(storage.archive, "restore", download)
    monkeypatch.setattr(storage, "verified_restore", lambda *a: None)
    monkeypatch.setattr(storage.idm, "verify_restored_recording", deep)
    plan = dict(sample="sample", result_sha256="result", release_sha256="release")
    pins = dict(
        collector="c", collector_verifier_sha256="verifier", collector_release_tar_sha256="tar"
    )
    args = (work, Mock(), scratch, plan, pins)
    if short:
        with pytest.raises(rt.Blocked, match="scratch"):
            storage.serial_restore(*args)
        assert not download.called and not deep.called
    else:
        result = storage.serial_restore(*args)
        assert result["admission"] == {"checked": True}
        assert download.call_args.args[2].parent == scratch
        deep.assert_called_once_with(download.call_args.args[2], index, deep=True)
    assert not list(scratch.iterdir())
