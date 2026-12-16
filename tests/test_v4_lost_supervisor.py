"""Release a collector lease held only because the runner left on a monitor fault."""

import json
import time

import pytest

import v4_cycle as vc
import v4_failed
import v4_release
import v4_runtime as rt
from supervise_recursive_bulk import restore_verified
from test_v4_cycle import cycle
from test_v4_runtime import rig

__all__ = ["cycle", "rig"]


def held(c, monkeypatch, *, result=None, status=None, events=None, state=None):
    """Run c0c2e6ca: four failed beats, blocked on the monitor, worker joined."""
    monkeypatch.setattr(vc, "quiet", lambda root: None)
    monkeypatch.setattr(vc, "Cycle", lambda *a: c)
    monkeypatch.setattr(v4_release, "campaign", lambda package, key: c.spec)
    lease, _ = c.acquire({"owner": c.owner, "release_commit": c.spec["commit"]}, time.time() + 3600)
    token = lease.row["v4_token"]
    batch = c.root / "batch-01"
    batch.mkdir()
    rt.write(batch / "restore.json", {"restored": True})
    rt.write(batch / "restore-clock.json", {"status": "passed", "received": 8, "armed": False})
    worker = batch / "restore-transaction/persistent-label-worker/worker-status.json"
    worker.parent.mkdir(parents=True)
    rt.write(worker, {"status": "stopped"})
    s = dict(status="blocked", stage="collect", wrapper_returncode=1,
             restoration=restore_verified(batch / "restore.json", batch / "restore-clock.json"))
    s.update(status or {})
    local = dict(token=token, safe_to_release=False, status=s, error=v4_failed.LOST,
                 handoff=None, pack_error=None, collector_release_commit=c.spec["commit"])
    local.update(result or {})
    rt.write(c.desk / "gui-started.json", {"token": token})
    rt.write(c.desk / "status.json", s)
    rt.write(c.desk / "result.json", local)
    (c.capture / "PAUSE").touch()
    folder = c.rig.evidence / ("V4-RUN-" + c.spec["run"])
    folder.mkdir(exist_ok=True)
    rt.write(folder / "state.json", {"status": "blocked", "incident": "monitor", "completed": 0, **(state or {})})
    rows = events or [
        {"event": "beat-failed"},
        {"event": "blocked", "code": "monitor"},
        {"event": "joined-worker", "returncode": 0},
    ]
    (folder / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return worker


def release(c, apply):
    return v4_failed.lost_supervisor(c.rig, c.package, "k", apply)


def test_monitor_stop_mid_capture_releases_only_when_applied(cycle, monkeypatch):
    held(cycle, monkeypatch)
    assert release(cycle, False) == {"released": False, "tranche": cycle.slug}
    assert cycle.rig.marker.exists()
    assert release(cycle, True) == {"released": True, "tranche": cycle.slug}
    assert not cycle.rig.marker.exists() and (cycle.desk / "released-marker").exists()
    assert release(cycle, True)["released"] == "earlier"
    cycle.rig.idle()


@pytest.mark.parametrize(
    "change",
    [
        dict(result=dict(error="Blocked('wrong rig marker')")),
        dict(result=dict(safe_to_release=True)),
        dict(result=dict(handoff={})),
        dict(status=dict(stage="heal")),
        dict(status=dict(wrapper_returncode=None)),
        dict(status=dict(operator_hold=True)),
        dict(state=dict(incident="capture")),
        dict(events=[{"event": "blocked", "code": "capture"}, {"event": "joined-worker"}]),
        dict(events=[{"event": "joined-worker"}, {"event": "blocked", "code": "monitor"}]),
    ],
)
def test_anything_but_that_exit_keeps_the_lease(cycle, monkeypatch, change):
    held(cycle, monkeypatch, **change)
    with pytest.raises((rt.Blocked, KeyError)):
        release(cycle, True)
    assert cycle.rig.marker.exists()


@pytest.mark.parametrize("broken", ["restore", "disarm", "worker"])
def test_restore_and_worker_are_rechecked(cycle, monkeypatch, broken):
    worker = held(cycle, monkeypatch)
    batch = cycle.root / "batch-01"
    if broken == "restore":
        rt.replace(batch / "restore.json", {"restored": False})
    elif broken == "disarm":
        rt.replace(batch / "restore-clock.json", {"status": "passed", "received": 8, "armed": True})
    else:
        rt.replace(worker, {"status": "running"})
    with pytest.raises((ValueError, rt.Blocked)):
        release(cycle, True)
    assert cycle.rig.marker.exists()
