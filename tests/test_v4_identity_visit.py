"""Exercise the real visit and its ordering. All device, OS and network I/O is fake."""

from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_foreground_check as foreground
import v4_identity_device as device
import v4_identity_trial as trial
from v4_runtime import Blocked, read, write

RECOVERY = "recover-012345abcdef"
SESSION = "11111111-2222-4333-8444-555555555555"


@pytest.fixture
def visit(tmp_path, monkeypatch):
    cfg = SimpleNamespace(runner="runner", helper="helper", phone_ip="fixture", tunnel_python="python")
    ep = ("fixture-rsd", 456)
    rig = object()
    folder, old = tmp_path / "trial", tmp_path / "original"
    for root in (folder, old):
        app = root / trial.APPS[0]
        app.mkdir(parents=True)
        write(app / app.stem, b"fixture")
    write(folder / trial.RECEIPT, dict(original=dict(test_profile="pinned"), deadline="cutoff"))
    events = []
    state = SimpleNamespace(
        events=events, folder=folder, old=old, fault=None, owner=None, running=False,
        revision=trial.REVISION, guards=0,
    )

    def guard():
        state.guards += 1
        if state.fault == "hold" and "validate" in events:
            raise Blocked("held")

    def tunnel():
        events.append("tunnel")
        if state.fault == "tunnel":
            raise Blocked("tunnel")

    @contextmanager
    def connection(target, out, *, require_wda):
        assert target is cfg and out.parent == folder and require_wda is False
        events.append("rsd")
        if state.fault == "target":
            raise Blocked("wrong RSD identity")
        try:
            yield ep
        finally:
            events.append("disconnect")

    def confirm(source, target, endpoint, out, allow):
        assert source == old and target is cfg and endpoint == ep
        assert out.parent == folder and allow is False
        events.append("profile")
        return "wrong" if state.fault == "profile" else "pinned"

    def validation(name):
        def check(machine, stage, deadline):
            assert machine is rig and stage == folder and deadline == "cutoff"
            events.append(name)
            return folder if state.fault == "changed" else old
        return check

    def idle(ip, path):
        assert ip == cfg.phone_ip
        if not state.running:
            assert path == "/status"
            if state.fault == "timeout" or (state.fault == "teardown" and "joined" in events):
                events.append("timeout")
                raise TimeoutError()
            if state.fault == "busy" or (state.fault == "appeared" and "validate" in events):
                events.append("busy")
                return dict(sessionId=None, value={"ready": True})
            events.append("refused")
            raise ConnectionRefusedError()
        value = {"/status": {"ready": True}, "/wda/locked": False, "/wda/video": None}[path]
        return dict(sessionId=state.owner, value=value)

    def installer(argv, **kwargs):
        assert events[-1] == "refused" and not state.running and state.owner is None
        assert argv[:-1] == ["python", "-m", "pymobiledevice3", "apps", "install",
                            "--rsd", ep[0], str(ep[1])]
        path = Path(argv[-1])
        assert path.name == trial.APPS[0] and path.parent in (old, folder)
        events.append("install-" + path.parent.name)
        if state.fault == "install":
            raise subprocess.SubprocessError("lost result")
        state.revision = trial.DIAG_REVISION if path.parent == folder else trial.REVISION

    class Child:
        def __init__(self, argv, **kwargs):
            assert events[-1] == "refused" and not state.running
            assert argv == ["python", "-m", "pymobiledevice3", "developer", "dvt",
                            "xcuitest", cfg.runner, "--rsd", ep[0], str(ep[1])]
            events.append("start")
            state.running = True

        def poll(self):
            return None if state.running else 0

        def terminate(self):
            assert state.running and state.owner is None
            events.append("terminate")

        def wait(self, timeout):
            assert events[-1] == "terminate"
            state.running = False
            events.append("joined")
            return 0

    def request(target, check, method, path):
        assert target is cfg and check is guard and state.running
        if method == "POST":
            assert path == "/session" and state.owner is None
            state.owner = SESSION
            value = {"sessionId": SESSION}
        elif method == "GET":
            assert path == "/session/" + SESSION + "/wda/actionTiming" and state.owner == SESSION
            revision = "0" * 40 if state.fault == "revision" else state.revision
            value = dict(schema_version=1, enabled=0, build_revision=revision)
        else:
            assert method == "DELETE" and path == "/session/" + SESSION and state.owner == SESSION
            value = state.owner = None
        events.append(method)
        return dict(sessionId=state.owner, value=value)

    def game(self, url, *, timeout):
        assert state.running and state.owner is None and url == "http://fixture:8100" + trial.PATH
        events.append("game")
        return dict(sessionId=None, value=dict(bundleId="other" if state.fault == "game" else trial.GAME))

    def compare(url, check):
        assert url == "http://fixture:8100" and check is guard
        assert state.running and state.owner is None and events[-1] == "DELETE"
        assert state.revision == trial.DIAG_REVISION
        events.append("compare")
        if state.fault == "sample":
            raise TimeoutError()
        return {"complete": True}

    monkeypatch.setattr(trial, "_tunnel", tunnel)
    monkeypatch.setattr(trial, "config", lambda r: None if state.fault == "registration" else cfg)
    monkeypatch.setattr(trial, "connection", connection)
    monkeypatch.setattr(trial, "confirm", confirm)
    monkeypatch.setattr(trial, "validate", validation("validate"))
    monkeypatch.setattr(trial, "validate_original", validation("rollback"))
    monkeypatch.setattr(trial, "compare", compare)
    monkeypatch.setattr(trial.V4PollTiming, "request", game)
    monkeypatch.setattr(trial, "idle_request", idle)
    monkeypatch.setattr(device, "idle_request", idle)
    monkeypatch.setattr(device, "_request", request)
    monkeypatch.setattr(device, "subprocess", SimpleNamespace(
        run=installer, DEVNULL=subprocess.DEVNULL, STDOUT=subprocess.STDOUT,
        SubprocessError=subprocess.SubprocessError,
    ))
    monkeypatch.setattr(foreground, "subprocess", SimpleNamespace(Popen=Child, STDOUT=subprocess.STDOUT))
    state.run = lambda step, source=None: trial._visit(
        rig, folder, cfg, old, step, guard, install_from=source,
    )
    return state


@pytest.mark.parametrize("step,source,action", [
    ("before", None, "game"), ("experiment", "folder", "compare"),
    ("restore", "old", None), (RECOVERY, None, None), (RECOVERY, "old", None),
])
def test_visit_orders_profile_refusal_installer_and_owned_runner(visit, step, source, action):
    v = visit
    path = getattr(v, source) if source else None
    live = v.run(step, path)
    assert live == dict(idle=True, revision=trial.DIAG_REVISION if step == "experiment" else trial.REVISION)
    expected = ["tunnel", "refused", "rsd", "profile"]
    if source:
        expected += ["validate" if step == "experiment" else "rollback", "refused", "install-" + path.name]
    expected += ["refused", "refused", "start", "POST", "GET", "DELETE"]
    if action:
        expected.append(action)
    assert v.events == expected + ["terminate", "joined", "disconnect", "refused"]
    assert v.guards > 0 and not v.running and v.owner is None
    if action == "compare":
        assert read(v.folder / "sample.json") == {"complete": True}
    else:
        assert not (v.folder / "sample.json").exists()


@pytest.mark.parametrize("step,source", [
    ("before", "old"), ("before", "folder"), ("experiment", None), ("experiment", "old"),
    ("restore", None), ("restore", "folder"), (RECOVERY, "folder"), ("../trial", "old"),
])
def test_visit_rejects_invalid_role_without_contact(visit, step, source):
    with pytest.raises(Blocked):
        visit.run(step, getattr(visit, source) if source else None)
    assert visit.events == []


@pytest.mark.parametrize("fault", [
    "tunnel", "registration", "busy", "timeout", "target", "profile", "changed", "hold", "appeared",
])
def test_failed_preflight_cannot_install_or_launch(visit, fault):
    visit.fault = fault
    with pytest.raises((Blocked, TimeoutError)):
        visit.run("experiment", visit.folder)
    assert not any(e.startswith("install") or e == "start" for e in visit.events)
    assert not (visit.folder / "experiment/installer.log").exists()


@pytest.mark.parametrize("step,fault", [
    ("before", "game"), ("before", "revision"), ("experiment", "revision"),
    ("experiment", "sample"), ("restore", "revision"), ("restore", "teardown"),
])
def test_after_owned_start_even_a_failed_sample_joins_and_checks_refusal(visit, step, fault):
    v = visit
    v.fault = fault
    with pytest.raises((Blocked, TimeoutError)):
        v.run(step, {"before": None, "experiment": v.folder, "restore": v.old}[step])
    assert v.events[-4:] == ["terminate", "joined", "disconnect",
                             "timeout" if fault == "teardown" else "refused"]
    assert v.events.count("POST") == v.events.count("DELETE") == 1
    assert v.events.count("compare") == int(fault == "sample")
    assert not (v.folder / "sample.json").exists()
    assert not v.running and v.owner is None


def test_unconfirmed_install_stays_logged_and_does_not_launch(visit):
    visit.fault = "install"
    with pytest.raises(Blocked):
        visit.run("experiment", visit.folder)
    assert visit.events[-3:] == ["refused", "install-trial", "disconnect"]
    assert visit.events.count("install-trial") == 1
    assert (visit.folder / "experiment/installer.log").is_file()
