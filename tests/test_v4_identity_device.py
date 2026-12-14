"""Offline coverage of direct runner identity, refusal and installation."""

from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_foreground_check as fc
import v4_identity_device as device
from v4_runtime import Blocked

REV = "f" * 40
CFG = SimpleNamespace(phone_ip="fixture", tunnel_python="paired-python")
STATUS, LOCKED, VIDEO = "/status", "/wda/locked", "/wda/video"
GETS = [("GET", p) for p in (STATUS, LOCKED, VIDEO)]


@pytest.fixture
def host(monkeypatch):
    state = SimpleNamespace(
        held=False, owned=str(uuid4()).upper(), owner=None, calls=[], installs=[],
        change={}, seen=0, closed=0, clock=0.,
    )

    def guard():
        if state.held:
            raise Blocked("hold")

    def reply(index, method, path):
        if method == "POST":
            assert state.owner is None and path == "/session"
            state.owner = state.owned
            value = {"sessionId": state.owner}
        elif method == "DELETE":
            assert state.owner == state.owned and path == "/session/" + state.owned
            value = state.owner = None
        elif path == STATUS:
            value = {"ready": True}
        elif path == LOCKED:
            value = False
        elif path == VIDEO:
            value = None
        else:
            assert state.owner == state.owned
            assert path == "/session/" + state.owned + "/wda/actionTiming"
            value = dict(schema_version=1, enabled=0, build_revision=REV)
        data = dict(sessionId=state.owner, value=value)
        change = state.change.get(index)
        if isinstance(change, Exception):
            raise change
        if callable(change):
            change(data)
        response = BytesIO(change if isinstance(change, bytes) else json.dumps(data).encode())
        response.status = change if type(change) is int else 200
        return response

    class Connection:
        def __init__(self, ip, port, *, timeout):
            assert (ip, port) == ("fixture", 8100) and timeout in (2, 12)
            state.seen += 1

        def request(self, method, path, *, body=None, headers):
            assert not state.held and method in ("GET", "POST", "DELETE")
            assert headers["Connection"] == "close"
            if method == "POST":
                assert json.loads(body) == {"capabilities": {"alwaysMatch": {}}}
            else:
                assert body is None
            state.calls.append((method, path))

        def getresponse(self):
            return reply(len(state.calls), *state.calls[-1])

        def close(self):
            state.closed += 1

    def install(argv, **kwargs):
        assert not state.held
        state.installs.append((argv, kwargs))
        kwargs["stdout"].write(b"private")

    def sleep(amount):
        state.clock += amount

    state.guard = guard
    monkeypatch.setattr(device, "time", SimpleNamespace(monotonic=lambda: state.clock, sleep=sleep))
    monkeypatch.setattr(fc, "HTTPConnection", Connection)
    monkeypatch.setattr(device, "HTTPConnection", Connection)
    monkeypatch.setattr(device.subprocess, "run", install)
    yield state
    assert state.closed == state.seen


def test_empty_owned_session_rechecks_idle(host):
    assert device.verify_target(CFG, host.guard, REV) == {"revision": REV, "idle": True}
    base = "/session/" + host.owned
    assert host.calls == (
        GETS + [("POST", "/session"), ("GET", STATUS), ("GET", base + "/wda/actionTiming")]
        + GETS + [("DELETE", base)] + GETS
    )
    assert host.owner is None


@pytest.mark.parametrize("index,change", [
    (1, lambda r: r.update(sessionId="busy")),
    (1, lambda r: r.pop("sessionId")),
    (1, lambda r: r.update(value={"ready": 1})),
    (1, 302),
    (2, lambda r: r.update(value=0)),
    (3, lambda r: r.update(value={"active": True})),
    (3, lambda r: r.update(sessionId="busy")),
    (4, lambda r: r.update(sessionId="../other")),
    (4, lambda r: r["value"].update(sessionId=str(uuid4()))),
    (4, b'{"sessionId":"a","sessionId":"b","value":{}}'),
    (4, TimeoutError()),
    (5, lambda r: r.update(sessionId="busy")),
    (7, lambda r: r.update(sessionId="busy")),
    (8, lambda r: r.update(value=True)),
    (9, lambda r: r.update(sessionId="busy")),
    (9, lambda r: r.update(value={"active": True})),
    (9, TimeoutError()),
    (10, TimeoutError()),
    (10, 307),
    (10, lambda r: r.update(sessionId="busy")),
    (11, lambda r: r.update(sessionId="busy")),
    (12, lambda r: r.update(value=True)),
    (13, lambda r: r.update(value={})),
])
def test_no_unknown_write_or_retry(host, index, change):
    host.change[index] = change
    with pytest.raises((Blocked, TimeoutError)):
        device.verify_target(CFG, host.guard, REV)
    assert len(host.calls) == index
    assert sum(m == "DELETE" for m, _ in host.calls) == int(index >= 10)


@pytest.mark.parametrize("change", [
    lambda r: r["value"].update(build_revision="other"),
    lambda r: r["value"].update(enabled=1),
    lambda r: r["value"].update(enabled=0.),
    lambda r: r["value"].update(schema_version=True),
    lambda r: r["value"].pop("enabled"),
    TimeoutError(), 302,
])
def test_bad_identity_closes_only_a_proven_session(host, change):
    host.change[6] = change
    with pytest.raises((Blocked, TimeoutError)):
        device.verify_target(CFG, host.guard, REV)
    assert host.calls[6:] == GETS + [("DELETE", "/session/" + host.owned)] + GETS
    assert host.owner is None


def test_duplicate_session_creation_is_ambiguous_even_if_last_id_matches(host):
    actual = json.dumps({"sessionId": host.owned, "value": {"sessionId": host.owned}})
    host.change[4] = ('{"sessionId":null,' + actual[1:]).encode()
    with pytest.raises(Blocked, match="duplicate"):
        device.verify_target(CFG, host.guard, REV)
    assert host.calls == GETS + [("POST", "/session")]


@pytest.mark.parametrize("index", [3, 6, 9])
def test_new_hold_prevents_further_writes(host, index):
    host.change[index] = lambda _: setattr(host, "held", True)
    with pytest.raises(Blocked):
        device.verify_target(CFG, host.guard, REV)
    assert len(host.calls) == index


def test_join_may_need_a_short_wait_for_refusal(host):
    host.change[3] = ConnectionRefusedError()
    device.wait_refusal(CFG, host.guard)
    assert host.clock == 1. and host.calls == [("GET", STATUS)] * 3


@pytest.mark.parametrize("problem", [
    TimeoutError(), ConnectionResetError(), 503, lambda r: r.update(sessionId="other"),
])
def test_ambiguous_teardown_is_never_retried(host, problem):
    host.change[2] = problem
    with pytest.raises((Blocked, OSError)):
        device.wait_refusal(CFG, host.guard)
    assert len(host.calls) == 2


def test_still_running_does_not_wait_indefinitely(host):
    with pytest.raises(Blocked):
        device.wait_refusal(CFG, host.guard)
    assert 20 <= host.clock <= 25


@pytest.fixture
def app(tmp_path):
    path = tmp_path.resolve() / device.APPS[0]
    path.mkdir()
    (path / path.stem).write_bytes(b"runner")
    return path


def test_installs_runner_only_and_requires_fresh_log(host, app):
    host.change = {1: ConnectionRefusedError(), 2: ConnectionRefusedError()}
    ep = ("confirmed", 123)
    device.install(CFG, app, ep, app.parent, host.guard)
    with pytest.raises(FileExistsError):
        device.install(CFG, app, ep, app.parent, host.guard)
    (argv, options), = host.installs
    assert argv == ["paired-python", "-m", "pymobiledevice3", "apps", "install",
                    "--rsd", "confirmed", "123", str(app)]
    assert options["check"] and options["timeout"] == 100
    assert options["stdin"] == subprocess.DEVNULL and options["stderr"] == subprocess.STDOUT
    assert options["stdout"].closed and (app.parent / "installer.log").read_bytes() == b"private"
    assert not (app.parent / "installer.log").stat().st_mode & 0o077


@pytest.mark.parametrize("problem", ["helper", "alias", "running", "timeout", "hold"])
def test_no_install_without_unambiguous_refusal(host, app, problem):
    if problem == "helper":
        app = app.rename(app.parent / device.APPS[1])
    if problem == "alias":
        target = app.rename(app.parent / "other")
        app.symlink_to(target, target_is_directory=True)
    if problem == "timeout":
        host.change[1] = TimeoutError()
    host.held = problem == "hold"
    with pytest.raises((Blocked, TimeoutError)):
        device.install(CFG, app, ("confirmed", 123), app.parent, host.guard)
    assert not host.installs and not (app.parent / "installer.log").exists()


def test_uncertain_install_retains_log_and_stops(host, app, monkeypatch):
    host.change[1] = ConnectionRefusedError()

    def timed_out(*args, **kwargs):
        host.installs.append(1)
        raise subprocess.TimeoutExpired(["private"], 100)

    monkeypatch.setattr(device.subprocess, "run", timed_out)
    with pytest.raises(Blocked, match="installation not confirmed"):
        device.install(CFG, app, ("confirmed", 123), app.parent, host.guard)
    assert host.installs == [1] and (app.parent / "installer.log").exists()
