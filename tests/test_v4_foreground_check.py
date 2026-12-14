"""No live XR2 or external network. Exercise the maintenance lease and client."""
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace
from urllib.error import URLError

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_foreground_check as fc
import v4_runtime as rt
from xr2_timed_paths import run_comparison

IDLE = {"/status": {"ready": True}, "/wda/locked": False, "/wda/video": None}


class Clock:
    t = 0.

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


def probe(monkeypatch, sequence, guard=lambda: None, compare_health=False):
    clock = Clock()
    client = fc.V4PollTiming()
    calls = []

    def request(url, *, timeout):
        assert timeout == 2 and url == "http://fixture:8100/wda/activeAppInfo"
        calls.append(clock.now())
        latency, app = sequence[min(len(sequence), len(calls)) - 1]
        clock.sleep(latency)
        if isinstance(app, Exception):
            raise app
        return {"value": {"bundleId": app, "secret": "not-for-logs"}}

    monkeypatch.setattr(client, "request", request)
    result = fc.sample("http://fixture:8100", "runner", guard, timing=client,
                       clock=clock.now, sleep=clock.sleep, compare_health=compare_health)
    assert "not-for-logs" not in json.dumps(result)
    assert "private-app" not in json.dumps(result)
    return result, calls


@pytest.mark.parametrize("response", [b"wrong", b"<!DOCTYPE html><html><title>Health Check</title><body><p>I-AM-ALIVE</p></body></html>"])
def test_maintenance_control_is_separate_from_screen_checks(monkeypatch, response):
    from io import BytesIO

    sent = []

    def control(self, request, timeout):
        sent.append((request.full_url, request.get_method(), timeout))
        return BytesIO(response)

    from urllib.request import OpenerDirector
    monkeypatch.setattr(OpenerDirector, "open", control)
    monkeypatch.setattr(fc, "POLL_COUNT", 8)
    result, requests = probe(monkeypatch, [(.125, fc.GAME)], compare_health=True)
    if response == b"wrong":
        assert len(sent) == len(requests) == 1
        assert result["completed"] == 1 and result["stop"] == "read-failed"
        return
    assert result["methods"] == ["foreground", "health", "health", "foreground"] * 2
    assert result["completed"] == 8 and len(requests) == 4
    assert sent == [("http://fixture:8100/health", "GET", 2)] * 4


def test_limits_and_stable_app(monkeypatch):
    for app in ("runner", fc.GAME):
        result, calls = probe(monkeypatch, [(.125, app)])
        assert result["complete"] and result["game"] == (app == fc.GAME)
        assert result["completed"] == len(calls) == 250
        assert all(b - a == .625 for a, b in zip(calls, calls[1:]))
    result, calls = probe(monkeypatch, [(1.5, fc.GAME)])
    assert not result["complete"] and result["stop"] == "time-limit"
    assert calls[-1] < 178 and result["elapsed_s"] < 180


@pytest.mark.parametrize("seconds,reply,reason", [
    (2., fc.GAME, "timeout"),
    (.1, TimeoutError(), "timeout"),
    (.1, URLError(TimeoutError()), "timeout"),
    (.1, ValueError(), "read-failed"),
    (.1, "private-app", "foreground-changed-or-unexpected"),
    (.1, "runner", "foreground-changed-or-unexpected"),
])
def test_no_retry_after_stop(monkeypatch, seconds, reply, reason):
    result, calls = probe(monkeypatch, [(.1, fc.GAME), (seconds, reply)])
    assert result["stop"] == reason and result["completed"] == 1
    assert not result["complete"] and len(calls) == 2


def test_real_timer_retires_after_failure():
    handler = signal.getsignal(signal.SIGALRM)
    with pytest.raises(TimeoutError):
        with fc.bounded(.02):
            try:
                time.sleep(.5)
            except Exception:
                pass  # Best-effort telemetry must not swallow the deadline.
    assert signal.getsignal(signal.SIGALRM) == handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


@pytest.mark.parametrize("err", [TimeoutError(), URLError(TimeoutError()), OSError()])
def test_no_launch_on_ambiguous_service(err):
    def status():
        raise err

    with pytest.raises(OSError):
        fc.allowed_launch(status)


def test_refuse_other_paths_or_foreign_session():
    with pytest.raises(rt.Blocked):
        fc.idle_request("unreachable", "/session")
    with pytest.raises(rt.Blocked):
        fc.allowed_launch(lambda: {"sessionId": "active", "value": {"ready": True}})


@pytest.mark.parametrize("case", ["refused", "healthy", "hold", "locked", "recording",
                                  "timeout", "cutoff", "changed", "failure", "ambiguous-launch"])
def test_guarded_lease_and_release(tmp_path, monkeypatch, case):
    rig = rt.Rig(tmp_path)
    rig.evidence.mkdir()
    rig.runtime.mkdir()
    (rig.runtime / "tmp").mkdir()
    monkeypatch.setattr(rig, "free", lambda: None)
    monkeypatch.setattr(rig, "idle", lambda: None)
    monkeypatch.setattr(fc, "ready", lambda *a: True)
    monkeypatch.setattr(fc, "config", lambda r: SimpleNamespace(phone_ip="fixture", runner="runner", tunnel_python="python"))
    monkeypatch.setattr(fc.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=b"state = running"))
    ops = []
    paths = []

    class Lease:
        def __init__(self, *args):
            pass

        def acquire(self, *args):
            ops.append("acquired")

        def guard(self):
            if case == "hold":
                raise rt.Blocked("operator hold")

        def release(self, note):
            ops.append("released")
            return rt.utc()

    class Child:
        def __init__(self, command, **kw):
            assert command[5:] == ["xcuitest", "runner", "--rsd", "address", "123"]
            assert case in ("refused", "ambiguous-launch") and paths == ["/status"]

        def poll(self):
            return None

        def terminate(self):
            ops.append("terminated")

        def wait(self, timeout):
            return 0

    monkeypatch.setattr(fc.subprocess, "Popen", Child)

    @contextmanager
    def connection(cfg, out, *, require_wda):
        assert require_wda is False
        ops.append("open")
        try:
            yield "address", 123
        finally:
            ops.append("closed")

    def get(ip, path):
        assert ip == "fixture" and path in IDLE
        paths.append(path)
        if case in ("refused", "ambiguous-launch") and len(paths) == 1:
            raise ConnectionRefusedError()
        if case in ("timeout", "ambiguous-launch"):
            raise TimeoutError()
        if case == "locked" and path == "/wda/locked":
            return {"value": True}
        if case == "recording" and path == "/wda/video":
            return {"value": {"active": True}}
        if case == "changed" and paths.count("/status") == 3:
            return {"value": {"ready": True}, "sessionId": "other"}
        return {"value": IDLE[path]}

    def sample(url, runner, guard, *, compare_health):
        assert not compare_health
        assert url == "http://fixture:8100" and runner == "runner"
        guard()
        ops.append("sample")
        if case == "failure":
            raise RuntimeError()
        return {"complete": True}

    monkeypatch.setattr(fc, "Lease", Lease)
    monkeypatch.setattr(fc, "idle_request", get)
    monkeypatch.setattr(fc, "sample", sample)
    monkeypatch.setattr(run_comparison, "connection", connection)
    cutoff = datetime.now(UTC) + timedelta(minutes=2 if case == "cutoff" else 20)

    def run():
        return fc.run(rig, "b" * 12, cutoff.isoformat(), "f" * 40)

    if case in ("refused", "healthy"):
        result = run()
        assert result["status_refused"] == (case == "refused")
        assert ops == ["acquired", "open", "sample", *(["terminated"] if case == "refused" else []),
                       "closed", "released"]
        with pytest.raises(FileExistsError):
            run()
        assert ops.count("acquired") == 1
    else:
        with pytest.raises((rt.Blocked, TimeoutError, RuntimeError)):
            run()
        assert not list(rig.evidence.rglob("receipt.json"))
        if case == "cutoff":
            assert not ops and not paths
        else:
            assert ops[-1] == "released"
            if case == "ambiguous-launch":
                assert ops == ["acquired", "open", "terminated", "closed", "released"]
            assert ("sample" in ops) == (case in ("changed", "failure"))
