"""Use the real HTTP handlers with a fake socket and a synthetic clock."""
from io import BytesIO
import json
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_identity_sample as fc
import wda_foreground as wda
from v4_runtime import Blocked

A = "/wda/activeAppInfo"
B = "/wda/activeAppIdentity"
URL = "http://127.0.0.1:8100"


def wire(monkeypatch, *, on_call=None, delay=.125, request_limit=fc.POLL_COUNT,
         pause=False, stuck=False):
    sent, guards = [], []
    now = 0.

    def clock():
        return now

    def sleep(duration):
        nonlocal now
        assert duration == .5
        now += duration

    def guard():
        guards.append(clock())
        if pause and len(guards) == 4:
            raise RuntimeError("pause")

    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(wda, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(fc, "time", SimpleNamespace(monotonic=clock, sleep=sleep))

    class Sock:
        def sendall(self, raw):
            method, path, _ = raw.split(b"\r\n", 1)[0].decode().split()
            assert method == "GET" and path in (A, B)
            assert b"Connection: close" in raw
            sent.append(path)
            value = {"bundleId": fc.GAME}
            if path == A:
                value.update(pid=987654321, name="private", processArguments={"env": {"private": "private"}})
            else:
                value.update(schema_version=1, resolve_s=.06, bundle_id_s=.001)
            payload = {"value": value, "sessionId": None}
            code = 200
            if on_call is not None:
                alternate = on_call(len(sent), payload)
                if alternate:
                    code, payload = alternate
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.reply = (
                f"HTTP/1.1 {code} X\r\nConnection: close\r\nLocation: /foreign\r\n"
                f"Content-Length: {len(body)}\r\n\r\n"
            ).encode() + body

        def recv(self, n, flags):
            nonlocal now
            assert n == 1 and flags == wda.MSG_PEEK
            if stuck and len(sent) == 2:
                # The independent timer must still interrupt a blocked read.
                time.sleep(4.)
                raise AssertionError("timer did not interrupt")
            now += delay
            return self.reply[:1]

        def makefile(self, mode):
            assert mode == "rb"
            return BytesIO(self.reply)

        def close(self):
            pass

    def connect(conn):
        assert conn.timeout == 2 and conn.host == "127.0.0.1" and conn.port == 8100
        conn.sock = Sock()

    monkeypatch.setattr(wda.HTTPConnection, "connect", connect)
    result = fc.compare(URL, guard, request_limit=request_limit)
    text = json.dumps(result, allow_nan=False)
    assert not any(x in text for x in ("private", "bundleId", "987654321", fc.GAME, "127.0.0.1"))
    assert result["polls"] == len(sent) == len(result["identity_phone_s"])
    return result, sent, guards


def test_both_routes_use_identical_fresh_wire_and_lease_checks(monkeypatch):
    result, sent, guards = wire(monkeypatch)
    assert sent == ([A, B, B, A] * 63)[:250]
    assert len(guards) == 500 and guards[:4] == [0., .5, .625, 1.125]
    assert result["game"] and result["completed"] == 250 and result["complete"]
    assert result["methods"] == (["foreground", "identity", "identity", "foreground"] * 63)[:250]
    assert result["identity_phone_s"] == ([None, [.06, .001], [.06, .001], None] * 63)[:250]
    assert result["poll_host_monotonic_s"][:2] == [[.5, .625], [1.125, 1.25]]
    assert result["poll_socket_host_monotonic_s"][:2] == [[.5, .625], [1.125, 1.25]]


def test_caps_and_hold(monkeypatch):
    result, sent, _ = wire(monkeypatch, delay=1.5)
    assert not result["complete"] and result["stop"] == "time-limit" and len(sent) < 250
    assert result["elapsed_s"] < 180 and result["poll_host_monotonic_s"][-1][-1] < 180
    result, sent, _ = wire(monkeypatch, request_limit=239)
    assert result["complete"] and len(sent) == 239
    result, sent, _ = wire(monkeypatch, delay=2.)
    assert result["stop"] == "timeout" and not result["complete"] and sent == [A]
    with pytest.raises(RuntimeError, match="pause"):
        wire(monkeypatch, pause=True)


@pytest.mark.parametrize("index,app", [(1, "private-runner"), (2, "private-other"), (3, ""), (4, "private-other")])
def test_reject_unexpected_game_at_any_position(monkeypatch, index, app):
    def change(i, d):
        if i == index:
            d["value"]["bundleId"] = app

    result, sent, _ = wire(monkeypatch, on_call=change)
    assert len(sent) == index and result["stop"] == "foreground-changed-or-unexpected"
    assert not result["game"] and not result["complete"] and result["identity_phone_s"][-1] is None


@pytest.mark.parametrize("bad", [
    {"schema_version": True}, {"schema_version": 1.0}, {"schema_version": 2},
    {"resolve_s": float("nan")}, {"resolve_s": float("inf")}, {"resolve_s": True},
    {"resolve_s": "0.1"}, {"resolve_s": -.1}, {"resolve_s": None},
    {"resolve_s": .12, "bundle_id_s": .01}, {"bundle_id_s": -1}, {"bundle_id_s": False},
    {"metadata": "private"}, "missing", "session", "duplicate", "redirect", "truncated",
])
def test_identity_errors_end_at_first_read_without_metadata(monkeypatch, bad):
    def alter(i, d):
        if i != 2:
            return
        if bad == "missing":
            d["value"].pop("bundle_id_s")
        elif bad == "session":
            d["sessionId"] = "private-session"
        elif bad == "duplicate":
            return 200, json.dumps(d).replace('"resolve_s":', '"resolve_s": 0.01,"resolve_s":').encode()
        elif bad == "redirect":
            return 302, d
        elif bad == "truncated":
            return 200, b'{"value":'
        else:
            d["value"].update(bad)

    result, sent, _ = wire(monkeypatch, on_call=alter)
    assert sent == [A, B] and result["completed"] == 1
    assert result["identity_phone_s"] == [None, None]
    assert not result["complete"] and result["stop"] in ("read-failed", "invalid-timing")


def test_signal_interrupts_blocked_identity_request(monkeypatch):
    original = signal.getsignal(signal.SIGALRM)
    started = time.monotonic()
    result, sent, _ = wire(monkeypatch, stuck=True)
    assert time.monotonic() - started < 3.5
    assert result["stop"] == "timeout" and result["completed"] == 1 and sent == [A, B]
    assert signal.getsignal(signal.SIGALRM) == original
    assert signal.getitimer(signal.ITIMER_REAL) == (0., 0.)


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, 251])
def test_invalid_budget_cannot_start(limit):
    with pytest.raises(Blocked):
        fc.compare(URL, lambda: None, request_limit=limit)
