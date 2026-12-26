"""Exercise the motion guard and real urllib handlers over synthetic sockets."""
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import collect_timed_pico_capture as capture
import v4_identity_reader as identity
import wda_foreground as wda


SESSION = "ABCD1234-5678-4321-A000-000000000001"
ORIGIN = "http://127.0.0.1:8100"


@pytest.fixture
def wire(monkeypatch, tmp_path):
    now = [0.]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    for module in (wda, identity, capture):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setenv("http_proxy", "http://127.0.0.2:8080")
    monkeypatch.setenv("no_proxy", "")
    state = SimpleNamespace(
        connects=[], sent=[], peeks=[], code=200, failure=None, delay=.25, raw=None,
        payload=dict(sessionId=SESSION, value=dict(
            bundleId=capture.GAME, schema_version=1, resolve_s=.025, bundle_id_s=.001,
        )),
    )
    done, unsafe = Event(), Event()
    deadline = wda.PlaybackDeadline(done, unsafe, clock.monotonic)
    state.deadline, state.unsafe = deadline, unsafe
    state.reader = identity.IdentityTiming(deadline, SESSION)

    class Stream(BytesIO):
        def readline(self, *args):
            if state.failure == "headers":
                raise TimeoutError
            return super().readline(*args)

        def read(self, *args):
            if state.failure == "body":
                raise TimeoutError
            now[0] += state.delay
            return super().read(*args)

    def file(mode):
        assert mode == "rb"
        body = state.raw if state.raw is not None else json.dumps(state.payload).encode()
        length = len(body) + int(state.failure == "truncated")
        return Stream((
            f"HTTP/1.1 {state.code} X\r\nConnection: close\r\nLocation: /other\r\n"
            f"Content-Length: {length}\r\n\r\n"
        ).encode() + body)

    def peek(n, flags):
        state.peeks.append((n, flags))
        if state.failure == "silent":
            raise TimeoutError
        return b"" if state.failure == "empty" else b"H"

    def connect(conn):
        state.connects.append((conn.host, conn.port, conn.timeout))
        if state.failure == "connect":
            raise TimeoutError
        if state.failure == "late-connect":
            now[0] += 2
        if state.failure == "disarm":
            deadline.stop()
        conn.sock = SimpleNamespace(sendall=state.sent.append, recv=peek, makefile=file,
                                    close=lambda: None)

    monkeypatch.setattr(wda.HTTPConnection, "connect", connect)

    def poll(origin=ORIGIN):
        reason = capture.motion_guard_failure(tmp_path / "pause", origin, None, None,
                                              timing=state.reader)
        deadline.finish(reason)
        return reason

    state.poll = poll
    deadline.start()
    try:
        yield state
    finally:
        deadline.stop()
        deadline.result(True)
        summary = json.dumps(state.reader.stats(), allow_nan=False)
        for private in (SESSION, ORIGIN, "127.0.0.1", capture.GAME, "private"):
            assert private not in summary


def test_fresh_single_get_with_session_and_numeric_stats(wire):
    assert isinstance(wire.reader, wda.V4PollTiming)
    assert wire.poll() is None and wire.poll() is None
    assert not wire.unsafe.is_set()
    assert wire.connects == [("127.0.0.1", 8100, 2)] * 2
    assert wire.peeks == [(1, wda.MSG_PEEK)] * 2
    assert len(wire.sent) == 2
    for request in wire.sent:
        assert request.startswith(b"GET /wda/activeAppIdentity HTTP/1.1\r\n")
        assert b"Connection: close" in request and b"Content-Type: application/json" in request
        assert SESSION.encode() not in request
    stats = wire.reader.stats()
    assert stats["completed"] == stats["polls"] == 2
    assert stats["identity_phone_s"] == [[.025, .001]] * 2
    assert stats["poll_host_monotonic_s"] == [[0, .25], [.25, .5]]
    assert stats["poll_http_host_monotonic_s"] == [[0, 0, .25], [.25, .25, .5]]
    assert "identity_phone_s" not in wire.reader.stats(include_times=False)
    wire.payload["value"]["bundleId"] = "private"
    assert wire.poll() == "other-foreground" and wire.unsafe.is_set()


@pytest.mark.parametrize("invalid", [
    {"resolve_s": float("nan")}, {"bundle_id_s": float("inf")}, {"bundle_id_s": -.01},
    {"resolve_s": True}, {"bundle_id_s": None}, {"resolve_s": "0.01"},
    {"resolve_s": .25}, {"bundleId": None}, {"bundleId": " "}, {"bundleId": []},
    {"schema_version": 1.0}, {"schema_version": True}, {"schema_version": 2}, {"extra": 1},
    "missing", "outer", "session", "null", "duplicate-session", "duplicate-app",
    "malformed", "nonobject", "redirect", "bad-status",
])
def test_invalid_or_foreign_reply_cancels_without_retry(wire, invalid):
    if isinstance(invalid, dict):
        wire.payload["value"].update(invalid)
    elif invalid == "missing":
        del wire.payload["value"]["resolve_s"]
    elif invalid == "outer":
        wire.payload["extra"] = "private"
    elif invalid in ("session", "null"):
        wire.payload["sessionId"] = SESSION.lower() if invalid == "session" else None
    elif invalid == "duplicate-session":
        wire.raw = b'{"sessionId":null,' + json.dumps(wire.payload).encode()[1:]
    elif invalid == "duplicate-app":
        wire.raw = json.dumps(wire.payload).encode().replace(
            b'"bundleId":', b'"bundleId":"private","bundleId":')
    elif invalid in ("malformed", "nonobject"):
        wire.raw = b"{" if invalid == "malformed" else b"[]"
    else:
        wire.code = 302 if invalid == "redirect" else 503
    assert wire.poll() == "guard-read-failed"
    assert wire.unsafe.is_set() and len(wire.sent) == len(wire.connects) == 1
    assert wire.reader.stats()["identity_phone_s"] == [None]


@pytest.mark.parametrize("failure", ["connect", "silent", "empty", "headers", "body", "truncated"])
def test_only_proven_silent_timeout_is_recoverable(wire, failure):
    wire.failure = failure
    expected = "guard-read-timeout" if failure in ("connect", "silent") else "guard-read-failed"
    assert wire.poll() == expected and wire.unsafe.is_set()
    assert len(wire.connects) == 1 and len(wire.sent) == int(failure != "connect")
    assert wire.reader.stats()["identity_phone_s"] == [None]


@pytest.mark.parametrize("delay", [2., 2.25])
def test_complete_late_reply_cannot_clear_the_deadline(wire, delay):
    wire.delay = delay
    wire.poll()
    assert wire.unsafe.is_set() and len(wire.sent) == 1


@pytest.mark.parametrize("failure", ["disarm", "late-connect"])
def test_no_get_after_disarm_or_expiry_during_connect(wire, failure):
    wire.failure = failure
    assert wire.poll() == "guard-read-failed"
    assert not wire.sent and wire.unsafe.is_set() == (failure == "late-connect")


@pytest.mark.parametrize("session", [None, 1, "", "bad", SESSION.replace("-", ""),
                                     "00000000-0000-0000-0000-000000000000"])
def test_require_pinned_session_and_armed_deadline(wire, session):
    with pytest.raises(ValueError):
        identity.IdentityTiming(wire.deadline, session)
    with pytest.raises(ValueError):
        identity.IdentityTiming(None, SESSION)


@pytest.mark.parametrize("url,timeout", [
    (ORIGIN + identity.IDENTITY_PATH, 2), (ORIGIN + wda.PATH + "?", 2),
    (ORIGIN + wda.PATH, 3), ("http://user@127.0.0.1:8100" + wda.PATH, 2),
    ("https://127.0.0.1:8100" + wda.PATH, 2), ("http://127.0.0.1:8101" + wda.PATH, 2),
    ("http://localhost:8100" + wda.PATH, 2), ("http://127.0.0.2:8100" + wda.PATH, 2),
])
def test_no_second_get_or_origin_change(wire, url, timeout):
    assert wire.poll() is None
    with pytest.raises(ValueError):
        wire.reader.request(ORIGIN + wda.PATH, timeout=2)
    wire.reader.begin(.25)
    with pytest.raises(ValueError):
        wire.reader.request(url, timeout=timeout)
    assert len(wire.sent) == 1


def test_timing_rows_cannot_outgrow_the_ordinary_record(wire):
    for _ in range(361):
        assert wire.poll() is None
    stats = wire.reader.stats()
    assert len(stats["identity_phone_s"]) == len(stats["poll_host_monotonic_s"]) == 360
    assert stats["omitted_poll_times"] == 1


@pytest.mark.parametrize("session", [SESSION, None])
def test_player_uses_the_booked_session_or_never_opens_the_board(wire, monkeypatch, tmp_path, session):
    """Through run_player: a bad session stops before the board port is opened."""
    from contextlib import nullcontext

    monkeypatch.delenv("TRUESKATE_WDA_FOREGROUND_TAKE", raising=False)
    monkeypatch.setenv("TRUESKATE_V4_GAME_RETURN", "1")
    monkeypatch.setenv("TRUESKATE_V4_IDENTITY_CHECK", "1")
    wire.payload["value"]["bundleId"] = "private"
    unsafe, opened = Event(), []
    port = SimpleNamespace(reset_input_buffer=lambda: None)
    monkeypatch.setattr(capture, "time", __import__("time"))
    monkeypatch.setattr(capture, "board_port", lambda args: opened.append(1) or nullcontext(port))
    monkeypatch.setattr(capture.sched.timed, "physical_step", lambda *a, **kw: 5000)

    def playback(port, **kwargs):
        assert unsafe.wait(4)
        raise RuntimeError("synthetic playback cancelled")

    monkeypatch.setattr(capture, "play", playback)
    args = SimpleNamespace(out=tmp_path, pause_file=tmp_path / "pause")
    plan = dict(gestures=[], duration_ms=2000, board_phase_us=0)
    if session is None:
        with pytest.raises(ValueError, match="owned WDA session"):
            capture.run_player(args, plan, ORIGIN, unsafe, session=session)
        assert not opened and not wire.sent
        return
    with pytest.raises(RuntimeError, match="synthetic playback"):
        capture.run_player(args, plan, ORIGIN, unsafe, session=session)
    assert len(wire.sent) == 1 and wire.sent[0].startswith(b"GET /wda/activeAppIdentity ")
    event = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])
    assert event["reason"] == "other-foreground"
