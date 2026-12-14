"""Synthetic WDA replies, including TCP closure immediately after a good read."""
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Event, Thread
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import collect_timed_pico_capture as capture
import wda_foreground as wda


@pytest.fixture
def endpoint():
    responses, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            requests.append((self.client_address[1], self.path, self.headers.get("Cache-Control")))
            response = responses.pop(0)
            body = response.get("body", json.dumps({"value": {"bundleId": capture.GAME}}).encode())
            self.send_response(response.get("code", 200))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body) + response.get("extra", 0)))
            self.send_header("Connection", response.get("connection", "keep-alive"))
            self.end_headers()
            self.wfile.write(body)
            if response.get("drop"):
                self.close_connection = True

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("localhost", 0), Handler) as server:
        host = "http://localhost:" + str(server.server_port)
        worker = Thread(target=server.serve_forever, args=(.01,), daemon=True)
        worker.start()
        try:
            yield host, responses, requests
        finally:
            server.shutdown()
            worker.join(timeout=2)
            assert not worker.is_alive()


def test_each_poll_checks_new_body_and_stops_on_changed_app(endpoint, tmp_path):
    host, responses, requests = endpoint
    responses.extend([{}, {}, {"body": b'{"value":{"bundleId":"other"}}'}])
    client = wda.ForegroundReader(host)
    try:
        checks = [capture.motion_guard_failure(tmp_path / "pause", host, None, None, reader=client)
                  for _ in range(3)]
        assert checks == [None, None, "other-foreground"]
        assert len(requests) == 3 and len({r[0] for r in requests}) == 1
        assert all(path == wda.PATH and "no-store" in cache for _, path, cache in requests)
        assert client.stats()["connections"] == 1 and client.stats()["completed"] == 3
    finally:
        client.close()
    with pytest.raises(ValueError):
        client.read(host + wda.PATH, timeout=2)


def test_explicit_close_means_new_connection_on_next_poll(endpoint):
    host, responses, requests = endpoint
    responses.extend([{"connection":"close"}, {}])
    client = wda.ForegroundReader(host)
    try:
        for _ in range(2):
            assert client.read(host + wda.PATH, timeout=2)["value"]["bundleId"] == capture.GAME
        assert len(requests) == client.stats()["connections"] == 2
    finally:
        client.close()


@pytest.mark.parametrize("bad", [
    {"code": 302, "connection": "close"}, {"code": 503, "connection": "close"}, {"body": b"{"}, {"body": b"{}"},
    {"body": b'{"value":{"bundleId":42}}'}, {"extra": 3, "drop": True},
])
def test_no_retry_or_fallback_on_invalid_response(endpoint, tmp_path, bad):
    host, responses, requests = endpoint
    responses.extend([{}, bad, {}])
    client = wda.ForegroundReader(host)
    try:
        assert capture.motion_guard_failure(tmp_path / "pause", host, None, None, reader=client) is None
        assert capture.motion_guard_failure(tmp_path / "pause", host, None, None, reader=client) == "guard-read-failed"
        with pytest.raises(ValueError):
            client.read(host + wda.PATH, timeout=2)
        assert len(requests) == 2 and len(responses) == 1
    finally:
        client.close()


def test_unannounced_eof_fails_without_reconnecting(endpoint, tmp_path):
    host, responses, requests = endpoint
    responses.extend([{"drop": True}, {}])
    client = wda.ForegroundReader(host)
    try:
        assert capture.motion_guard_failure(tmp_path / "pause", host, None, None, reader=client) is None
        assert capture.motion_guard_failure(tmp_path / "pause", host, None, None, reader=client) == "guard-read-failed"
        assert client.stats()["connections"] == 1 and len(requests) == 1
    finally:
        client.close()


def test_no_read_on_pause_worker_failure_or_wrong_target(endpoint, tmp_path):
    host, _, requests = endpoint
    client = wda.ForegroundReader(host)
    pause = tmp_path / "pause"
    try:
        with pytest.raises(ValueError):
            client.read(host + "/wda/tap", timeout=2)
        with pytest.raises(ValueError):
            client.read(host + wda.PATH, timeout=3)
        assert capture.motion_guard_failure(pause, host, [SimpleNamespace(exitcode=1)], None,
                                            reader=client) == "screenshot-worker-failed"
        assert capture.motion_guard_failure(pause, host, None, SimpleNamespace(poll=lambda: 1),
                                            reader=client) == "frame-witness-stopped"
        pause.touch()
        assert capture.motion_guard_failure(pause, host, None, None, reader=client) == "operator-pause"
        assert requests == []
    finally:
        client.close()


def test_late_success_fails_explicitly(monkeypatch, tmp_path):
    class Response:
        status = 200
        def read(self):
            return json.dumps({"value":{"bundleId":capture.GAME}}).encode()
    class Socket:
        sock = None
        def request(self, *args, **kwargs):
            pass
        def getresponse(self):
            return nullcontext(Response())
        def close(self):
            pass
    ticks = iter((1, 3.001))
    monkeypatch.setattr(wda, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(wda, "HTTPConnection", lambda host, port, timeout: Socket())
    host = "http://localhost:8100"
    client = wda.ForegroundReader(host)
    assert capture.motion_guard_failure(tmp_path / "pause", host, None, None, reader=client) == "guard-read-timeout"
    assert client.completed == 0 and client.polls == 1


@pytest.mark.parametrize("host", ["phone", "https://localhost:8111", "http://localhost", "http://localhost:8000/",
                                  "http://name@localhost:8100", "http://localhost:8100?bad", "http://localhost:0"])
def test_only_direct_origin_with_port(host):
    with pytest.raises(ValueError):
        wda.ForegroundReader(host)


def test_offline_player_cancels_before_logging(monkeypatch, tmp_path, endpoint):
    host, responses, requests = endpoint
    responses.extend([{"body": b'{"value":{"bundleId":"hidden-app-id"}}'}, {}])
    monkeypatch.setenv("TRUESKATE_WDA_FOREGROUND_TAKE", tmp_path.name)
    port = SimpleNamespace(reset_input_buffer=lambda: None)
    unsafe = Event()
    monkeypatch.setattr(capture, "board_port", lambda args: nullcontext(port))
    monkeypatch.setattr(capture.sched.timed, "physical_step", lambda *a, **kw: 5000)
    def playback(port, **kwargs):
        assert unsafe.wait(4)
        assert not (tmp_path / "events.jsonl").exists()
        raise RuntimeError("synthetic playback cancelled")
    monkeypatch.setattr(capture, "play", playback)
    args = SimpleNamespace(out=tmp_path, pause_file=tmp_path / "pause")
    with pytest.raises(RuntimeError, match="synthetic playback"):
        capture.run_player(args, dict(gestures=[], duration_ms=2000, board_phase_us=0), host, unsafe)
    assert len(requests) == 1
    raw = (tmp_path / "events.jsonl").read_text()
    assert "hidden-app-id" not in raw and "localhost" not in raw
    event, stats = map(json.loads, raw.splitlines())
    assert event["reason"] == "other-foreground"
    assert stats["event"] == "foreground-read-counts" and stats["polls"] == stats["connections"] == 1


@pytest.mark.parametrize("selection", ["not-this-take", "*", ""])
def test_wrong_take_keeps_original_guard(monkeypatch, tmp_path, selection):
    monkeypatch.setenv("TRUESKATE_WDA_FOREGROUND_TAKE", selection)
    port = SimpleNamespace(reset_input_buffer=lambda: None)
    unsafe = Event()
    calls = []
    monkeypatch.setattr(capture, "board_port", lambda args: nullcontext(port))
    monkeypatch.setattr(capture.sched.timed, "physical_step", lambda *a, **kw: 5000)

    def original(url, timeout):
        calls.append((url,timeout))
        raise TimeoutError

    def playback(port, **kwargs):
        assert unsafe.wait(3)
        raise RuntimeError("synthetic cancellation")

    monkeypatch.setattr(capture, "play", playback)
    monkeypatch.setattr(capture, "http", original)
    args = SimpleNamespace(out=tmp_path, pause_file=tmp_path / "pause")
    with pytest.raises(RuntimeError, match="synthetic cancellation"):
        capture.run_player(args, dict(gestures=[], duration_ms=2000, board_phase_us=0), "phone", unsafe)
    assert calls == [("phone" + wda.PATH, 2)]
    assert json.loads((tmp_path / "events.jsonl").read_text())["reason"] == "guard-read-timeout"


def test_foreground_timing_windows_are_bounded_and_private(monkeypatch):
    host = "http://local.invalid:8801"
    starts = []
    ticks = iter(t for i in range(361) for t in (float(i), i + .125))
    class Socket:
        sock = None
        def request(self, *args, **kwargs):
            self.sock = object()
            starts.append(1)
        def getresponse(self):
            return nullcontext(SimpleNamespace(status=200, read=lambda: b'{"value":{"bundleId":"private-app"}}'))
        def close(self):
            pass
    monkeypatch.setattr(wda, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(wda, "HTTPConnection", lambda *a, **kw: Socket())
    client = wda.ForegroundReader(host, retain_times=True)
    for _ in range(361):
        client.read(host + wda.PATH, timeout=2)
    assert "poll_host_monotonic_s" not in client.stats()
    client.close()
    stats = client.stats()
    assert next(ticks, None) is None and len(starts) == stats["polls"] == 361
    windows = stats["poll_host_monotonic_s"]
    assert len(windows) == 360 and stats["omitted_poll_times"] == 1
    assert windows[0] == [0., .125] and windows[-1] == [359., 359.125]
    assert "private-app" not in json.dumps(stats) and "local.invalid" not in json.dumps(stats)


def test_foreground_timing_no_second_read_on_failure(monkeypatch):
    ticks = iter([123.])
    def fail(*a, **kw):
        raise TimeoutError
    socket = SimpleNamespace(sock=None, request=fail, close=lambda: None)
    monkeypatch.setattr(wda, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(wda, "HTTPConnection", lambda *a, **kw: socket)
    host = "http://local.invalid:8801"
    client = wda.ForegroundReader(host, retain_times=True)
    with pytest.raises(TimeoutError):
        client.read(host + wda.PATH, timeout=2)
    with pytest.raises(ValueError):
        client.read(host + wda.PATH, timeout=2)
    client.close()
    assert client.stats()["poll_host_monotonic_s"] == [[123., None]]
    assert client.completed == 0 and client.polls == 1


def test_foreground_timing_requires_both_exact_names(monkeypatch):
    class Selected(Exception):
        pass
    choices = []
    def reader(*a, **kwargs):
        choices.append(kwargs.get("retain_times", False))
        raise Selected
    def no_board(*a, **kwargs):
        choices.append(None)
        raise Selected
    monkeypatch.setattr(wda, "ForegroundReader", reader)
    monkeypatch.setattr(capture, "board_port", no_board)
    args = SimpleNamespace(out=Path("take-001"))
    for first, second, expected in [
        ("take-001", "take-001", True),
        ("take-001", "take-002", False),
        ("take-001", "*", False),
        ("take-001", "", False),
        ("take-002", "take-001", None),
        ("", "take-001", None),
    ]:
        monkeypatch.setenv("TRUESKATE_WDA_FOREGROUND_TAKE", first)
        monkeypatch.setenv("TRUESKATE_WDA_FOREGROUND_TIMING_TAKE", second)
        with pytest.raises(Selected):
            capture.run_player(args, {}, "unused", Event())
        assert choices.pop() is expected
