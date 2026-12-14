"""Synthetic WDA replies, including TCP closure immediately after a good read."""
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import struct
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
            if "headers" in response:
                response["headers"].update(self.headers)
            body = response.get("body", json.dumps({"value": {"bundleId": capture.GAME}}).encode())
            self.send_response(response.get("code", 200))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body) + response.get("extra", 0)))
            self.send_header("Connection", response.get("connection", "keep-alive"))
            if "location" in response:
                self.send_header("Location", response["location"])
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


def test_v4_urllib_gets_keep_fresh_sockets_and_never_follow_redirects(endpoint, tmp_path):
    host, responses, requests = endpoint
    headers = {}
    redirect = {"code": 302, "location": "/elsewhere", "connection": "close", "body": b""}
    responses.extend([{"headers": headers}, {}, redirect, {}])
    timing = wda.V4PollTiming()
    reasons = [capture.motion_guard_failure(tmp_path / "pause", host, None, None, timing=timing)
               for _ in range(3)]
    assert reasons == [None, None, "guard-read-failed"]
    assert len({port for port, _, _ in requests}) == len(requests) == 3
    assert all(path == wda.PATH and cache is None for _, path, cache in requests)
    assert headers["Connection"] == "close"
    assert headers["Content-Type"] == "application/json"
    stats = timing.stats()
    assert stats["polls"] == 3 and stats["completed"] == 2
    for (start, end), (connected, headers_at, body), (sent, first) in zip(
        stats["poll_host_monotonic_s"], stats["poll_http_host_monotonic_s"],
        stats["poll_socket_host_monotonic_s"], strict=True
    ):
        assert start <= connected <= sent <= first <= headers_at
        if end is not None:
            assert headers_at <= body <= end
    assert stats["poll_http_host_monotonic_s"][-1][-1] is None
    assert stats["poll_host_monotonic_s"][-1][-1] is None
    assert host not in json.dumps(stats) and capture.GAME not in json.dumps(stats)
    assert len(stats["poll_tcp_counters"]) == 3
    for counters in stats["poll_tcp_counters"]:
        if counters is not None:
            assert len(counters) == 5 and counters[3] > 0


@pytest.mark.parametrize("failure,reason,steps", [
    ("connect", "guard-read-timeout", [None, None, None]),
    ("silent", "guard-read-timeout", [.125, None, None]),
    ("empty", "guard-read-failed", [.125, None, None]),
    ("headers", "guard-read-failed", [.125, None, None]),
    ("body", "guard-read-failed", [.125, 1., None]),
    ("truncated", "guard-read-failed", [.125, 1., None]),
    ("late", "guard-read-timeout", [.125, 1., 2.25]),
    ("wrong", "other-foreground", [.125, 1., 2.25]),
    ("malformed", "guard-read-failed", [.125, 1., 2.25]),
    ("ontime", None, [.125, 1., 2.]),
])
def test_v4_urllib_substeps_and_original_deadline(tmp_path, monkeypatch, failure, reason, steps):
    now = [0.]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(wda, "time", clock)
    monkeypatch.setattr(capture, "time", clock)
    body = json.dumps({"value": {"bundleId": "other" if failure == "wrong" else capture.GAME}}).encode()
    if failure == "malformed":
        body = b"{"
    length = len(body) + int(failure == "truncated")
    response = f"HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n".encode() + body
    connections, sends, peeks, samples = [], [], [], []

    class Stream(BytesIO):
        def readline(self, *args):
            if failure == "headers":
                raise TimeoutError
            now[0] = 1.
            return super().readline(*args)

        def read(self, *args):
            if failure == "body":
                raise TimeoutError
            now[0] = 2. if failure == "ontime" else 2.25
            return super().read(*args)

    def peek(n, flags):
        assert n == 1 and flags == wda.MSG_PEEK
        peeks.append(n)
        now[0] = .4
        if failure == "silent":
            raise TimeoutError
        return b"" if failure == "empty" else response[:1]

    def unavailable(sock):
        samples.append(1)
        raise TimeoutError("diagnostic unavailable")

    def send(data):
        sends.append(data)
        now[0] = .25

    def connect(conn):
        connections.append(conn.timeout)
        if failure == "connect":
            raise TimeoutError
        now[0] = .125
        conn.sock = SimpleNamespace(sendall=send, recv=peek, makefile=lambda mode: Stream(response),
                                    close=lambda: None)

    monkeypatch.setattr(wda, "_tcp_counters", unavailable)
    monkeypatch.setattr(wda.HTTPConnection, "connect", connect)
    timing = wda.V4PollTiming()
    assert capture.motion_guard_failure(tmp_path / "pause", "http://localhost:8100", None, None,
                                        timing=timing) == reason
    assert connections == [2] and len(sends) == int(failure != "connect")
    assert len(peeks) == len(sends) == len(samples)
    stats = timing.stats()
    assert stats["poll_socket_host_monotonic_s"] == [[
        None if failure == "connect" else .25,
        None if failure in ("connect", "silent", "empty") else .4,
    ]]
    assert stats["poll_tcp_counters"] == [None]
    assert stats["poll_http_host_monotonic_s"] == [steps]
    assert stats["poll_host_monotonic_s"] == [[0., None if failure == "malformed" else steps[2]]]
    assert stats["completed"] == int(reason is None)


def test_v4_stage_clock_failure_cannot_change_the_guard(tmp_path, endpoint, monkeypatch):
    host, responses, requests = endpoint
    responses.extend([{}, {"body": b'{"value":{"bundleId":"other"}}'}, {}])
    ticks = iter([0., .1, 1., 3.1, 4., 6.1])
    monkeypatch.setattr(capture, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    def broken():
        raise TimeoutError("diagnostic clock unavailable")
    monkeypatch.setattr(wda, "time", SimpleNamespace(monotonic=broken))
    timing = wda.V4PollTiming()
    checks = [capture.motion_guard_failure(tmp_path / "pause", host, None, None, timing=timing)
              for _ in range(3)]
    assert checks == [None, "other-foreground", "guard-read-timeout"]
    assert len(requests) == 3
    assert timing.stats()["poll_http_host_monotonic_s"] == [[None] * 3] * 3
    assert timing.stats()["poll_socket_host_monotonic_s"] == [[None, None]] * 3


def test_v4_stage_rows_are_bounded_with_the_parent_windows():
    timing = wda.V4PollTiming()
    for i in range(361):
        timing.begin(i)
        timing._mark(0)
        timing._socket_step(0)
    stats = timing.stats()
    assert len(stats["poll_http_host_monotonic_s"]) == len(stats["poll_host_monotonic_s"]) == 360
    assert len(stats["poll_tcp_counters"]) == len(stats["poll_socket_host_monotonic_s"]) == 360
    assert stats["omitted_poll_times"] == 1
    assert "poll_http_host_monotonic_s" not in timing.stats(include_times=False)
    assert "poll_socket_host_monotonic_s" not in timing.stats(include_times=False)
    assert "poll_tcp_counters" not in timing.stats(include_times=False)


@pytest.mark.parametrize("platform,kind", [
    ("darwin", "valid"), ("linux", "valid"), ("darwin", "short"),
    ("linux", "short"), ("freebsd", "unknown"), ("darwin", "missing"),
])
def test_v4_portable_tcp_counters(monkeypatch, platform, kind):
    calls = []
    options = SimpleNamespace(IPPROTO_TCP=6, TCP_CONNECTION_INFO=262, TCP_INFO=11)
    if kind == "missing":
        del options.TCP_CONNECTION_INFO
    monkeypatch.setattr(wda, "socket", options)
    monkeypatch.setattr(wda, "sys", SimpleNamespace(platform=platform))

    def getsockopt(level, opt, size):
        calls.append((level, opt, size))
        data = bytearray(size)
        if platform == "darwin":
            struct.pack_into("=I", data, 32, 120)
            struct.pack_into("=Q", data, 72, 119)
            struct.pack_into("=Q", data, 88, 2**33)
            struct.pack_into("=Q", data, 104, 2)
        else:
            struct.pack_into("=I", data, 24, 3)
            struct.pack_into("=I", data, 100, 2)
            struct.pack_into("=Q", data, 128, 2**33)
            struct.pack_into("=Q", data, 208, 119)
        return bytes(data if kind == "valid" else data[:-1])

    timing = wda.V4PollTiming()
    timing.begin(1.)
    timing._socket_step(1, SimpleNamespace(getsockopt=getsockopt))
    if kind in ("missing", "unknown"):
        assert not calls
    else:
        assert calls == ([(6, 262, 112)] if platform == "darwin" else [(6, 11, 216)])
    row = timing.stats()["poll_tcp_counters"][0]
    if kind != "valid":
        assert row is None
    else:
        assert row == ([120, None] if platform == "darwin" else [None, 3]) + [119, 2**33, 2]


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
    timing = wda.V4PollTiming()
    timing._opener = None
    with pytest.raises(ValueError):
        timing.request(host + wda.PATH, timeout=2)
    with pytest.raises(ValueError):
        timing.request("http://localhost:8100" + wda.PATH, timeout=3)


@pytest.mark.parametrize("mode", ["persistent", "v4", "v4-log-error"])
def test_offline_player_cancels_before_logging(monkeypatch, tmp_path, endpoint, mode):
    host, responses, requests = endpoint
    responses.extend([{"body": b'{"value":{"bundleId":"hidden-app-id"}}'}, {}])
    if mode == "persistent":
        monkeypatch.setenv("TRUESKATE_WDA_FOREGROUND_TAKE", tmp_path.name)
    else:
        monkeypatch.delenv("TRUESKATE_WDA_FOREGROUND_TAKE", raising=False)
        monkeypatch.setenv("TRUESKATE_V4_GAME_RETURN", "1")
    if mode == "v4-log-error":
        def unavailable(self):
            raise ValueError("failed diagnostic")
        monkeypatch.setattr(wda.V4PollTiming, "stats", unavailable)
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
    event, *reports = map(json.loads, raw.splitlines())
    assert event["reason"] == "other-foreground"
    if mode == "v4-log-error":
        assert not reports
        return
    stats, = reports
    assert stats["event"] == "foreground-read-counts" and stats["polls"] == 1
    if mode == "persistent":
        assert stats["connections"] == 1
        assert "poll_http_host_monotonic_s" not in stats
    else:
        assert all(t is not None for t in stats["poll_http_host_monotonic_s"][0])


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
