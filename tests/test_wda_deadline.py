"""Active V4 guard tests. Only fake serial descriptors and loopback HTTP are used."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from threading import Barrier, Event, Thread
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "ops"))
import wda_foreground as wda
import collect_timed_pico_capture as capture


class Trips(Event):
    def __init__(self):
        super().__init__()
        self.at = []

    def set(self):
        self.at.append(time.monotonic())
        super().set()


@pytest.mark.parametrize("elapsed,expired", [(1.999, False), (2.0, True), (2.001, True)])
def test_expiry_and_disarm_share_the_same_boundary(elapsed, expired):
    now = [0.]
    unsafe = Trips()
    watch = wda.PlaybackDeadline(Event(), unsafe, lambda: now[0])
    watch.start()
    watch.begin(0.)
    now[0] = elapsed
    watch.stop()
    # A response after the bounded join cannot change a published stop.
    assert watch.result(reader_joined=False) == ("guard-read-failed" if expired else None)
    assert watch.finish("guard-read-timeout")
    assert watch.result(reader_joined=True) == ("guard-read-failed" if expired else None)
    assert len(unsafe.at) == int(expired)
    with pytest.raises(RuntimeError, match="retired"):
        watch.begin(elapsed)
    with pytest.raises(RuntimeError, match="retired"):
        watch.check_connected()


def test_reader_cannot_clear_an_expired_deadline_before_watchdog_runs():
    now, unsafe = [0.], Trips()
    watch = wda.PlaybackDeadline(Event(), unsafe, lambda: now[0])
    watch.begin(0.)
    now[0] = 2.
    # Hold back the deadline thread until the reader gets the lock.
    assert watch.finish(None)
    watch.start()
    watch.stop()
    assert watch.result(True) == "guard-read-failed"
    assert len(unsafe.at) == 1


def test_concurrent_guard_timeout_and_disarm_latch_once():
    for _ in range(12):
        now = [0.]
        unsafe = Trips()
        watch = wda.PlaybackDeadline(Event(), unsafe, lambda: now[0])
        watch.start()
        watch.begin(0.)
        now[0] = 2.
        gate = Barrier(2)
        def finish():
            gate.wait(timeout=2)
            watch.finish("guard-read-timeout")
        worker = Thread(target=finish)
        worker.start()
        gate.wait(timeout=2)
        watch.stop()
        worker.join(2)
        assert not worker.is_alive()
        assert watch.result(reader_joined=True) == "guard-read-timeout"
        assert len(unsafe.at) == 1


def test_deadline_rearms_for_each_get_and_ignores_a_late_helper_switch():
    now = [0.]
    unsafe = Trips()
    watch = wda.PlaybackDeadline(Event(), unsafe, lambda: now[0])
    watch.start()
    for _ in range(300):
        watch.begin(now[0])
        now[0] += .25
        assert not watch.finish(None)
        now[0] += .5
    watch.begin(now[0])
    watch.stop()
    assert watch.finish("other-foreground")
    assert watch.result(reader_joined=True) is None and not unsafe.is_set()


def test_retiring_a_guard_does_not_block_on_watchdog_exit():
    release, exited, unsafe = Event(), Event(), Trips()

    class DelayedExit(wda.PlaybackDeadline):
        def _watch(self):
            release.wait(4)
            super()._watch()
            exited.set()

    watch = DelayedExit(Event(), unsafe)
    watch.start()
    try:
        with pytest.raises(RuntimeError, match="still active"):
            watch.result(True)
        watch.begin(time.monotonic())
        watch.stop()
        assert watch.result(True) is None
        assert not exited.is_set()
    finally:
        release.set()
    assert exited.wait(1) and not unsafe.is_set()


@pytest.mark.parametrize("reason", [None, "other-foreground", "guard-read-failed", "guard-read-timeout"])
def test_expiry_cannot_authorize_recovery_from_an_unknown_or_bad_reply(reason):
    now, unsafe = [0.], Trips()
    watch = wda.PlaybackDeadline(Event(), unsafe, lambda: now[0])
    watch.start()
    watch.begin(0.)
    now[0] = 2.1
    watch.stop()
    assert watch.finish(reason)
    assert watch.result(True) == (reason or "guard-read-failed")
    assert len(unsafe.at) == 1


def test_player_retires_guard_before_the_helper_switch(tmp_path, monkeypatch):
    entered, switched, unsafe = Event(), Event(), Trips()

    def read(self, url, *, timeout):
        entered.set()
        assert switched.wait(3)
        return {"value": {"bundleId": "helper"}}

    def playback(port, *, after_disarm, **kw):
        assert entered.wait(3)
        after_disarm()
        return {"status": "passed", "timed_receipt_check": {"matched": True}}

    monkeypatch.setenv("TRUESKATE_V4_GAME_RETURN", "1")
    monkeypatch.delenv("TRUESKATE_WDA_FOREGROUND_TAKE", raising=False)
    monkeypatch.setattr(wda.V4PollTiming, "request", read)
    port = SimpleNamespace(reset_input_buffer=lambda: None)
    monkeypatch.setattr(capture, "board_port", lambda _: nullcontext(port))
    monkeypatch.setattr(capture.sched.timed, "physical_step", lambda *a, **kw: 5000)
    monkeypatch.setattr(capture, "play", playback)
    args = SimpleNamespace(out=tmp_path, pause_file=tmp_path / "PAUSE")
    capture.run_player(args, dict(gestures=[], duration_ms=4000, board_phase_us=0),
                       "unused", unsafe, after_disarm=switched.set)
    assert not unsafe.is_set()
    summary = json.loads((tmp_path / "events.jsonl").read_text())
    assert summary["event"] == "foreground-read-counts" and summary["polls"] == 1


def test_unknown_timeout_is_not_silent_socket_evidence(monkeypatch, tmp_path):
    def fail(*a, **kw):
        raise TimeoutError
    timing = wda.V4PollTiming()
    monkeypatch.setattr(timing, "request", fail)
    assert capture.motion_guard_failure(tmp_path / "pause", "http://localhost:8100", None, None,
                                        timing=timing) == "guard-read-failed"


@pytest.mark.parametrize("disarm", [True, False])
def test_no_get_when_disarm_or_deadline_wins_during_connect(monkeypatch, tmp_path, disarm):
    now = [0.]
    clock = SimpleNamespace(monotonic=lambda: now[0])
    monkeypatch.setattr(capture, "time", clock)
    unsafe, sent = Trips(), []
    watch = wda.PlaybackDeadline(Event(), unsafe, clock.monotonic)
    timing = wda.V4PollTiming(watch)

    def connect(conn):
        conn.sock = SimpleNamespace(sendall=sent.append, close=lambda: None)
        if disarm:
            watch.stop()
        else:
            now[0] = 2.

    monkeypatch.setattr(wda.HTTPConnection, "connect", connect)
    watch.start()
    try:
        reason = capture.motion_guard_failure(tmp_path / "pause", "http://localhost:8100",
                                              None, None, timing=timing)
        assert watch.finish(reason)
    finally:
        watch.stop()
    assert watch.result(True) == (None if disarm else "guard-read-failed")
    assert len(unsafe.at) == int(not disarm)
    assert not sent


def test_guard_does_not_wait_for_dribbling_reply(monkeypatch, tmp_path):
    # Hold the end of a valid body until cancellation. The intermediate byte
    # prevents a two-second socket timeout from standing in for the deadline.
    sent, released, requests = Event(), Event(), []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = json.dumps({"value": {"bundleId": capture.GAME}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:1])
            time.sleep(1.)
            self.wfile.write(body[1:2])
            sent.set()
            if released.wait(4):
                self.wfile.write(body[2:])

        def log_message(self, *args):
            pass

    unsafe = Trips()
    log = tmp_path / "events.jsonl"
    def playback(port, **kw):
        try:
            assert sent.wait(4) and unsafe.wait(3)
            assert not log.exists()
            port.fileno()
        finally:
            released.set()

    monkeypatch.setenv("TRUESKATE_V4_GAME_RETURN", "1")
    monkeypatch.delenv("TRUESKATE_WDA_FOREGROUND_TAKE", raising=False)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    port = SimpleNamespace(reset_input_buffer=lambda: None)
    monkeypatch.setattr(capture, "board_port", lambda _: nullcontext(port))
    monkeypatch.setattr(capture.sched.timed, "physical_step", lambda *a, **kw: 5000)
    monkeypatch.setattr(capture, "play", playback)
    args = SimpleNamespace(out=tmp_path, pause_file=tmp_path / "PAUSE")
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, args=(.01,), daemon=True)
        worker.start()
        try:
            with pytest.raises(RuntimeError, match="lost helper foreground"):
                capture.run_player(args, dict(gestures=[], duration_ms=4000, board_phase_us=0),
                                   f"http://127.0.0.1:{server.server_port}", unsafe)
        finally:
            server.shutdown()
            worker.join(2)
    stop, stats = map(json.loads, log.read_text().splitlines())
    start, end = stats["poll_host_monotonic_s"][0]
    assert stop["reason"] == "guard-read-timeout"
    assert requests == [wda.PATH] and len(unsafe.at) == 1
    assert start + 2 <= unsafe.at[0] < end <= stop["host_s"]
    assert stats["completed"] == 0


def test_silent_or_partial_timeout_on_real_socket(monkeypatch, tmp_path):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    def check(data):
        release = Event()
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.wfile.write(data)
                release.wait(5)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.serve_forever, args=(.01,), daemon=True)
            worker.start()
            try:
                timing = wda.V4PollTiming()
                reason = capture.motion_guard_failure(tmp_path / "pause",
                    f"http://127.0.0.1:{server.server_port}", None, None, timing=timing)
                sent, first = timing.stats()["poll_socket_host_monotonic_s"][0]
                assert sent is not None and (first is not None) == bool(data)
                counters = timing.stats()["poll_tcp_counters"][0]
                if counters is not None:
                    assert (counters[3] > 0) == bool(data)
                return reason
            finally:
                release.set()
                server.shutdown()
                worker.join(2)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(check, [b"", b"HT", b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\n{"]))
    assert results == ["guard-read-timeout", "guard-read-failed", "guard-read-failed"]
