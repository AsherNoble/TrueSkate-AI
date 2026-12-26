"""No messages leave this machine. Optional integration uses an isolated local ntfy."""

import io
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib import request

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from datetime import UTC

import v4_phone as phone
import v4_runtime as rt
from v4_heartbeat import NoRedirect

RUN = "a" * 32
TAG = "round4i"


class Fake:
    def __init__(self):
        self.now = 1800000000
        self.rows = []
        self.calls = []
        self.lost = False
        self.reject = False
        self.queued = False

    def open(self, req, timeout):
        assert timeout == 7
        url = req.full_url
        self.calls.append(req.method)
        lines = []
        if req.method == "POST":
            if self.reject:
                raise TimeoutError
            headers = {k.lower(): v for k, v in req.header_items()}
            seq = headers["x-sequence-id"]
            self.rows = [
                r for r in self.rows if r["time"] <= self.now or r["sequence_id"] != seq
            ]
            row = {
                "sequence_id": seq,
                "id": str(len(self.calls)),
                "event": "message",
                "time": int(headers.get("x-delay", self.now)),
            }
            self.rows.append(row)
            if self.lost:
                self.lost = False
                raise TimeoutError
            lines = [row]
        elif req.method == "DELETE":
            self.rows = [
                r
                for r in self.rows
                if r["time"] <= self.now or not url.endswith("/" + r["sequence_id"])
            ]
        elif url.endswith("v1/account"):
            lines = [{"stats": {"messages_remaining": 250}}]
        else:
            assert "/json?poll=1" in url
            lines = [
                row
                for row in self.rows
                if "scheduled=1" in url or (not self.queued and row["time"] <= self.now)
            ]
        response = io.BytesIO(b"".join(rt.encode(item) for item in lines))
        response.status = 200
        response.url = url
        return response


@pytest.fixture
def channel(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    cfg = root / "phone.json"
    rt.write(cfg, {"topic": "loopback-only"})
    client = Fake()

    def load():
        return phone.Phone(cfg, client, root, RUN, clock=lambda: client.now)

    return load, client


def test_budget_reserves_messages_for_fleet():
    assert phone.duration(12 * 3600, 250) == 300
    assert phone.duration(24 * 3600, 250) <= 525
    for amount in (0, 1, 5, 25):
        with pytest.raises(rt.Blocked):
            phone.duration(12 * 3600, amount)


def test_scheduled_renewal_survives_lost_ack_and_cancels(channel):
    load, client = channel
    monitor = load()
    client.lost = True
    seq = monitor.arm(1, 3600, TAG, "prepare")
    for _ in range(4):
        client.now += 40
        assert load().refresh(TAG, "capture") == seq
    assert client.calls.count("POST") == 1
    client.now += 40
    load().refresh(TAG, "capture")
    assert client.calls.count("POST") == 2
    assert len(client.rows) == 1
    assert load().close() == seq
    assert not client.rows
    assert load().close() == seq
    assert client.calls.count("DELETE") == 1


def test_a_real_fault_replaces_the_delayed_notice_only_once(channel):
    load, client = channel
    seq = load().arm(5, 3600, TAG, "prepare")
    client.lost = True
    assert load().incident(TAG, "capture", "wda") == seq
    assert load().incident(TAG, "capture", "scene") == seq
    assert len(client.rows) == 1 and client.rows[0]["time"] == client.now
    assert client.calls.count("POST") == 2
    assert load().arm(6, 3600, TAG, "recover") != seq


def test_late_resume_leaves_old_delivery_alone(channel):
    load, client = channel
    seq = load().arm(1, 3600, TAG, "prepare")
    client.now += 350
    with pytest.raises(rt.Blocked):
        load().refresh(TAG, "capture")
    assert load().incident(TAG, "capture", "scene") == seq
    assert len(client.rows) == 1 and client.calls.count("POST") == 1


def test_slow_immediate_failure_cannot_mistake_a_queued_alert_for_delivery(
    channel, monkeypatch
):
    load, client = channel
    seq = load().arm(1, 3600, TAG, "prepare")
    client.now = client.rows[0]["time"] - 16
    original = client.open

    def slow(req, timeout):
        if req.method == "POST":
            client.reject = True
        if client.reject:
            client.now += 6  # Each request is still below its seven-second timeout.
        return original(req, timeout)

    with monkeypatch.context() as patch:
        patch.setattr(client, "open", slow)
        with pytest.raises(rt.Blocked, match="receipt"):
            load().incident(TAG, "capture", "wda")
    client.reject = False
    assert load().state()["status"] == "notifying" and load().pending() == 4
    with pytest.raises(rt.Blocked, match="pending"):
        load().arm(2, 3600, TAG, "recover")
    assert [row["sequence_id"] for row in client.rows] == [seq]
    assert client.calls.count("POST") == 2 and "DELETE" not in client.calls


@pytest.mark.parametrize("status", ["notifying", "expired", "sent"])
def test_rearm_waits_for_delivery_of_the_reserved_alert(channel, status):
    load, client = channel
    seq = load().arm(1, 3600, TAG, "prepare")
    fallback = client.rows[0]
    if status == "notifying":
        client.reject = True
        with pytest.raises(rt.Blocked, match="receipt"):
            load().incident(TAG, "capture", "scene")
        client.reject = False
    elif status == "sent":
        # Prior versions could mark a fallback sent before actual delivery.
        load().save(load().state(), "sent")
    else:
        client.now = fallback["time"] - 10
        with pytest.raises(rt.Blocked, match="expired"):
            load().refresh(TAG, "capture")
    prior = load().state()
    assert prior["status"] == status
    posts = client.calls.count("POST")
    assert load().incident(TAG, "capture", "scene") == seq
    with pytest.raises(rt.Blocked, match="pending"):
        load().arm(2, 3600, TAG, "recover")
    assert client.rows == [fallback]
    client.now = fallback["time"] + 1
    client.queued = True
    with pytest.raises(rt.Blocked, match="delivery"):
        load().arm(2, 3600, TAG, "recover")
    client.queued = False
    client.rows[:] = [dict(fallback, sequence_id=seq + "0")]
    with pytest.raises(rt.Blocked, match="delivery"):
        load().arm(2, 3600, TAG, "recover")
    assert load().state() == prior
    assert client.calls.count("POST") == posts and "DELETE" not in client.calls
    client.rows[:] = [fallback]
    assert load().arm(2, 3600, TAG, "recover") != seq
    assert client.rows[0] == fallback and len(client.rows) == 2
    assert client.calls.count("POST") == posts + 1


def test_unknown_phone_state_cannot_replace_a_reservation(channel):
    load, client = channel
    load().arm(1, 3600, TAG, "prepare")
    load().save(load().state(), "unknown")
    with pytest.raises(rt.Blocked, match="phone state"):
        load().arm(2, 3600, TAG, "recover")
    assert client.calls.count("POST") == 1


def test_local_close_cannot_hide_a_pending_reservation_on_resume(channel):
    load, client = channel
    seq = load().arm(1, 3600, TAG, "prepare")
    load().save(load().state(), "closed")
    with pytest.raises(rt.Blocked, match="pending"):
        load().arm(2, 3600, TAG, "recover")
    assert load().state()["sequence"] == seq and client.calls.count("POST") == 1
    client.rows.clear()
    assert load().arm(2, 3600, TAG, "recover") != seq


def test_real_server_if_configured(tmp_path, monkeypatch):
    """Run manually with a compiled ntfy server. This can only bind loopback."""
    binary = os.getenv("V4_LOCAL_NTFY")
    if not binary:
        pytest.skip("set V4_LOCAL_NTFY for the optional ntfy server trial")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = tmp_path.resolve()
    root.chmod(0o700)
    addr = f"127.0.0.1:{port}"
    url = "http://" + addr + "/"
    monkeypatch.setattr(phone, "ROOT", url)
    cfg = root / "phone.json"
    rt.write(cfg, {"topic": "isolated-local-test"})
    (root / "ntfy.yml").write_text("{}\n")
    args = [
        binary,
        "serve",
        "--config",
        str(root / "ntfy.yml"),
        "--listen-http",
        addr,
        "--base-url",
        url[:-1],
        "--auth-file",
        str(root / "auth.db"),
        "--auth-default-access",
        "read-write",
        "--visitor-message-daily-limit",
        "250",
        "--cache-file",
        str(root / "cache.db"),
    ]
    client = request.build_opener(request.ProxyHandler({}), NoRedirect())
    monitor = phone.Phone(cfg, client, root, RUN)
    with (root / "ntfy.log").open("wb") as output:
        server = subprocess.Popen(
            args,
            stdout=output,
            stderr=subprocess.STDOUT,
            cwd=root,
            env={"HOME": str(root), "PATH": "/usr/bin:/bin"},
        )
        try:
            for i in range(80):
                try:
                    if monitor.request("GET", url + "v1/health")[0]["healthy"]:
                        break
                except rt.Blocked:
                    time.sleep(0.1)
                if server.poll() is not None:
                    pytest.fail((root / "ntfy.log").read_text()[-800:])
            assert monitor.budget(12 * 3600) == 300
            seq = monitor.arm(1, 3600, TAG, "prepare")
            first = monitor.cached(seq)
            assert first["time"] > time.time() + 260
            assert not monitor.request("GET", monitor.url + "/json?poll=1")
            monitor.clock = lambda: time.time() + 203
            assert monitor.refresh(TAG, "capture") == seq
            assert monitor.cached(seq)["id"] != first["id"]
            assert monitor.close() == seq and not monitor.cached(seq)
            monitor.clock = time.time
            seq = monitor.arm(7, 3600, TAG, "prepare")
            monitor.incident(TAG, "capture", "scene")
            monitor.incident(TAG, "capture", "restore")
            delivered = monitor.cached(seq)
            assert delivered and delivered["time"] <= time.time() + 2
            rows = monitor.request("GET", monitor.url + "/json?poll=1&scheduled=1")
            assert [r["id"] for r in rows if r["event"] == "message"] == [
                delivered["id"]
            ]
            # A real local delayed delivery with no heartbeat and no client
            # running during the deadline. Keep the delay above ntfy's minimum.
            if os.getenv("V4_EXERCISE_OUTAGE") == "1":
                monkeypatch.setattr(monitor, "budget", lambda seconds: 16)
                overdue = monitor.arm(8, 180, TAG, "prepare")
                before = monitor.cached(overdue)
                assert before["time"] > time.time()
                time.sleep(20)
                until = time.monotonic() + 40
                while time.monotonic() < until:
                    records = monitor.request("GET", monitor.url + "/json?poll=1")
                    fired = [
                        m
                        for m in records
                        if m.get("sequence_id") == overdue and m["event"] == "message"
                    ]
                    if fired:
                        break
                    time.sleep(1)
                assert len(fired) == 1 and fired[0]["id"] == before["id"]
                assert monitor.incident(TAG, "capture", "interrupted") == overdue
                assert monitor.cached(overdue)["id"] == before["id"]
        finally:
            server.terminate()
            server.wait(timeout=15)


def test_stale_receipt_does_not_resend_after_provider_cache_expires(channel):
    load, client = channel
    seq = load().arm(8, 3600, TAG, "prepare")
    client.rows.clear()
    client.now += 4000
    with pytest.raises(rt.Blocked, match="expired"):
        load().refresh(TAG, "capture")
    assert load().incident(TAG, "recover", "interrupted") == seq
    assert client.calls.count("POST") == 1


@pytest.mark.parametrize("local", ["armed", "notifying", "expired", "sent"])
@pytest.mark.parametrize("condition", ["exact", "wrong-id", "unsent", "pending",
                                       "no-count", "other-run", "alarm", "no-alarm-field"])
def test_resume_after_provider_history_ages_out(channel, monkeypatch, local, condition):
    from datetime import datetime, timedelta
    from v4_heartbeat import Watch

    load, client = channel
    folder = load().path.parent
    cfg = folder / "watch.json"
    rt.write(cfg, {"key": "c" * 64, "endpoint": "https://trueskate-v4-watch.test.workers.dev"})
    rt.write(folder / "started.json", {"deadline": (datetime.now(UTC) + timedelta(hours=3)).isoformat()})
    remote = {"closed": True}

    def call(payload=None):
        if payload is not None:
            remote.update(payload, closed=False, incident=None)
        return dict(remote)

    watch = Watch(cfg, folder, RUN)
    watch.phone = load()
    monkeypatch.setattr(watch, "call", call)
    first = watch.report("start", "capture", TAG)["standby"]
    load().save(load().state(), local)
    client.now += 4000
    client.rows.clear()
    remote.update(delivered=1, next=None, incident={"id": first, "sent": True})
    if condition == "wrong-id":
        remote["incident"]["id"] += "0"
    elif condition == "unsent":
        remote["incident"]["sent"] = False
    elif condition == "no-count":
        remote["delivered"] = 0
    elif condition == "pending":
        client.rows.append({"event":"message", "sequence_id":first, "time":client.now + 120, "id":"pending"})
    elif condition == "other-run":
        remote["run"] = "b" * 32
    elif condition == "alarm":
        remote["next"] = client.now + 20
    elif condition == "no-alarm-field":
        del remote["next"]
    if condition != "exact":
        with pytest.raises(rt.Blocked):
            watch.report("start", "recover", TAG)
        assert client.calls.count("POST") == 1
        assert load().state()["sequence"] == first
        assert remote["seq"] == 1
    else:
        reply = watch.report("start", "recover", TAG)
        assert reply["seq"] == 2 and reply["event"] == "resume"
        assert reply["standby"] == "v4-" + RUN[:16] + "-2"
        assert len(client.rows) == 1 and client.rows[0]["time"] > client.now
        assert client.calls.count("POST") == 2
    assert "DELETE" not in client.calls


def test_confirmed_delivery_cannot_reuse_a_sequence(channel):
    load, client = channel
    seq = load().arm(3, 3600, TAG, "capture")
    client.rows.clear()
    with pytest.raises(rt.Blocked, match="cannot reuse"):
        load().arm(3, 3600, TAG, "recover", confirmed=seq)
    assert client.calls.count("POST") == 1


def test_watch_lost_heartbeat_shares_alert_id_and_finish_cancels(channel, monkeypatch):
    from datetime import datetime, timedelta

    from v4_heartbeat import Watch

    load, client = channel
    folder = load().path.parent
    config = folder / "watch.json"
    rt.write(
        config,
        {"key": "c" * 64, "endpoint": "https://trueskate-v4-watch.test.workers.dev"},
    )
    rt.write(
        folder / "started.json",
        {"deadline": (datetime.now(UTC) + timedelta(hours=1)).isoformat()},
    )
    remote = {"closed": True}

    def mock(payload=None):
        if payload:
            remote.update(payload, closed=payload["event"] == "finish",
                          next=None, incident=None)
        return dict(remote)

    watch = Watch(config, folder, RUN)
    watch.phone = load()
    monkeypatch.setattr(watch, "call", mock)
    sent = watch.report("start", "prepare", TAG)
    assert sent["standby"] == client.rows[0]["sequence_id"]
    assert watch.report("beat", "capture", TAG)["standby"] == sent["standby"]
    assert watch.report("blocked", "capture", TAG, "wda")["standby"] == sent["standby"]
    assert len(client.rows) == 1 and client.rows[0]["time"] == client.now
    second = watch.report("start", "recover", TAG)
    assert second["standby"] != sent["standby"] and second["event"] == "resume"
    assert watch.report("finish", "done", TAG)["closed"]
    assert len(client.rows) == 1 and client.rows[0]["sequence_id"] == sent["standby"]
    with pytest.raises(rt.Blocked):
        Watch(config, folder, RUN, probe=True).protect()


def test_remote_status_is_read_only_and_filters_other_runs(channel, monkeypatch):
    from v4_heartbeat import Watch

    load, client = channel
    folder = load().path.parent
    config = folder / "watch.json"
    rt.write(
        config,
        {"key": "c" * 64, "endpoint": "https://trueskate-v4-watch.test.workers.dev"},
    )
    watch = Watch(config, folder, RUN)
    state = {
        "run": RUN,
        "closed": False,
        "phase": "verify",
        "cycle": TAG,
        "seq": 4,
        "delivered": 1,
        "lastSeen": (client.now - 20) * 1000,
        "next": (client.now + 280) * 1000,
    }
    monkeypatch.setattr(watch, "call", lambda: state)
    monkeypatch.setattr("v4_heartbeat.time.time", lambda: client.now)
    assert "phone_in_seconds" not in watch.status()
    watch.phone = load()
    notice = {
        "event": "message",
        "sequence_id": "v4-" + RUN[:16] + "-1",
        "time": client.now + 112,
    }
    client.rows.extend(
        [
            dict(notice, sequence_id=None),
            dict(notice, sequence_id="v4-" + "b" * 16 + "-3"),
            dict(notice, time=client.now - 9),
        ]
    )
    assert watch.status()["phone_in_seconds"] is None
    client.rows.append(notice)
    assert watch.status() == {
        "closed": False,
        "cycle": TAG,
        "seq": 4,
        "phase": "verify",
        "delivered": 1,
        "age_seconds": 20,
        "alarm_in_seconds": 280,
        "incident": None,
        "phone_in_seconds": 112,
    }
    state.update(
        next=None,
        incident={"id": "private", "reason": "missed", "attempts": 1, "sent": True},
    )
    assert watch.status()["incident"] == {
        "reason": "missed",
        "attempts": 1,
        "sent": True,
    }
    client.rows.append(dict(notice, sequence_id="v4-" + RUN[:16] + "-2"))
    with pytest.raises(rt.Blocked, match="multiple pending"):
        watch.status()
    state["run"] = "b" * 32
    with pytest.raises(rt.Blocked, match="matching run"):
        watch.status()
    assert client.calls == ["GET"] * 4
    assert {p.name for p in folder.iterdir()} == {"watch.json", "phone.json"}
