"""Exercise the V4 heartbeat protocol with an offline Worker and phone feed."""

from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import pytest

from test_v4_phone import RUN, TAG, channel

import v4_heartbeat as heartbeat
import v4_phone
import v4_runtime as rt

__all__ = ["channel"]


class Worker:
    """Return the summary fields available from the real Worker, without standby."""

    def __init__(self):
        self.remote = {"closed": True}
        self.accepted = []
        self.drop = None
        self.offline = False

    def __call__(self, payload=None):
        if self.offline:
            raise TimeoutError
        if payload is None:
            return self.remote.copy()
        if self.drop == "request":
            raise TimeoutError
        event = payload["event"]
        if self.accepted:
            last = self.accepted[-1]
            if payload == last:
                return self.remote.copy()
            assert not self.remote["closed"] and payload["seq"] > last["seq"]
            if event != "resume":
                assert payload["standby"] == last["standby"]
        else:
            assert event == "start"
        self.accepted.append(payload)
        delivered = self.remote.get("delivered", 0)
        self.remote = {
            **{k: payload[k] for k in ("seq", "cycle", "phase", "run")},
            "closed": event == "finish",
            "next": None if event in ("blocked", "finish") else 1,
            "delivered": delivered + int(event == "blocked"),
            "incident": (
                {"sent": True, "id": payload["standby"]} if event == "blocked" else None
            ),
        }
        if self.drop in ("reply", "outage"):
            self.offline = self.drop == "outage"
            raise TimeoutError
        return self.remote.copy()


@pytest.fixture
def monitor(channel, monkeypatch):
    phone, client = channel
    folder = phone().path.parent
    rt.write(
        folder / "started.json",
        {"deadline": (datetime.now(UTC) + timedelta(hours=8)).isoformat()},
    )
    server = Worker()
    send = client.open

    def filtered(req, timeout):
        since = parse_qs(urlsplit(req.full_url).query).get("since")
        if not since:
            return send(req, timeout)
        history = client.rows
        client.rows = [r for r in history if r["time"] >= int(since[0])]
        try:
            return send(req, timeout)
        finally:
            client.rows = history

    monkeypatch.setattr(client, "open", filtered)

    def load():
        watch = object.__new__(heartbeat.Watch)
        watch.run, watch.folder, watch.state = RUN, folder, folder / "heartbeat.json"
        watch.phone, watch.call = phone(), server
        return watch

    load().report("start", "capture", TAG)
    return load, server, client


@pytest.mark.parametrize("loss", ["request", "reply", "outage", "delete", "delete-reply"])
def test_finish_keeps_standby_until_matching_closure(monitor, monkeypatch, loss):
    load, worker, client = monitor
    original = client.open
    worker.drop = loss
    cancellations = []

    def interrupted_delete(req, timeout):
        if req.method == "DELETE":
            cancellations.append(worker.remote["closed"])
            if loss == "delete":
                raise TimeoutError
            if loss == "delete-reply":
                original(req, timeout)
                raise TimeoutError
        return original(req, timeout)

    with monkeypatch.context() as patch:
        patch.setattr(client, "open", interrupted_delete)
        if loss == "reply":
            assert load().report("finish", "done", TAG)["closed"]
        else:
            with pytest.raises((rt.Blocked, TimeoutError)):
                load().report("finish", "done", TAG)
            if loss != "delete-reply":
                assert load().phone.pending() > 0
                assert "DELETE" not in client.calls
    assert all(cancellations)
    worker.drop, worker.offline = None, False
    ack = load().report("finish", "done", TAG)
    assert ack["closed"] and rt.read(load().folder / "heartbeat-ack.json") == ack
    assert load().phone.state()["status"] == "closed" and not client.rows
    assert [event["event"] for event in worker.accepted] == ["start", "finish"]
    assert client.calls.count("DELETE") == 1


@pytest.mark.parametrize("late", [False, True])
def test_finish_retry_after_late_commit_or_worker_replay_expiry(monitor, late):
    load, worker, client = monitor
    worker.drop = "request"
    with pytest.raises(rt.Blocked):
        load().report("finish", "done", TAG)
    sent = rt.read(load().state)
    worker.drop = None
    retry = load()
    if late:
        def delayed(payload=None):
            response = worker(payload)
            if payload is None:
                worker(sent)  # Accepted between the status read and retry.
            return response

        retry.call = delayed
    else:
        rt.replace(retry.state, dict(sent, sent=sent["sent"] - 95_000))
    ack = retry.report("finish", "done", TAG)
    assert ack["closed"] and ack["seq"] == sent["seq"] + int(not late)
    assert len(worker.accepted) == 2 and client.calls.count("DELETE") == 1


def test_finish_cannot_claim_cleanup_for_an_overdue_queued_notice(monitor):
    load, worker, client = monitor
    client.now += 350
    client.queued = True
    with pytest.raises(rt.Blocked, match="queued"):
        load().report("finish", "done", TAG)
    assert worker.remote["closed"] and load().phone.state()["status"] == "armed"
    client.queued = False
    assert load().report("finish", "done", TAG)["closed"]
    assert load().phone.state()["status"] == "closed"
    assert client.calls.count("POST") == 1 and "DELETE" not in client.calls


@pytest.mark.parametrize("wrong", ["run", "seq", "phase", "cycle", "next"])
def test_unrelated_closed_summary_cannot_cancel_a_notice(monitor, wrong):
    load, worker, client = monitor
    worker.drop = "outage"
    with pytest.raises(TimeoutError):
        load().report("finish", "done", TAG)
    worker.offline = False
    worker.remote[wrong] = 123
    with pytest.raises(rt.Blocked):
        load().report("finish", "done", TAG)
    assert load().phone.pending() > 0 and "DELETE" not in client.calls


@pytest.mark.parametrize("cut", ["phone-receipt", "intent", "request"])
@pytest.mark.parametrize("age", ["fresh", "older-than-feed", "gone"])
def test_recover_only_the_exact_unregistered_resume(
    monitor, monkeypatch, cut, age
):
    load, worker, client = monitor
    load().report("blocked", "capture", TAG, "wda")
    worker.drop = "request" if cut == "request" else None

    def interrupted_write(path, data):
        if (cut == "phone-receipt" and data.get("status") == "armed") or (
            cut == "intent" and data.get("event") == "resume"
        ):
            raise OSError("interrupted local write")
        return rt.replace(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(heartbeat, "replace", interrupted_write)
        patch.setattr(v4_phone, "replace", interrupted_write)
        with pytest.raises((rt.Blocked, OSError)):
            load().report("start", "recover", TAG)
    worker.drop = None
    old = load().phone.state()["sequence"]
    assert old == client.rows[-1]["sequence_id"] != worker.remote["incident"]["id"]
    posts = client.calls.count("POST")
    if age != "fresh":
        client.now += 2500
        assert load().phone.cached(old) is None
    if age == "gone":
        client.rows[-1]["sequence_id"] = old + "0"
        with pytest.raises(rt.Blocked):
            load().report("start", "recover", TAG)
        assert client.calls.count("POST") == posts and len(worker.accepted) == 2
        return
    report = load().report("start", "recover", TAG)
    new = worker.accepted[-1]["standby"]
    assert report["seq"] > int(old.rsplit("-", 1)[1])
    assert (new == old) == (age == "fresh")
    assert client.calls.count("POST") == posts + int(age != "fresh")
    assert load().phone.pending() > 0 and "DELETE" not in client.calls
    assert [p["event"] for p in worker.accepted] == ["start", "blocked", "resume"]
