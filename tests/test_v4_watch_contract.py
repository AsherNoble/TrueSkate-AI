"""Run the real Python Watch against the real Worker transitions, fully offline."""

import io
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_v4_phone import RUN, TAG, channel  # Also puts scripts/ops on the path.

import v4_heartbeat as heartbeat
import v4_runtime as rt
from v4_launch import launch_alerts

__all__ = ["channel"]
TOOLS = Path(__file__).resolve().parents[1] / "tools/v4-watch"
# Mirrors RigWatch.update, status and alarm, without Cloudflare storage or fetch.
HARNESS = """
import { readFileSync } from "node:fs"
const [stateURL, notifyURL] = process.argv.slice(1)
const { claim, delivered, receive, summary, tick } = await import(stateURL)
const { publish } = await import(notifyURL)
let { state, payload, now, feed } = JSON.parse(readFileSync(0, "utf8"))
const request = async (_, init) => {
  if (init.method) throw Error("the rig already owns this notice")
  return new Response(feed)
}
if (payload) state = receive(state, payload, now)  // A refusal fails the test.
else if (feed !== null) {
  state = tick(state, now)
  const next = claim(state, now)
  if (next) state = await publish("offline", next, request)
    ? delivered(next, next.incident.id) : next
}
console.log(JSON.stringify({ state, summary: summary(state) }))
"""


class Worker:
    """Answer Watch.call from the JavaScript state machine, with lossy replies."""

    def __init__(self, node, phone):
        self.node, self.phone = node, phone
        self.state, self.drop, self.accepted = None, None, []

    def run(self, payload=None, feed=None):
        data = {"state": self.state, "payload": payload, "feed": feed}
        done = subprocess.run(
            [self.node, "--input-type=module", "-e", HARNESS]
            + [(TOOLS / name).as_uri() for name in ("state.mjs", "notify.mjs")],
            input=json.dumps(data | {"now": self.phone.now * 1000}),
            capture_output=True, text=True, timeout=30, env={},
        )
        assert done.returncode == 0, done.stderr
        self.state, summary = json.loads(done.stdout).values()
        return summary

    def alarm(self):
        rows = [r for r in self.phone.rows if r["time"] <= self.phone.now]
        return self.run(feed="\n".join(map(json.dumps, rows)))

    def open(self, req, timeout):
        if self.drop == "offline" or (self.drop == "request" and req.data):
            raise TimeoutError
        payload = json.loads(req.data) if req.data else None
        assert payload is None or len(req.data) <= 768  # worker.mjs body limit
        response = io.BytesIO(json.dumps(self.run(payload)).encode())
        if payload:
            self.accepted.append(payload["event"])
            if self.drop in ("reply", "outage"):
                self.drop = "offline" if self.drop == "outage" else None
                raise TimeoutError
        response.status, response.url = 200, req.full_url
        return response


@pytest.fixture
def monitor(channel, monkeypatch):
    if not (node := shutil.which("node")):
        pytest.skip("Node required for the offline Worker contract")
    phone, client = channel
    folder, worker = phone().path.parent, Worker(node, client)
    url = "https://trueskate-v4-watch.test.workers.dev"
    rt.write(folder / "watch.json", {"key": "c" * 64, "endpoint": url})
    deadline = datetime.fromtimestamp(client.now + 3600, UTC)
    rt.write(folder / "started.json", {"deadline": deadline.isoformat()})
    clock = SimpleNamespace(time=lambda: client.now, time_ns=lambda: client.now * 10**9)
    monkeypatch.setattr(heartbeat, "time", clock)

    def report(*args):
        watch = heartbeat.Watch(folder / "watch.json", folder, RUN)
        watch.client, watch.phone = worker, phone()
        return watch.report(*args)

    report("start", "capture", TAG)
    return report, worker, phone, client


def test_bootstrap_recognizes_worker_and_phone_receipts(monitor):
    report, worker, phone, client = monitor
    folder = phone().path.parent

    def check(status, previous):
        return launch_alerts(
            lambda stem: rt.read(folder / (stem + ".json")), RUN, status, previous, client.now
        )

    assert check("running", 0)
    prior = worker.state["seq"]
    assert not check("running", prior)
    report("blocked", "capture", TAG, "wda")
    assert not check("running", prior)
    prior = worker.state["seq"]
    report("start", "recover", TAG)
    assert check("running", prior)
    report("finish", "done", TAG)
    assert not check("running", prior)
    assert check("finished", worker.state["seq"])


def test_lost_finish_ack_then_lost_cleanup_reply(monitor, monkeypatch):
    report, worker, phone, client = monitor
    worker.drop, send = "outage", client.open
    with pytest.raises(TimeoutError):
        report("finish", "done", TAG)
    closed, worker.drop = worker.state, None
    assert closed["closed"] and phone().pending() > 0
    def lost_delete(req, timeout):
        response = send(req, timeout)
        if req.method == "DELETE":
            raise TimeoutError
        return response

    monkeypatch.setattr(client, "open", lost_delete)
    with pytest.raises(rt.Blocked, match="DELETE"):
        report("finish", "done", TAG)
    assert phone().state()["status"] == "armed" and not client.rows
    assert report("finish", "done", TAG)["closed"]
    assert phone().state()["status"] == "closed" and client.calls.count("DELETE") == 1
    client.now += 400
    assert worker.alarm()["incident"] is None
    assert worker.state == closed and worker.accepted == ["start", "finish"]


@pytest.mark.parametrize("first", ["missed", "blocked"])
def test_overlapping_stop_shares_one_id_until_recovery(monitor, first):
    report, worker, phone, client = monitor
    old, expires = worker.state["last"]["standby"], client.now + 300
    if first == "blocked":  # The phone hears the stop, but the Worker does not.
        client.now, worker.drop = client.now + 200, "request"
        with pytest.raises(TimeoutError):
            report("blocked", "capture", TAG, "wda")
    client.now, worker.drop = expires, None
    missed = worker.alarm()["incident"]
    assert (missed["id"], missed["reason"], missed["sent"]) == (old, "missed", True)
    stop = report("blocked", "capture", TAG, "wda")
    assert stop["incident"] == missed and stop["delivered"] == 1
    assert [row["sequence_id"] for row in client.rows] == [old]
    client.now, worker.drop = client.now + 20, "reply"
    ack = report("start", "recover", TAG)
    new = worker.state["last"]["standby"]
    assert new == f"v4-{RUN[:16]}-{ack['seq']}" != old
    assert ack["incident"] is None and phone().pending() == 300
    client.now += 300
    assert worker.alarm()["incident"]["id"] == new and worker.state["delivered"] == 2
    assert [row["sequence_id"] for row in client.rows] == [old, new]
    assert report("finish", "done", TAG)["closed"] and "DELETE" not in client.calls
    assert worker.accepted == ["start", "blocked", "resume", "finish"]
