"""The pre-take Wi-Fi link check holds a take while copies from XR2 are slow."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts/ops")]

from v4_device import link  # noqa: E402

FAST = {"bytes": 4_000_000, "up_s": 0.8, "down_s": 0.75, "up_mbps": 5.0, "down_mbps": 5.33}
SLOW = dict(FAST, down_s=2.2, down_mbps=1.82)


class Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def run(results, room=lambda pause: True):
    clock = Clock()
    seen = iter(results)
    records = []
    try:
        row = link.wait_for_link(lambda: dict(next(seen)), records.append, room,
                                 clock=clock, sleep=clock.sleep)
    except RuntimeError as error:
        return error, records, clock
    return row, records, clock


def test_a_fast_link_passes_at_once():
    row, records, clock = run([FAST])
    assert row["down_mbps"] == 5.33 and clock.sleeps == []
    assert [r["status"] for r in records] == ["ok"]


def test_one_slow_copy_is_retried_at_once_then_paused():
    row, records, clock = run([SLOW, SLOW, FAST])
    assert row["down_mbps"] == 5.33
    assert clock.sleeps == [0, link.PAUSE_S]
    assert records[-1]["status"] == "ok" and len(records[-1]["measurements"]) == 3


def test_a_link_that_stays_slow_stops_after_the_wait_budget():
    error, records, clock = run([SLOW] * 100)
    assert isinstance(error, RuntimeError) and str(error).startswith(link.MARKER)
    assert "1.82 MB/s" in str(error)
    assert sum(clock.sleeps) <= link.MAX_WAIT_S
    assert records[-1]["status"] == "slow" and "gave_up_after_s" in records[-1]


def test_a_failed_copy_never_passes():
    error, records, _ = run([{"error": "connection reset"}] * 100)
    assert isinstance(error, RuntimeError) and "copy failed" in str(error)


def test_no_wait_beyond_the_last_whole_take():
    # Room for one immediate retry only; the first real pause would leave no whole take.
    error, records, clock = run([SLOW] * 100, room=lambda need: need < link.PAUSE_S + link.PROBE_TIMEOUT_S)
    assert isinstance(error, RuntimeError) and clock.sleeps == [0]


def test_probe_parses_its_copy_and_reports_failures():
    def fake(stdout="", returncode=0, stderr="", raises=False):
        def run(cmd, **kw):
            assert cmd[1].endswith("xr2_link_probe.py") and cmd[-1] == str(link.PROBE_BYTES)
            if raises:
                raise subprocess.TimeoutExpired(cmd, kw["timeout"])
            return SimpleNamespace(stdout=stdout, returncode=returncode, stderr=stderr)
        return run

    good = json.dumps({"bytes": 4_000_000, "up_s": 0.8, "down_s": 0.5})
    row = link.probe("py", ("addr", 1), run=fake(good))
    assert row["down_mbps"] == 8.0 and row["up_mbps"] == 5.0 and link.passes(row)
    assert not link.passes(link.probe("py", ("addr", 1), run=fake("", 1, "boom\nreset")))
    assert link.probe("py", ("addr", 1), run=fake(raises=True))["error"].startswith("copy took")
    assert link.PROBE.is_file()
    # A result line that is not the JSON row, lacks a field or took no time is a
    # failed copy that reopens the tunnel, never a crash or a pass.
    for stdout in (good + "\nwarning: late log line", '{"bytes": 4000000, "up_s": 0.8}',
                   json.dumps({"bytes": 4_000_000, "up_s": 0.8, "down_s": 0.0}), "[1, 2]"):
        row = link.probe("py", ("addr", 1), run=fake(stdout))
        assert row["error"].startswith("unreadable copy result") and not link.passes(row)


def test_slow_link_stop_gets_its_own_alert(tmp_path):
    from v4_cycle import stop_reason
    from v4_phone import DETAILS
    from v4_runner import report_failure
    from v4_runtime import write

    rid = "recursive-v2-3m155-100001"
    cap = tmp_path / "captures"
    (cap / rid).mkdir(parents=True)
    batch = tmp_path / "batch-01/restore-transaction/tunnel-batch-002"
    batch.mkdir(parents=True)
    book = {"manifest_sha256": write(tmp_path / "manifest.json", {"recordings": [{"id": rid}]})}
    (batch / "link-check.json").write_text(json.dumps({"status": "slow", "gave_up_after_s": 600}))
    why = stop_reason(cap, {"stage": "verify-stop"}, book)
    assert why == "Wi-Fi link to XR2 stayed slow"
    assert "rejoin" in DETAILS[report_failure("capture", why)][why]
    # A batch that went on to record is judged by its take, not by an earlier wait.
    (batch / "result.json").write_text("{}")
    assert stop_reason(cap, {"stage": "verify-stop"}, book) != why


def open_linked(results, room=lambda pause: True):
    """Run linked() with fake tunnels; each copy result names the tunnel it used."""
    from contextlib import contextmanager

    clock = Clock()
    seen = iter(results)
    opened, closed, records = [], [], []

    @contextmanager
    def tunnel(opening):
        opened.append(opening)
        try:
            yield ("addr", opening)
        finally:
            closed.append(opening)

    def measure(endpoint):
        return dict(next(seen), endpoint=endpoint)

    try:
        with link.linked(tunnel, measure, records.append, room,
                         clock=clock, sleep=clock.sleep) as endpoint:
            assert closed == opened[:-1]  # only the passing tunnel stays open
            result = endpoint
    except RuntimeError as error:
        result = error
    return result, opened, closed, records, clock


LOST = {"error": "OSError: [Errno 65] No route to host"}


def test_a_failed_copy_opens_a_new_tunnel():
    endpoint, opened, closed, records, clock = open_linked([LOST, FAST])
    assert endpoint == ("addr", 2) and opened == closed == [1, 2]
    rows = records[-1]["measurements"]
    assert [r["opening"] for r in rows] == [1, 2] and records[-1]["status"] == "ok"
    assert clock.sleeps == [0]


def test_a_slow_copy_keeps_its_tunnel():
    endpoint, opened, *_ = open_linked([SLOW, FAST])
    assert endpoint == ("addr", 1) and opened == [1]


def test_tunnels_are_bounded_and_share_one_wait_budget():
    error, opened, closed, records, clock = open_linked([LOST] * 100)
    assert isinstance(error, RuntimeError) and str(error).startswith(link.MARKER)
    assert opened == closed == [1, 2, 3]
    assert sum(clock.sleeps) <= link.MAX_WAIT_S and "gave_up_after_s" in records[-1]
    assert {r["opening"] for r in records[-1]["measurements"]} == {1, 2, 3}


def test_no_new_tunnel_once_a_whole_take_no_longer_fits():
    error, opened, *_ = open_linked([LOST] * 10, room=lambda need: False)
    assert isinstance(error, RuntimeError) and opened == [1]


def open_failing(results, fails, room=lambda pause: True):
    """linked() whose tunnels in `fails` raise as they open."""
    from contextlib import contextmanager

    clock = Clock()
    seen = iter(results)
    opened, records = [], []

    @contextmanager
    def tunnel(opening):
        opened.append(opening)
        if opening in fails:
            raise subprocess.CalledProcessError(1, ["verify"])
        yield ("addr", opening)

    try:
        with link.linked(tunnel, lambda endpoint: dict(next(seen)), records.append, room,
                         clock=clock, sleep=clock.sleep) as endpoint:
            result = endpoint
    except Exception as error:  # noqa: BLE001 - the test inspects what escaped
        result = error
    return result, opened, records, clock


def test_a_failed_reopen_counts_as_a_failed_copy():
    endpoint, opened, records, clock = open_failing([LOST, FAST], {2})
    assert endpoint == ("addr", 3) and opened == [1, 2, 3]
    failed = records[-1]["measurements"][1]
    assert failed["opening"] == 2 and failed["error"] == "tunnel reopen failed: CalledProcessError"
    assert link.PAUSE_S in clock.sleeps and records[-1]["status"] == "ok"


def test_a_failed_last_reopen_ends_with_the_link_alert():
    # The reviewed link-stop closure reads this marker, a slow status and a give-up time.
    error, opened, records, _ = open_failing([LOST, LOST], {3})
    assert isinstance(error, RuntimeError) and str(error).startswith(link.MARKER + ": ")
    assert isinstance(error.__cause__, subprocess.CalledProcessError) and opened == [1, 2, 3]
    assert records[-1]["status"] == "slow" and "gave_up_after_s" in records[-1]
    assert all("error" in r for r in records[-1]["measurements"])


def test_a_failed_reopen_past_the_last_whole_take_ends_at_once():
    rooms = iter([True, False])
    error, opened, records, clock = open_failing([LOST], {2}, room=lambda need: next(rooms))
    assert isinstance(error, RuntimeError) and opened == [1, 2] and link.PAUSE_S not in clock.sleeps


def test_the_batch_first_connection_failure_is_not_a_link_stop():
    error, opened, records, _ = open_failing([], {1})
    assert isinstance(error, subprocess.CalledProcessError) and opened == [1] and records == []
