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
