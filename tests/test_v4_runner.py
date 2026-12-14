"""Run the real campaign sequencer through synthetic outages and restarts."""

import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runner as run
import v4_runtime as rt
from test_v4_handback import batch
from test_v4_phone import channel
from test_v4_runtime import rig

# Imported fixtures must remain visible to pytest.
__all__ = ["batch", "channel", "rig"]


class FakeWatch:
    def __init__(self, spec):
        self.spec = spec
        self.events = []
        self.state = {"closed": True}

    def report(self, event, phase, cycle, code=""):
        self.events.append((event, phase, cycle, code))
        self.state = {
            "run": self.spec["run"],
            "closed": event == "finish",
            "phase": phase,
        }

    def call(self):
        return self.state


@pytest.fixture
def env(rig, batch, monkeypatch):
    now = datetime.now(UTC)
    pkg = rig.releases / "test"
    pkg.mkdir(parents=True)
    result, gate, *_ = batch
    prior = {
        "tranche": "round4a-20261214",
        "collector": result,
        "started": (now - timedelta(hours=2)).isoformat(),
        "storage": dict(
            gate,
            tranche="round4a-20261214",
            released_at=(now - timedelta(hours=1)).isoformat(),
        ),
    }
    spec = {
        "prior": [prior],
        "cycles": [{"tranche": "round4" + k + "-20261214", "limit": 73} for k in "bc"],
        "run": "a" * 32,
        "hours": 2,
        "commit": "c" * 40,
        "prepared": now.isoformat(),
        "launch_before": (now + timedelta(minutes=15)).isoformat(),
    }
    key = rt.write(pkg / "campaign.json", spec)
    watch = FakeWatch(spec)
    counts = Counter()
    edits = {}

    def hit(op):
        counts[op] += 1
        if edits.get("crash") == op:
            edits.pop("crash")
            raise RuntimeError("simulated interruption " + op)

    class FakeCycle(run.Cycle):
        def stage(self, records):
            self.own(self.root)
            self.desk.mkdir(exist_ok=True)
            assert len(records) == 1 + self.index
            return {"plans": {"one": 1}, "target": 73}

        def gui_command(self):
            return ["dummy"]

        def collector_result(self):
            got = rt.read(self.desk / "result.json")
            self.release_collector(got["token"])
            rt.write(self.directory / "collector-result.json", got)
            hit(self.name + "-closure")
            return got

        def storage_plan(self, received):
            self.own(self.proof)
            self.own(self.control)
            return rt.write(self.control / "storage-plan.json", received)

        def storage_command(self, key, phase):
            return ["dummy"], {}

        def handback(self, received, key):
            x = rt.read(self.proof / "storage-handback.json")
            hit(self.name + "-handback")
            return x

    class Sim(run.Runner):
        def child(self, cmd, action, log, *, env=None, supervise=None):
            c = self.cycle
            if action == "capture":
                supervise()
                token = rt.read(c.desk / "booking.json")["token"]
                rt.write(c.desk / "result.json", dict(result, token=token))
            elif action == "copy":
                if edits.get("fail"):
                    edits["fail"] -= 1
                    hit(c.name + "-copy-failed")
                    return 1
                rt.write(c.proof / "storage-result.json", {"copy_only": True})
            else:
                rt.write(
                    c.proof / "storage-handback.json",
                    dict(gate, tranche=c.slug, released_at=rt.utc()),
                )
            hit(c.name + "-" + action)
            return 0

    monkeypatch.setattr(run, "Cycle", FakeCycle)
    monkeypatch.setattr(run, "sealed", lambda _: True)
    monkeypatch.setattr(run.time, "sleep", lambda _: None)
    monkeypatch.setattr(run, "retryable", lambda c, since: edits.get("retry", False))
    return lambda: Sim(rig, pkg, key, spec, watch), counts, edits, watch


def test_expired_fallback_during_staging_cannot_dispatch(env, channel, monkeypatch):
    create, counts, _, watch = env
    load, client = channel
    phone = load()
    phone.arm(1, 7200, "round4b", "recover")
    client.now = phone.state()["due"] - 106
    original, stage = watch.report, run.Cycle.stage

    def report(event, phase, cycle, code=""):
        if event == "start":
            phone.arm(2, 7200, cycle, phase)
        elif event == "beat":
            phone.refresh(cycle, phase)
        return original(event, phase, cycle, code)

    def slow_stage(cycle, records):
        base = stage(cycle, records)
        client.now += 110
        return base

    monkeypatch.setattr(watch, "report", report)
    monkeypatch.setattr(run.Cycle, "stage", slow_stage)
    sim = create()
    with pytest.raises(rt.Blocked, match="monitor"):
        sim.run()
    assert phone.state()["status"] == "expired" and phone.pending() is None
    assert not counts and not sim.rig.marker.exists()
    assert not (sim.cycle.desk / "rig-lease.json").exists()
    assert not (sim.cycle.directory / "dispatch.json").exists()
    assert watch.events[-1] == ("blocked", "capture", "round4b", "monitor")
    assert sim.status()["incident"] == "monitor"


def test_protective_beat_must_still_be_fresh_after_a_slow_ack(env, monkeypatch):
    create, counts, _, watch = env
    sim = create()
    original = watch.report
    t = [500.0]

    def slow(event, phase, cycle, code=""):
        if event == "beat" and phase == "capture":
            t[0] += run.BEAT + 1
        return original(event, phase, cycle, code)

    monkeypatch.setattr(watch, "report", slow)
    monkeypatch.setattr(run.time, "monotonic", lambda: t[0])
    with pytest.raises(rt.Blocked, match="monitor"):
        sim.run()
    assert not counts and not sim.rig.marker.exists()
    assert not (sim.cycle.directory / "dispatch.json").exists()


def test_running_worker_keeps_heartbeat_grace(env, monkeypatch):
    create, _, _, watch = env
    sim = create()
    sim.folder.mkdir()
    sim.phase = "capture"
    sim.last_ok = 500
    t = [610]

    def unavailable(*args):
        raise TimeoutError

    monkeypatch.setattr(watch, "report", unavailable)
    monkeypatch.setattr(run.time, "monotonic", lambda: t[0])
    sim.tick(force=True)
    assert sim.status()["status"] == "running"
    t[0] += 41
    with pytest.raises(rt.Blocked, match="monitor"):
        sim.tick()


def test_closed_monitor_still_retries_phone_cleanup(env, monkeypatch):
    create, counts, _, watch = env
    original = watch.report
    attempts = []

    def report(event, phase, cycle, code=""):
        original(event, phase, cycle, code)
        if event == "finish":
            attempts.append(watch.state["closed"])
            if len(attempts) == 1:
                raise TimeoutError("lost cancellation reply")

    monkeypatch.setattr(watch, "report", report)
    assert create().run()["completed"] == 2
    assert attempts == [True, True]
    assert all(count == 1 for count in counts.values())


def test_two_cycles_and_finite_completion(env):
    create, counts, _, watch = env
    sim = create()
    summary = sim.run()
    assert (
        summary["completed"] == 2
        and summary["verified"] == 146
        and summary["trainable"] == 144
    )
    assert rt.read(sim.folder / "state.json")["eta"]["verified"] == 219
    assert create().status() == rt.read(sim.folder / "state.json")
    assert watch.events[-1][:2] == ("finish", "done")
    assert all(k == 1 for k in counts.values())
    for resume in (True, False):
        with pytest.raises(rt.Blocked):
            create().run(resume)


@pytest.mark.parametrize("stale", ["running", "blocked", "missing"])
def test_status_after_final_snapshot_failure_is_read_only(env, monkeypatch, stale):
    create, counts, _, watch = env
    sim = create()
    save = sim.snapshot

    def interrupt(status):
        if status != "finished":
            save(status)
        elif stale == "blocked":
            raise OSError("final snapshot failed")

    monkeypatch.setattr(sim, "snapshot", interrupt)
    if stale == "blocked":
        with pytest.raises(OSError, match="final snapshot"):
            sim.run()
    else:
        sim.run()
    state = sim.folder / "state.json"
    if stale == "missing":
        state.unlink()
    else:
        assert rt.read(state)["status"] == stale

    def evidence():
        return {
            p: p.read_bytes() for p in sim.rig.evidence.rglob("*") if p.is_file()
        }

    before, operations, events = evidence(), counts.copy(), watch.events.copy()
    reader = create()
    reader.watch = None
    report = reader.status()
    assert report["status"] == "finished" and report["phase"] == "done"
    assert report["recovered_from_receipts"] and report["pid"] is None
    assert report["snapshot_incident"] == sim.incident
    assert report["completed"] == 2 and report["observed"] == sim.observed[-2:]
    assert report["eta"]["verified"] == 219
    assert report["eta"]["outcomes"]["total"]["released"] == 3
    assert reader.index == 0 and reader.status() == report
    assert evidence() == before and counts == operations and watch.events == events
    with pytest.raises(rt.Blocked, match="cannot restart"):
        reader.run(resume=True)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "torn",
        "run",
        "key",
        "completed",
        "verified",
        "trainable",
        "utc",
        "cycle",
        "collector",
        "handback",
        "unreleased",
        "other-run",
        "wrong-snapshot-total",
        "later-incident",
    ],
)
def test_status_refuses_unproven_completion(env, change):
    create, *_ = env
    sim = create()
    final = sim.run()
    receipt = sim.folder / "finished.json"
    cycle = sim.make_cycle(0)
    verified = cycle.directory / "verified.json"
    gate = cycle.proof / "storage-handback.json"
    if change == "missing":
        receipt.unlink()
    elif change == "torn":
        rt.replace(receipt, b'{"completed":2,')
    elif change in final:
        final[change] = sim.spec["prepared"] if change == "utc" else 0
        rt.replace(receipt, final)
    elif change == "cycle":
        verified.unlink()
    elif change == "collector":
        rt.replace(cycle.directory / "collector-result.json", {})
    elif change == "handback":
        rt.replace(gate, {})
    elif change == "unreleased":
        row = dict(rt.read(gate), rig_released=False)
        rt.replace(gate, row)
        rt.replace(verified, dict(rt.read(verified), storage=row))
    elif change == "other-run":
        rt.replace(sim.folder / "state.json", {"status": "running", "run": "b" * 32})
    else:
        state = rt.read(sim.folder / "state.json")
        if change == "wrong-snapshot-total":
            state["eta"]["verified"] += 1
        else:
            state.update(
                status="blocked", phase="capture", incident="restore", utc=rt.utc()
            )
        rt.replace(sim.folder / "state.json", state)
    with pytest.raises(rt.Blocked):
        create().status()


@pytest.mark.parametrize("fixed, expected", [(False, 3600), (True, 5400)])
def test_preflight_and_live_use_same_storage_price_as_launch(env, fixed, expected):
    create, *_ = env
    sim = create()
    sim.deadline = (datetime.now(UTC) + timedelta(hours=4)).isoformat()
    sim.observed[0].update(clips=146, storage_seconds=1800)
    if fixed:
        sim.spec["fixed_storage"] = True
    before = sim.eta()
    launch = run.launch_estimate(sim.spec, sim.observed, before["as_of"], sim.deadline)
    assert before["fixed_storage"] is fixed
    assert before["closure"] == launch["archive"]
    assert before["closure"]["seconds"] == [expected] * 3
    sim.opened = before["as_of"]
    during = sim.eta()
    assert during["closure"]["seconds"][1] == pytest.approx(
        expected - during["elapsed_seconds"], abs=0.02
    )


@pytest.mark.parametrize("stage", ["future", "expired", "during-check"])
def test_readiness_must_still_be_inside_launch_window(env, monkeypatch, stage):
    create, calls, _, watch = env
    sim = create()
    sim.spec["reserved_before"] = 0
    now = run.when(sim.spec["prepared"])

    class Clock:
        @staticmethod
        def now(zone):
            return now

    monkeypatch.setattr(run, "datetime", Clock)
    if stage == "future":
        now -= timedelta(seconds=1)
    elif stage == "expired":
        now = run.when(sim.spec["launch_before"])

    def services(*args):
        nonlocal now
        assert stage == "during-check"
        now = run.when(sim.spec["launch_before"])
        return True

    monkeypatch.setattr("v4_services.ready", services)
    watch.phone = SimpleNamespace(budget=lambda _: 300)
    monkeypatch.setattr(
        sim.cycle, "preflight", lambda _: ({"quotas": []}, None, {}, set())
    )
    with pytest.raises(rt.Blocked, match="launch window"):
        sim.check()
    assert not watch.events and not calls and not sim.folder.exists()
    with pytest.raises(rt.Blocked, match="launch window"):
        sim.run()
    assert not sim.folder.exists()


def test_preflight_and_live_outcomes_leave_launch_and_scoring_alone(env, monkeypatch):
    create, *_ = env
    sim = create()
    stamp = datetime.fromisoformat(sim.spec["prepared"])
    sim.spec.update(
        reserved_before=0,
        failures=[
            {
                "started": (stamp - timedelta(minutes=40)).isoformat(),
                "blocked": (stamp - timedelta(minutes=10)).isoformat(),
                "clips": 0,
            }
        ],
    )
    sim.key = rt.replace(sim.package / "campaign.json", sim.spec)
    sim.cycle = sim.make_cycle(0)
    sim.watch.phone = SimpleNamespace(budget=lambda _: 300)
    monkeypatch.setattr("v4_services.ready", lambda *_: True)
    monkeypatch.setattr(
        sim.cycle, "preflight", lambda _: ({"quotas": []}, None, {}, set())
    )
    preflight = sim.check()
    assert preflight["run"] == sim.spec["run"]
    assert preflight["launch_before"] == sim.spec["launch_before"]
    before = preflight["eta"]["outcomes"]
    assert before["zero_yield_streak"] == 1 and before["total"]["failed"] == 1
    sim.run()
    after = sim.status()["eta"]["outcomes"]
    assert after["zero_yield_streak"] == 0 and after["total"]["released"] == 3
    assert after["total"]["failed_seconds"] == 1800
    assert "outcomes" not in rt.read(sim.folder / "started.json")["launch"]
    for name in ("estimate.json", "projection.json", "accuracy.json"):
        assert b"outcomes" not in (sim.cycle.directory / name).read_bytes()


@pytest.mark.parametrize("failure", ["outcomes", "forecast"])
def test_report_failure_does_not_mask_an_incident(env, monkeypatch, failure):
    create, counts, _, watch = env
    sim = create()

    def unavailable(*_):
        raise RuntimeError("unavailable history")

    if failure == "outcomes":
        monkeypatch.setattr(run, "recent_outcomes", unavailable)
    else:
        original = sim.eta
        monkeypatch.setattr(
            sim, "eta", lambda: unavailable() if sim.incident else original()
        )
    sim.rig.stop.touch()
    with pytest.raises(rt.Blocked):
        sim.run()
    state = create().status()
    assert state["status"] == "blocked" and state["incident"] == "held"
    assert not counts and watch.events[-1][-1] == "held"
    assert state["eta"]["outcomes"] is None


@pytest.mark.parametrize(
    "point",
    ["round4b-" + k for k in ("capture", "closure", "copy", "verify", "handback")]
    + ["round4c-" + k for k in ("capture", "copy", "verify")],
)
def test_resume_uses_full_receipts_and_never_redispatches(env, point):
    create, counts, edits, watch = env
    edits.update(crash=point)
    sim = create()
    with pytest.raises(RuntimeError, match="interruption"):
        sim.run()
    assert rt.read(sim.folder / "state.json")["status"] == "blocked"
    assert watch.events[-1][0] == "blocked"
    assert create().run(resume=True)["verified"] == 146
    for tag in ("round4b", "round4c"):
        assert (
            counts[tag + "-capture"]
            == counts[tag + "-copy"]
            == counts[tag + "-verify"]
            == 1
        )


@pytest.mark.parametrize("ready", [True, False])
def test_retry_cost_visible_before_rearming_or_dispatch(env, monkeypatch, ready):
    create, counts, edits, watch = env
    edits.update(crash="round4b-copy")
    first = create()
    with pytest.raises(RuntimeError, match="interruption"):
        first.run()
    started = rt.read(first.cycle.directory / "start.json")["utc"]
    blocked = rt.read(first.folder / "state.json")["utc"]
    previous = list(watch.events)
    later = run.when(blocked) + timedelta(seconds=1500)
    monkeypatch.setattr(run, "utc", lambda: later.isoformat())
    retry = create()
    if ready:
        # Inspect the very first running snapshot before entering the next step.
        snapshot = retry.snapshot

        def inspect(status):
            if status == "running":
                snapshot(status)
                initial.append(retry.status())
                raise rt.Blocked("capture initial snapshot")
            snapshot(status)

        initial = []
        monkeypatch.setattr(retry, "snapshot", inspect)
        with pytest.raises(rt.Blocked, match="initial snapshot"):
            retry.run(resume=True)
        assert len(initial) == 1
        state = initial[0]
    else:
        def refused():
            raise rt.Blocked("unresolved Drive failure")

        monkeypatch.setattr(retry, "resume_ready", refused)
        with pytest.raises(rt.Blocked, match="unresolved Drive failure"):
            retry.run(resume=True)
        state = retry.status()
        assert state["status"] == "blocked" and watch.events == previous
    assert state["eta"]["elapsed_seconds"] == round(
        (later - run.when(started)).total_seconds(), 2
    )
    assert state["eta"]["interrupted_seconds"] >= 1500
    assert retry.opened == started and retry.deadline == first.deadline
    assert counts["round4b-copy"] == 1 and not counts["round4b-verify"]


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("failures", [0, 2, 3])
def test_running_state_proves_monitor_start_before_dispatch(
    env, monkeypatch, resume, failures
):
    """The detached launcher trusts this snapshot as its startup receipt."""
    create, counts, edits, watch = env
    if resume:
        edits.update(crash="round4b-capture")
        with pytest.raises(RuntimeError, match="interruption"):
            create().run()
    sim = create()
    path = sim.folder / "state.json"
    pid = run.os.getpid() + 1
    monkeypatch.setattr(run.os, "getpid", lambda: pid)

    def disk():
        return path.read_bytes() if path.exists() else None

    def workers():
        return {k: n for k, n in counts.items() if not k.endswith("-closure")}

    previous, dispatched = disk(), workers()
    assert (previous is not None) is resume
    send, save = watch.report, run.replace
    starts, following, published = [], [], []

    def report(event, phase, cycle, code=""):
        if event == "start":
            starts.append(disk())
            if len(starts) <= failures:
                raise TimeoutError("no acknowledgment")
        elif not following:
            # The next monitor call precedes every later snapshot and worker.
            # Do not raise here: the runner tolerates a failed heartbeat.
            started = rt.read(sim.folder / "started.json")
            state = rt.read(path) if path.exists() else {"status": "missing"}
            following.append((state, started, workers()))
        return send(event, phase, cycle, code)

    def replace(target, value):
        if target == path:
            published.append(value["status"])
        return save(target, value)

    monkeypatch.setattr(watch, "report", report)
    monkeypatch.setattr(run, "replace", replace)
    if failures == 3:
        with pytest.raises(rt.Blocked, match="could not confirm start"):
            sim.run(resume)
        assert published == ["blocked"] and not following
        assert workers() == dispatched
        # PID, run and key also match here, so a launcher must check status.
        state, started = rt.read(path), rt.read(sim.folder / "started.json")
        assert state["status"] == "blocked" and state["incident"] == "monitor"
    else:
        assert sim.run(resume)["completed"] == 2
        state, started, before = following[0]
        assert state["status"] == "running" and before == dispatched
    assert starts == [previous] * min(failures + 1, 3)
    assert state["pid"] == pid
    assert state["run"] == started["run"] == sim.spec["run"]
    assert started["key"] == sim.key


@pytest.mark.parametrize("change", ["key", "tranche", "utc", "missing"])
def test_bad_start_cannot_rearm_an_existing_cycle(env, change):
    create, counts, edits, watch = env
    edits.update(crash="round4b-copy")
    first = create()
    with pytest.raises(RuntimeError, match="interruption"):
        first.run()
    before = list(watch.events)
    path = first.cycle.directory / "start.json"
    if change == "missing":
        path.unlink()
    else:
        stamp = first.deadline if change == "utc" else "foreign"
        rt.replace(path, {**rt.read(path), change: stamp})
    with pytest.raises(rt.Blocked, match="cycle start"):
        create().run(resume=True)
    assert watch.events == before and not counts["round4b-verify"]


def test_one_known_failure_recovers_without_page_or_duplicate_capture(env):
    create, counts, edits, watch = env
    edits.update(fail=1, retry=True)
    assert create().run()["completed"] == 2
    assert (
        counts["round4b-copy-failed"]
        == counts["round4b-copy"]
        == counts["round4b-capture"]
        == 1
    )
    assert "recover" in {phase for event, phase, _, _ in watch.events}
    assert "blocked" not in {event for event, *_ in watch.events}


@pytest.mark.parametrize("may_retry,attempts", [(False, 1), (True, 3)])
def test_unknown_or_exhausted_error_stops_before_next_cycle(env, may_retry, attempts):
    create, counts, edits, watch = env
    edits.update(fail=9, retry=may_retry)
    with pytest.raises(rt.Blocked):
        create().run()
    assert counts["round4b-copy-failed"] == attempts
    assert counts["round4c-capture"] == 0
    assert [event for event, *_ in watch.events].count("blocked") == 1
    with pytest.raises(rt.Blocked):
        create().run(resume=True)
    assert counts["round4b-copy-failed"] == attempts
    assert [event for event, *_ in watch.events].count("blocked") == 1


def test_state_file_alone_never_authorizes_completion(env):
    create, counts, edits, _watch = env
    edits.update(crash="round4b-copy")
    sim = create()
    with pytest.raises(RuntimeError):
        sim.run()
    rt.replace(sim.folder / "state.json", {"status": "finished", "completed": 2})
    (sim.cycle.desk / "result.json").unlink()
    with pytest.raises(rt.Blocked, match="no collector exit"):
        create().run(resume=True)
    assert counts["round4b-capture"] == 1
    assert counts["round4c-capture"] == 0


def test_stop_switch_suppresses_capture_and_estimate(env):
    create, counts, _edits, watch = env
    sim = create()
    sim.rig.stop.touch()
    with pytest.raises(rt.Blocked):
        sim.run()
    assert not counts and watch.events[-1][-1] == "held"
    assert rt.read(sim.folder / "state.json")["eta"]["campaign"] is None


def test_replaying_first_release_keeps_second_incident_until_rearmed(env):
    create, counts, edits, watch = env
    edits.update(crash="round4c-copy")
    sim = create()
    with pytest.raises(RuntimeError, match="interruption"):
        sim.run()
    state = sim.folder / "state.json"
    previous = rt.read(state)
    assert previous["status"] == "blocked" and previous["completed"] == 1
    after = create()
    after.deadline = rt.read(sim.folder / "started.json")["deadline"]
    after.reconcile()
    assert rt.read(state) == previous
    assert watch.events[-1][0] == "blocked" and after.index == 1
    assert counts["round4b-capture"] == 1 and counts["round4c-capture"] == 1


@pytest.mark.parametrize(
    "point", ["start-log", "progress-log", "supervisor", "heartbeat", "normal"]
)
def test_join_survives_secondary_monitor_or_log_failure(
    env, tmp_path, monkeypatch, point
):
    create, *_ = env
    runner = create()
    runner.deadline = (datetime.now(UTC) + timedelta(minutes=2)).isoformat()
    receipt = tmp_path / "worker-finished"
    permits, incidents, joined = [], [], []

    def allow():
        permits.append(1)
        if point == "supervisor" and len(permits) == 2:
            raise rt.Blocked("lost permission")

    def fault(exc):
        incidents.append(str(exc))
        raise ConnectionError("monitor unavailable")

    def log(event, **data):
        if (event == "started-worker" and point == "start-log") or (
            event == "worker-progress" and point == "progress-log"
        ):
            raise OSError("log unavailable")
        if event == "joined-worker":
            joined.append((receipt.read_text(), data["returncode"]))
            if point == "start-log":
                raise OSError("exit log also unavailable")

    def tick():
        if point == "heartbeat":
            raise rt.Blocked("heartbeat failed")

    monkeypatch.setattr(runner, "fault", fault)
    monkeypatch.setattr(runner, "log", log)
    monkeypatch.setattr(runner, "tick", tick)
    command = [
        sys.executable,
        "-I",
        "-c",
        "from pathlib import Path; import sys,time; time.sleep(.14); Path(sys.argv[1]).write_text('finished')",
        str(receipt),
    ]

    def execute():
        # Use the real supervisor and an isolated child with no device access.
        return run.Runner.child(
            runner, command, "capture", tmp_path / "worker.log", supervise=allow
        )

    if point == "normal":
        assert execute() == 0
        assert not incidents
    else:
        with pytest.raises((rt.Blocked, OSError)) as exc:
            execute()
        assert incidents == [str(exc.value)]
        assert len(permits) == (1 if point == "start-log" else 2)
        assert "fault report failed: ConnectionError" in exc.value.__notes__
    assert joined == [("finished", 0)]
