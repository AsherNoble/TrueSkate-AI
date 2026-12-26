"""Swap, pilot and restoration ordering with a real V4 lease. All phone I/O is fake."""

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_identity_play as play
import v4_identity_trial as trial
import v4_runtime as rt
from test_v4_identity_trial import owner
from v4_exclusions import temporary_runner
from v4_identity_stage import DIAG_REVISION
from v4_services import PREVIOUS_REVISION as REVISION

__all__ = ["owner"]


class Clock:
    """Advance waiting without sleeping. Each tick may change the rig."""

    def __init__(self, now=0.0):
        self.now, self.ticks, self.react = now, 0, {}

    def monotonic(self):
        return self.now

    def time_ns(self):
        return 1

    def sleep(self, seconds):
        assert seconds == play.PAUSE
        self.now += seconds
        self.ticks += 1
        assert self.ticks < 1000, "never restored"
        self.react.get(self.ticks, lambda: None)()


@pytest.fixture
def pilot(owner, monkeypatch):
    o = owner
    deadline = (datetime.now(UTC) + timedelta(hours=6)).isoformat()
    receipt = o.folder / "identity-stage.json"
    o.pin = rt.replace(receipt, dict(rt.read(receipt), deadline=deadline))
    o.spec = dict(
        run="c" * 32, commit="a" * 40, rolling_pair=True, hours=4,
        launch_before=(datetime.now(UTC) + timedelta(minutes=30)).isoformat(),
        identity=dict(ticket=o.folder.name[-12:], pin=o.pin, deadline=deadline),
    )
    original = o.rig.evidence / "V4-XR2-original"

    def checked(name):
        def check(rig, stage, end):
            assert (rig, stage, end) == (o.rig, o.folder, deadline)
            o.calls.append(name)
            return original
        return check

    def visit(rig, stage, device, old, step, guard, *, install_from=None):
        guard()
        base = step.split("-")[0]
        assert install_from == {
            "before": None, "play": o.folder, "restore": original, "recover": o.expected_source,
        }[base]
        assert rig.marker.is_file()
        o.visits.append(base)
        if step == "play":
            (o.folder / step).mkdir()
            (o.folder / step / "installer.log").touch()
        effect = o.effects.get(base)
        if isinstance(effect, BaseException):
            raise effect
        if callable(effect):
            effect()
        guard()
        return {"idle": True, "revision": DIAG_REVISION if step == "play" else REVISION}

    monkeypatch.setattr(trial, "validate", checked("validate"))
    monkeypatch.setattr(trial, "validate_original", checked("original"))
    monkeypatch.setattr(trial, "_visit", visit)
    o.clock = Clock()
    monkeypatch.setattr(play, "time", o.clock)
    # Booking expiry uses the real clock. Only the waiting loop is simulated.
    real = trial.time.monotonic
    o.clock.monotonic = lambda: real() + o.clock.now
    o.campaign = o.rig.evidence / ("V4-RUN-" + o.spec["run"])
    o.begin = lambda: (o.campaign.mkdir(), rt.write(o.campaign / "started.json", {}))
    o.work = lambda: play.work(o.rig, o.spec)
    return o


def restored(o):
    assert not o.rig.marker.exists()
    assert (o.folder / trial.DONE).is_file() and (o.folder / "receipt.json").is_file()
    assert all(r["status"] != "running" for r in rt.read(o.rig.board)["requests"])
    with pytest.raises((rt.Blocked, FileNotFoundError)):
        play.installed(o.rig, o.spec)


def test_pilot_may_start_only_between_the_swap_and_the_restoration(pilot):
    o = pilot
    with pytest.raises(FileNotFoundError):
        play.installed(o.rig, o.spec)

    def start():
        assert play.installed(o.rig, o.spec)["pid"] == os.getpid()
        assert not o.rig.marker.exists() and o.visits == ["before", "play"]
        assert play.progress(o.rig, o.spec)["installed"]
        o.begin()

    o.clock.react[3] = start
    result = o.work()
    assert result["revision"] == REVISION and result["sample"] is None
    assert o.visits == ["before", "play", "restore"] and o.clock.ticks == 3
    restored(o)
    state = play.progress(o.rig, o.spec)
    assert state["restored"] and not state["installed"]
    with pytest.raises((rt.Blocked, FileExistsError)):
        o.work()
    assert o.visits == ["before", "play", "restore"]


def test_unlaunched_pilot_still_gives_the_original_back(pilot):
    pilot.work()
    assert pilot.clock.now >= play.GRACE
    assert pilot.visits == ["before", "play", "restore"]
    restored(pilot)


def test_waits_for_the_controller_its_worker_and_any_hold(pilot):
    o = pilot
    lock = rt.locked(o.rig.runtime / "tmp/v4-campaign.lock")
    worker = o.rig.evidence / "worker"
    worker.mkdir()
    lease = rt.Lease(o.rig, worker)

    def running():
        play.installed(o.rig, o.spec)
        lock.__enter__()
        o.begin()

    def still_held(then):
        def step():
            assert o.visits == ["before", "play"] and not (o.folder / play.RETURN).exists()
            then()
        return step

    def worker_only():
        lease.acquire("storage", "finish", 5)
        lock.__exit__(None, None, None)

    o.clock.react = {
        2: running, 9: still_held(worker_only),
        15: still_held(lambda: (lease.release("done"), o.rig.stop.touch())),
        22: still_held(o.rig.stop.unlink),
    }
    o.work()
    assert o.clock.ticks == 22 and o.visits == ["before", "play", "restore"]
    restored(o)


@pytest.mark.parametrize("problem", [rt.Blocked("bad install"), TimeoutError(), KeyboardInterrupt()])
def test_failed_swap_restores_under_its_own_booking(pilot, problem):
    pilot.effects["play"] = problem
    with pytest.raises(type(problem)):
        pilot.work()
    assert pilot.visits == ["before", "play", "restore"] and pilot.clock.ticks == 0
    restored(pilot)


def test_wrong_original_never_installs(pilot):
    pilot.effects["before"] = rt.Blocked("wrong original")
    with pytest.raises(rt.Blocked):
        pilot.work()
    assert pilot.visits == ["before"] and not pilot.rig.marker.exists()


def test_release_interrupted_after_the_swap_still_restores(pilot, monkeypatch):
    o = pilot
    real, calls = rt.released, []

    def once(*args):
        calls.append(args)
        if len(calls) == 1:
            raise rt.Blocked("rig marker present")
        return real(*args)

    monkeypatch.setattr(rt, "released", once)
    with pytest.raises(rt.Blocked):
        o.work()
    assert o.visits == ["before", "play", "restore"] and o.clock.ticks == 0
    restored(o)


def test_unverified_restoration_keeps_the_booking_and_can_be_resumed(pilot):
    o = pilot
    o.clock.react[1] = o.begin
    o.effects["restore"] = rt.Blocked("unverified")
    with pytest.raises(rt.Blocked):
        o.work()
    assert o.rig.marker.is_file() and not (o.folder / trial.DONE).exists()
    with pytest.raises(rt.Blocked):
        play.installed(o.rig, o.spec)
    play.resume(o.rig, o.spec)
    assert o.visits == ["before", "play", "restore", "recover"]
    restored(o)


def test_a_dead_restorer_blocks_the_next_cycle_and_can_be_replaced(pilot, monkeypatch):
    o = pilot
    play.swap(o.rig, o.spec)
    monkeypatch.setattr(play, "_alive", lambda pid: False)
    with pytest.raises(rt.Blocked):
        play.installed(o.rig, o.spec)
    o.begin()
    play.resume(o.rig, o.spec)
    assert o.visits == ["before", "play", "restore"]
    restored(o)


def test_gives_up_only_at_the_deadline_without_claiming_a_restoration(pilot, monkeypatch):
    o = pilot
    play.swap(o.rig, o.spec)
    o.begin()
    o.rig.stop.touch()
    late = (datetime.now(UTC) + timedelta(hours=7)).isoformat()
    o.clock.react[4] = lambda: monkeypatch.setattr(play, "utc", lambda: late)
    with pytest.raises(rt.Blocked, match="still not restored"):
        play.give_back(o.rig, o.spec)
    assert not (o.folder / trial.DONE).exists() and o.rig.stop.exists()


def test_packet_reference_is_fresh_bounded_and_complete(pilot):
    spec = pilot.spec
    ref = spec["identity"]
    assert temporary_runner(spec) == ref
    late = (datetime.now(UTC) + timedelta(hours=2)).isoformat()
    for change in (
        dict(rolling_pair=1), dict(previous_setup={}), dict(launch_before=late),
        dict(identity=None), dict(identity=dict(ref, extra=1)),
        dict(identity=dict(ref, ticket="../x")), dict(identity=dict(ref, pin="0")),
    ):
        with pytest.raises(rt.Blocked):
            temporary_runner(dict(spec, **change))


def test_another_packet_cannot_use_the_installed_runner(pilot):
    play.swap(pilot.rig, pilot.spec)
    play.installed(pilot.rig, pilot.spec)
    for change in (dict(run="d" * 32), dict(commit="b" * 40)):
        with pytest.raises(rt.Blocked):
            play.installed(pilot.rig, dict(pilot.spec, **change))


def test_isolated_entry_imports_every_dependency():
    path = Path(play.__file__)
    result = subprocess.run([sys.executable, "-IB", str(path), "--help"],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and "give-back" in result.stdout, result.stderr[-800:]
