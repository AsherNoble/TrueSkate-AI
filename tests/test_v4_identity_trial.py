"""Exercise trial ordering and failure recovery offline with a real V4 lease."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_identity_trial as trial
import v4_runtime as rt
from v4_identity_stage import DIAG_REVISION
from v4_services import PREVIOUS_REVISION as REVISION


class Interrupted(BaseException):
    """An interruption outside the ordinary Exception hierarchy."""


@pytest.fixture
def owner(tmp_path, monkeypatch):
    rig = rt.Rig(tmp_path.resolve())
    for path in (rig.marker.parent, rig.board.parent, rig.evidence):
        path.mkdir(parents=True)
    row = {"status": "scheduled", "exclusive": False, "need": "reviewed"}
    note = {"until": "free"}
    monkeypatch.setattr(rt, "REVIEWED_BOARD", tuple(rt.digest(rt.encode(x)) for x in (row, note)))
    rt.write(rig.board, {"now": note, "requests": [row]})
    monkeypatch.setattr(rig, "free", lambda reserve=0: rt.FLOOR + reserve)
    ticket = "abcdef123456"
    folder = rig.evidence / ("V4-IDENTITY-" + ticket)
    original = rig.evidence / "V4-XR2-original"
    folder.mkdir(mode=0o700)
    original.mkdir(mode=0o700)
    deadline = (datetime.now(UTC) + timedelta(hours=2)).isoformat()
    pin = rt.write(folder / "identity-stage.json", {
        "folder": folder.name, "deadline": deadline, "original": {"test_profile": "f" * 64},
    })
    state = SimpleNamespace(rig=rig, folder=folder, pin=pin, calls=[], visits=[], effects={})
    cfg = SimpleNamespace(phone_ip="fixture", runner="fixture-runner")

    def react(name):
        state.calls.append(name)
        effect = state.effects.get(name)
        if isinstance(effect, BaseException):
            raise effect
        if callable(effect):
            effect()
        return effect

    def validate(r, stage, end):
        assert (r, stage, end) == (rig, folder, deadline)
        react("validate")
        return original

    def rollback_source(r, stage, end):
        assert (r, stage, end) == (rig, folder, deadline)
        react("original")
        return original

    def visit(r, stage, device, old, step, guard, *, install_from=None):
        assert (r, stage, device, old) == (rig, folder, cfg, original)
        assert "validate" in state.calls and "ready" in state.calls
        if step.startswith("recover-"):
            assert install_from == state.expected_source
        else:
            assert install_from == {"before": None, "experiment": folder, "restore": original}[step]
        guard()
        assert rig.marker.is_file() and rig.marker.stat().st_nlink == 2
        running, = [q for q in rt.read(rig.board)["requests"] if q["status"] == "running"]
        assert running["exclusive"] is True
        state.visits.append(step)
        if step == "experiment" and not state.effects.get("skip-install"):
            (folder / step).mkdir()
            (folder / step / "installer.log").touch()
        effect = react(step)
        guard()
        if isinstance(effect, dict):
            return effect
        return {"idle": True, "revision": DIAG_REVISION if step == "experiment" else REVISION}

    monkeypatch.setattr(trial, "_tunnel", lambda: react("tunnel"))
    monkeypatch.setattr(trial, "ready", lambda r, end: react("ready") is not False)
    monkeypatch.setattr(trial, "config", lambda r: cfg)
    monkeypatch.setattr(trial, "validate", validate)
    monkeypatch.setattr(trial, "validate_original", rollback_source)
    monkeypatch.setattr(trial, "_visit", visit)
    state.run = lambda: trial.trial(rig, ticket, deadline, "a" * 40, state.pin)
    state.expected_source = original
    state.recover = lambda: trial.recover(rig, ticket, deadline, "a" * 40, state.pin)
    return state


def assert_released(owner):
    rig = owner.rig
    assert not rig.marker.exists()
    row, = rt.read(rig.board)["requests"][1:]
    assert row["status"] == "done"
    marker, = owner.folder.rglob("released-marker")
    assert rt.released(rig, marker.parent, row["who"], row["v4_token"]) == row["done_at"]


def assert_retained(owner):
    assert owner.rig.marker.is_file()
    assert not list(owner.folder.rglob("released-marker"))
    row, = rt.read(owner.rig.board)["requests"][1:]
    assert row["status"] == "running"


def test_verified_original_after_trial_and_no_ticket_replay(owner):
    owner.run()
    assert owner.visits == ["before", "experiment", "restore"]
    assert_released(owner)
    with pytest.raises((rt.Blocked, FileExistsError)):
        owner.run()
    assert owner.visits == ["before", "experiment", "restore"]
    assert_released(owner)


@pytest.mark.parametrize("failure", ["pin", "signature", "hold", "not-ready", "tunnel"])
def test_rejects_before_device_access(owner, failure):
    if failure == "pin":
        owner.pin = "0" * 64
    elif failure == "signature":
        owner.effects["validate"] = rt.Blocked("changed runner")
    elif failure == "hold":
        owner.rig.stop.touch()
    elif failure == "not-ready":
        owner.effects["ready"] = False
    elif failure == "tunnel":
        owner.effects["tunnel"] = rt.Blocked("no tunnel")
    with pytest.raises(rt.Blocked):
        owner.run()
    assert owner.visits == []
    if failure == "hold":
        assert owner.rig.stop.exists()


def test_failed_initial_identity_never_installs(owner):
    owner.effects["before"] = rt.Blocked("wrong original")
    with pytest.raises(rt.Blocked):
        owner.run()
    assert owner.visits == ["before"]


@pytest.mark.parametrize("problem", [rt.Blocked("bad trial"), TimeoutError(), Interrupted()])
def test_restores_after_experiment_interruption(owner, problem):
    owner.effects["experiment"] = problem
    with pytest.raises((type(problem), rt.Blocked)):
        owner.run()
    assert owner.visits == ["before", "experiment", "restore"]
    assert_released(owner)


@pytest.mark.parametrize("failed_experiment", [False, True])
def test_restore_error_never_releases_or_retries(owner, failed_experiment):
    if failed_experiment:
        owner.effects["experiment"] = Interrupted()
    owner.effects["restore"] = rt.Blocked("unverified original")
    with pytest.raises((rt.Blocked, Interrupted)):
        owner.run()
    assert owner.visits == ["before", "experiment", "restore"]
    assert_retained(owner)
    with pytest.raises((rt.Blocked, FileExistsError)):
        owner.run()
    assert owner.visits == ["before", "experiment", "restore"]
    assert_retained(owner)


@pytest.mark.parametrize("evidence", [
    {"revision": DIAG_REVISION, "idle": True},
    {"revision": REVISION, "idle": False},
])
def test_wrong_restored_identity_or_nonidle_retains_lease(owner, evidence):
    owner.effects["restore"] = evidence
    with pytest.raises(rt.Blocked):
        owner.run()
    assert owner.visits == ["before", "experiment", "restore"]
    assert_retained(owner)


def test_operator_hold_during_trial_is_never_cleared(owner):
    owner.effects["experiment"] = owner.rig.stop.touch
    with pytest.raises(rt.Blocked):
        owner.run()
    assert owner.rig.stop.exists() and owner.visits == ["before", "experiment"]
    assert_retained(owner)


@pytest.mark.parametrize("unconfirmed", [True, False])
def test_recovery_only_installs_if_no_previous_original_attempt(owner, unconfirmed):
    owner.effects["restore"] = TimeoutError()
    with pytest.raises(TimeoutError):
        owner.run()
    assert_retained(owner)
    if unconfirmed:
        (owner.folder / "restore").mkdir()
        (owner.folder / "restore/installer.log").touch()
        owner.expected_source = None
    with pytest.raises(rt.Blocked):
        trial.recover(owner.rig, owner.folder.name[-12:],
                      rt.read(owner.folder / "identity-stage.json")["deadline"], "b"*40, owner.pin)
    assert_retained(owner)
    assert owner.recover()["revision"] == REVISION
    assert_released(owner)
    assert len(owner.visits) == 4 and owner.visits[-1].startswith("recover-")
    with pytest.raises((FileNotFoundError, rt.Blocked)):
        owner.recover()
    assert len(owner.visits) == 4


def test_no_install_on_interrupted_experiment_preflight(owner):
    owner.effects.update({"skip-install": True, "experiment": TimeoutError()})
    owner.expected_source = None
    with pytest.raises(TimeoutError):
        owner.run()
    assert_released(owner)
    assert owner.visits[:2] == ["before", "experiment"]
    assert owner.visits[2].startswith("recover-")
