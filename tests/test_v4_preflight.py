"""Prove that a blocked setup cannot become an extra physical attempt."""

import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_preflight as setup
import v4_runtime as rt
from test_v4_runtime import rig
from v4_cycle import Cycle
from v4_runner import Runner, report_failure

# Imported fixtures must remain visible to pytest.
__all__ = ["rig"]


@pytest.fixture
def stopped(rig, monkeypatch):
    return make_stopped(rig, monkeypatch)


def make_stopped(rig, monkeypatch, *, spent=None, scene_retry=False):
    # Inject the process table so these offline fixtures do not inspect the host.
    import v4_cycle

    monkeypatch.setattr(v4_cycle.subprocess, "check_output", lambda *a, **kw: "1 idle")
    now = datetime.now(UTC)
    start = now.isoformat()
    slug = "round4b-20261214"
    one = {"id": spent or "rid", "park": "park", "skateboard": 1}
    if scene_retry:
        one.update(park="SLS 2025 Paris", skateboard=2)
    rows = [one] + ([dict(one, id="recursive-3m155-00002")] if spent else [])
    original = {
        "run": "a" * 32,
        "commit": "b" * 40,
        "cycles": [{"tranche": slug, "limit": 73}],
        "hours": 12,
        "preview": {"recordings": rows},
        "reclamation": "reclaim",
        "indexes": {"stock": "pin"},
        "prepared": start,
        "launch_before": (now + timedelta(hours=4)).isoformat(),
    }
    if scene_retry:
        original["rolling_pair"] = True
    prior = rig.releases / ("v4-campaign-" + "b" * 10 + "-" + "a" * 10)
    prior.mkdir(parents=True)
    original["archive_sha256"] = rt.write(prior / "release.tar.gz", b"release")
    key = rt.write(prior / "campaign.json", original)
    monkeypatch.setattr(setup, "campaign", lambda p, k: rt.read(p / "campaign.json", k))
    current = dict(
        original, commit="c" * 40, previous_setup={"package": prior.name, "key": key}
    )
    if scene_retry:
        current["previous_setup"]["scene_retry"] = "newark-current"
    if spent:
        current["previous_setup"]["withhold_first"] = spent
    pkg = rig.releases / "renewed"
    pkg.mkdir()
    next_key = rt.write(pkg / "campaign.json", current)
    folder = rig.evidence / ("V4-RUN-" + original["run"])
    seq = folder / "round4b"
    seq.mkdir(parents=True)
    cycle = Cycle(rig, prior, original, 0, seq)
    cycle.own(cycle.root)
    cap = cycle.capture
    desk = cycle.desk
    root = cycle.root
    scene = root / "heals/before-batch"
    for p in (
        cap / ".round-binding-memo",
        desk,
        root / "logs",
        root / "batch-01",
        scene / "connection",
        root / "plans",
        root / "release",
        root / "jitter-candidate",
    ):
        p.mkdir(parents=True)
    for path in [
        "captures/PAUSE",
        "captures/campaign.lock",
        "decode-threads",
        "logs/controller.stdout",
        "logs/controller.stderr",
        "controller/events.jsonl",
        "controller/supervision.json",
        "controller/park-inputs.json",
        "controller/previous-result.json",
        "controller/teachers.json",
        "controller/storage-handback.json",
        "batch-01/bind.log",
        "heals/before-batch/connection/tunnel.log",
    ]:
        (root / path).touch()
    rt.write(root / "release.tar.gz", b"release")
    rt.write(scene / "connection/wda.log", b"Request to launch")
    rt.write(root / "batch-01/heal.log", ("failed " + setup.WDA + "\n").encode())
    rt.write(
        scene / "heal.json",
        {
            "rid": "rid",
            "park": "park",
            "skateboard": 1,
            "status": "failed",
            "steps": [],
            "error": setup.WDA,
        },
    )
    deadline = (now + timedelta(hours=12)).isoformat()
    rt.write(
        folder / "started.json",
        {
            "started": start,
            "deadline": deadline,
            "run": original["run"],
            "commit": original["commit"],
            "key": key,
        },
    )
    rt.write(seq / "start.json", {"key": key, "utc": rt.utc(), "tranche": slug})
    rt.write(seq / "estimate.json", {"expected": "first"})
    rt.write(seq / "gui.log", b"")
    identity = rt.write(root / "manifest.json", original["preview"])
    pins = {
        r["id"]: rt.write(root / "plans" / (r["id"] + ".json"), {"plan": "fixed"})
        for r in rows
    }
    lease, _ = cycle.acquire(
        {
            "owner": cycle.owner,
            "selector_root": str(cycle.selector),
            "release_commit": original["commit"],
            **({"rolling_pair": True, "target": 73} if scene_retry else {}),
            "plans": pins,
            "manifest_sha256": identity,
        },
        datetime.fromisoformat(deadline).timestamp(),
    )
    token = lease.row["v4_token"]
    if scene_retry:
        (scene / "connection/wda.log").unlink()
        (scene / "selector").mkdir()
        rt.write(scene / "selector/card.png", b"reviewed")
        state = rt.write(root / "selector-state.json", {"ready": False})
        rt.replace(scene / "heal.json", dict(
            rid="rid", park=one["park"], skateboard=2,
            status="failed", error=setup.SCENERY,
        ))
        rt.replace(root / "batch-01/heal.log", ("failed " + setup.SCENERY).encode())
        material = [rt.sha(scene / "heal.json"), state, setup.tree(scene / "selector")]
        monkeypatch.setattr(setup, "NEWARK_SCENE", rt.digest(rt.encode(material)))
    rt.write(
        cap / "campaign.json",
        {
            "manifest_sha256": identity,
            "recordings": {},
            "capture_failures": {},
            "round_epoch": "sample",
            "retry_clean_faults": 3,
        },
    )
    rt.write(desk / "gui-started.json", {"pid": 999999999, "token": token})
    status = {"status": "blocked", "stage": "heal", "restoration": None}
    rt.write(desk / "status.json", status)
    rt.write(
        desk / "result.json",
        {
            "status": status,
            "token": token,
            "safe_to_release": True,
            "handoff": None,
            "error": "RuntimeError('scene selection failed')",
            "collector_release_commit": original["commit"],
        },
    )
    rt.write(seq / "gui-exit.json", {"returncode": 0})
    lease.release("inactive setup")
    rt.write(
        folder / "state.json",
        {
            "utc": rt.utc(),
            "tranche": slug,
            "run": original["run"],
            "status": "blocked",
            "completed": 0,
            "incident": "scene",
        },
    )
    other = Cycle(rig, pkg, current, 0, seq)
    monkeypatch.setattr(
        other, "candidate", lambda _: (current["preview"], {}, pins, [])
    )
    return SimpleNamespace(
        spec=current,
        key=next_key,
        package=pkg,
        folder=folder,
        rig=rig,
        records=[],
        cycle=other,
    ), cycle


@pytest.mark.parametrize("change", ["none", "shot", "ledger", "wrapper", "link"])
def test_only_reviewed_newark_refusal_can_restore_the_same_start(rig, monkeypatch, change):
    runner, c = make_stopped(rig, monkeypatch, scene_retry=True)
    opened = rt.read(c.directory / "start.json")
    initial = rt.read(runner.folder / "started.json")
    if change == "shot":
        (c.root / "heals/before-batch/selector/card.png").write_bytes(b"other")
    elif change == "ledger":
        path = c.capture / "campaign.json"
        rt.replace(path, dict(rt.read(path), recordings={"rid": "pending"}))
    elif change == "wrapper":
        (c.root / "batch-01/wrapper.log").touch()
    elif change == "link":
        runner.spec["previous_setup"]["scene_retry"] = "other"
    if change != "none":
        with pytest.raises(rt.Blocked):
            setup.reconcile_setup(runner, apply=True)
        assert c.root.is_dir() and rt.read(runner.folder / "started.json") == initial
        return
    proof = setup.reconcile_setup(runner, apply=False)
    assert proof == setup.reconcile_setup(runner, apply=True)
    assert rt.read(runner.folder / "started.json")["deadline"] == initial["deadline"]
    assert rt.read(c.directory / "start.json") == dict(opened, key=runner.key)
    assert rt.read(runner.folder / "setup-without-recording/preserved.json")["physical_attempts"] == 0


def test_no_renewed_services_no_resume(stopped):
    runner, old = stopped
    with pytest.raises(rt.Blocked, match="renew"):
        Runner.run(runner, resume=True)
    with pytest.raises(rt.Blocked, match="explicit resume"):
        Runner.run(runner)
    assert (
        old.root.exists() and not (runner.folder / "setup-without-recording").exists()
    )


def test_new_report_identifies_wda_before_play(stopped):
    _, old = stopped
    with pytest.raises(RuntimeError, match="WebDriverAgent") as e:
        old.collector_result()
    assert report_failure("capture", str(e.value)) == "wda"


@pytest.mark.parametrize("failure", ["none", "collector", "cycle", "pointer"])
def test_setup_move_is_recoverable_without_renewing_time(stopped, monkeypatch, failure):
    runner, c = stopped
    before = rt.read(runner.folder / "started.json")
    dry = setup.reconcile_setup(runner, apply=False)
    audit = runner.folder / "setup-without-recording"
    assert not audit.exists() and c.root.exists()
    move = setup.move_once

    def cut(src, dst):
        move(src, dst)
        if dst.name == failure:
            raise RuntimeError("power lost")

    if failure != "none":
        with monkeypatch.context() as m:
            m.setattr(setup, "move_once", cut)

            def interrupt(*_):
                raise RuntimeError("power lost")

            if failure == "pointer":
                m.setattr(setup, "replace", interrupt)
            with pytest.raises(RuntimeError, match="power lost"):
                setup.reconcile_setup(runner, apply=True)
        assert setup.reconcile_setup(runner, apply=False) == dry
    assert setup.reconcile_setup(runner, apply=True) == dry
    assert (
        setup.tree(audit / "collector") == dry["files"]
        and setup.tree(audit / "cycle") == dry["control"]
    )
    assert (
        rt.read(audit / "preserved.json")["physical_attempts"] == 0
        and not c.root.exists()
    )
    assert rt.read(c.directory / "estimate.json") == {"expected": "first"}
    assert rt.read(c.directory / "start.json")["utc"] == dry["cycle_start"]
    assert rt.read(runner.folder / "started.json") == dict(
        before, key=runner.key, commit=runner.spec["commit"], previous=before["key"]
    )
    with pytest.raises(rt.Blocked):
        setup.reconcile_setup(runner, apply=True)


@pytest.mark.parametrize(
    "change",
    [
        "gesture",
        "attempt",
        "fault",
        "hold",
        "firmware",
        "foreign",
        "pause",
        "premature",
        "unreleased",
        "plan",
        "different",
        "symlink",
        "unknown",
        "extra",
        "result",
    ],
)
def test_no_revival_of_started_or_ambiguous_attempts(stopped, change):
    runner, c = stopped
    if change in ("attempt", "fault"):
        path = c.capture / "campaign.json"
        data = rt.read(path)
        data["recordings" if change == "attempt" else "capture_failures"]["rid"] = (
            "failed"
        )
        rt.replace(path, data)
    elif change == "gesture":
        path = c.root / "heals/before-batch/heal.json"
        rt.replace(path, dict(rt.read(path), steps=[{"tap": True}]))
    elif change == "hold":
        runner.rig.stop.touch()
    elif change == "firmware":
        (c.root / "batch-01/restore-transaction").mkdir()
    elif change == "foreign":
        rt.replace(c.root / "v4-owner.json", {})
    elif change == "pause":
        rt.replace(c.capture / "PAUSE", b"operator hold")
    elif change == "premature":
        c.proof.mkdir()
    elif change == "unreleased":
        (c.desk / "released-marker").unlink()
    elif change == "plan":
        rt.replace(c.root / "plans/rid.json", {})
    elif change == "different":
        runner.spec["hours"] = 13
    elif change == "symlink":
        os.symlink(c.capture, c.root / "release/link")
    elif change == "unknown":
        (c.desk / "unexplained").touch()
    elif change == "extra":
        (c.capture / "rid").mkdir()
    elif change == "result":
        rt.replace(
            c.desk / "result.json",
            dict(rt.read(c.desk / "result.json"), safe_to_release=False),
        )
    with pytest.raises((rt.Blocked, FileNotFoundError)):
        setup.reconcile_setup(runner, apply=True)
    assert c.root.exists() and not (runner.folder / "setup-without-recording").exists()


def test_scope_keeps_cap_and_all_prior_inputs():
    a = {"commit": "a", "run": "x", "limit": 73, "prepared": "old"}
    b = dict(a, commit="b", prepared="new", previous_setup={"key": "a"})
    setup.compatible(a, b)
    for modified in (dict(b, run="y"), dict(b, limit=74), dict(b, commit="a")):
        with pytest.raises(rt.Blocked):
            setup.compatible(a, modified)
    with pytest.raises(rt.Blocked):
        setup.compatible(b, dict(b, commit="c"))
