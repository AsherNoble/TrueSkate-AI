"""A spent calibration is never replayed, never admitted and never free."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_preflight as setup
import v4_runtime as rt
from fixed_scene_selector import GAME, Selector
from test_v4_preflight import make_stopped
from test_v4_runtime import rig

# Imported fixtures must remain visible to pytest.
__all__ = ["rig"]
from v4_device import withheld as w

RID = "recursive-v2-3m155-00001"
CLOCK = {"summary": {"status": "passed", "armed": False, "received": 8}}


def put(folder, name, value=b""):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return rt.write(path, value)


def log(key, steps):
    return b"".join(rt.encode({key: x}) for x in steps)


REPLIES = {
    "/wda/locked": False,
    "/wda/video": None,
    "/wda/activeAppInfo": {"bundleId": GAME},
}
FOREGROUND = "/wda/activeAppInfo"


def idle_selector(guard, reply=lambda path: REPLIES[path]):
    """The real Selector.check_idle without its menu profile or a phone."""
    selector = object.__new__(Selector)
    selector.phone = "http://phone"
    selector.guard = guard
    selector.asked = []

    def request(url, *, timeout):
        path = url.removeprefix(selector.phone)
        selector.asked.append((path, timeout))
        return {"value": reply(path)}

    selector.request = request
    return selector


@pytest.fixture
def interruption(rig, monkeypatch):
    import recover_timed_capture_retry

    monkeypatch.setattr(
        recover_timed_capture_retry,
        "failed_capture_evidence",
        lambda *args: {"recording_uuid": None},
    )
    runner, c = make_stopped(rig, monkeypatch, spent=RID)
    root = c.root
    cap = c.capture
    batch = root / "batch-01"
    txn = batch / "restore-transaction"
    tunnel = txn / "tunnel-batch-001"
    row = cap / RID
    (cap / ".plan-preflight-cache").mkdir()
    put(cap, "offline-label-worker.lock")
    put(root, "selector-state.json", {"ready": False})
    (root / "heals/before-batch/selector").mkdir()
    rt.replace(root / "heals/before-batch/heal.json", {"status": "healed"})
    put(batch, "wrapper.log")
    put(batch, "restore-clock.bin")
    clock = put(batch, "restore-clock.json", CLOCK)
    restore = put(batch, "restore.json", {"restored": True})
    put(txn, "persistent-label-worker/worker-status.json", {"status": "stopped"})
    put(
        txn,
        "events.jsonl",
        log(
            "phase",
            [
                "install",
                "usb",
                "tunnel",
                "capture",
                "restore",
                "join-label-worker",
                "restored",
            ],
        ),
    )
    result = {"status": "blocked", "reason": w.STOPPED + RID, "attempts": 0}
    put(tunnel, "result.json", dict(result, returncode=1))
    put(
        tunnel,
        "capture-ahead/supervisor.json",
        dict(
            result,
            invocations=[{}],
            config={
                "manifest_sha256": rt.sha(root / "manifest.json"),
                "forward": ["--rig-owner", c.owner],
            },
        ),
    )
    put(
        tunnel,
        "capture-ahead/campaign-0001.log",
        b"retry recovery requires idle, unlocked gameplay",
    )
    prev = rt.read(cap / "campaign.json")
    rt.replace(cap / "campaign.json", dict(prev, pending_exports=[]))
    (row / "retry-recovery").mkdir(parents=True)
    (row / "connection-1234").mkdir()
    for name in (
        "before.png",
        "park-reference.png",
        "skateboard-reference.png",
        "scene-selection.json",
        "scene.json",
        "scene-selection/00001-name.png",
        "clock-preflight.bin",
        "clock-menu-preflight.bin",
        "clock-menu-preflight.json",
        "delete_phone_recordings.py.log",
    ):
        put(row, name)
    put(row, "clock-preflight.json", CLOCK)
    put(row, "events.jsonl", {"event": "stopped", "error": w.ERROR})
    put(row, "plan.json", {"plan": "fixed"})
    put(
        row,
        "attachments-before.json",
        {"locations": ["tmp/Attachments"], "remaining_uuids": []},
    )
    anchors = row / "anchors-before"
    for name in (
        "clock-preflight.bin",
        "clock-preflight.json",
        "clock-postflight.bin",
        "clock-postflight.json",
        "receipts.json",
        "phone.jsonl",
        "phone-clock.jsonl",
        "pull_phone_file.py.log",
        "plan.json",
    ):
        put(anchors, name)
    rt.replace(anchors / "plan.json", {"anchor": "before"})
    put(row, "anchors-before-plan.json", {"anchor": "before"})
    put(anchors, "anchor-check.json", {"observations": [1]})
    put(anchors, "player.json", {"status": "passed"})
    put(
        anchors,
        "events.jsonl",
        log(
            "event",
            [
                "board-preflight",
                "playback-start",
                "playback-finished",
                "board-postflight",
                "complete",
                "session-ended",
            ],
        ),
    )
    status = {
        "status": "blocked",
        "stage": "verify-stop",
        "wrapper_returncode": 1,
        "restoration": {"receipt_sha256": restore, "clock_sha256": clock},
    }
    rt.replace(c.desk / "status.json", status)
    f = c.desk / "result.json"
    rt.replace(
        f,
        dict(
            rt.read(f),
            status=status,
            error="ValueError('unexpected physical stop requires inspection')",
        ),
    )
    f = runner.folder / "state.json"
    rt.replace(f, dict(rt.read(f), incident="capture"))
    return runner, c


@pytest.mark.parametrize(
    "name",
    [
        "start-intent.json",
        "recording.json",
        "receipts.json",
        "admission.json",
        "marker-intent.json",
        "retry-recovery/partial.json",
        "anchors-before/unexpected",
        "native.mp4",
        "raw-acquisition.json",
    ],
)
def test_unknown_or_recorded_activity_stays_in_place(interruption, name):
    runner, c = interruption
    put(c.capture / RID, name)
    with pytest.raises(rt.Blocked):
        setup.reconcile_setup(runner, apply=True)
    assert c.capture.exists() and not (runner.folder / "stopped-calibration").exists()


@pytest.mark.parametrize(
    "change",
    ["active", "attachments", "wrong-id", "prior", "another-tunnel", "cap", "pause"],
)
def test_requires_a_single_reviewed_idle_stop(interruption, change):
    runner, c = interruption
    if change == "active":
        rt.replace(
            c.capture / RID / "clock-preflight.json",
            {"summary": dict(CLOCK["summary"], armed=True)},
        )
    if change == "attachments":
        path = c.capture / RID / "attachments-before.json"
        rt.replace(path, dict(rt.read(path), remaining_uuids=["unknown"]))
    if change == "wrong-id":
        runner.spec["previous_setup"]["withhold_first"] = "recursive-3m155-00002"
    if change == "another-tunnel":
        (c.root / "batch-01/restore-transaction/tunnel-batch-002").mkdir()
    if change == "prior":
        with pytest.raises(rt.Blocked):
            setup.compatible(runner.spec, dict(runner.spec, commit="d" * 40))
        return
    if change == "cap":
        path = c.capture / "campaign.json"
        rt.replace(path, dict(rt.read(path), retry_clean_faults=4))
    if change == "pause":
        rt.replace(c.capture / "PAUSE", b"operator")
    with pytest.raises(rt.Blocked):
        setup.reconcile_setup(runner, apply=True)


@pytest.mark.parametrize(
    "bad", [None, "changed", "wrong_scene", "attached", "board", "hold"]
)
def test_live_recheck_and_permanent_debit(interruption, monkeypatch, bad):
    import collect_timed_pico_capture as capture
    from run_timed_pico_capture_ahead import consecutive_fault_cap

    runner, c = interruption
    dry = setup.reconcile_setup(runner, apply=False)
    assert dry["withheld"] == RID and c.root.exists()
    assert setup.reconcile_setup(runner, apply=True) == dry
    current = runner.cycle
    info = w.reference(current)
    old = Path(info["audit"]) / "collector"
    root = current.root
    put(root, "manifest.json", (old / "manifest.json").read_bytes())
    put(root, "captures/campaign.lock")
    put(root, "captures/campaign.json", rt.read(old / "captures/campaign.json"))
    book = {
        "withheld": info,
        "physical_deadline": info["physical_deadline"],
        "manifest_sha256": dry["manifest"],
        "token": "new",
    }
    txn = root / "batch-01/restore-transaction"
    put(
        txn,
        "original-preflight.json",
        CLOCK if bad != "board" else {"summary": dict(CLOCK["summary"], received=7)},
    )
    shot = txn.parent / "before.png"
    pin = rt.write(shot, b"shot")
    calls = []

    def fake(args, ep):
        def service(name):
            calls.append(name)
            put(args.out, name + ".log")
            return {"remaining_uuids": ["0" * 32] if bad == "attached" else []}

        return service

    def scene(*args, **kw):
        if bad == "wrong_scene":
            raise ValueError("wrong scene")
        return {"valid": True}

    def guard():
        if bad == "hold":
            raise rt.Blocked("held")

    monkeypatch.setattr(capture, "service_for", fake)
    monkeypatch.setattr(capture, "validate_scene", scene)
    if bad == "changed":
        put(old, "unexpected")

    def recover():
        w.inspect_idle(root, book, shot, None, lambda x: "tmp/Attachments", idle_selector(guard))
        put(
            root,
            "heals/before-batch/heal.json",
            {"rid": RID, "status": "healed", "steps": [{"before": {"sha256": pin}}]},
        )
        return w.charge(root, book, txn, guard)

    if bad:
        with pytest.raises((rt.Blocked, ValueError, RuntimeError)):
            recover()
        assert rt.read(current.capture / "campaign.json")["capture_failures"] == {}
        return
    state = recover()
    assert calls == ["delete_phone_recordings.py"] * 2
    assert state["recordings"] == {
        RID: "failed capture; recovered clean; permanently withheld"
    }
    assert state["capture_failures"][RID]["proof_sha256"] == rt.sha(
        current.capture / RID / "retry-recovery/proof.json"
    )
    assert setup.tree(old) == dry["files"]
    with pytest.raises(rt.Blocked):
        w.charge(root, book, txn, guard)
    w.verify_charged(root, book, runner.folder, (RID,), runner.key)
    put(current.capture / RID, "unexpected")
    with pytest.raises(rt.Blocked):
        w.verify_charged(root, book, runner.folder, (RID,), runner.key)
    rows = [{"id": x} for x in (RID, "b", "c")]
    assert not consecutive_fault_cap(current.capture, rows, state)
    state["capture_failures"].update(b={}, c={})
    assert consecutive_fault_cap(current.capture, rows, state)


@pytest.fixture
def idle(tmp_path, monkeypatch):
    """Run the real check_idle on simulated time. Log every call in its real order.

    reply(n, path) returns the seconds one request of the nth check takes. It may
    advance the clock itself and raise, or return a (seconds, value) pair.
    """
    import collect_timed_pico_capture as capture

    now = [100.0]
    calls = []
    folder = tmp_path / "batch-01/inspection"
    folder.parent.mkdir()
    shot = tmp_path / "shot.png"
    rt.write(shot, b"shot")

    def service_for(args, endpoint):
        def service(name):
            calls.append("list")
            now[0] += 30  # Time outside the guard must never count against it.
            (args.out / (name + ".log")).write_text("listing")
            return {"remaining_uuids": []}

        return service

    def scene(*args, **kw):
        calls.append("scene")
        now[0] += 30
        return {"valid": True}

    monkeypatch.setattr(capture, "service_for", service_for)
    monkeypatch.setattr(capture, "validate_scene", scene)
    monkeypatch.setattr(
        w, "source", lambda *a: (tmp_path, {"id": RID, "park": "p", "skateboard": 0})
    )
    monkeypatch.setattr(w, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def run(reply):
        def answer(path):
            took = reply(calls.count("guard"), path)
            took, value = took if isinstance(took, tuple) else (took, REPLIES[path])
            now[0] += took
            return value

        selector = idle_selector(lambda: calls.append("guard"), answer)
        original = selector.request
        result.asked = selector.asked
        try:
            w.inspect_idle(
                tmp_path,
                {"token": "t"},
                shot,
                None,
                lambda key: "tmp/Attachments",
                selector,
            )
        finally:
            # Later menu actions must use the selector's own request again.
            assert selector.request is original

    result = SimpleNamespace(run=run, calls=calls, folder=folder, now=now)
    return result


ORDER = ["guard", "list", "guard", "scene", "list", "guard"]
STAGES = ["before-source", "before-scene", "before-menu"]
ASKED = [(path, 3) for path in REPLIES]


def foreground(seconds):
    return lambda n, path: seconds if path == FOREGROUND else 0.0


def test_recovery_limit_is_the_playback_poll_timeout(tmp_path):
    import collect_timed_pico_capture as capture

    seen = []

    def read(url, *, timeout):
        seen.append(timeout)
        return {"value": {"bundleId": capture.GAME}}

    assert (
        capture.motion_guard_failure(
            tmp_path / "PAUSE",
            "http://phone",
            None,
            None,
            reader=SimpleNamespace(read=read),
        )
        is None
    )
    assert seen == [w.PLAYBACK_POLL_S]


@pytest.mark.parametrize("seconds", [1.9, 2.0])
def test_replies_within_the_limit_keep_every_check(idle, seconds):
    idle.run(foreground(seconds))
    assert idle.calls == ORDER
    assert idle.asked == ASKED * 3
    assert set(rt.read(idle.folder / "checked.json")) == {
        "id",
        "scene",
        "shot",
        "listings",
        "token",
    }
    assert rt.read(idle.folder / "guard-timing.json") == {
        "token": "t",
        "limit_s": 2,
        "guards": [
            {
                "stage": s,
                "elapsed_s": seconds,
                "foreground_s": seconds,
                "outcome": "passed",
            }
            for s in STAGES
        ],
    }


@pytest.mark.parametrize("slow", [1, 2, 3])
def test_slow_reply_refuses_at_once_and_keeps_its_time(idle, slow):
    with pytest.raises(rt.Blocked, match=rf"{STAGES[slow - 1]} took 2\.500 s"):
        idle.run(lambda n, path: foreground(2.5 if n == slow else 1.9)(n, path))
    ends = [i for i, call in enumerate(ORDER) if call == "guard"]
    assert idle.calls == ORDER[: ends[slow - 1] + 1]
    assert idle.asked == ASKED * slow
    assert not (idle.folder / "checked.json").exists()
    rows = rt.read(idle.folder / "guard-timing.json")["guards"]
    assert [r["outcome"] for r in rows] == ["passed"] * (slow - 1) + ["slow"]
    assert rows[-1]["foreground_s"] == 2.5


@pytest.mark.parametrize("failed", [1, 2, 3])
@pytest.mark.parametrize("seconds", [0.1, 2.5])
@pytest.mark.parametrize("lost", REPLIES)
def test_guard_failure_keeps_its_own_error_and_time(idle, failed, seconds, lost):
    error = TimeoutError("lost reply")

    def reply(n, path):
        if n == failed and path == lost:
            idle.now[0] += seconds
            raise error
        return 0.0

    with pytest.raises(TimeoutError) as caught:
        idle.run(reply)
    assert caught.value is error and idle.calls.count("guard") == failed
    sent = list(REPLIES).index(lost) + 1
    assert idle.asked == ASKED * (failed - 1) + ASKED[:sent]
    assert not (idle.folder / "checked.json").exists()
    assert rt.read(idle.folder / "guard-timing.json")["guards"][-1] == {
        "stage": STAGES[failed - 1],
        "elapsed_s": seconds,
        "foreground_s": None,
        "outcome": "TimeoutError",
    }


def test_slow_wrong_app_keeps_the_selector_error(idle):
    with pytest.raises(RuntimeError, match="True Skate lost foreground"):
        idle.run(
            lambda n, path: (2.5, {"bundleId": "other"}) if path == FOREGROUND else 0.0
        )
    (row,) = rt.read(idle.folder / "guard-timing.json")["guards"]
    assert row["foreground_s"] == 2.5 and row["outcome"] == "RuntimeError"


def test_a_check_that_never_reads_the_foreground_is_refused():
    class Other:
        phone, request = "http://phone", None

        def check_idle(self):
            pass

    rows = []
    with pytest.raises(rt.Blocked, match="never timed the foreground"):
        w.timed_guard(Other(), "before-menu", rows)
    assert rows[0]["outcome"] == "untimed"


def test_unwritable_evidence_never_hides_the_slow_reply(idle, monkeypatch):
    def full(*args, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(w, "write", full)
    with pytest.raises(rt.Blocked, match=r"before-source took 2\.500 s"):
        idle.run(foreground(2.5))


@pytest.mark.parametrize(
    "times", [(0.8, 0.8, 0.8), (2.5, 0.1, 0.1), (0.1, 2.5, 0.1)]
)
def test_limit_covers_only_the_foreground_request(idle, times):
    """A total over 2 s is healthy while the foreground reply itself is quick."""
    took = dict(zip(REPLIES, times, strict=True))
    idle.run(lambda n, path: took[path])
    assert idle.calls == ORDER and idle.asked == ASKED * 3
    assert (idle.folder / "checked.json").exists()
    for row in rt.read(idle.folder / "guard-timing.json")["guards"]:
        assert row["outcome"] == "passed"
        assert row["elapsed_s"] == pytest.approx(sum(times))
        assert row["foreground_s"] == pytest.approx(times[-1])


def test_different_anchor_plan_is_not_a_recoverable_stop(interruption):
    runner, cycle = interruption
    rt.replace(cycle.capture / RID / "anchors-before-plan.json", {"anchor": "other"})
    with pytest.raises(rt.Blocked, match="calibration"):
        setup.reconcile_setup(runner, apply=False)


def test_second_fault_cannot_repeat_or_reset_the_first_or_buy_a_third(interruption):
    runner, _ = interruption
    initial = runner.spec
    row = initial["preview"]["recordings"][0]
    rows = [row] + [dict(row, id=f"recursive-3m155-0000{i}") for i in range(2, 5)]
    original = dict(initial, preview={"recordings": rows})
    ids = [r["id"] for r in rows]
    after = dict(original, commit="d" * 40, previous_setup={"withheld_ids": ids[:2]})
    setup.compatible(original, after)
    for selected in (ids[1:2], ids[:1], ids[1::-1], ids[:3], [], [ids[0], ids[2]]):
        with pytest.raises(rt.Blocked):
            setup.compatible(
                original, dict(after, previous_setup={"withheld_ids": selected})
            )
    with pytest.raises(rt.Blocked):
        setup.compatible(
            after,
            dict(after, commit="e" * 40, previous_setup={"withheld_ids": ids[:3]}),
        )


def test_interruption_at_return_needs_complete_original_helper_data(
    interruption, monkeypatch
):
    import xr2_timed_paths.analyze as analysis
    import xr2_timed_paths.clock_envelope as clocks

    runner, c = interruption
    folder = c.capture / RID
    anchor = folder / "anchors-before"
    for path in (
        anchor / "anchor-check.json",
        folder / "clock-preflight.json",
        folder / "clock-preflight.bin",
    ):
        path.unlink()
    rt.replace(
        anchor / "events.jsonl",
        log(
            "event",
            [
                "board-preflight",
                "playback-start",
                "playback-finished",
                "board-postflight",
                "complete",
            ],
        ),
    )
    rt.replace(anchor / "player.json", {"status": "passed", "board_boot_challenge": 12})
    for role in ("preflight", "postflight"):
        rt.replace(anchor / f"clock-{role}.json", CLOCK)
    rt.replace(
        folder / "events.jsonl",
        {
            "event": "stopped",
            "error": "Command '['/xr2_touch_timeline/run_helper_pilot.py', '--phase-anchors', 'anchors-before-test']' returned non-zero exit status 1.",
        },
    )
    logpath = (
        c.root
        / "batch-01/restore-transaction/tunnel-batch-001/capture-ahead/campaign-0001.log"
    )
    checked = {
        "usb_matches_schedule": True,
        "raw_lifts_match": True,
        "phone_endpoints_within_tolerance": True,
        "all_usb_positions_resolved": True,
        "observations": [1, 2, 3, 4],
    }
    monkeypatch.setattr(analysis, "analyze_trace", lambda p: checked)
    calls = []
    monkeypatch.setattr(
        clocks,
        "usb_exchanges",
        lambda probes, expected_boot: calls.append(expected_boot),
    )
    with pytest.raises(rt.Blocked, match="activation"):
        setup.reconcile_setup(runner, apply=False)
    rt.replace(
        logpath,
        logpath.read_bytes()
        + b'\nhttp(base+"/wda/apps/activate",{"bundleId":original})\nurllib.error.HTTPError: HTTP Error 400',
    )
    assert setup.reconcile_setup(runner, apply=False)["withheld"] == RID
    assert calls == [12, 12] and not (anchor / "anchor-check.json").exists()
    for name in (
        "usb_matches_schedule",
        "raw_lifts_match",
        "phone_endpoints_within_tolerance",
        "all_usb_positions_resolved",
    ):
        checked[name] = False
        with pytest.raises(rt.Blocked, match="calibration"):
            setup.reconcile_setup(runner, apply=False)
        checked[name] = True
