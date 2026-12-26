"""An exhausted block remains failed across preservation, retries and new packets."""

import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_failed as failed
from v4_runtime import Blocked, digest, encode, read, write


def test_backup_includes_both_names_of_release_and_rejects_unexpected_links(tmp_path):
    root, run = tmp_path / "collector", tmp_path / "run"
    (root / "controller").mkdir(parents=True)
    run.mkdir()
    write(run / "state.json", {"status": "blocked"})
    owner = root / "controller/owner"
    owner.write_bytes(b"original")
    (owner.parent / "released-marker").hardlink_to(owner)
    path = tmp_path / "save.tar.gz"

    def save():
        with tarfile.open(path, "w:gz") as tar:
            tar.add(root, "collector")
            tar.add(run, "run")
        return failed.backup(path, "collector", "run")

    pin = digest(b"original")
    assert save()["collector"] == digest(
        encode({"controller/owner": pin, "controller/released-marker": pin})
    )
    (run / "alias").symlink_to(owner)
    with pytest.raises(Blocked, match="unexpected backup entry"):
        save()


@pytest.fixture
def rejection(tmp_path, monkeypatch):
    import supervise_recursive_bulk

    monkeypatch.setattr(
        supervise_recursive_bulk,
        "exact_cleanup",
        lambda f: {"kind": "exact-owned-export-clean"},
    )
    write(tmp_path / "native-clock.json", {"pts": [2, 3]})
    write(tmp_path / "native_pts.json", [0, 1])
    write(tmp_path / "native.mp4", b"original")
    events = [{"event": "start-intent"}, {"event": "start-confirmed"}] + [
        {
            "event": "dispatch-scene",
            "verified": False,
            "error": "visible deck differs from the supplied deck reference",
        }
        for _ in range(10)
    ]
    events.extend(
        [
            {"event": "verified-export"},
            {
                "event": "stopped",
                "error": "settled stock scene did not match before the motion dispatch deadline",
            },
        ]
    )
    for i, row in enumerate(events):
        row["host_s"] = i
    monkeypatch.setattr(failed, "events", lambda path: events)
    return events


def test_final_recording_is_never_an_admission(rejection, tmp_path):
    assert failed.rejected(tmp_path)["frames"] == 2
    rejection[3]["verified"] = True
    with pytest.raises(Blocked):
        failed.rejected(tmp_path)
    rejection[3]["verified"] = False
    rejection.insert(-2, {"event": "player-started"})
    with pytest.raises(Blocked):
        failed.rejected(tmp_path)


@pytest.mark.parametrize("local_status", ["sent", "notifying", "expired"])
def test_no_close_on_pending_or_unconfirmed_alert(tmp_path, local_status):
    status = {
        "run": "a",
        "seq": 3,
        "closed": False,
        "cycle": "round4i",
        "next": None,
        "incident": {"sent": False, "id": "s"},
        "delivered": 1,
    }
    phone = SimpleNamespace(
        pending=lambda: None, state=lambda: {"status": local_status, "sequence": "s"}
    )
    seen = []

    def finish(*args):
        seen.append(args)
        status.update(seq=4, closed=True)

    watch = SimpleNamespace(
        call=lambda: status.copy(), run="a", report=finish, phone=phone
    )

    def close(apply=True):
        return failed.settle_monitor(watch, tmp_path, "round4i", tmp_path, apply)

    with pytest.raises(Blocked):
        close()
    status["incident"]["sent"] = True
    phone.pending = lambda: 100
    with pytest.raises(Blocked):
        close()
    phone.pending = lambda: None
    status["incident"]["id"] = "different"
    with pytest.raises(Blocked):
        close()
    status["incident"]["id"] = "s"
    status["delivered"] = 0
    with pytest.raises(Blocked):
        close()
    status["delivered"] = 1
    assert close(False) == 1 and not seen
    assert close() == close() == 1 and seen == [("finish", "done", "round4i")]
    assert read(tmp_path / "incident.json")["closed"] is False


def test_preservation_replays_after_lost_close_reply(tmp_path, monkeypatch):
    import v4_cycle
    import v4_release
    from v4_preflight import tree

    folder = tmp_path / "V4-RUN-r"
    phase = folder / "round4i"
    phase.mkdir(parents=True)
    root = tmp_path / "collector"
    cap = root / "captures"
    cap.mkdir(parents=True)
    for name in (
        "campaign.lock",
        "offline-label-worker.lock",
        "attachment-transition.lock",
        "PAUSE",
    ):
        write(cap / name, b"")
    rig = SimpleNamespace(evidence=tmp_path, idle=lambda holds: None)
    c = SimpleNamespace(
        root=root,
        holds=(folder / "STOP",),
        proof=tmp_path / "proof",
        control=tmp_path / "control",
        directory=phase,
    )
    monkeypatch.setattr(v4_cycle, "Cycle", lambda *a: c)
    monkeypatch.setattr(v4_cycle, "quiet", lambda *a: None)
    monkeypatch.setattr(
        v4_release,
        "campaign",
        lambda *a: {"run": "r", "cycles": [{"tranche": "round4i-20261214"}]},
    )
    write(folder / "state.json", {"status": "blocked"})
    backed = {p.name: digest(encode(tree(p))) for p in (root, folder)}
    monkeypatch.setattr(
        failed,
        "inspect_stop",
        lambda *a: ({"run": "r", "key": "k", "clips": 0}, {"attempts": 3}),
    )
    calls = []

    def monitor(*args):
        calls.append(args[-1])
        if args[-1]:
            if len(calls) == 2:
                raise ConnectionError
            write(folder / "failed-cycle/watch-closed.json", {"closed": True})
        return 1

    monkeypatch.setattr(failed, "settle_monitor", monitor)

    def settle(apply=True):
        return failed.preserve(rig, tmp_path, "k", object(), backed, apply)

    backed["collector"] = "wrong"
    with pytest.raises(Blocked):
        settle()
    backed["collector"] = digest(encode(tree(root)))
    assert settle(False)[0]["clips"] == 0 and root.exists()
    with pytest.raises(ConnectionError):
        settle()
    assert not root.exists() and (folder / "STOP").is_file()
    assert settle() == settle()
    assert calls == [False, True, True]
    assert read(folder / "state.json") == {"status": "blocked"}
    assert not (folder / "finished.json").exists()
    assert (folder / "failed-cycle/collector/captures/PAUSE").exists()


def test_rejected_scene_produces_specific_safe_incident(
    tmp_path, rejection, monkeypatch
):
    import v4_timing
    from v4_cycle import stop_reason
    from v4_phone import REASONS, notice
    from v4_runner import report_failure

    rid = "recursive-v2-3m155-100001"
    cap = tmp_path / "captures"
    (cap / rid).mkdir(parents=True)
    write(cap / rid / "events.jsonl", b"")
    book = {
        "manifest_sha256": write(
            tmp_path / "manifest.json", {"recordings": [{"id": rid}]}
        )
    }
    monkeypatch.setattr(v4_timing, "events", lambda path: rejection)
    why = stop_reason(cap, {"stage": "verify-stop"}, book)
    assert report_failure("capture", why) == "scene"

    def alert(detail):
        from v4_runtime import replace

        replace(
            tmp_path / "state.json",
            {
                "run": "r",
                "status": "blocked",
                "incident": "scene",
                "incident_detail": detail,
            },
        )
        return notice(tmp_path, "r", "scene")

    assert "deck" in alert(why)
    assert alert("private error") == REASONS["scene"]
    rejection[-1]["error"] = "helper did not become the foreground app"
    assert "foreground" in alert(stop_reason(cap, {"stage": "verify-stop"}, book))
    assert notice(tmp_path, "different", "scene") == REASONS["scene"]


@pytest.fixture
def withheld_video(tmp_path, monkeypatch):
    import finalize_deferred_native as native

    take = tmp_path / "take"
    take.mkdir()
    pin = write(take / "native.mp4", b"stock")
    proof = {
        "schema": "pico-independent-video-clock-v1",
        "max_position_error": 0.02,
        "max_time_us": 5000,
        "status": "withheld",
        "video_sha256": pin,
        "receipts_sha256": write(take / "receipts.json", {}),
    }
    write(take / "export.json", {"sha256": pin})
    write(take / "native_pts.json", [1, 2, 169])
    write(take / "cleanup.json", {"remaining_uuids": []})
    write(take / "clock-evidence.json", proof)
    monkeypatch.setattr(
        native,
        "verify_deferred_finalization",
        lambda p: {"capture": {"status": "captured"}},
    )
    return take


@pytest.mark.parametrize(
    "wrong",
    [
        "video",
        "clock",
        "receipt",
        "admission",
        "labels",
        "worker-registration",
        "repeated-pts",
        "limit",
        "position",
        "duration",
        "pending",
    ],
)
def test_withheld_timing_requires_the_entire_receipt(withheld_video, wrong):
    from v4_runtime import replace

    take = withheld_video
    assert failed.timing_withheld(take)["first_to_last_seconds"] == 168
    path = take / "clock-evidence.json"
    if wrong == "video":
        replace(take / "native.mp4", b"changed")
    if wrong == "receipt":
        replace(take / "receipts.json", {"changed": 1})
    if wrong in ("admission", "labels", "worker-registration"):
        write(take / (wrong + ".json"), {})
    if wrong == "repeated-pts":
        replace(take / "native_pts.json", [1, 2, 2, 169])
    if wrong == "clock":
        replace(path, dict(read(path), status="passed"))
    if wrong == "limit":
        replace(path, dict(read(path), max_time_us=5100))
    if wrong == "position":
        replace(path, dict(read(path), max_position_error=0.021))
    if wrong == "duration":
        replace(take / "native_pts.json", [0, 181])
    if wrong == "pending":
        replace(take / "cleanup.json", {"remaining_uuids": ["unsettled"]})
    with pytest.raises(Blocked):
        failed.timing_withheld(take)


@pytest.mark.parametrize(
    "bad",
    [
        "valid",
        "nonzero",
        "cap",
        "pending",
        "different",
        "ambiguous",
        "credit",
        "worker",
    ],
)
def test_timing_hold_can_only_spend_the_unfinished_sibling(tmp_path, bad, monkeypatch):
    import run_timed_pico_capture_ahead as ahead
    import supervise_recursive_bulk as bulk
    import v4_guard_stop as guard
    from v4_runtime import replace

    ids = ["recursive-3m155-0000" + str(i) for i in (1, 2, 3)]
    root = tmp_path / "collector"
    c = SimpleNamespace(root=root)
    cap = root / "captures"
    cap.mkdir(parents=True)
    write(
        root / "manifest.json",
        {"quotas": [], "recordings": [{"id": rid} for rid in ids]},
    )
    ledger = {
        "recordings": {},
        "capture_failures": {},
        "retry_clean_faults": 3,
        "pending_exports": [],
    }
    for i, rid in enumerate(ids[:2], 1):
        take = cap / rid
        (take / "retry-recovery").mkdir(parents=True)
        events = write(take / "events.jsonl", b"")
        pin = write(
            take / "retry-recovery/proof.json",
            {
                "status": "clean-failed-capture",
                "events_sha256": events,
                "recording_uuid": "original",
            },
        )
        write(take / "export.json", {"uuid": "original"})
        write(take / "native_pts.json", [0, 2])
        ledger["capture_failures"][rid] = {
            "status": "permanently withheld",
            "proof_sha256": pin,
        }
        ledger["recordings"][rid] = (
            "failed capture; recovered clean; permanently withheld"
        )
    ledger["recordings"][ids[-1]] = "withheld independent timing evidence"
    last = root / "batch-01/restore-transaction/tunnel-batch-001"
    last.mkdir(parents=True)
    write(
        last / "result.json",
        {
            "status": "stopped",
            "reason": ahead.HANDOFF,
            "attempts": 1,
            "returncode": int(bad == "worker"),
        },
    )
    charged = {"earlier": ids[:1], "id": ids[1]}
    book = {"target": 73, "withheld": charged}
    progress = {
        "clips": int(bad == "nonzero"),
        "complete": False,
        "recordings": 3,
        "smoke": True,
        "stop": None,
    }
    local = {
        "status": {"progress": progress, "wrapper_returncode": 0},
        "error": "RuntimeError('no admitted clips for handoff')",
    }
    monkeypatch.setattr(
        ahead,
        "snapshot",
        lambda *a, **kw: {
            "state": ledger,
            "pending": [1] if bad == "pending" else [],
            "faults": ids[:2],
        },
    )
    monkeypatch.setattr(ahead, "consecutive_fault_cap", lambda *a: bad == "cap")
    monkeypatch.setattr(ahead, "rows_for", lambda *a: [])
    monkeypatch.setattr(bulk, "campaign_progress", lambda *a: progress)
    monkeypatch.setattr(bulk, "quotas", lambda *a: {})
    monkeypatch.setattr(
        bulk, "exact_cleanup", lambda *a: {"kind": "exact-owned-export-clean"}
    )
    monkeypatch.setattr(guard, "timeout", lambda *a: bad != "ambiguous")
    monkeypatch.setattr(guard, "active", lambda *a: charged)
    monkeypatch.setattr(guard, "guard_folder", lambda *a: tmp_path)
    monkeypatch.setattr(failed, "timing_withheld", lambda *a: {"frames": 15})
    monkeypatch.setattr(
        failed,
        "remaining_validation",
        lambda *a: {"remaining_plans": {"new": "checked"}},
    )
    if bad == "different":
        replace(cap / ids[0] / "export.json", {"uuid": "different"})
    if bad == "credit":
        ledger["recordings"][ids[-1]] = "admitted"

    def inspect():
        return failed.settled_block(c, root, book, local, ledger, ids)

    if bad != "valid":
        with pytest.raises(Blocked):
            inspect()
    else:
        timing, policy = inspect()
        assert len(timing["guards"]) == 2 and timing["frames"] == 15
        assert policy == {"remaining_plans": {"new": "checked"}}


def test_single_wrapper_verifies_each_failed_clock_before_charging_all_plans(
    tmp_path, withheld_video, monkeypatch
):
    import shutil

    import run_timed_pico_capture_ahead as ahead
    import supervise_recursive_bulk as bulk
    import v4_guard_stop as guard
    from v4_runtime import replace

    ids = [f"recursive-v2-3m155-20000{n}" for n in range(3)]
    root = tmp_path / "collector"
    cap = root / "captures"
    txn = root / "batch-01/restore-transaction"
    cap.mkdir(parents=True)
    manifest = {"recordings": [{"id": rid} for rid in ids], "quotas": []}
    write(root / "manifest.json", manifest)
    for i, rid in enumerate(ids, 1):
        shutil.copytree(withheld_video, cap / rid)
        tunnel = txn / f"tunnel-batch-{i:03d}"
        tunnel.mkdir(parents=True)
        write(
            tunnel / "result.json",
            {
                "status": "stopped",
                "reason": ahead.HANDOFF,
                "attempts": 1,
                "returncode": 0,
            },
        )
    ledger = {
        "recordings": dict.fromkeys(ids, "withheld independent timing evidence"),
        "capture_failures": {},
    }
    progress = {
        "clips": 0,
        "smoke": True,
        "complete": False,
        "recordings": 3,
        "stop": None,
    }
    result = {
        "status": {"progress": progress, "wrapper_returncode": 0},
        "error": "RuntimeError('no admitted clips for handoff')",
    }
    cycle = SimpleNamespace(root=root)
    monkeypatch.setattr(guard, "active", lambda c: None)
    monkeypatch.setattr(ahead, "rows_for", lambda p: [])
    monkeypatch.setattr(
        ahead,
        "snapshot",
        lambda *a, **kw: {"state": ledger, "pending": [], "faults": []},
    )
    monkeypatch.setattr(ahead, "consecutive_fault_cap", lambda *a: False)
    monkeypatch.setattr(bulk, "campaign_progress", lambda *a: progress)
    monkeypatch.setattr(bulk, "quotas", lambda *a: {})
    monkeypatch.setattr(
        failed, "remaining_validation", lambda *args: {"spent_plans": ids}
    )

    def inspect():
        return failed.settled_block(cycle, root, {"target": 73}, result, ledger, ids)

    detail, policy = inspect()
    assert detail["guards"] == [] and list(detail["timing_rejections"]) == ids
    assert policy == {"spent_plans": ids}
    tunnel = txn / "tunnel-batch-002/result.json"
    ok = read(tunnel)
    replace(tunnel, dict(ok, attempts=2))
    with pytest.raises(Blocked):
        inspect()
    replace(tunnel, ok)
    replace(cap / ids[0] / "cleanup.json", {"remaining_uuids": ["not empty"]})
    with pytest.raises(Blocked):
        inspect()
    replace(cap / ids[0] / "cleanup.json", {"remaining_uuids": []})
    write(cap / ids[1] / "admission.json", {})
    with pytest.raises(Blocked):
        inspect()


def test_timing_prices_both_guard_exits_then_direct_settlement(tmp_path):
    folder, root = tmp_path / "run", tmp_path / "current"
    folder.mkdir()

    def stamp(i):
        return f"2026-12-14T00:00:{i:02d}Z"

    def log(path, events):
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, b"".join(encode({"utc": stamp(t), "phase": p}) for t, p in events))

    write(folder / "events.jsonl", b"")
    for i, attempt in enumerate(
        [
            folder / "round4i-guard-01/collector",
            folder / "round4i-guard-02/collector",
            root,
        ]
    ):
        start = 10 * i
        stop = [(start + 5, "verify-stop")] if i < 2 else []
        log(
            attempt / "controller/events.jsonl",
            [(start, "collect"), *stop, (start + 8, "settle")],
        )
        log(
            attempt / "batch-01/restore-transaction/events.jsonl",
            [(start + 1, "capture"), (start + 4, "restore")],
        )
    detail = failed.timing(folder, root, stamp(0), stamp(30))
    assert [a["phase_seconds"]["restore"] for a in detail["attempts"]] == [1, 1, 4]
    assert sum(detail["phase_seconds"].values()) == 30


def test_stop_notices_distinguish_withholds_from_the_hardware_cap(tmp_path):
    from v4_cycle import stop_reason
    from v4_phone import REASONS, notice
    from v4_runner import report_failure
    from v4_runtime import replace

    cap = tmp_path / "captures"
    ids = [f"recursive-3m155-10003{x}" for x in range(3)]
    for rid in ids:
        (cap / rid).mkdir(parents=True)
    pin = write(
        tmp_path / "manifest.json", {"recordings": [{"id": rid} for rid in ids]}
    )
    book = {"manifest_sha256": pin, "plans": dict.fromkeys(ids, "fixed")}
    ledger = {
        "manifest_sha256": pin,
        "recordings": dict.fromkeys(ids, "withheld independent timing evidence"),
        "pending_exports": [],
        "retry_clean_faults": 3,
    }
    replace(cap / "campaign.json", ledger)

    def alert(stage, code):
        detail = stop_reason(cap, {"stage": stage, "progress": {"clips": 0}}, book)
        assert report_failure(stage, detail) == code
        replace(
            tmp_path / "state.json",
            {
                "run": "r",
                "status": "blocked",
                "incident": code,
                "incident_detail": detail,
            },
        )
        return notice(tmp_path, "r", code)

    assert "independent timing" in alert("settle", "capture")
    ledger["pending_exports"] = [ids[0]]
    replace(cap / "campaign.json", ledger)
    assert alert("settle", "capture") == REASONS["capture"]
    write(
        cap / ids[-1] / "events.jsonl",
        encode({"event": "motion-guard-stopped", "reason": "guard-read-timeout"})
        + encode({"event": "stopped", "error": "private diagnostic"}),
    )
    assert "timed out" in alert("verify-stop", "capture")
    replace(
        cap / "campaign.json", dict(ledger, capture_failures={rid: {} for rid in ids})
    )
    message = alert("verify-stop", "stop")
    assert "fault cap" in message and "private" not in message
    assert notice(tmp_path, "elsewhere", "stop") == REASONS["stop"]
