"""Exercise the read-only exporter, local verification, timeline and plan pool."""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_receive as recv
import v4_reclaim as reclaim
import v4_runtime as rt
import v4_storage as storage
from test_drive_archive import recording
from test_v4_storage import closed

# Imported fixtures must remain visible to pytest.
__all__ = ["closed", "recording"]

RID = "recursive-v2-3m155-100001"
SLUG = "round4i-20261214"
RUN = "f" * 32
COMMIT = "b" * 40


def put(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    return rt.write(path, row)


@pytest.mark.parametrize(
    "count,recorded,scene",
    [(0, False, None), (1, False, None), (2, False, None), (1, True, None),
     (2, True, None), (0, False, "opening"), (1, True, "opening"),
     (2, True, "opening"), (1, True, "later")],
)
def test_ssh_export_only_selected_receipts_and_timings(tmp_path, count, recorded, scene):
    ids = ["recursive-v3-3m155-100002", "recursive-3m155-100003"][:count]
    home = tmp_path.resolve()
    packages = home / "trueskate-ai-releases"
    pkg = packages / ("v4-campaign-" + COMMIT[:10] + "-" + RUN[:10])
    spec = {"run": RUN, "commit": COMMIT, "cycles": [{"tranche": SLUG}]}
    if ids:
        spec["previous_setup"] = (
            {"withhold_first": ids[0]} if count == 1 else {"withheld_ids": ids}
        )
    if recorded:
        spec["previous_setup"] = {"guard": ids[0], "withheld_ids": [ids[0]]}
    if scene:
        spec["rolling_pair"] = True
        spec["previous_setup"] = {
            "key": "previous", "package": "original", "scene_retry": "newark-current"
        }
        if scene == "later":
            spec["cycles"].insert(0, {"tranche": "round4h-20261214"})
    key = put(pkg / "campaign.json", spec)
    root = home / "trueskate-evidence"
    storage_dir = root / ("IDM-DRIVE-TRANCHE-" + SLUG.upper())
    cycle = root / ("V4-RUN-" + RUN) / "round4i"
    c = root / ("M1-RECURSIVE-" + SLUG.upper())
    take = c / "captures" / RID
    put(
        take / "events.jsonl",
        {
            "event": "foreground-read-counts",
            "host_s": 2,
            "completed": 1,
            "poll_host_monotonic_s": [[1, 1.18], [1.68, None]],
            "poll_http_host_monotonic_s": [[1.02, 1.17, 1.18], [1.69, None, None]],
            "token": "sensitive",
        },
    )
    put(take / "native.mp4", b"sensitive")
    put(take / "native_pts.json", [13.0, 13.02, 13.044])
    put(
        take / "recorder-timing.jsonl",
        {"host_s": 2, "step": "stop", "reply_s": 1, "other": "sensitive"},
    )
    put(c / "controller/events.jsonl", {"utc": rt.utc(), "phase": "collect"})
    put(c / "manifest.json", {})
    ledger = {}
    for i, spent in enumerate(ids):
        prior = cycle.parent / (
            "stopped-calibration" if not i else "stopped-calibration-02"
        )
        if recorded:
            prior = cycle.parent / f"round4i-guard-{i + 1:02d}"
        files = {}
        for name in (
            "controller/events.jsonl",
            "batch-01/restore-transaction/events.jsonl",
        ):
            files[name] = put(prior / "collector" / name, {"phase": "capture"})
        intent = put(
            prior / "intent.json",
            {
                "recorded": recorded,
                "replacement": key if i + 1 == count or recorded else "previous",
                "key": key if recorded and (i or scene) else "previous",
                "withheld": spent,
                "earlier": ids[:i],
                "files": files,
            },
        )
        put(prior / "preserved.json", {"physical_attempts": 1, "intent": intent})
        proof = put(
            c / "captures" / spent / "retry-recovery/proof.json",
            {"recording_uuid": "protected"} if recorded else {"reviewed_stop": intent},
        )
        if recorded:
            put(
                prior / "collector/captures" / spent / "retry-recovery/proof.json",
                {"recording_uuid": "protected"},
            )
        ledger.setdefault("capture_failures", {})[spent] = {"proof_sha256": proof}
        put(c / "captures" / spent / "anchors-before/phone-clock.jsonl", b"sensitive")
    put(c / "captures/campaign.json", ledger)
    put(c / "batch-01/restore-transaction/events.jsonl", {})
    put(
        cycle.parent / "events.jsonl",
        {
            "utc": rt.utc(),
            "event": "blocked",
            "phase": "prepare",
            "tranche": SLUG,
            "reason": "sensitive",
        },
    )
    deadline = rt.utc()
    put(cycle.parent / "started.json", {"deadline": deadline})
    if scene:
        old = cycle.parent / "setup-without-recording"
        ctrl = "controller/events.jsonl"
        setup = put(old / "collector" / ctrl, {"phase": "heal"})
        intent = put(old / "intent.json", {
            "key": "previous", "replacement": key, "deadline": deadline,
            "files": {ctrl: setup},
        })
        put(old / "preserved.json", {"physical_attempts": 0, "intent": intent})
    put(cycle.parent / "heartbeat.json", b"sensitive")
    gate = {
        "tranche": SLUG,
        "rig_released": True,
        "lease": "verify-test",
        "released_at": rt.utc(),
        "mode": "reclaim",
    }
    collector = {"handoff": {"reserved_ids": [RID], "recording_ids": [RID]}}
    collector["handoff"]["reserved_ids"].extend(ids)
    put(
        cycle / "verified.json",
        {"tranche": SLUG, "storage": gate, "collector": collector},
    )
    for name in ("estimate.json", "accuracy.json", "start.json"):
        put(cycle / name, {})
    put(storage_dir / "storage-handback.json", gate)
    for name in (
        "storage-result.json",
        "storage-events.jsonl",
        "sample-restore.json",
        "verify-test/inventory.json",
        "queue/handoff.json",
        "queue/training-bundle.index",
        "queue/training-bundle-receipt.json",
        "queue/receipts/" + RID + ".index",
        "queue/receipts/" + RID + ".json",
        "originals/" + RID + ".intent",
        "originals/" + RID + ".done",
        "verifier-" + COMMIT[:10] + "/STORAGE-RELEASE.json",
    ):
        put(storage_dir / name, {})
    put(pkg / "storage-round4i/collector-result.json", collector)
    put(pkg / "storage-round4i/storage-plan.json", {})

    def export():
        return recv.export(home, key, RUN, COMMIT, SLUG)

    data = export()
    assert b"sensitive" not in b"".join(data.values())
    assert ("setup.jsonl" in data) == (scene == "opening")
    if scene == "opening":
        # A matching hash alone cannot turn a physical attempt into empty setup.
        for bad in ({"key": "wrong"}, {"replacement": "wrong"}, {"recorded": True},
                    {"deadline": "later"}, {"files": {ctrl: "wrong"}}):
            original = rt.read(old / "intent.json")
            rt.replace(old / "intent.json", dict(original, **bad))
            rt.replace(old / "preserved.json", {
                "physical_attempts": 0, "intent": rt.sha(old / "intent.json")
            })
            with pytest.raises(ValueError):
                export()
            rt.replace(old / "intent.json", original)
            rt.replace(old / "preserved.json", {"physical_attempts": 0, "intent": intent})
        rt.replace(old / "preserved.json", {"physical_attempts": 1, "intent": intent})
        with pytest.raises(ValueError):
            export()
        rt.replace(old / "preserved.json", {"physical_attempts": 0, "intent": intent})
    if recorded:
        for i, rid in enumerate(ids):
            assert json.loads(data[f"guard-{i + 1:02d}.json"]) == {
                "id": rid,
                "attempts": 1,
                "recording_starts": 1,
            }
        assert "calibration.json" not in data
    if count == 2 and not recorded:
        assert json.loads(data["calibration-02.json"])["id"] == ids[1]
    if ids and not recorded:
        spent = ids[0]
        assert json.loads(data["calibration.json"]) == {
            "id": spent,
            "attempts": 1,
            "recording_starts": 0,
        }
        assert (
            "calibration-controller.jsonl" in data
            and "calibration-transaction.jsonl" in data
        )
        assert "setup.jsonl" not in data
    measured = json.loads(data["takes/" + RID + ".json"])["measured"]
    assert (
        measured["media"] == {"frames": 3, "first_to_last_seconds": 0.044}
        and measured["recorder"][0]["reply_s"] == 1
        and measured["foreground"]["completed"] == 1
        and measured["foreground"]["poll_http_host_monotonic_s"]
        == [[1.02, 1.17, 1.18], [1.69, None, None]]
    )
    rt.append(
        cycle.parent / "events.jsonl",
        {"utc": rt.utc(), "event": "resuming", "phase": "recover", "tranche": SLUG},
    )
    assert export() == data
    mirror = home / "mirror"
    recv.stage(mirror, {"estimate.json": data["estimate.json"]})
    recv.stage(mirror, data)
    recv.stage(mirror, export())
    with pytest.raises(rt.Blocked):
        recv.stage(mirror, {"estimate.json": b"different"})
    rt.replace(take / "native_pts.json", [13.0, 13.0])
    with pytest.raises(ValueError):
        export()
    rt.replace(take / "native_pts.json", [13.0, 13.02, 13.044])
    stats = rt.read(take / "events.jsonl")
    extra = {
        "poll_socket_host_monotonic_s": [[1.03, 1.15], [1.70, None]],
        "poll_tcp_counters": [[0, None, 0, 170, 0], None],
    }
    rt.replace(take / "events.jsonl", {**stats, **extra})
    updated = json.loads(export()["takes/" + RID + ".json"])["measured"]
    assert updated["foreground"] == {**measured["foreground"], **extra}
    for bad in (
        {"poll_socket_host_monotonic_s": [[1.03, "sensitive"], [1.70, None]]},
        {"poll_socket_host_monotonic_s": [[1.03, True], [1.70, None]]},
        {"poll_socket_host_monotonic_s": [[1.03, 1.15]]},
        {"poll_tcp_counters": [[0, None, 0, "sensitive", 0], None]},
        {"poll_tcp_counters": [[0, None, 0, -1, 0], None]},
        {"poll_tcp_counters": [[0, None, 0, True, 0], None]},
        {"poll_tcp_counters": [[0, None, 0, 2**64, 0], None]},
        {"poll_tcp_counters": [[0, 0, 170, 0], None]},
        {"poll_tcp_counters": [None]},
        {"poll_tcp_counters": [None] * 361, "poll_host_monotonic_s": [[1, 2]] * 361,
         "poll_http_host_monotonic_s": None, "poll_socket_host_monotonic_s": None},
    ):
        rt.replace(take / "events.jsonl", {**stats, **extra, **bad})
        with pytest.raises(ValueError):
            export()
    stats["poll_http_host_monotonic_s"][0][1] = "sensitive"
    rt.replace(take / "events.jsonl", stats)
    with pytest.raises(ValueError):
        export()
    (take / "events.jsonl").unlink()
    (take / "events.jsonl").symlink_to(cycle.parent / "heartbeat.json")
    with pytest.raises(ValueError):
        export()


@pytest.mark.parametrize(
    "name", ["../outside.json", "/outside.json", "foreign.py", "sub/../../data.json"]
)
def test_unsafe_delivery_path_never_published(tmp_path, name):
    with pytest.raises(rt.Blocked):
        recv.stage(tmp_path / "private", {name: b"x"})


@pytest.fixture
def mirror(closed, monkeypatch):
    step, store = closed
    monkeypatch.setattr(reclaim, "RELEASE", storage.RELEASE)
    monkeypatch.setattr(reclaim, "inactive", lambda *a: None)
    monkeypatch.setattr(reclaim, "durable_auth", lambda *a: None)
    beginning = datetime.fromisoformat(
        step.result["collector_released_at"]
    ) - timedelta(minutes=30)

    def instant(seconds):
        return (beginning + timedelta(seconds=seconds)).isoformat()

    def series(pairs):
        return b"".join(rt.encode({"utc": instant(t), "phase": s}) for t, s in pairs)

    root = step.rig.home / "mirror"
    run_dir = step.rig.evidence / ("V4-RUN-" + RUN)
    pointer = {"run": RUN, "commit": COMMIT, "key": "pinned"}
    signature = put(run_dir / "started.json", pointer)
    version = storage.RELEASE / "STORAGE-RELEASE.json"
    pins = dict(rt.read(version), storage=COMMIT)
    pin = rt.replace(version, pins)
    plan = dict(
        step.plan,
        release_sha256=pin,
        supervisor={"run": RUN, "started_sha256": signature},
    )
    plan_key = rt.replace(step.control / "storage-plan.json", plan)
    step = storage.Storage(step.rig, step.control, plan_key)
    step.run_copy()
    gate = reclaim.finish(step, plan_key, "reclaim")
    verified = {
        "tranche": SLUG,
        "collector": step.result,
        "storage": gate,
        "started": instant(0),
    }
    material = {
        "version/STORAGE-RELEASE.json": rt.encode(pins),
        "control/storage-plan.json": rt.encode(plan),
        "control/collector-result.json": (
            step.control / "collector-result.json"
        ).read_bytes(),
        "verified.json": rt.encode(verified),
        "started.json": rt.encode(pointer),
        "start.json": rt.encode({"utc": instant(0), "tranche": SLUG, "key": "pinned"}),
        "setup.jsonl": series([(12, "preflight"), (20, "heal")]),
        "setup-preserved.json": rt.encode({"physical_attempts": 0}),
        "runner.jsonl": rt.encode(
            {"utc": instant(40), "phase": "capture", "code": "wda", "event": "blocked"}
        )
        + rt.encode({"utc": instant(240), "phase": "recover", "event": "resuming"}),
        "controller.jsonl": series(
            [(300, "preflight"), (400, "collect"), (1600, "settle"), (1760, "close")]
        ),
        "transaction.jsonl": series(
            [(430, "install"), (440, "capture"), (1200, "native"), (1500, "restored")]
        ),
        "takes/take.json": rt.encode(
            {
                "events": [
                    {"host_s": t, "event": e}
                    for t, e in (
                        (1, "start-intent"),
                        (5, "start-confirmed"),
                        (172, "display-observer-closed"),
                    )
                ]
            }
        ),
        "ledger.json": (step.capture / "campaign.json").read_bytes(),
        "manifest.json": (step.capture.parent / "manifest.json").read_bytes(),
        "accuracy.json": b"{}",
        "inventory.json": (step.proof / gate["lease"] / "inventory.json").read_bytes(),
    }
    for name in (
        "storage-result.json",
        "storage-handback.json",
        "storage-events.jsonl",
        "sample-restore.json",
        "queue/handoff.json",
        "queue/training-bundle.index",
        "queue/training-bundle-receipt.json",
        "queue/receipts/take.json",
        "queue/receipts/take.index",
        "originals/take.intent",
        "originals/take.done",
    ):
        material[name] = (step.proof / name).read_bytes()
    recv.stage(root, material)
    prior = [{"collector": {"handoff": {"reserved_ids": [str(i)]}}} for i in range(8)]
    monkeypatch.setattr(recv, "previous", lambda p, t: prior)
    spec = {
        "run": RUN,
        "commit": COMMIT,
        "cycles": [{"tranche": SLUG, "limit": 73}],
        "reclamation": "reclaim",
        "files": {},
        "prior": prior,
        "preview": rt.read(root / "manifest.json"),
        "archive_sha256": pins["collector_release_tar_sha256"],
        "indexes": {"take.json": "plan"},
    }
    return root, spec, store, verified


@pytest.mark.parametrize("fixed_storage", [False, True])
def test_laptop_verifies_real_fixture_before_publication(mirror, fixed_storage):
    root, spec, store, record = mirror
    if fixed_storage:
        spec["fixed_storage"] = True
        spec["exclude_h_pause"] = True
    report = recv.verify(root, spec, "pinned", SLUG, store)
    assert report == record and recv.verify(root, spec, "pinned", SLUG, store) == report
    times = rt.read(root / "timing.json")
    assert times["attempts"][0]["confirmed_to_close_seconds"] == 167
    assert (
        times["phase_seconds"]["interrupted"] == 200
        and times["blocked"][0]["code"] == "wda"
    )
    assert sum(part["seconds"] for part in times["partitions"]) == pytest.approx(
        times["seconds"]
    )
    assert times["device_seconds_until_pack"]["native"] == 300
    pool = root / "pool"
    pool.mkdir()
    recv.publish(pool, spec, report)
    recv.publish(pool, spec, report)
    start = rt.read(pool / "round4i-started.json")
    assert start["token"] == record["started"]
    assert ("fixed_storage" in start) is fixed_storage
    assert start.get("fixed_storage", False) is fixed_storage
    assert start.get("exclude_h_pause", False) is fixed_storage
    assert rt.read(pool / "round4i-result.json") == report["collector"]
    assert rt.read(pool / "round4i-storage-handback.json") == report["storage"]
    rt.replace(pool / "round4i-result.json", {})
    with pytest.raises(rt.Blocked, match="conflicting"):
        recv.publish(pool, spec, report)


@pytest.mark.parametrize(
    "change", ["build", "local", "remote", "cleanup", "inventory", "launcher"]
)
def test_untrusted_receipt_does_not_enter_pool(mirror, change):
    root, spec, store, _record = mirror
    if change == "build":
        spec["files"] = {"new": "foreign"}
    elif change == "local":
        rt.replace(root / "ledger.json", {})
    elif change == "remote":
        store.files[next(iter(store.files))] += b"bad"
    elif change == "cleanup":
        path = root / "originals/take.done"
        rt.replace(path, dict(rt.read(path), observed_absent=False))
    elif change == "inventory":
        rt.replace(root / "inventory.json", {})
    elif change == "launcher":
        rt.replace(root / "started.json", {})
    with pytest.raises((rt.Blocked, ValueError, KeyError)):
        recv.verify(root, spec, "pinned", SLUG, store)
    assert not (root / "independent-cloud-verification.json").exists()


def test_spent_calibration_and_pause_are_separate_from_fresh_session(mirror):
    root, spec, store, record = mirror
    base = datetime.fromisoformat(record["started"])

    def stamp(seconds):
        return (base + timedelta(seconds=seconds)).isoformat()

    put(root / "calibration.json", {"id": RID, "attempts": 1, "recording_starts": 0})
    for t, name in [(245, "bind"), (250, "collect"), (275, "verify-stop")]:
        rt.append(
            root / "calibration-controller.jsonl", {"utc": stamp(t), "phase": name}
        )
    for t, name in [(251, "install"), (255, "capture"), (265, "restore")]:
        rt.append(
            root / "calibration-transaction.jsonl", {"utc": stamp(t), "phase": name}
        )
    rt.append(
        root / "runner.jsonl",
        {"utc": stamp(276), "phase": "capture", "event": "blocked", "code": "capture"},
    )
    rt.append(
        root / "runner.jsonl",
        {"utc": stamp(295), "phase": "recover", "event": "resuming"},
    )
    recv.verify(root, spec, "pinned", SLUG, store)
    times = rt.read(root / "timing.json")
    assert times["stopped_calibrations"][0]["phase_seconds"]["capture"] == 10
    assert times["phase_seconds"]["interrupted capture"] == 25
    assert times["phase_seconds"]["interrupted"] == 219
    assert times["device_seconds_until_pack"]["native"] == 300
    assert sum(times["device_seconds_until_pack"].values()) == 1360
    assert sum(p["seconds"] for p in times["partitions"]) == pytest.approx(
        times["seconds"]
    )
