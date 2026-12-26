"""Full offline V4 storage handoff, with only the network and movie exporter replaced."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_drive_archive import Store, dump, recording

# Imported fixtures must remain visible to pytest.
__all__ = ["recording"]

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import assemble_timed_pico_corpus as assembler
import v4_runtime as rt
import v4_storage as storage
from trueskate_ai.data import drive_archive as ar


@pytest.fixture
def closed(recording, tmp_path, monkeypatch):
    root, _, _, original, _, folder, _ = recording
    from trueskate_ai.idm.timed_dataset import load_bundle

    (folder / "take").mkdir()
    (folder / "frames.npy").rename(folder / "take/frames.npy")
    manifest = json.loads((folder / "bundle.json").read_bytes())
    manifest["recordings"][0]["frames"] = "take/frames.npy"
    (folder / "bundle.json").write_bytes(rt.encode(manifest))
    bundle_id, _ = load_bundle(folder / "bundle.json")
    admission = json.loads((original / "admission.json").read_bytes())
    (original / "admission.json").write_bytes(
        rt.encode(dict(admission, bundle_digest=bundle_id))
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TRUESKATE_PARK_PROFILE", "round4")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"1")
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(free=72 * 2**30)
    )
    rig = rt.Rig()
    root.rename(rig.evidence)
    root = rig.evidence
    slug = "round4i-20261214"
    campaign = root / ("M1-RECURSIVE-" + slug.upper())
    (root / "round").rename(campaign)
    proof = root / ("IDM-DRIVE-TRANCHE-" + slug.upper())
    release = proof / "verifier"
    release.mkdir(parents=True)
    monkeypatch.setattr(storage, "RELEASE", release)
    monkeypatch.setattr(storage.verifier, "RELEASE", release)
    capture = campaign / "captures"
    for name in (
        "campaign.lock",
        "offline-label-worker.lock",
        "attachment-transition.lock",
        "PAUSE",
    ):
        (capture / name).touch()
    take = capture / "take"
    target = campaign / "closed-v4i/bundle"
    shutil.copytree(take / "admitted-bundle", target)
    manifest, ledger = campaign / "manifest.json", capture / "campaign.json"
    receipt = dump(campaign / "batch-01/restore.json", {"restored": True})
    clock = dump(
        campaign / "batch-01/restore-clock.json",
        {"status": "passed", "received": 8, "armed": False},
    )
    restore = {"receipt_sha256": rt.sha(receipt), "clock_sha256": rt.sha(clock)}
    h = {
        "manifest": str(manifest),
        "capture": str(capture),
        "manifest_sha256": rt.sha(manifest),
        "ledger_sha256": rt.sha(ledger),
        "bundle_digest": bundle_id,
        "bundle_root": str(target),
        "restoration": restore,
        "progress": {"clips": 1, "stop": None, "smoke": True, "complete": False},
        "recording_ids": ["take"],
        "reserved_ids": ["take"],
        "admitted": [
            {
                "id": "take",
                "clips": 1,
                "trainable_clips": 1,
                "admission_sha256": rt.sha(take / "admission.json"),
            }
        ],
    }
    dump(target.parent / "handoff.json", h)
    control = rig.releases / "test"
    control.mkdir(parents=True, mode=0o700)
    controller = campaign / "controller"
    controller.mkdir()
    rig.marker.parent.mkdir(parents=True)
    scheduled = {
        "who": "test",
        "status": "scheduled",
        "exclusive": False,
        "need": f"Tidy {rig.runtime}/tmp: excludes anything modified in the last 48 h. Stops if the busy lock appears.",
    }
    note = {
        "who": "earlier",
        "until": "free from yesterday",
        "what": "busy lock released",
        "fine_alongside": "anything booked below",
    }
    reviewed = (ar.identity(scheduled), ar.identity(note))
    for module in (rt, storage):
        monkeypatch.setattr(module, "REVIEWED_BOARD", reviewed)
    dump(rig.board, {"requests": [scheduled], "now": note})
    lease = rt.Lease(rig, controller)
    row = lease.acquire("codex " + slug, "test", 5)
    packet = dump(campaign / "release.tar.gz", {})
    booking = {
        "owner": row["who"],
        "token": row["v4_token"],
        "release_commit": "b" * 40,
        "release_tar_sha256": rt.sha(packet),
    }
    dump(controller / "booking.json", booking)
    result = {
        "token": row["v4_token"],
        "collector_release_commit": "b" * 40,
        "handoff": h,
        "safe_to_release": True,
        "error": None,
        "pack_error": None,
        "status": {
            "status": "finished",
            "stage": "close",
            "progress": h["progress"],
            "restoration": restore,
        },
    }
    dump(controller / "result.json", result)
    result.update(
        collector_evidence=str(controller),
        collector_released_at=lease.release("closed"),
    )
    src = dump(control / "collector-result.json", result)
    pins = dump(
        release / "STORAGE-RELEASE.json",
        {
            "collector": "b" * 40,
            "park_profile": "round4",
            "collector_verifier_sha256": {},
            "collector_release_tar_sha256": rt.sha(packet),
        },
    )
    plan = dump(
        control / "storage-plan.json",
        {
            "tranche": slug,
            "recording_ids": ["take"],
            "sample": "take",
            "result_sha256": rt.sha(src),
            "release_sha256": rt.sha(pins),
        },
    )
    store = Store()

    def client(*a, guard, **kw):
        store.guard = guard
        return store

    monkeypatch.setattr(ar, "Rclone", client)
    monkeypatch.setattr(
        assembler,
        "verify_export",
        lambda folder: json.loads((folder / "labels.json").read_bytes()),
    )

    def child(stage, index):
        storage.verifier._child(stage, index)
        return SimpleNamespace(poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(storage.verifier, "_start", child)
    return storage.Storage(rig, control, rt.sha(plan)), store


def test_copy_and_resume_verified_only(closed):
    stage, store = closed
    result = stage.run_copy()
    assert result["rig_released"] and result["sample_restore"]["admission"]["deep"]
    assert result["recordings_verified"] == 1
    files = dict(store.files)
    assert stage.run_copy() == result and store.files == files
    assert not stage.rig.marker.exists()
    assert (stage.capture / "take/native.mp4").exists()
    assert not (stage.work / "evictions.jsonl").exists()
    (stage.proof / "storage-result.json").unlink()
    (stage.proof / "sample-restore.json").unlink()
    assert (
        stage.run_copy()["sample_restore"]["admission"]["checked"]
        and store.files == files
    )


def test_copy_refuses_hold_or_moved_admission(closed):
    stage, store = closed
    stage.rig.stop.touch()
    with pytest.raises(rt.Blocked):
        stage.run_copy()
    stage.rig.stop.unlink()
    (stage.capture / "take/admission.json").write_bytes(b"{}")
    with pytest.raises(rt.Blocked):
        stage.run_copy()
    assert not store.files and not stage.rig.marker.exists()


@pytest.fixture
def interrupted_drive(closed, monkeypatch):
    import v4_reclaim as reclaim

    stage, _ = closed
    monkeypatch.setattr(reclaim, "RELEASE", storage.RELEASE)
    run = "c" * 32
    directory = stage.rig.evidence / ("V4-RUN-" + run) / stage.name
    directory.mkdir(parents=True)
    identity = {"campaign": "d" * 64, "run": run, "tranche": stage.slug}
    for path in (stage.control, stage.proof, stage.capture.parent):
        rt.write(path / "v4-owner.json", identity)
    pin = rt.write(
        directory.parent / "started.json", {"run": run, "key": identity["campaign"]}
    )
    rt.write(directory / "collector-result.json", stage.result)
    plan = dict(stage.plan, supervisor={"run": run, "started_sha256": pin})
    key = rt.replace(stage.control / "storage-plan.json", plan)
    stage = storage.Storage(stage.rig, stage.control, key)
    cycle = SimpleNamespace(
        **vars(stage),
        root=stage.capture.parent,
        identity=identity,
        directory=directory,
        spec={"run": run, "files": {}},
        verifier=storage.RELEASE,
    )

    def interrupt(phase="copy", failure=None):
        if failure:

            def copy(store):
                with storage.queue.queue_lock(stage.work):
                    raise rt.Blocked(failure)

            monkeypatch.setattr(stage, "copy", copy)

        command = stage.run_copy
        if phase == "verify":
            stage.run_copy()

            def command():
                return reclaim.finish(stage, key, "retain")

        intent = directory / f"{phase}-1.json"
        rt.write(intent, {"key": key, "attempt": 1, "started": rt.utc()})
        rename = Path.rename

        def crash(source, target):
            if source == stage.rig.marker:
                raise SystemExit("joined, before rename")
            return rename(source, target)

        with rt.locked(stage.control / ".storage.lock"), monkeypatch.context() as patch:
            patch.setattr(Path, "rename", crash)
            with pytest.raises(SystemExit, match="before rename"):
                command()
        return cycle, stage.lease, intent, command

    return interrupt


@pytest.mark.parametrize("phase", ["copy", "verify"])
def test_resume_joined_drive_release_requires_real_success(interrupted_drive, phase):
    cycle, lease, intent, command = interrupted_drive(phase)
    board = rt.read(cycle.rig.board)
    assert board["requests"][-1]["status"] == "done"
    assert storage.reconcile_release(cycle)
    assert rt.read(cycle.rig.board) == board
    assert lease.owner_file.samefile(lease.released)
    assert not storage.reconcile_release(cycle)
    assert not (cycle.proof / "storage-handback.json").exists()
    assert (cycle.proof / "storage-result.json").exists() == (phase == "verify")
    storage.check_interrupted(cycle, phase, intent)
    assert command()["rig_released"]


@pytest.mark.parametrize(
    "fault",
    [
        "running",
        "marker",
        "plan",
        "unpinned",
        "queue",
        "storage",
        "owner",
        "missing-log",
    ],
)
def test_no_drive_takeover_or_cross_cycle_release(interrupted_drive, fault):
    from contextlib import nullcontext

    cycle, lease, intent, _ = interrupted_drive()
    hold = nullcontext()
    if fault == "running":
        board = rt.read(cycle.rig.board)
        board["requests"][-1] = lease.row
        rt.replace(cycle.rig.board, board)
    elif fault == "marker":
        cycle.rig.marker.unlink()
        cycle.rig.marker.write_bytes(lease.owner_file.read_bytes())
    elif fault in ("plan", "unpinned"):
        key = "foreign" if fault == "plan" else None
        rt.replace(intent, dict(rt.read(intent), key=key))
    elif fault == "queue":
        hold = rt.locked(cycle.work / ".lock", existing=True)
    elif fault == "storage":
        hold = rt.locked(cycle.control / ".storage.lock", existing=True)
    elif fault == "owner":
        rt.replace(cycle.proof / "v4-owner.json", {"run": "foreign"})
    elif fault == "missing-log":
        cycle.events.unlink()
        (cycle.proof / "storage-status.json").unlink()
    before = rt.read(cycle.rig.board)
    with hold, pytest.raises(rt.Blocked):
        storage.reconcile_release(cycle)
    assert rt.read(cycle.rig.board) == before
    assert cycle.rig.marker.exists() and not lease.released.exists()


def test_drive_release_rechecks_completion_at_rename(interrupted_drive, monkeypatch):
    cycle, lease, _, _ = interrupted_drive()
    board = rt.read(cycle.rig.board)
    board["requests"][-1] = lease.row
    release = rt.Lease.release

    def changed(self, *args, **kwargs):
        rt.replace(cycle.rig.board, board)
        return release(self, *args, **kwargs)

    monkeypatch.setattr(rt.Lease, "release", changed)
    with pytest.raises(rt.Blocked, match="has not completed"):
        storage.reconcile_release(cycle)
    assert rt.read(cycle.rig.board) == board
    assert cycle.rig.marker.exists() and not lease.released.exists()


@pytest.mark.parametrize("retry", [False, True])
def test_missing_exit_cannot_hide_logged_failure(interrupted_drive, retry):
    failure = "rclone lsjson exceeded its wall-clock limit" if retry else "bad proof"
    cycle, _, intent, _ = interrupted_drive(failure=failure)
    # Crash after append but before replacing the storage status snapshot.
    log = storage.events(cycle.events)
    assert log[-1]["phase"] == "failed" and log[-1]["retryable"] is retry
    rt.replace(cycle.proof / "storage-status.json", log[-2])
    assert storage.reconcile_release(cycle)
    if retry:
        storage.check_interrupted(cycle, "copy", intent)
    else:
        with pytest.raises(rt.Blocked, match="unresolved Drive failure"):
            storage.check_interrupted(cycle, "copy", intent)


def test_independent_inventory_checks_remote_objects_and_local_binding(closed):
    from v4_inventory import inventory

    stage, store = closed
    stage.run_copy()
    args = (
        stage.proof,
        stage.control,
        storage.RELEASE,
        rt.sha(stage.control / "storage-plan.json"),
        store,
    )
    result = inventory(*args)
    assert result["trainable_clips"] == 1 and result["direct_stage_files"] > 0
    assert len(result["pixels"]["take"]) == 2
    saved = dict(store.files)
    key = next(k for k in store.files if "/recordings/" in k)
    store.files[key] += b"bad"
    with pytest.raises(rt.Blocked, match="Drive listing"):
        inventory(*args)
    store.files = saved
    original = store.list
    store.list = lambda root: original(root) * 2
    with pytest.raises(rt.Blocked, match="duplicate"):
        inventory(*args)
    store.list = original
    (stage.proof / "sample-restore.json").write_bytes(b"{}")
    with pytest.raises(rt.Blocked, match="receipts differ"):
        inventory(*args)


@pytest.fixture
def verified(closed, monkeypatch):
    import v4_reclaim as reclaim

    stage, store = closed
    monkeypatch.setattr(reclaim, "RELEASE", storage.RELEASE)
    monkeypatch.setattr(reclaim, "inactive", lambda *a: None)
    monkeypatch.setattr(reclaim, "durable_auth", lambda *a: None)
    stage.run_copy()
    key = rt.sha(stage.control / "storage-plan.json")
    return (
        stage,
        store,
        lambda mode="reclaim", **kw: reclaim.finish(stage, key, mode, **kw),
    )


def test_preview_reclaim_and_restart(verified):
    stage, store, finish = verified
    saved = dict(store.files)
    take = stage.capture / "take"
    native = take / "native.mp4"
    assert finish("preview")["originals"]["files"] == 2 and native.exists()
    assert not (stage.proof / "storage-handback.json").exists()
    gate = finish()
    assert gate["originals"]["files_absent"] == 2
    assert (
        not native.exists() and not (take / "admitted-bundle/take/frames.npy").exists()
    )
    assert (take / "admission.json").is_file() and (
        take / "admitted-bundle/labels.json"
    ).is_file()
    assert (Path(stage.closed["bundle_root"]) / "take/frames.npy").exists()
    assert store.files == saved and gate == finish()
    assert not stage.rig.marker.exists()


def test_retain_after_preview_and_restart(verified):
    stage, store, finish = verified
    saved = dict(store.files)
    assert finish("preview")["originals"]["files"] == 2
    gate = finish("retain")
    assert gate["mode"] == "retain" and gate["originals"] is None
    assert gate == finish("retain") and store.files == saved
    assert (stage.capture / "take/native.mp4").exists()
    assert (stage.capture / "take/admitted-bundle/take/frames.npy").exists()
    assert not stage.rig.marker.exists()


@pytest.mark.parametrize("fault", ["ledger", "absent", "changed"])
def test_retain_requires_intact_originals_and_no_evictions(verified, fault):
    stage, _store, finish = verified
    native = stage.capture / "take/native.mp4"
    if fault == "ledger":
        (stage.work / "evictions.jsonl").touch()
    elif fault == "absent":
        native.unlink()
    else:
        native.write_bytes(bytes(native.stat().st_size))
    with pytest.raises(rt.Blocked, match="retain"):
        finish("retain")
    assert not (stage.proof / "storage-handback.json").exists()
    assert not stage.rig.marker.exists()


@pytest.mark.parametrize("suffix", [".intent", ".done"])
def test_retain_cannot_seal_interrupted_reclamation(verified, monkeypatch, suffix):
    import v4_reclaim as reclaim

    stage, _store, finish = verified
    write = reclaim.write

    def interrupt(path, *args, **kwargs):
        digest = write(path, *args, **kwargs)
        if path.suffix == suffix:
            raise InterruptedError("interrupted after durable receipt")
        return digest

    with monkeypatch.context() as patch:
        patch.setattr(reclaim, "write", interrupt)
        with pytest.raises(InterruptedError):
            finish()
    with pytest.raises(rt.Blocked, match="cannot retain"):
        finish("retain")
    assert not (stage.proof / "storage-handback.json").exists()
    gate = finish()
    assert gate["originals"]["removed_this_attempt"] == (2 if suffix == ".intent" else 0)
    assert gate == finish() and not stage.rig.marker.exists()


@pytest.mark.parametrize(
    "reason", ["independent", "changed", "absent", "busy", "linked"]
)
def test_reclaim_refuses_unverified_or_active_pixels(verified, monkeypatch, reason):
    import v4_reclaim as reclaim

    stage, _store, finish = verified
    take = stage.capture / "take"
    native = take / "native.mp4"
    args = {}
    if reason == "independent":
        args["independent"] = {"verified": True}
    if reason == "changed":
        native.write_bytes(b"modified")
    if reason == "absent":
        native.unlink()
    if reason == "busy":
        monkeypatch.setattr(reclaim, "inactive", lambda *a: rt.require(False, "busy"))
    if reason == "linked":
        (take / "alias").hardlink_to(native)
    with pytest.raises((rt.Blocked, ValueError)):
        finish(**args)
    assert (take / "admitted-bundle/take/frames.npy").exists()
    assert (
        not (stage.proof / "storage-handback.json").exists()
        and not stage.rig.marker.exists()
    )


@pytest.mark.parametrize("after", [1, 2])
def test_reconcile_crash_between_unlink_and_queue_receipt(verified, monkeypatch, after):
    stage, _store, finish = verified
    original = Path.unlink
    removed = []

    def unlink(path, *args, **kwargs):
        original(path, *args, **kwargs)
        if path.name in ("native.mp4", "frames.npy"):
            removed.append(path)
            if len(removed) == after:
                raise InterruptedError("injected interruption after unlink")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", unlink)
        with pytest.raises(InterruptedError):
            finish()
    with pytest.raises(rt.Blocked, match="cannot retain"):
        finish("retain")
    assert not (stage.proof / "storage-handback.json").exists()
    gate = finish()
    assert gate["originals"]["removed_this_attempt"] == 2 - after
    assert not stage.rig.marker.exists() and gate == finish()
