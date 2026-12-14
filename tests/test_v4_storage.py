"""Full offline V4 storage handoff, with only the network and movie exporter replaced."""
from pathlib import Path
from types import SimpleNamespace
import json
import shutil
import subprocess
import sys

import pytest

from test_drive_archive import Store, dump, recording

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
import v4_storage as storage
from trueskate_ai.data import drive_archive as ar
import assemble_timed_pico_corpus as assembler


@pytest.fixture
def closed(recording, tmp_path, monkeypatch):
    root, _, _, _, _, _, bundle_id = recording
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TRUESKATE_PARK_PROFILE", "round4")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"1")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=72*2**30))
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
    for name in ("campaign.lock", "offline-label-worker.lock", "attachment-transition.lock", "PAUSE"):
        (capture / name).touch()
    take = capture / "take"
    target = campaign / "closed-v4i/bundle"
    shutil.copytree(take / "admitted-bundle", target)
    manifest, ledger = campaign / "manifest.json", capture / "campaign.json"
    receipt = dump(campaign / "batch-01/restore.json", {"restored": True})
    clock = dump(campaign / "batch-01/restore-clock.json", {"status": "passed", "received": 8, "armed": False})
    restore = dict(receipt_sha256=rt.sha(receipt), clock_sha256=rt.sha(clock))
    h = dict(manifest=str(manifest), capture=str(capture), manifest_sha256=rt.sha(manifest),
             ledger_sha256=rt.sha(ledger), bundle_digest=bundle_id, bundle_root=str(target),
             restoration=restore, progress=dict(clips=1, stop=None, smoke=True, complete=False),
             recording_ids=["take"], reserved_ids=["take"],
             admitted=[dict(id="take", clips=1, trainable_clips=1, admission_sha256=rt.sha(take / "admission.json"))])
    dump(target.parent / "handoff.json", h)
    control = rig.releases / "test"
    control.mkdir(parents=True, mode=0o700)
    controller = campaign / "controller"
    controller.mkdir()
    rig.marker.parent.mkdir(parents=True)
    scheduled = dict(who="test", status="scheduled", exclusive=False,
                     need=f"Tidy {rig.runtime}/tmp: excludes anything modified in the last 48 h. Stops if the busy lock appears.")
    note = dict(who="earlier", until="free from yesterday", what="busy lock released",
                fine_alongside="anything booked below")
    reviewed = (ar.identity(scheduled), ar.identity(note))
    for module in (rt, storage):
        monkeypatch.setattr(module, "REVIEWED_BOARD", reviewed)
    dump(rig.board, dict(requests=[scheduled], now=note))
    lease = rt.Lease(rig, controller)
    row = lease.acquire("codex " + slug, "test", 5)
    packet = dump(campaign / "release.tar.gz", {})
    booking = dict(owner=row["who"], token=row["v4_token"], release_commit="b"*40, release_tar_sha256=rt.sha(packet))
    dump(controller / "booking.json", booking)
    result = dict(token=row["v4_token"], collector_release_commit="b"*40, handoff=h,
                  safe_to_release=True, error=None, pack_error=None,
                  status=dict(status="finished", stage="close", progress=h["progress"], restoration=restore))
    dump(controller / "result.json", result)
    result.update(collector_evidence=str(controller), collector_released_at=lease.release("closed"))
    src = dump(control/"collector-result.json", result)
    pins = dump(release/"STORAGE-RELEASE.json", dict(collector="b"*40, park_profile="round4",
                collector_verifier_sha256={}, collector_release_tar_sha256=rt.sha(packet)))
    plan = dump(control / "storage-plan.json", dict(tranche=slug, recording_ids=["take"], sample="take",
                result_sha256=rt.sha(src), release_sha256=rt.sha(pins)))
    store = Store()
    def client(*a, guard, **kw):
        store.guard = guard
        return store
    monkeypatch.setattr(ar, "Rclone", client)
    monkeypatch.setattr(assembler, "verify_export", lambda folder: json.loads((folder/"labels.json").read_bytes()))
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
    assert (stage.capture/"take/native.mp4").exists()
    assert not (stage.work/"evictions.jsonl").exists()
    (stage.proof / "storage-result.json").unlink()
    (stage.proof / "sample-restore.json").unlink()
    assert stage.run_copy()["sample_restore"]["admission"]["checked"] and store.files == files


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


def test_independent_inventory_checks_remote_objects_and_local_binding(closed):
    from v4_inventory import inventory

    stage, store = closed
    stage.run_copy()
    args = (stage.proof, stage.control, storage.RELEASE, rt.sha(stage.control / "storage-plan.json"), store)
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
    (stage.proof / "sample-restore.json").write_bytes(b'{}')
    with pytest.raises(rt.Blocked, match="receipts differ"):
        inventory(*args)
