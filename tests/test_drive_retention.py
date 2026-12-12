"""Offline storage acceptance using the real compact loader and an in-memory remote."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from test_drive_archive import Store, dump, recording
from trueskate_ai.collection.skateboards import CATALOGUE, PARKS
from trueskate_ai.data import drive_archive as archive, drive_stage
from trueskate_ai.idm.timed_dataset import combine_bundles, compact_bundle, load_bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import drive_retention as retention
import drive_tranche_queue as queue
from drive_withheld_review import inspect_movie
from trueskate_ai.collection import pico_training_schedule as schedule


@pytest.fixture
def closed(recording, tmp_path):
    root, manifest, _, _, ledger, _, _ = recording
    root = root.rename(tmp_path / "trueskate-evidence")
    campaign = root / "M1-RECURSIVE-ROUND4C-20261212"
    (root / manifest.parent.name).rename(campaign)
    manifest = campaign / manifest.name
    captures = campaign / "captures"
    ledger = captures / ledger.name
    (captures / "PAUSE").touch()
    state = retention.read(ledger)
    plans = retention.read(manifest)
    for rid, disposition in (("late", retention.TIMING), ("fault", retention.FAULT)):
        plans["recordings"].append(dict(id=rid))
        state["recordings"][rid] = disposition
        take = captures / rid
        take.mkdir()
        movie = take / "native.mp4"
        movie.write_bytes(b"synthetic withheld pixels " + rid.encode())
        dump(take / "export.json", dict(bytes=movie.stat().st_size, sha256=archive.digest(movie), uuid=rid))
        ticks = list(range(5701 if rid == "late" else 61))
        dump(take / "native-clock.json", dict(pts=ticks, time_base="1/60", width=200, height=432))
        dump(take / "native_pts.json", [t/60 for t in ticks])
        dump(take / "recording.json", dict(uuid=rid))
        dump(take / "cleanup.json", dict(remaining_uuids=[]))
        dump(take / "plan.json", dict(schema=schedule.SCHEMA, timing_profile="continuous-95s-stock-v1",
                                      duration_ms=95000))
        if disposition == retention.TIMING:
            dump(take / "capture.json", dict(status="captured"))
            receipts = dump(take / "receipts.json", dict(fixture=True))
            dump(take / "clock-evidence.json", dict(status="withheld", video_sha256=archive.digest(movie),
                 reason="synthetic timing rejection", receipts_sha256=archive.digest(receipts)))
        else:
            events = dump(take / "events.jsonl", dict(event="stopped"))
            scene = dump(take / "scene.json", dict(fixture=True))
            proof = dump(take / "retry-recovery/proof.json",
                         dict(status="clean-failed-capture", recording_uuid=rid,
                              events_sha256=archive.digest(events), scene_sha256=archive.digest(scene)))
            state["capture_failures"] = {rid: dict(status="permanently withheld", proof_sha256=archive.digest(proof))}
    # Exercise the V4 catalogue sidecar and load_bundle's real skateboard provenance.
    admitted = captures / "take/admitted-bundle"
    labels = retention.read(admitted / "labels.json")
    labels["source"].pop("deck")
    labels["source"].update(park=PARKS[-1], skateboard=0)
    dump(admitted / "labels.json", labels)
    dump(captures / "take/labels.json", labels)
    (admitted / "skateboards.json").write_bytes(CATALOGUE.read_bytes())
    original = retention.read(admitted / "bundle.json")
    row, = original["recordings"]
    row.pop("deck")
    row.update(park=PARKS[-1], skateboard=0)
    dump(admitted / "bundle.json", original)
    admission = captures / "take/admission.json"
    dump(admission, dict(retention.read(admission), labels_sha256=archive.digest(admitted / "labels.json"),
                         bundle_digest=load_bundle(admitted / "bundle.json")[0]))
    plans["recordings"][0]["park"] = PARKS[-1]
    dump(manifest, plans)
    dump(ledger, dict(state, manifest_sha256=archive.digest(manifest)))

    output = campaign / "closed-v4c"
    piece = output / "pieces/take"
    compact_bundle(captures / "take/admitted-bundle/bundle.json", piece)
    index = retention.read(piece / "bundle.json")
    index["recordings"][0]["recut"] = dict(admission_sha256=archive.digest(captures / "take/admission.json"))
    dump(piece / "bundle.json", index)
    bundle = output / "bundle"
    digest = combine_bundles([piece / "bundle.json"], bundle)["bundle"]
    directory = tmp_path / "queue"
    store = Store()
    with queue.queue_lock(directory):
        handoff = queue.enqueue(directory, root, manifest, captures, "round4c-20261212", ["take"],
                                archive.DEFAULT_REMOTE, bundle, digest)
        assert queue.drain(directory, handoff, store, limit=1, width=1)["complete"]
    pins = dict(manifest_sha256=archive.digest(manifest), ledger_sha256=archive.digest(ledger), bundle_digest=digest)
    dump(output / "handoff.json", dict(pins, manifest=str(manifest), capture=str(captures),
                                       recording_ids=["take"], bundle_root=str(bundle),
                                       progress=dict(smoke=True, stop=None)))
    review = dump(tmp_path / "review.json", dict(
        pins, tranche=handoff["tranche"], bundle_index_sha256=archive.digest(directory / "training-bundle.index"),
        dependencies_cleared=True, inactive_compact_ids=["take"], inactive_withheld_ids=["late", "fault"],
        protected_ids=[], withheld_evidence={
            rid: inspect_movie(root, captures.relative_to(root), state, rid) for rid in ("late", "fault")}))
    return directory, review, tmp_path, store


def test_proof_recreates_both_names_and_exact_withheld_evidence(closed, monkeypatch, capsys):
    directory, review, tmp_path, store = closed
    root = tmp_path / "trueskate-evidence"
    human = root / "expert.mov"
    human.write_bytes(b"unrelated human example")
    before = {p: archive.signature(p) for p in root.rglob("*") if p.is_file()}
    result = retention.prove(*closed)
    assert retention.prove(*closed) == result
    assert result["restore"]["bundle_digest"] == retention.read(review)["bundle_digest"]
    assert result["restore"]["compact"]["downloaded_files"] == 5
    groups = result["candidate_groups"]
    assert [len(group["paths"]) for group in groups] == [2, 1, 1]
    assert [group["links"] for group in groups] == [2, 1, 1]
    assert result["candidate_allocated_bytes"] == sum(
        (root / group["paths"][0]).stat().st_blocks * 512 for group in groups)
    saved = directory / "retention" / result["review_sha256"]
    assert retention.read(saved / "restore-proof.json") == result
    index = retention.read(saved / "supplemental.index")
    with pytest.raises(ValueError, match="timed bundle"):
        drive_stage.download_plan(index, [])
    restored = tmp_path / "restored"
    restored.mkdir()
    monkeypatch.setattr(archive, "Rclone", lambda *args, **kwargs: store)
    monkeypatch.setattr(sys, "argv", [
        "drive_retention.py", "--restore-receipt", str(saved / "supplemental-receipt.json"),
        "--scratch", str(restored), "--max-seconds", "60",
    ])
    retention.main()
    assert result["restore"]["bundle_digest"] in capsys.readouterr().out
    assert len(index["metadata"]["links"]) == 3
    for link in index["metadata"]["links"]:
        assert (restored / link["source"]).samefile(restored / link["alias"])
    for row in index["files"]:
        assert archive.match_file(restored, row)
    piece = Path(index["metadata"]["closed"]) / "pieces/take/bundle.json"
    assert load_bundle(restored / piece)[0] == load_bundle(root / piece)[0]
    assert all(archive.signature(p) == sig for p, sig in before.items())
    assert not any("expert" in name or "/retention/" in name and name.endswith("frames.npy")
                   for name in store.files)


@pytest.mark.parametrize("changes", [
    dict(dependencies_cleared=False), dict(protected_ids=["take"]), dict(protected_ids=["late"]),
    dict(bundle_index_sha256="a" * 64), dict(ledger_sha256="0" * 64),
    dict(inactive_withheld_ids=["human"]), dict(inactive_withheld_ids=["take"], inactive_compact_ids=[]),
    dict(inactive_compact_ids=["../take"]), dict(inactive_compact_ids=["fault"], inactive_withheld_ids=[]),
])
def test_unreviewed_or_conflicting_selection_never_uploads(closed, changes):
    _, review, _, store = closed
    dump(review, dict(retention.read(review), **changes))
    with pytest.raises(ValueError):
        retention.prove(*closed)
    assert not any("/retention/" in name for name in store.files)


@pytest.mark.parametrize("damage", ["extra-link", "sidecar", "movie", "recovery", "stop", "removed-pause", "symlink"])
def test_damaged_local_evidence_fails_before_publication(closed, damage):
    _, _, tmp_path, store = closed
    campaign, = (tmp_path / "trueskate-evidence").glob("M1-*")
    capture = campaign / "captures"
    out = campaign / "closed-v4c"
    if damage == "extra-link":
        os.link(out / "bundle/take/frames.npy", tmp_path / "audit.npy")
    elif damage == "sidecar":
        (out / "bundle/take/pts.npy").write_bytes(b"changed")
    elif damage == "movie":
        (capture / "late/native.mp4").write_bytes(b"changed")
    elif damage == "recovery":
        dump(capture / "fault/retry-recovery/proof.json", dict(status="failed"))
    elif damage == "stop":
        data = retention.read(out / "handoff.json")
        data["progress"]["stop"] = "recorder cap"
        dump(out / "handoff.json", data)
    elif damage == "removed-pause":
        (capture / "PAUSE").rename(capture / "OTHER")
    else:
        path = capture / "late/native.mp4"
        path.rename(tmp_path / "elsewhere")
        path.symlink_to(tmp_path / "elsewhere")
    with pytest.raises((ValueError, FileNotFoundError)):
        retention.prove(*closed)
    assert not any("/retention/" in name for name in store.files)


def test_corrupt_restore_and_interruption_cannot_issue_a_proof(closed, monkeypatch):
    directory, _, _, store = closed
    copy_members = store.copy_members

    def corrupt(source, target, names):
        copy_members(source, target, names)
        if isinstance(source, str) and "/retention/" in source:
            movie = next(target.rglob("native.mp4"))
            movie.write_bytes(b"changed after listing")

    monkeypatch.setattr(store, "copy_members", corrupt)
    with pytest.raises(ValueError, match="downloaded archive member"):
        retention.prove(*closed)
    assert not list(directory.rglob("restore-proof.json"))
    monkeypatch.setattr(store, "copy_members", copy_members)
    bundle_frame = next(name for name in store.files if "/bundles/" in name and name.endswith("/frames.npy"))
    original = store.files[bundle_frame]
    store.files[bundle_frame] = b"corrupt"
    with pytest.raises(ValueError, match="SHA-256"):
        retention.prove(*closed)
    assert not list(directory.rglob("restore-proof.json"))
    store.files[bundle_frame] = original
    assert retention.prove(*closed)["restore"]["compact"]["verified"]


def test_withheld_only_does_not_require_local_compact_frames(closed):
    _, review, tmp_path, store = closed
    dump(review, dict(retention.read(review), inactive_compact_ids=[], protected_ids=["take"]))
    bundle_frame = next((tmp_path / "trueskate-evidence").glob("*/closed-v4c/bundle/take/frames.npy"))
    bundle_frame.rename(tmp_path / "staged-frame")
    result = retention.prove(*closed)
    assert len(result["candidate_groups"]) == 2
    assert "compact" not in result["restore"]
    assert not any("/retention/" in name and "/pieces/" in name for name in store.files)


def test_changed_clearance_or_interrupted_transfer_never_commits_proof(closed):
    directory, review, _, store = closed
    initial = retention.read(review)
    store.after_copy = lambda: dump(review, dict(initial, protected_ids=["take"]))
    with pytest.raises(ValueError, match="review or source changed"):
        retention.prove(*closed)
    assert not list(directory.rglob("restore-proof.json"))
    assert not any("/retention/" in name and name.endswith("/archive-index.json") for name in store.files)
    dump(review, initial)

    def interrupt():
        raise TimeoutError("window closed")

    store.after_copy = interrupt
    with pytest.raises(TimeoutError):
        retention.prove(*closed)
    assert not list(directory.rglob("restore-proof.json"))
    store.after_copy = lambda: None
    assert retention.prove(*closed)["restore"]["restored_pairs"] == 3


def test_low_space_fails_closed_and_compact_only_uses_no_withheld_movies(closed, monkeypatch):
    _, review, _, store = closed
    dump(review, dict(retention.read(review), inactive_withheld_ids=[], protected_ids=["fault", "late"]))
    with monkeypatch.context() as patch:
        patch.setattr(retention.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
        with pytest.raises(ValueError, match="insufficient scratch"):
            retention.prove(*closed)
    assert not any("/retention/" in name for name in store.files)
    result = retention.prove(*closed)
    assert len(result["candidate_groups"]) == 1
    assert not any("/retention/" in name and name.endswith("native.mp4") for name in store.files)
