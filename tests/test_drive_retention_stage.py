"""Offline, real loader and immutable Drive fixture. No service credentials."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from test_drive_archive import recording, dump
from test_drive_retention import closed
import drive_retention as retention
import drive_retention_evict as eviction
import drive_retention_stage as stage
from trueskate_ai.data import drive_archive as archive


@pytest.fixture
def window(closed):
    directory, review, home, store = closed
    dump(review, dict(retention.read(review), inactive_withheld_ids=[], protected_ids=["late", "fault"]))
    index = retention.read(directory / "training-bundle.index")
    scratch = home / "stage"
    scratch.mkdir(mode=0o700)
    total = sum(row["bytes"] for row in index["files"])

    def open_stage(receipt=None):
        return stage.Stage(directory, review, scratch, archive.identity(index), receipt)

    def finish(receipt):
        return retention.prove(directory, review, scratch, store, staged=open_stage(receipt))

    return SimpleNamespace(directory=directory, review=review, scratch=scratch, store=store, index=index,
                           total=total, new=open_stage, finish=finish, home=home,
                           first=index["files"][0]["bytes"])


def test_two_windows_one_actual_restore_and_reviewed_apply(window, monkeypatch, capsys):
    w = window
    now = datetime.now(timezone.utc)
    owner = "exclusive test fixture"
    marker = w.home / "trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording"
    marker.parent.mkdir(parents=True)
    marker.write_text(owner)
    dump(w.home / "Desktop/RIG-BOARD.json", dict(requests=[dict(
        who=owner, exclusive=True, status="running", earliest=now.isoformat(),
        until=(now + timedelta(minutes=5)).isoformat())]))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: w.home))
    monkeypatch.setattr(retention.shutil, "disk_usage", lambda path: SimpleNamespace(free=95 * 1024**3))
    copied = []
    real_copy = w.store.copy_members

    def copy(source, dest, names):
        names = list(names)
        if isinstance(source, str) and "/bundles/" in source:
            copied.extend(names)
        real_copy(source, dest, names)

    def fake_store(*args, guard):
        w.store.guard = guard
        return w.store

    monkeypatch.setattr(w.store, "copy_members", copy)
    monkeypatch.setattr(archive, "Rclone", fake_store)

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["drive_retention_stage.py", "--queue", str(w.directory),
            "--review", str(w.review), "--scratch", str(w.scratch),
            "--expected-bundle-index-sha256", archive.identity(w.index),
            "--rig-lease-owner", owner, "--max-seconds", "90", *args])
        stage.main()
        return json.loads(capsys.readouterr().out)

    before = dict(w.store.files)
    movies = {p: archive.digest(p) for p in (w.home / "trueskate-evidence").rglob("native.mp4")}
    first = invoke("--download-bytes", str(w.first))
    assert not first["complete"] and first["staged_files"] == 1
    marker.write_text("collector")
    with pytest.raises(RuntimeError):
        invoke("--previous-stage-sha256", first["stage_sha256"], "--download-bytes", str(w.total))
    marker.write_text(owner)
    last = invoke("--previous-stage-sha256", first["stage_sha256"], "--download-bytes", str(w.total))
    assert last["complete"] and first["downloaded_bytes"] + last["downloaded_bytes"] == w.total
    assert w.store.files == before and not list(w.directory.rglob("restore-proof.json"))
    proof = invoke("--previous-stage-sha256", last["stage_sha256"], "--finish")
    assert sorted(copied) == sorted(row["path"] for row in w.index["files"])
    assert proof["restore"]["bundle_digest"] == w.index["metadata"]["bundle_digest"]
    assert proof["restore"]["restored_pairs"] == 3
    summary = proof["restore"]["compact"]
    assert len(summary["parts"]) == 2 and summary["downloaded_bytes"] == w.total
    assert all(v == w.store.files[k] for k, v in before.items())
    assert all("/retention/" in k for k in w.store.files.keys() - before.keys())
    assert not list(w.directory.rglob("eviction-plan.json"))
    proof_path, = w.directory.rglob("restore-proof.json")
    args = (w.directory, w.review, archive.digest(proof_path), w.store)
    plan = eviction._run(*args, limit=1)
    result = eviction._run(*args, limit=1, apply=True, approved_plan=plan["plan_sha256"])
    assert result["complete"] and len(result["removed"]) == 2
    assert {p: archive.digest(p) for p in (w.home / "trueskate-evidence").rglob("native.mp4")} == movies
    assert sorted(copied) == sorted(row["path"] for row in w.index["files"])


@pytest.mark.parametrize("fault", ["pin", "missing", "modified", "alias", "symlink", "wrong-review",
                                   "cloud", "incomplete", "loader", "forged-range", "cache-hit"])
def test_no_proof_from_incomplete_download_or_stale_identity(window, fault, monkeypatch):
    w = window
    work = w.new()
    checkpoint = work.download(w.store, w.first if fault == "incomplete" else w.total)
    pin = checkpoint["stage_sha256"]
    receipt = w.scratch / (pin + ".json")
    frame = work.bundle / "take/frames.npy"
    if fault == "pin":
        receipt.write_bytes(receipt.read_bytes() + b" ")
    elif fault == "missing":
        frame.rename(w.home / "other")
    elif fault == "modified":
        frame.write_bytes(b"bad")
    elif fault == "alias":
        os.link(frame, w.home / "audit")
    elif fault == "symlink":
        frame.symlink_to(frame.rename(w.home / "saved"))
    elif fault == "wrong-review":
        dump(w.review, dict(retention.read(w.review), protected_ids=["other"]))
    elif fault == "cloud":
        key = next(k for k in w.store.files if "/bundles/" in k and k.endswith("/frames.npy"))
        w.store.files[key] = b"bad"
    elif fault == "loader":
        monkeypatch.setattr(retention, "load_bundle", lambda path: ("f" * 64, []))
    elif fault in ("forged-range", "cache-hit"):
        record = retention.read(receipt)
        record["parts"][0]["offset" if fault == "forged-range" else "downloaded_bytes"] = 3
        pin = archive.identity(record)
        (w.scratch / (pin + ".json")).write_bytes(archive.canonical(record))
    with pytest.raises((ValueError, FileNotFoundError)):
        w.finish(pin)
    assert not list(w.directory.rglob("restore-proof.json"))
    assert not list(w.directory.rglob("eviction-plan.json"))


def test_stage_needs_private_space_independent_index_and_compact_only_scope(window, monkeypatch):
    w = window
    with pytest.raises(ValueError, match="independent"):
        stage.Stage(w.directory, w.review, w.scratch, "0" * 64, None)
    w.scratch.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        w.new()
    w.scratch.chmod(0o700)
    with pytest.raises(ValueError, match="budget"):
        w.new().download(w.store, w.first - 1)
    with monkeypatch.context() as patch:
        patch.setattr(retention.shutil, "disk_usage", lambda path: SimpleNamespace(free=1))
        with pytest.raises(ValueError, match="insufficient"):
            w.new().download(w.store, w.first)
    assert not list(w.scratch.iterdir())
    dump(w.review, dict(retention.read(w.review), inactive_withheld_ids=["late"], protected_ids=[]))
    with pytest.raises(ValueError, match="compact-only"):
        w.new()


def test_dependency_change_mid_download_cannot_checkpoint(window):
    w = window
    work = w.new()
    w.store.after_copy = lambda: dump(w.review, dict(retention.read(w.review), dependencies_cleared=False))
    with pytest.raises(ValueError, match="review or closure changed"):
        work.download(w.store, w.total)
    assert not list(w.scratch.glob("*.json"))
    assert not list(w.directory.rglob("restore-proof.json"))
