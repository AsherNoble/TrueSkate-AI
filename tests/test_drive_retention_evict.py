"""Exercise the real eviction CLI against disposable synthetic files and a fake rig board."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from test_drive_archive import dump, recording
from test_drive_retention import closed
import drive_retention as retention
import drive_retention_evict as eviction
from trueskate_ai.data import drive_archive as archive


@pytest.fixture
def batch(closed, monkeypatch, capsys, request):
    directory, review, home, store = closed
    if hasattr(request, "param"):
        dump(review, dict(retention.read(review), **request.param))
    proof = retention.prove(*closed)
    folder = directory / "retention" / proof["review_sha256"]
    proof_hash = archive.digest(folder / "restore-proof.json")
    root = home / "trueskate-evidence"
    groups = [[root / path for path in group["paths"]] for group in proof["candidate_groups"]]
    owner = "fixture storage"
    marker = home / "trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording"
    marker.parent.mkdir(parents=True)
    marker.write_text(owner)
    now = datetime.now(timezone.utc)
    row = dict(who=owner, exclusive=True, status="running", earliest=(now - timedelta(seconds=1)).isoformat(),
               until=(now + timedelta(minutes=5)).isoformat())
    board = dump(home / "Desktop/RIG-BOARD.json", dict(requests=[row]))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(retention.shutil, "disk_usage", lambda path: SimpleNamespace(free=100 * 1024**3))

    def fake_store(*args, guard):
        store.guard = guard
        return store

    def invoke(*extra):
        monkeypatch.setattr(sys, "argv", [
            "drive_retention_evict.py", "--queue", str(directory), "--review", str(review),
            "--expected-proof-sha256", proof_hash, "--rig-lease-owner", owner, "--max-seconds", "60",
            *extra,
        ])
        eviction.main()
        return json.loads(capsys.readouterr().out)

    def apply(plan, limit=10):
        return invoke("--apply", "--durable-auth-confirmed", "--approved-plan-sha256", plan["plan_sha256"],
                      "--limit", str(limit))

    monkeypatch.setattr(archive, "Rclone", fake_store)
    return SimpleNamespace(invoke=invoke, apply=apply, groups=groups, folder=folder, root=root,
                           board=board, marker=marker, review=review, store=store, proof=proof)


def test_explicit_bounded_apply_preserves_everything_else_and_restores(batch, tmp_path):
    review_asset = batch.root / "audit.mp4"
    review_asset.write_bytes(b"operator review")
    human = batch.root / "expert.mov"
    human.write_bytes(b"human")
    originals = {p: archive.digest(p) for p in batch.root.rglob("*") if p.is_file()}
    candidates = {p for group in batch.groups for p in group}
    plan = batch.invoke()
    assert not plan["apply"] and all(p.exists() for p in candidates)
    with pytest.raises(SystemExit):
        batch.invoke("--apply")
    with pytest.raises(ValueError, match="reviewed dry-run"):
        batch.apply(dict(plan_sha256="a" * 64))
    assert all(p.exists() for p in candidates)
    first = batch.apply(plan, limit=1)
    assert first["pending_groups"] == 2 and len(first["removed"]) == 2
    assert all(not p.exists() for p in batch.groups[0])
    assert all(p.exists() for group in batch.groups[1:] for p in group)
    assert batch.apply(plan)["complete"]
    assert batch.apply(plan)["removed"] == []
    assert len(list(batch.folder.glob("*.done.json"))) == 4
    assert all(not p.exists() for p in candidates)
    assert all(archive.digest(p) == sha for p, sha in originals.items() if p not in candidates)

    restored = tmp_path / "recovery"
    restored.mkdir()
    result = retention.restore_proof(batch.store, batch.proof["archive"], batch.proof["index_sha256"], restored)
    assert result["bundle_digest"] == batch.proof["restore"]["bundle_digest"]
    assert all(archive.digest(restored / p.relative_to(batch.root)) == originals[p] for p in candidates)


@pytest.mark.parametrize("batch", [
    dict(inactive_compact_ids=[], inactive_withheld_ids=["late"], protected_ids=["take"]),
    dict(inactive_withheld_ids=[], protected_ids=["late"]),
], indirect=True)
def test_only_explicitly_cleared_group_is_eligible(batch):
    originals = {p: archive.digest(p) for p in batch.root.rglob("*") if p.is_file()}
    approved, = batch.groups
    assert batch.apply(batch.invoke())["complete"]
    assert {p for p in originals if not p.exists()} == set(approved)
    assert all(archive.digest(p) == sha for p, sha in originals.items() if p not in approved)


def test_plan_hash_without_saved_dry_run_is_insufficient(batch, tmp_path):
    plan = batch.invoke()
    (batch.folder / "eviction-plan.json").rename(tmp_path / "missing-plan")
    with pytest.raises(FileNotFoundError):
        batch.apply(plan)
    assert all(p.exists() for group in batch.groups for p in group)


@pytest.mark.parametrize("batch,limit", [
    ({}, 1),
    (dict(inactive_compact_ids=[], inactive_withheld_ids=["late"], protected_ids=["take"]), 1),
    (dict(inactive_withheld_ids=[], protected_ids=["late"]), 2),
], indirect=["batch"])
def test_paired_metadata_reads_reject_mixed_movies_or_multiple_groups(batch, limit):
    with pytest.raises(ValueError, match="single compact-only step"):
        eviction._run(batch.folder.parent.parent, batch.review, archive.identity(batch.proof),
                      batch.store, limit=limit, paired_reads=True)
    assert not (batch.folder / "eviction-plan.json").exists()
    assert all(p.exists() for group in batch.groups for p in group)


def test_each_name_gets_a_fresh_listing_including_the_verified_index(batch, monkeypatch):
    plan = batch.invoke()
    store = batch.store
    reads = []
    original = store.list

    def observe(remote, **options):
        reads.append((remote, options.get("recursive", True)))
        return original(remote, **options)

    monkeypatch.setattr(store, "list", observe)
    store.reads.clear()
    store.events.clear()
    result = batch.apply(plan)
    assert result["complete"] and len(result["removed"]) == 4
    assert not store.events  # No upload or download of any payload during apply.
    assert len(store.reads) == 2  # Direct canonical index readback at preflight.
    for index in store.reads:
        remote = index.removesuffix("/" + archive.INDEX)
        assert reads.count((remote, False)) == 1
        assert reads.count((remote, True)) == 1 + len(result["removed"])
    assert len(reads) == 12


@pytest.mark.parametrize("damage", ["duplicate-index", "index-size", "index-hash", "missing-index",
                                    "duplicate-file", "missing-hash", "extra-file", "missing-file"])
def test_changed_listing_between_links_preserves_last_copy(batch, monkeypatch, damage):
    plan = batch.invoke()
    combined, piece = batch.groups[0]
    original = batch.store.list

    def intervene(remote, **options):
        items = original(remote, **options)
        if piece.exists() or "/bundles/" not in remote or not options.get("recursive", True):
            return items
        commit, = [item for item in items if item["Path"] == archive.INDEX]
        pixel, = [item for item in items if item["Path"].endswith("/frames.npy")]
        if damage == "duplicate-index":
            items.append(commit)
        elif damage == "index-size":
            commit["Size"] += 1
        elif damage == "index-hash":
            commit["Hashes"]["sha256"] = "0" * 64
        elif damage == "missing-index":
            items.remove(commit)
        elif damage == "duplicate-file":
            items.append(pixel)
        elif damage == "missing-hash":
            pixel.pop("Hashes")
        elif damage == "extra-file":
            items.append(dict(pixel, Path="other-name"))
        else:
            items.remove(pixel)
        return items

    monkeypatch.setattr(batch.store, "list", intervene)
    with pytest.raises(ValueError):
        batch.apply(plan)
    assert combined.is_file() and not piece.exists()
    assert all(group[0].exists() for group in batch.groups[1:])


@pytest.mark.parametrize("damage", ["later-movie", "sidecar", "index", "proof", "cloud", "alias", "parent",
                                    "third-link", "missing", "replaced", "retouched", "review", "ledger",
                                    "queue-link", "lock-link"])
def test_preflight_damage_stops_before_first_removal(batch, damage, tmp_path):
    plan = batch.invoke()
    combined, piece = batch.groups[0]
    last = batch.groups[-1][0]
    if damage == "later-movie":
        last.write_bytes(b"x" * last.stat().st_size)
    elif damage == "sidecar":
        piece.with_name("labels.json").write_bytes(b"changed")
    elif damage == "index":
        (batch.folder / "supplemental.index").write_bytes(b"{}")
    elif damage == "proof":
        path = batch.folder / "restore-proof.json"
        dump(path, dict(retention.read(path), candidate_groups=[]))
    elif damage == "cloud":
        key = next(k for k in batch.store.files if "/retention/" in k and k.endswith("native.mp4"))
        batch.store.files[key] = b"changed"
    elif damage == "alias":
        original = piece.rename(tmp_path / "saved")
        piece.symlink_to(original)
    elif damage == "parent":
        original = piece.parent.rename(tmp_path / "saved")
        piece.parent.symlink_to(original, target_is_directory=True)
    elif damage == "third-link":
        os.link(piece, tmp_path / "review-copy")
    elif damage == "missing":
        last.rename(tmp_path / "unexplained")
    elif damage == "replaced":
        saved = last.rename(tmp_path / "saved")
        last.write_bytes(saved.read_bytes())
    elif damage == "retouched":
        os.utime(last, (1, 1))
    elif damage == "review":
        dump(batch.review, dict(retention.read(batch.review), protected_ids=["late"]))
    elif damage == "ledger":
        ledger = last.parents[1] / "campaign.json"
        ledger.write_bytes(ledger.read_bytes() + b" ")
    elif damage == "lock-link":
        lock = batch.folder.parents[1] / ".lock"
        lock.symlink_to(lock.rename(tmp_path / "saved"))
        with pytest.raises(OSError):
            with eviction.queue.queue_lock(lock.parent):
                pytest.fail("followed a symlinked lock")
    else:
        proof = batch.folder / "restore-proof.json"
        original = proof.rename(tmp_path / "saved")
        proof.symlink_to(original)
    with pytest.raises((ValueError, FileNotFoundError)):
        batch.apply(plan)
    assert combined.exists() and piece.exists()
    assert not list(batch.folder.glob("*.intent.json"))


@pytest.mark.parametrize("fault", ["marker", "expired", "not-exclusive", "competing", "paused", "tranche", "board-now"])
def test_exclusive_booking_is_mandatory(batch, fault):
    plan = batch.invoke()
    board = retention.read(batch.board)
    row, = board["requests"]
    if fault == "marker":
        batch.marker.write_text("collector")
    elif fault == "expired":
        row["until"] = "2020-01-01T00:00:00+00:00"
    elif fault == "not-exclusive":
        row["exclusive"] = False
    elif fault == "competing":
        board["requests"].append(dict(row, who="collector"))
    elif fault == "paused":
        batch.marker.with_name("PAUSE-drive-bulk").touch()
    elif fault == "tranche":
        batch.marker.with_name("PAUSE-drive-round4c").touch()
    else:
        board["now"] = {"who": "collector"}
    dump(batch.board, board)
    with pytest.raises((RuntimeError, TimeoutError)):
        batch.apply(plan)
    assert all(p.exists() for group in batch.groups for p in group)


def test_restart_after_unlink_before_receipt(batch, monkeypatch):
    plan = batch.invoke()
    combined, piece = batch.groups[0]
    save = eviction.save_record

    def crash_before_receipt(path, record):
        if path.name.endswith(".done.json"):
            raise InterruptedError("crash")
        save(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(eviction, "save_record", crash_before_receipt)
        with pytest.raises(InterruptedError):
            batch.apply(plan)
    assert combined.exists() and not piece.exists()
    assert len(list(batch.folder.glob("*.intent.json"))) == 1
    assert not list(batch.folder.glob("*.done.json"))
    assert batch.apply(plan)["complete"]
    assert len(list(batch.folder.glob("*.done.json"))) == 4
    combined.write_bytes(b"new data")
    with pytest.raises(ValueError, match="conflicting eviction completion"):
        batch.apply(plan)
    assert combined.read_bytes() == b"new data"


@pytest.mark.parametrize("change", ["lease", "review", "extra-link", "sidecar", "cloud", "plan"])
def test_ongoing_changes_halt_at_a_safe_boundary(batch, change, monkeypatch, tmp_path):
    plan = batch.invoke()
    combined, piece = batch.groups[0]
    save = eviction.save_record

    def intervene(path, record):
        save(path, record)
        if not path.name.endswith(".done.json") or Path(record["path"]).name != "frames.npy":
            return
        if change == "lease":
            batch.marker.write_text("collector")
        elif change == "review":
            dump(batch.review, dict(retention.read(batch.review), dependencies_cleared=False))
        elif change == "extra-link":
            os.link(combined, tmp_path / "active")
        elif change == "sidecar":
            combined.with_name("pts.npy").write_bytes(b"damaged")
        elif change == "plan":
            dump(batch.folder / "eviction-plan.json", {})
        else:
            key = next(k for k in batch.store.files if "/retention/" in k and k.endswith("native.mp4"))
            batch.store.files[key] = b"damaged"

    monkeypatch.setattr(eviction, "save_record", intervene)
    with pytest.raises((ValueError, RuntimeError)):
        batch.apply(plan)
    assert not piece.exists()
    assert combined.exists()
    assert all(group[0].exists() for group in batch.groups[1:])


@pytest.mark.parametrize("fault", ["pause", "parent", "leaf", "interrupted"])
def test_durable_intent_does_not_override_last_checks(batch, monkeypatch, tmp_path, fault):
    plan = batch.invoke()
    combined, piece = batch.groups[0]
    save = eviction.save_record

    def intervene(path, record):
        save(path, record)
        if not path.name.endswith(".intent.json"):
            return
        if fault == "pause":
            batch.marker.with_name("PAUSE-drive-round4c").touch()
        elif fault == "parent":
            original = piece.parent.rename(tmp_path / "original")
            piece.parent.symlink_to(original, target_is_directory=True)
        elif fault == "leaf":
            original = piece.rename(tmp_path / "original")
            piece.symlink_to(original)
        else:
            raise InterruptedError("before unlink")

    with monkeypatch.context() as patch:
        patch.setattr(eviction, "save_record", intervene)
        with pytest.raises((InterruptedError, TimeoutError, ValueError)):
            batch.apply(plan)
    assert len(list(batch.folder.glob("*.intent.json"))) == 1
    assert not list(batch.folder.glob("*.done.json"))
    assert combined.exists() and piece.samefile(combined)
    if fault == "interrupted":
        assert batch.apply(plan)["complete"]
