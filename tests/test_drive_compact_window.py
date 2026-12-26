"""Run the scoped storage supervisor only on disposable evidence and simulated Drive."""
from datetime import datetime, timedelta, timezone
import fcntl
import inspect
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
from test_drive_archive import recording, dump
from test_drive_retention import closed
import drive_compact_window as window
from drive_compact_window import archive, queue, eviction, retention, verify


@pytest.fixture
def job(closed, monkeypatch, request):
    tranche = getattr(request, "param", window.WINDOW)
    code = tranche.split("-")[0][-1]
    original, source_review, home, store = closed
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(verify.subprocess, "check_output", lambda *a, **kw: b"1")
    monkeypatch.setattr(retention.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * 1024**3))
    private = home / "trueskate-ai-releases"
    scratch = private / "scratch"
    scratch.mkdir(mode=0o700, parents=True)
    root = home / "trueskate-evidence"
    proof = root / "IDM-DRIVE-TRANCHE-ROUND4C-20261212"
    proof.mkdir()
    directory = original.rename(proof / "queue")
    review = dump(private / "review.json", dict(retention.read(source_review),
                  inactive_withheld_ids=[], protected_ids=["fault", "late"]))
    owner = "codex drive-" + tranche
    runtime = home / "trueskate-ai-runtime/tmp"
    runtime.mkdir(parents=True)
    marker = runtime / "RIG-BUSY-curved-recording"
    marker.write_text(owner)
    now = datetime.now(timezone.utc)
    active = dict(who=owner, exclusive=True, status="running", earliest=now.isoformat(),
                  until=(now+timedelta(minutes=15)).isoformat())
    old = dict(who="deferred", exclusive=False, status="scheduled", reply="deferred",
               need=f"Tidy {runtime}: skip anything modified in the last 48 h. Stops if the busy lock appears.")
    note = dict(who="legacy", until="free from yesterday", what="busy lock released",
                fine_alongside="anything booked below")
    board = dump(home / "Desktop/RIG-BOARD.json", dict(requests=[active, old], now=note))
    pins = (archive.identity(old), archive.identity(note))
    loader = Path(inspect.getfile(retention.load_bundle))
    scope = archive.identity(dict(review=retention.read(review), board=pins, loader=archive.digest(loader)))
    scopes = "G_SCOPES" if tranche == window.G_WINDOW else "SCOPES"
    monkeypatch.setattr(window, scopes, {"round4c-20261212": scope})
    active_root = root / ("IDM-DRIVE-TRANCHE-" + tranche.upper())
    release = active_root / "verifier"
    release.mkdir(parents=True)
    monkeypatch.setattr(verify, "RELEASE", release)
    current = root / ("M1-RECURSIVE-" + tranche.upper())
    target = root / "M1-RECURSIVE-ROUND4C-20261212"
    for campaign in (current, target):
        captures = campaign / "captures"
        captures.mkdir(parents=True, exist_ok=True)
        for name in ("PAUSE", "campaign.lock", "offline-label-worker.lock"):
            (captures / name).touch()
    manifest = dump(current / "manifest.json", dict(schema=queue.idm.CAMPAIGN, recordings=[dict(id="finished")]))
    ledger = dump(current / "captures/campaign.json", dict(recordings=dict(finished="admitted"),
                  manifest_sha256=archive.digest(manifest), pending_exports=[]))
    bundle = current / f"closed-v4{code}/bundle"
    progress = dict(smoke=True, stop=None, clips=1)
    restoration = dict(receipt_sha256="1"*64, clock_sha256="2"*64)
    handoff = dict(manifest=str(manifest), capture=str(ledger.parent), bundle_root=str(bundle),
                   bundle_digest="3"*64, manifest_sha256=archive.digest(manifest), ledger_sha256=archive.digest(ledger),
                   progress=progress, restoration=restoration, reserved_ids=["finished"], recording_ids=["finished"],
                   admitted=[dict(id="finished", clips=1, trainable_clips=1, admission_sha256="4"*64)])
    dump(bundle.parent / "handoff.json", handoff)
    result = dump(private / "result.json", dict(status=dict(stage="close", status="finished", progress=progress,
                  restoration=restoration), handoff=handoff, collector_released_at=now.isoformat(), safe_to_release=True))
    if tranche == window.G_WINDOW:
        monkeypatch.setattr(window, "G_RESULT", archive.digest(result))
    active_dir = active_root / "queue"
    for name in ("training-bundle.index", "training-bundle-receipt.json"):
        dump(active_dir / name, {})
    dump(active_dir / "handoff.json", dict(schema=queue.SCHEMA, root=str(root), remote_root=archive.DEFAULT_REMOTE,
         tranche=tranche, manifest=str(manifest.relative_to(root)), ledger=str(ledger.relative_to(root)),
         manifest_sha256=archive.digest(manifest), ledger_sha256=archive.digest(ledger), recording_ids=["finished"],
         bundle=dict(root=str(bundle), digest=handoff["bundle_digest"])))
    # Storage-only branches lack the newer collector. The combined release exercises the real checker.
    if not (Path(queue.__file__).parent / "v4_handback.py").exists():
        monkeypatch.setitem(sys.modules, "v4_handback", SimpleNamespace(
            closed_result=lambda x: x["handoff"], check_settled=lambda *a: None))
    progress_fn = queue.progress
    published = dict(complete=True)
    monkeypatch.setattr(queue, "progress", lambda d, h: published if d == active_dir else progress_fn(d, h))
    def run(action="prove", **overrides):
        args = dict(owner=owner, seconds=60, result_path=result, result_sha256=archive.digest(result),
                    board_pins=pins, check_live=lambda name, ids: name=="round4c-20261212" and ids==("take",))
        args.update(overrides)
        return window.step(directory, review, scratch, store, action=action, **args)
    return SimpleNamespace(run=run, board=board, marker=marker, review=review, target=target,
                           current=current, result=result, runtime=runtime, store=store, published=published,
                           pixels=target/"closed-v4c/bundle/take/frames.npy")


@pytest.mark.parametrize("job", [window.WINDOW, window.G_WINDOW], indirect=True)
def test_compact_only_reuses_all_proof_and_apply_gates(job):
    initial = job.board.read_bytes()
    original = {p:archive.digest(p) for p in job.target.rglob("*") if p.is_file()}
    with pytest.raises(RuntimeError, match="competing"):
        eviction.booking_guard(job.marker.read_text(), 60)()
    proof = job.run()
    sha = archive.identity(proof)
    assert proof["restore"]["restored_pairs"] == 3
    plan = job.run("plan", proof_sha256=sha)
    assert plan["apply"] is False and job.pixels.is_file()
    args = dict(proof_sha256=sha, approved_plan=plan["plan_sha256"])
    with pytest.raises(ValueError, match="durable"):
        job.run("apply", **args)
    with pytest.raises(ValueError, match="reviewed dry-run"):
        job.run("apply", proof_sha256=sha, approved_plan="1"*64, durable_auth_confirmed=True)
    assert job.pixels.is_file()
    done = job.run("apply", **args, durable_auth_confirmed=True)
    assert done["complete"] and len(done["removed"]) == 2
    assert all(p.endswith("/frames.npy") for p in done["removed"])
    for path, digest in original.items():
        if str(path.relative_to(job.target.parent)) in done["removed"]:
            assert not path.exists()
        else:
            assert archive.digest(path) == digest
    assert job.board.read_bytes() == initial


def test_paired_reads_keep_exact_plan_and_fresh_barriers_per_name(job, monkeypatch):
    sha = archive.identity(job.run())
    original = job.run("plan", proof_sha256=sha)
    serial = job.run("plan", proof_sha256=sha, measure_reads=True)
    assert not serial["cloud_checks"][0]["paired_reads"]
    assert "cloud_checks" not in original
    store = job.store
    listing = store.list
    store.events.clear()
    store.reads.clear()
    barrier = threading.Barrier(2, timeout=5)
    pair = original["plan"]["groups"][0]["paths"]
    paths = [job.target.parent / name for name in pair]
    calls = []

    def observe(remote, **options):
        recursive = options.get("recursive", True)
        before = tuple(p.exists() for p in paths)
        calls.append((remote, recursive, before))
        barrier.wait()
        rows = listing(remote, **options)
        assert before == tuple(p.exists() for p in paths)
        return rows

    monkeypatch.setattr(store, "list", observe)
    plan = job.run("plan", proof_sha256=sha, paired_reads=True)
    assert serial["plan"] == original["plan"] == plan["plan"]
    assert serial["plan_sha256"] == original["plan_sha256"] == plan["plan_sha256"]
    assert plan["cloud_checks"][0]["paired_reads"]
    store.reads.clear()
    calls.clear()
    result = job.run("apply", proof_sha256=sha, approved_plan=plan["plan_sha256"],
                     durable_auth_confirmed=True, paired_reads=True)
    assert not store.events and len(store.reads) == 2
    assert len(calls) == 8
    for index in store.reads:
        remote = index.removesuffix("/" + archive.INDEX)
        assert calls.count((remote, False, (True, True))) == 1
        assert calls.count((remote, True, (True, True))) == 2
        assert calls.count((remote, True, (True, False))) == 1
    assert result["removed"] == list(reversed(pair))
    checks = result["cloud_checks"]
    assert [c["phase"] for c in checks] == ["preflight", "before_unlink", "before_unlink"]
    assert [c["path"] for c in checks] == [None, *result["removed"]]
    for check in checks:
        assert check["paired_reads"]
        assert [x["kind"] for x in check["archives"]] == ["idm-retention", "timed-bundle"]
        for row in check["archives"]:
            assert 0 <= row["listing_seconds"] <= check["wall_seconds"]
            assert ("index_read_seconds" in row) == (check["phase"] == "preflight")


@pytest.mark.parametrize("fault", ["bundle", "supplement", "lost_marker", "exception"])
def test_paired_reads_fail_closed_and_recheck_before_resume(job, monkeypatch, fault):
    with pytest.raises(ValueError, match="metadata read options"):
        job.run(paired_reads=True)
    sha = archive.identity(job.run())
    plan = job.run("plan", proof_sha256=sha)
    args = dict(proof_sha256=sha, approved_plan=plan["plan_sha256"],
                paired_reads=True, durable_auth_confirmed=True)
    combined, alias = [job.target.parent / name for name in plan["plan"]["groups"][0]["paths"]]
    listing = job.store.list
    marker = job.marker.read_bytes()

    def intervene(remote, **options):
        rows = listing(remote, **options)
        if not alias.exists() and options.get("recursive", True):
            if fault == "lost_marker":
                job.marker.unlink(missing_ok=True)
            elif fault == "exception":
                raise TimeoutError("simulated Drive timeout")
            elif ("/bundles/" in remote) == (fault == "bundle"):
                rows[0]["Hashes"].clear()
        return rows

    with monkeypatch.context() as patch:
        patch.setattr(job.store, "list", intervene)
        with pytest.raises((OSError, RuntimeError, ValueError)):
            job.run("apply", **args)
    assert combined.is_file() and not alias.exists()
    if fault == "lost_marker":
        # A new lease needs a valid marker before resuming.
        job.marker.write_bytes(marker)
    resumed = job.run("apply", **args)
    assert resumed["complete"] and resumed["removed"] == [plan["plan"]["groups"][0]["paths"][0]]
    assert len(resumed["cloud_checks"]) == 2


def test_compact_staged_restore_needs_independent_digest(job):
    stage = job.run("download", download_bytes=1024**3)
    assert stage["complete"]
    with pytest.raises(ValueError):
        job.run("finish")
    assert job.run("finish", previous_stage=stage["stage_sha256"])["restore"]["restored_pairs"] == 3
    assert job.pixels.is_file()


@pytest.mark.parametrize("fault", ["owner", "review", "other", "deferred", "new-note", "pending", "process",
                                    "lost", "unsettled", "unpublished", "hold", "target-hold", "marker",
                                    "other-lock", "active-lock", "result", "duration", "movies", "pins"])
def test_changed_authority_prevents_any_apply(job, fault):
    proof = job.run()
    sha = archive.identity(proof)
    plan = job.run("plan", proof_sha256=sha)
    args = dict(proof_sha256=sha, approved_plan=plan["plan_sha256"], durable_auth_confirmed=True)
    board = retention.read(job.board)
    active, scheduled = board["requests"]
    if fault == "owner":
        args["owner"] = "codex drive-round4f-20261213"
    elif fault == "review":
        dump(job.review, dict(retention.read(job.review), protected_ids=[]))
    elif fault == "other":
        board["requests"].append(dict(active, who="other"))
    elif fault == "deferred":
        scheduled["reply"] = "now active"
    elif fault == "new-note":
        board["now"]["who"] = "collector"
    elif fault == "pending":
        board["requests"].append(dict(status="pending"))
    elif fault == "process":
        args["check_live"] = lambda *a: False
    elif fault == "lost":
        active["exclusive"] = False
    elif fault == "unsettled":
        (job.current / "captures/PAUSE").unlink()
    elif fault == "unpublished":
        job.published["complete"] = False
    elif fault in ("hold", "target-hold"):
        (job.runtime / ("PAUSE-drive-round4e" if fault=="hold" else "PAUSE-drive-round4c")).touch()
    elif fault == "marker":
        job.marker.write_text("collector")
    elif fault in ("other-lock", "active-lock"):
        campaign = job.current if fault == "active-lock" else job.target
        lock = (campaign / "captures/campaign.lock").open("rb")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif fault == "result":
        args["result_sha256"] = "5"*64
    elif fault == "duration":
        args["seconds"] = 1801
    elif fault == "movies":
        dump(job.review,dict(retention.read(job.review), inactive_withheld_ids=["late"]))
    elif fault == "pins":
        args["board_pins"] = ("6"*64, "7"*64)
    dump(job.board, board)
    before = job.board.read_bytes()
    with pytest.raises((RuntimeError, OSError, ValueError, TimeoutError)):
        job.run("apply", **args)
    assert job.pixels.is_file() and job.pixels.stat().st_nlink == 2 and job.board.read_bytes()==before


def test_changed_board_during_restoration_cannot_commit_proof(job):
    def mutate():
        board = retention.read(job.board)
        board["requests"][1]["reply"] = "now active"
        dump(job.board, board)
    job.store.after_copy = mutate
    with pytest.raises(RuntimeError, match="unreviewed board"):
        job.run()
    assert not list(job.target.parent.rglob("restore-proof.json"))
    assert job.pixels.stat().st_nlink == 2


def test_window_owner_and_result_bind_separate_reviews(job):
    pins = tuple(archive.identity(item) for item in
                 (retention.read(job.board)["requests"][1], retention.read(job.board)["now"]))
    review = retention.read(job.review)
    earlier = "codex drive-" + window.WINDOW
    later = "codex drive-" + window.G_WINDOW
    assert window._scope(review, pins, window._window(earlier, archive.digest(job.result))[1])
    with pytest.raises(ValueError, match="unreviewed"):
        window._window(later, archive.digest(job.result))
    with pytest.raises(ValueError, match="unreviewed"):
        window._window("codex drive-round4h-20261213", window.G_RESULT)
    with pytest.raises(ValueError, match="compact-only"):
        window._scope(review, pins, window._window(later, window.G_RESULT)[1])
    assert set(window.G_SCOPES) == {"round4e-20261213", "round4f-20261213"}
    assert not set(window.G_SCOPES).intersection(window.SCOPES)
    assert job.pixels.stat().st_nlink == 2
