"""Disposable copies, an in-memory Drive and a scratch-only admission process."""
from datetime import datetime, timedelta, timezone
import json
import os
import fcntl
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_drive_archive import Store, dump, recording
from trueskate_ai.data import drive_archive as archive

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import drive_tranche_queue as queue
import drive_tranche_verify as verify
from drive_retention_evict import booking_guard


@pytest.fixture
def scoped(tmp_path, monkeypatch):
    """No real board contents, processes or evidence paths."""
    home = tmp_path.resolve()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"1")
    runtime = home / "trueskate-ai-runtime/tmp"
    runtime.mkdir(parents=True)
    owner = "codex drive-round4e-20261213"
    marker = runtime / "RIG-BUSY-curved-recording"
    marker.write_text(owner)
    now = datetime.now(timezone.utc)
    current = dict(who=owner, status="running", exclusive=True, earliest=now.isoformat(),
                   until=(now + timedelta(minutes=10)).isoformat())
    scheduled = dict(who="deferred fixture", status="scheduled", exclusive=False,
                     need=f"Tidy {runtime}: excludes anything modified in the last 48 h. Stops if the busy lock appears.")
    note = dict(who="earlier fixture", until="free from yesterday", what="busy lock released",
                fine_alongside="anything booked below")
    pins = (archive.identity(scheduled), archive.identity(note))
    data = dict(requests=[current, scheduled], now=note)
    board = dump(home / "Desktop/RIG-BOARD.json", data)
    root = home / "trueskate-evidence"
    proof = root / "IDM-DRIVE-TRANCHE-ROUND4E-20261213"
    campaign = root / "M1-RECURSIVE-ROUND4E-20261213"
    captures = campaign / "captures"
    captures.mkdir(parents=True)
    for name in ("PAUSE", "campaign.lock", "offline-label-worker.lock"):
        (captures / name).touch()
    directory = proof / "queue"
    directory.mkdir(parents=True)
    release = proof / "verifier"
    release.mkdir()
    monkeypatch.setattr(verify, "RELEASE", release)
    scratch = home / "trueskate-ai-releases/verification"
    scratch.mkdir(parents=True, mode=0o700)
    result = dump(scratch / "result.json", {})
    handoff = dict(root=str(root), remote_root=archive.DEFAULT_REMOTE, tranche="round4e-20261213",
                   manifest=str(campaign.relative_to(root)/"manifest.json"),
                   ledger=str(captures.relative_to(root)/"campaign.json"),
                   bundle=dict(root=str(campaign/"closed-v4e/bundle")))
    handoff_path = dump(directory / "handoff.json", handoff)
    monkeypatch.setattr(queue, "read_handoff", lambda _: handoff)

    def lease(stage=scratch):
        return verify._evidence_lease(directory, stage, result, owner, 60, pins)
    return SimpleNamespace(data=data, board=board, marker=marker, owner=owner, handoff=handoff,
                           captures=captures, pins=pins, lease=lease, runtime=runtime, handoff_path=handoff_path)


def test_reviewed_scope_only_allows_verification_and_keeps_board_unchanged(scoped):
    initial = scoped.board.read_bytes()
    with scoped.lease() as guard:
        guard()
        with pytest.raises(RuntimeError, match="competing"):
            booking_guard(scoped.owner, 60)()
        with (scoped.captures / "campaign.lock").open("rb") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert scoped.board.read_bytes() == initial
    with (scoped.captures / "campaign.lock").open("rb") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError), scoped.lease():
            pytest.fail("collector already active")


@pytest.mark.parametrize("change", ["other", "pending", "exclusive", "active", "terms", "now",
                                    "owner", "lost", "replaced", "pause", "campaign", "handoff"])
def test_any_new_conflict_or_replaced_lease_stops_verification(scoped, change):
    with scoped.lease() as guard:
        active, old = scoped.data["requests"]
        if change in ("other", "pending"):
            scoped.data["requests"].append(dict(who="collector", status="pending" if change == "pending" else "running"))
        elif change == "exclusive":
            old["exclusive"] = True
        elif change == "active":
            old["status"] = "running"
        elif change == "terms":
            old["reply"] = "changed"
        elif change == "now":
            scoped.data["now"]["who"] = "new owner"
        elif change == "owner":
            active["status"] = "done"
        elif change == "lost":
            scoped.marker.write_text("another owner")
        elif change == "replaced":
            scoped.marker.rename(scoped.marker.with_suffix(".before"))
            scoped.marker.write_text(scoped.owner)
        elif change == "pause":
            (scoped.runtime / "PAUSE-drive-round4e").touch()
        elif change == "campaign":
            (scoped.captures / "PAUSE").unlink()
        elif change == "handoff":
            dump(scoped.handoff_path, {})
        dump(scoped.board, scoped.data)
        with pytest.raises((RuntimeError, FileNotFoundError)):
            guard()


def test_reviewed_scope_refuses_runtime_scratch_or_wrong_bundle(scoped):
    with pytest.raises(ValueError), scoped.lease(scoped.runtime):
        pytest.fail("runtime scratch overlaps the deferred task")
    scoped.handoff["bundle"]["root"] = str(scoped.runtime)
    with pytest.raises(ValueError), scoped.lease():
        pytest.fail("bundle outside closed V4")


@pytest.fixture
def job(recording, tmp_path, monkeypatch):
    root, manifest, captures, take, ledger, original, digest = recording
    directory = tmp_path / "queue"
    scratch = tmp_path / "private"
    scratch.mkdir(mode=0o700)
    marker = tmp_path / "trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording"
    marker.parent.mkdir(parents=True)
    marker.write_text("fixture")
    now = datetime.now(timezone.utc)
    board = dump(tmp_path / "Desktop/RIG-BOARD.json", dict(requests=[dict(
        who="fixture", status="running", exclusive=True, earliest=now.isoformat(),
        until=(now+timedelta(minutes=5)).isoformat())]))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TRUESKATE_PARK_PROFILE", "round4")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"1")
    monkeypatch.setattr(verify.shutil, "disk_usage", lambda _: SimpleNamespace(free=80 * 1024**3))
    monkeypatch.setattr(verify, "RELEASE", tmp_path)
    store = Store()
    with queue.queue_lock(directory):
        handoff = queue.enqueue(directory, root, manifest, captures, "round4d-fixture", ["take"],
                                archive.DEFAULT_REMOTE, original, digest)
        status = queue.drain(directory, handoff, store, limit=1, width=1, defer_bundle=True)
    assert not status["complete"] and not status["pending"] and not status["bundle_verified"]
    assert not any("/bundles/" in k for k in store.files)
    (captures / "PAUSE").touch()
    pins = dump(tmp_path / "STORAGE-RELEASE.json",
                dict(collector="c"*40, collector_verifier_sha256={}, collector_release_tar_sha256="d"*64,
                     park_profile="round4"))
    restoration = dict(receipt_sha256="e"*64, clock_sha256="f"*64)
    progress = dict(clips=1, stop=None, smoke=True, complete=False)
    closure = dict(manifest=str(manifest), capture=str(captures), manifest_sha256=archive.digest(manifest),
                   ledger_sha256=archive.digest(ledger), bundle_digest=digest, bundle_root=str(original),
                   restoration=restoration, progress=progress, recording_ids=["take"], reserved_ids=["take"],
                   admitted=[dict(id="take", clips=1, trainable_clips=1,
                                  admission_sha256=archive.digest(take / "admission.json"))])
    dump(take / "handoff.json", closure)
    result = dump(tmp_path / "fixture.json", dict(handoff=closure, collector_release_commit="c"*40,
                  safe_to_release=True, error=None, pack_error=None, status=dict(status="finished",
                  stage="close", progress=progress, restoration=restoration)))
    # This collector-only module is present when testing the combined release.
    try:
        import v4_handback
    except ModuleNotFoundError:
        def closed_result(row):
            if row["status"]["status"] != "finished" or row.get("operator_hold"):
                raise ValueError("collector held")
            return row["handoff"]
        stub = SimpleNamespace(closed_result=closed_result, check_settled=lambda *_: None)
        monkeypatch.setitem(sys.modules, "v4_handback", stub)
    args = dict(owner="fixture", max_seconds=60, result_path=result, result_sha256=archive.digest(result),
                release_sha256=archive.digest(pins), sample="take",
                index_sha256=archive.digest(directory / "receipts/take.index"))
    return SimpleNamespace(directory=directory, marker=marker, board=board, store=store, handoff=handoff,
                           scratch=scratch, root=root, result=result, args=args,
                           finish=lambda: verify.finish(directory, store, scratch, **args))


def assert_incomplete(job):
    assert not queue.progress(job.directory, job.handoff)["complete"]
    assert not (job.directory / "training-bundle-receipt.json").exists()
    assert not (job.directory / "evictions.jsonl").exists()
    assert not list(job.scratch.iterdir())


@pytest.mark.parametrize("problem", ["hold", "review", "release", "sample", "space", "owner", "scratch", "pressure",
                                     "profile", "corruption", "pending", "pause", "admission"])
def test_refuses_before_starting_upload(job, problem, monkeypatch):
    if problem in ("hold", "review"):
        source = json.loads(job.result.read_bytes())
        if problem == "hold":
            source["operator_hold"] = True
        else:
            source["status"]["status"] = "review"
        job.args["result_sha256"] = archive.digest(dump(job.result, source))
    elif problem == "release":
        job.args["release_sha256"] = "0"*64
    elif problem == "sample":
        job.args["index_sha256"] = "0"*64
    elif problem == "space":
        monkeypatch.setattr(verify.shutil, "disk_usage",
                            lambda _: SimpleNamespace(free=verify.FLOOR + verify.RESERVE + 1))
    elif problem == "owner":
        job.marker.write_text("collector")
    elif problem == "pressure":
        monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: b"2")
    elif problem == "scratch":
        job.scratch.chmod(0o755)
    elif problem == "profile":
        monkeypatch.setenv("TRUESKATE_PARK_PROFILE", "legacy")
    elif problem == "corruption":
        pack = next(k for k in job.store.files if "/packs/" in k)
        job.store.files[pack] += b"bad"
    elif problem == "pending":
        (job.directory / "receipts/take.json").unlink()
    elif problem == "pause":
        (job.root / "round/captures/PAUSE").unlink()
    elif problem == "admission":
        (job.root / "round/captures/take/admission.json").write_bytes(b"changed")
    monkeypatch.setattr(verify, "_start", lambda *_: pytest.fail("unverified input"))
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError)):
        job.finish()
    assert not any("/bundles/" in k for k in job.store.files)
    assert_incomplete(job)


@pytest.mark.parametrize("retry", [False, True])
def test_worker_and_publication_join_before_completion(job, monkeypatch, retry):
    # The synthetic movie has no real clock. Stub only its exporter, leave
    # the registered assembler, byte checks and ordinary loader in the child.
    ops = Path(verify.__file__).resolve().parent
    worker = """
import sys, time, json
from pathlib import Path
ops, src, stage, sha = sys.argv[1:]
sys.path[:0] = [ops, src]
import drive_tranche_verify
import assemble_timed_pico_corpus as assembler
assembler.verify_export = lambda take: json.loads((take/'labels.json').read_bytes())
stage = Path(stage)
for i in range(200):
    if (stage/'upload-started').exists():
        break
    time.sleep(.02)
else:
    raise RuntimeError('publication never started')
drive_tranche_verify._child(stage, sha)
"""
    children = []
    if retry:
        def no_proof(stage, sha):
            return subprocess.Popen([sys.executable, "-I", "-c", "pass"], start_new_session=True)
        monkeypatch.setattr(verify, "_start", no_proof)
        with pytest.raises(FileNotFoundError):
            job.finish()
        assert_incomplete(job)
        committed = dict(job.store.files)
        assert any("/bundles/" in path and path.endswith(archive.INDEX) for path in committed)

    def start(stage, sha):
        assert (stage / "restore/round/captures/take/native.mp4").is_file()
        proc = subprocess.Popen([sys.executable, "-I", "-B", "-c", worker, str(ops), str(ops.parents[1]/"src"),
                                 str(stage), sha], cwd=stage, start_new_session=True)
        children.append(proc)
        return proc
    monkeypatch.setattr(verify, "_start", start)
    original = job.store.copy_members
    listing = job.store.list
    def observe(remote, **kwargs):
        if retry and "/bundles/" in remote:
            assert children and children[0].poll() is None
            stage, = job.scratch.iterdir()
            (stage / "upload-started").touch()
        return listing(remote, **kwargs)
    job.store.list = observe
    def transfer(source, target, names):
        if isinstance(source, Path):
            assert not retry, "already committed bundle must be rechecked without another upload"
            proc, = children
            assert proc.poll() is None and "/bundles/" in target
            stage, = job.scratch.iterdir()
            (stage / "upload-started").touch()
            assert not queue.progress(job.directory, job.handoff)["complete"]
        else:
            assert not children
        return original(source, target, names)
    job.store.copy_members = transfer
    before = {p: archive.signature(p) for p in job.root.rglob("*") if p.is_file()}
    if not retry:
        monkeypatch.setenv("TRUESKATE_DRIVE_MEASURE_SAMPLE", "1")
    else:
        monkeypatch.delenv("TRUESKATE_DRIVE_MEASURE_SAMPLE", raising=False)
    proof = job.finish()
    if retry:
        assert "sample_timings" not in proof
    else:
        parts = proof["sample_timings"]
        assert parts["before_join_seconds"] > 0 and parts["wait_for_child_seconds"] >= 0
        assert parts["before_join_seconds"] + parts["wait_for_child_seconds"] <= proof["publish_and_admission_seconds"]
        assert parts["child"]["child_seconds"] <= proof["publish_and_admission_seconds"]
        assert "child" not in proof["admission"]
    assert proof["admission"]["checked"] and proof["admission"]["deep"]
    assert proof["restore"]["index_sha256"] == job.args["index_sha256"]
    assert proof["bundle_index_sha256"] == archive.digest(job.directory / "training-bundle.index")
    assert before == {p: archive.signature(p) for p in job.root.rglob("*") if p.is_file()}
    assert not list(job.scratch.iterdir()) and children[0].returncode == 0
    assert queue.progress(job.directory, job.handoff)["complete"]
    if retry:
        assert job.store.files == committed


@pytest.mark.parametrize("lazy", [False, True])
def test_real_isolated_worker_rejects_synthetic_movie_without_capture_proof(job, monkeypatch, lazy):
    monkeypatch.setenv("TRUESKATE_DRIVE_LAZY_SAMPLE","1" if lazy else "0")
    with pytest.raises(RuntimeError, match="deep sample verifier failed"):
        job.finish()
    assert_incomplete(job)


@pytest.mark.parametrize("requested, capped", [("1","1"),("2","2"),("4","2"),(None,"2")])
def test_lazy_sample_has_a_private_bounded_decode_without_memos(tmp_path, monkeypatch, requested, capped):
    monkeypatch.delenv("TRUESKATE_DRIVE_LAZY_SAMPLE", raising=False)
    removed = ("TRUESKATE_NATIVE_DECODE_CACHE","TRUESKATE_STOCK_WITNESS_CACHE",
               "TRUESKATE_NATIVE_HWACCEL","TRUESKATE_PRIME_DISPATCH_GRIDS",
               "TRUESKATE_STREAM_SCENERY")
    for key in removed:
        monkeypatch.setenv(key,"1")
    for key in ("TRUESKATE_NATIVE_DECODE_THREADS","TRUESKATE_SWSCALE_THREADS"):
        if requested:
            monkeypatch.setenv(key,requested)
        else:
            monkeypatch.delenv(key,raising=False)
    monkeypatch.setattr(subprocess,"Popen",lambda command,**kwargs: (command,kwargs))
    default,base=verify._start(tmp_path,"a"*64)
    assert base["env"] is None
    monkeypatch.setenv("TRUESKATE_DRIVE_LAZY_SAMPLE","1")
    argv,opts=verify._start(tmp_path,"a"*64)
    assert argv==default and argv[1:3]==["-I","-B"] and opts["cwd"]==tmp_path
    env=opts["env"]
    assert all(key not in env and os.environ[key]=="1" for key in removed)
    assert env["TRUESKATE_NATIVE_DECODE_THREADS"]==env["TRUESKATE_SWSCALE_THREADS"]==capped
    assert env["TRUESKATE_LAZY_SCOPE_GRIDS"]=="1"


def test_rechecks_source_after_waiting_for_admission(job):
    def changed():
        (Path(job.handoff["bundle"]["root"]) / "frames.npy").touch()
    with pytest.raises(ValueError, match="changed while waiting"):
        queue.publish_training_bundle(job.directory, job.handoff, job.store, before_commit=changed)
    assert_incomplete(job)


@pytest.mark.parametrize("signal_error", [PermissionError, ProcessLookupError])
@pytest.mark.parametrize("phase", ["term", "kill"])
@pytest.mark.parametrize("exited", [False, True])
def test_stop_requires_positive_exit_on_group_signal_error(monkeypatch, signal_error, phase, exited):
    sent, waits = [], []
    def signal_group(pid, sig):
        assert pid == 101
        sent.append(sig)
        if phase == "term" or sig == verify.signal.SIGKILL:
            raise signal_error("signal failed")
    def wait(timeout):
        waits.append(timeout)
        if not exited or (phase == "kill" and len(waits) == 1):
            raise subprocess.TimeoutExpired("verify sample", timeout)
        return 0
    child = SimpleNamespace(poll=lambda: None, pid=101, wait=wait)
    monkeypatch.setattr(verify.os, "killpg", signal_group)
    def interrupted():
        try:
            raise RuntimeError("collector changed")
        finally:
            verify._stop(child)
    if exited:
        with pytest.raises(RuntimeError, match="collector changed"):
            interrupted()
    else:
        with pytest.raises(signal_error, match="signal failed"):
            interrupted()
    assert sent == [verify.signal.SIGTERM] + ([verify.signal.SIGKILL] if phase == "kill" else [])
    assert waits == [3] * len(sent)


@pytest.mark.parametrize("problem", ["lost", "transfer", "failed", "incomplete", "changed", "competing"])
def test_interruption_reaps_child_and_refuses_receipt(job, problem, monkeypatch):
    children = []
    def launch(stage, sha):
        command = "import time; time.sleep(90)"
        if problem == "failed":
            command = "raise SystemExit(2)"
        elif problem in ("incomplete", "changed"):
            index = json.loads((stage / "sample.index").read_bytes())
            dump(stage / "checked.json", dict(checked=True, deep=problem!="incomplete", recording="take",
                 files=len(index["files"]), bundle_digest=index["metadata"]["bundle_digest"]))
            command = "pass"
        children.append(subprocess.Popen([sys.executable, "-I", "-c", command], start_new_session=True))
        return children[-1]
    def interrupt():
        if not children:
            return
        if problem == "transfer":
            raise RuntimeError("upload interrupted")
        if problem == "lost":
            job.marker.write_text("collector")
        if problem == "competing":
            board = json.loads(job.board.read_bytes())
            board["requests"].append(dict(who="other", status="scheduled"))
            dump(job.board, board)
        if problem == "changed":
            job.result.write_text("{}")
    monkeypatch.setattr(verify, "_start", launch)
    job.store.after_copy = interrupt
    with pytest.raises((RuntimeError, ValueError)):
        job.finish()
    assert len(children) == 1 and children[0].returncode is not None
    assert_incomplete(job)


@pytest.mark.parametrize("enabled", [True, False])
def test_child_timing_cannot_change_positive_proof(job, monkeypatch, enabled):
    import assemble_timed_pico_corpus as assembler
    monkeypatch.setenv("TRUESKATE_DRIVE_MEASURE_SAMPLE", "1" if enabled else "0")
    monkeypatch.setenv("TRUESKATE_NATIVE_DECODE_THREADS", "2")
    monkeypatch.delenv("TRUESKATE_SWSCALE_THREADS", raising=False)
    monkeypatch.setenv("TRUESKATE_LAZY_SCOPE_GRIDS", "1")
    monkeypatch.setattr(assembler, "verify_export", lambda take: json.loads((take/"labels.json").read_bytes()))
    checked = []

    def inline(stage, sha):
        verify._child(stage, sha)
        checked.append((stage/"checked.json").read_bytes())
        assert (stage/"child-timing.json").exists() == enabled
        return SimpleNamespace(poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(verify, "_start", inline)
    proof = job.finish()
    assert checked == [archive.canonical(proof["admission"])]
    assert set(proof["admission"]) == {"recording", "bundle_digest", "files", "split", "deep", "checked"}
    assert proof["admission"]["deep"] is True and proof["admission"]["checked"] is True
    assert ("sample_timings" in proof) == enabled
    if enabled:
        child = proof["sample_timings"]["child"]
        assert child["native_threads"] == "2" and child["scaler_threads"] == "unset" and child["lazy"]
        assert child["child_seconds"] <= proof["publish_and_admission_seconds"]
        assert sum(child[k+"_seconds"] for k in ("members","loader","registered")) <= child["child_seconds"]+1e-6


@pytest.mark.parametrize("problem", ["missing-proof", "refused", "missing-time", "index", "oversize",
                                     "extra", "negative", "bad-setting", "boolean", "duration", "nan", "slow"])
def test_timing_never_supplies_a_proof_or_waives_review(job, monkeypatch, problem):
    import assemble_timed_pico_corpus as assembler
    monkeypatch.setenv("TRUESKATE_DRIVE_MEASURE_SAMPLE", "1")
    monkeypatch.setattr(assembler, "verify_export", lambda take: json.loads((take/"labels.json").read_bytes()))

    def inline(stage, sha):
        verify._child(stage, sha)
        t = stage/"child-timing.json"
        data = json.loads(t.read_bytes())
        if problem == "missing-proof":
            (stage/"checked.json").unlink()
        elif problem == "refused":
            p = stage/"checked.json"
            p.write_bytes(archive.canonical(dict(json.loads(p.read_bytes()), deep=False)))
        elif problem == "missing-time":
            t.unlink()
        elif problem == "oversize":
            t.write_bytes(b" " * 1025)
        elif problem == "nan":
            t.write_text(json.dumps(dict(data,members_seconds=float("nan"))))
        else:
            data.update({"index": {"index_sha256": "0"*64}, "extra": {"unrecognized": 1},
                         "negative": {"members_seconds": -.001}, "bad-setting": {"scaler_threads": "unknown"},
                         "boolean": {"loader_seconds": True}, "duration": {"child_seconds": 0.},
                         "slow": {"registered_seconds": 6000.}}[problem])
            t.write_bytes(archive.canonical(data))
        return SimpleNamespace(poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(verify, "_start", inline)
    with pytest.raises((ValueError,FileNotFoundError)):
        job.finish()
    assert_incomplete(job)


def test_child_timing_only_reports_a_bounded_thread_enum(monkeypatch):
    for raw in ("1", "2", "3", "4", "anything-else"):
        monkeypatch.setenv("TRUESKATE_SWSCALE_THREADS", raw)
        assert verify._thread_setting("TRUESKATE_SWSCALE_THREADS") == (raw if raw.isdigit() else "other")
