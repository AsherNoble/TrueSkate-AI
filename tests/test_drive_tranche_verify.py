"""Disposable copies, an in-memory Drive and a scratch-only admission process."""
from datetime import datetime, timedelta, timezone
import json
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
    proof = job.finish()
    assert proof["admission"]["checked"] and proof["admission"]["deep"]
    assert proof["restore"]["index_sha256"] == job.args["index_sha256"]
    assert proof["bundle_index_sha256"] == archive.digest(job.directory / "training-bundle.index")
    assert before == {p: archive.signature(p) for p in job.root.rglob("*") if p.is_file()}
    assert not list(job.scratch.iterdir()) and children[0].returncode == 0
    assert queue.progress(job.directory, job.handoff)["complete"]
    if retry:
        assert job.store.files == committed


def test_real_isolated_worker_rejects_synthetic_movie_without_capture_proof(job):
    with pytest.raises(RuntimeError, match="deep sample verifier failed"):
        job.finish()
    assert_incomplete(job)


def test_rechecks_source_after_waiting_for_admission(job):
    def changed():
        (Path(job.handoff["bundle"]["root"]) / "frames.npy").touch()
    with pytest.raises(ValueError, match="changed while waiting"):
        queue.publish_training_bundle(job.directory, job.handoff, job.store, before_commit=changed)
    assert_incomplete(job)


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
