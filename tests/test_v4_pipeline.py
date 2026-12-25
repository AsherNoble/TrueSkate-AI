"""Two-cycle offline rehearsal with the real storage queue, release and readback.

Only the phone, rig load sensors, movie exporter, notification and network are
substituted. Recovery must use the same leases, recordings and cloud objects.
"""

import shutil
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import assemble_timed_pico_corpus as assembler
import v4_cycle
import v4_receive
import v4_reclaim
import v4_runner
import v4_runtime as rt
import v4_storage
from test_drive_archive import Store, recording
from test_v4_handback import batch
from test_v4_release import archive
from test_v4_runner import FakeWatch
from test_v4_runtime import rig
from trueskate_ai.idm.timed_dataset import load_bundle
from v4_release import install

# Imported fixtures must remain visible to pytest.
__all__ = ["batch", "recording", "rig"]


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    return rt.write(path, data)


def stage_take(c, source, rid):
    """Construct an independently admissible synthetic recording with a distinct ID."""
    c.own(c.root)
    c.desk.mkdir()
    c.capture.mkdir()
    take = c.capture / rid
    shutil.copytree(source / "round/captures/take", take)
    put(c.root / "plan.json", rt.read(source / "round/plan.json"))
    manifest = rt.read(source / "round/manifest.json")
    manifest["recordings"][0]["id"] = rid
    pin = put(c.root / "manifest.json", manifest)
    put(
        c.capture / "campaign.json",
        {
            "manifest_sha256": pin,
            "recordings": {rid: "admitted"},
            "pending_exports": [],
        },
    )
    for name in (
        "campaign.lock",
        "offline-label-worker.lock",
        "attachment-transition.lock",
        "PAUSE",
    ):
        (c.capture / name).touch()
    put(c.root / "release.tar.gz", (c.package / "release.tar.gz").read_bytes())
    bundle = take / "admitted-bundle"
    (bundle / rid).mkdir()
    (bundle / "frames.npy").rename(bundle / rid / "frames.npy")
    content = rt.read(bundle / "bundle.json")
    content["recordings"][0].update(id=rid, group=rid, frames=rid + "/frames.npy")
    rt.replace(bundle / "bundle.json", content)
    identity, _ = load_bundle(bundle / "bundle.json")
    admission = take / "admission.json"
    rt.replace(admission, dict(rt.read(admission), id=rid, bundle_digest=identity))
    return {
        "owner": c.owner,
        "manifest_sha256": pin,
        "release_commit": c.spec["commit"],
        "release_tar_sha256": c.spec["archive_sha256"],
        "plans": {rid: "synthetic"},
        "target": 1,
    }


def record(c):
    book = rt.read(c.desk / "booking.json")
    (rid,) = book["plans"]
    token = book["token"]
    put(c.desk / "gui-started.json", {"token": token, "pid": 999999999})
    rt.append(c.desk / "events.jsonl", {"utc": rt.utc(), "phase": "collect"})
    root = c.root / "batch-01"
    txn = root / "restore-transaction"
    put(txn / "events.jsonl", {"phase": "capture", "utc": rt.utc()})
    receipt = put(root / "restore.json", {"restored": True})
    clock = put(
        root / "restore-clock.json", {"status": "passed", "received": 8, "armed": False}
    )
    proof = {"receipt_sha256": receipt, "clock_sha256": clock}
    take = c.capture / rid
    bundle = c.root / ("closed-v" + c.name.removeprefix("round")) / "bundle"
    shutil.copytree(take / "admitted-bundle", bundle)
    identity, _ = load_bundle(bundle / "bundle.json")
    progress = {"clips": 1, "stop": None, "complete": True, "smoke": True}
    handoff = {
        "manifest": str(c.root / "manifest.json"),
        "capture": str(c.capture),
        "manifest_sha256": book["manifest_sha256"],
        "ledger_sha256": rt.sha(c.capture / "campaign.json"),
        "bundle_digest": identity,
        "bundle_root": str(bundle),
        "restoration": proof,
        "progress": progress,
        "recording_ids": [rid],
        "reserved_ids": [rid],
        "admitted": [
            {
                "id": rid,
                "clips": 1,
                "trainable_clips": 1,
                "admission_sha256": rt.sha(take / "admission.json"),
            }
        ],
    }
    put(bundle.parent / "handoff.json", handoff)
    rt.append(c.desk / "events.jsonl", {"utc": rt.utc(), "phase": "close"})
    status = {
        "stage": "close",
        "status": "finished",
        "progress": progress,
        "restoration": proof,
    }
    put(c.desk / "status.json", status)
    put(
        c.desk / "result.json",
        {
            "token": token,
            "collector_release_commit": c.spec["commit"],
            "handoff": handoff,
            "safe_to_release": True,
            "error": None,
            "pack_error": None,
            "status": status,
            "reopened_loader_digest": identity,
        },
    )


@pytest.fixture
def pipeline(rig, recording, batch, monkeypatch):
    monkeypatch.setenv("HOME", str(rig.home))
    monkeypatch.setenv("TRUESKATE_PARK_PROFILE", "round4")
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(free=72 * 2**30)
    )
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **kw: "1 idle" if kw.get("text") else b"1",
    )
    monkeypatch.setattr(v4_reclaim, "inactive", lambda *a: None)
    monkeypatch.setattr(v4_reclaim, "durable_auth", lambda *a: None)
    monkeypatch.setattr(
        assembler, "verify_export", lambda f: rt.read(f / "labels.json")
    )
    board = rt.read(rig.board)
    board["requests"][0].update(
        who="test",
        need=f"Tidy {rig.runtime}/tmp: skip anything modified in the last 48 h. Stops if the busy lock appears.",
    )
    board["now"].update(
        until="free from yesterday",
        what="busy lock released",
        fine_alongside="anything booked below",
    )
    rt.replace(rig.board, board)
    pins = tuple(
        rt.digest(rt.encode(obj)) for obj in (board["requests"][0], board["now"])
    )
    for mod in (rt, v4_storage):
        monkeypatch.setattr(mod, "REVIEWED_BOARD", pins)
    source = recording[0]
    shutil.copytree(source / "qual", rig.evidence / "qual")
    now = datetime.now(UTC)
    result, gate, *_ = batch
    prior = {
        "tranche": "round4a-20261214",
        "collector": dict(
            result, collector_released_at=(now - timedelta(hours=2)).isoformat()
        ),
        "started": (now - timedelta(hours=3)).isoformat(),
        "storage": dict(
            gate,
            tranche="round4a-20261214",
            released_at=(now - timedelta(hours=1)).isoformat(),
        ),
    }
    commit = "c" * 40
    run = "a" * 32
    pkg = rig.releases / ("v4-campaign-" + commit[:10] + "-" + run[:10])
    pkg.mkdir(mode=0o700, parents=True)
    packet = archive(pkg)
    files = install(packet, rt.sha(packet), pkg / "release")
    ids = ["recursive-v3-3m155-123450", "recursive-v2-3m155-123451"]
    preview = rt.read(source / "round/manifest.json")
    preview["recordings"][0]["id"] = ids[0]
    spec = {
        "run": run,
        "commit": commit,
        "prior": [prior],
        "fixed_storage": True,
        "cycles": [{"tranche": "round4" + t + "-20261214", "limit": 1} for t in "bc"],
        "hours": 12,
        "prepared": now.isoformat(),
        "launch_before": (now + timedelta(hours=2)).isoformat(),
        "reclamation": "reclaim",
        "files": files,
        "archive_sha256": rt.sha(packet),
        "preview": preview,
        "indexes": {rid + ".json": "synthetic" for rid in ids},
    }
    key = put(pkg / "campaign.json", spec)
    watch = FakeWatch(spec)
    store = Store()
    counts = Counter()

    def client(*a, guard, **kw):
        store.guard = guard
        return store

    def child(stage, index):
        v4_storage.verifier._child(stage, index)
        return SimpleNamespace(poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(v4_storage.archive, "Rclone", client)
    monkeypatch.setattr(v4_storage.verifier, "_start", child)
    monkeypatch.setattr(v4_runner.time, "sleep", lambda _: None)
    faults = {}

    class RehearsalCycle(v4_cycle.Cycle):
        def stage(self, records):
            assert len(records) == self.index + 1
            return stage_take(self, source, ids[self.index])

    class Controller(v4_runner.Runner):
        def child(self, command, action, log, *, env=None, supervise=None):
            c = self.cycle
            counts[c.name, action] += 1
            if action == "capture":
                supervise()
                record(c)
            else:
                for mod in (v4_storage, v4_storage.verifier, v4_reclaim):
                    monkeypatch.setattr(mod, "RELEASE", c.verifier)
                digest = rt.sha(c.control / "storage-plan.json")
                # Both installed storage CLIs hold this lock until worker exit.
                with rt.locked(c.control / ".storage.lock"):
                    storage = v4_storage.Storage(rig, c.control, digest)
                    if action == "copy":
                        try:
                            storage.run_copy()
                        except rt.Blocked as exc:
                            if (
                                not faults.get("retry")
                                or str(exc) != "incomplete recording upload"
                            ):
                                raise
                            return 1
                    else:
                        v4_reclaim.finish(storage, digest, "reclaim")
            if faults.get("cut") == (c.name, action):
                faults.pop("cut")
                raise RuntimeError("power interruption")
            return 0

    monkeypatch.setattr(v4_runner, "Cycle", RehearsalCycle)

    def factory():
        return Controller(rig, pkg, key, spec, watch)

    return factory, store, counts, faults, ids


@pytest.mark.parametrize(
    "cuts",
    [
        (),
        (("round4b", "capture"),),
        (("round4b", "verify"),),
        (("round4c", "copy"),),
        tuple(
            (name, phase)
            for name in ("round4b", "round4c")
            for phase in ("capture", "copy", "verify")
        ),
    ],
    ids=["lost-reply", "after-capture", "after-reclaim", "after-copy", "all-six-exits"],
)
def test_verified_cycles_survive_delivery_failure_and_interruption(pipeline, cuts):
    create, store, counts, faults, ids = pipeline

    def lost_ack():
        store.after_copy = lambda: None
        raise RuntimeError("rclone copyto failed (exit 5): connection reset")

    store.after_copy = lost_ack
    faults.update(retry=True)
    runner = create()
    original = None
    for index, cut in enumerate(cuts):
        faults["cut"] = cut
        with pytest.raises(RuntimeError, match="power interruption"):
            runner.run(resume=bool(index))
        assert "cut" not in faults
        if original is None:
            original = rt.read(runner.folder / "started.json")
        assert original == rt.read(runner.folder / "started.json")
        runner = create()
    result = runner.run(resume=bool(cuts))
    if original:
        assert rt.read(runner.folder / "started.json") == original
        assert runner.deadline == original["deadline"]
    assert (
        result["completed"] == 2
        and result["verified"] == 2
        and result["trainable"] == 2
    )
    assert counts["round4b", "copy"] == 2 and counts["round4c", "copy"] == 1
    store.guard = lambda: None
    mirrors = []
    for i, rid in enumerate(ids):
        c = runner.make_cycle(i)
        assert counts[c.name, "capture"] == counts[c.name, "verify"] == 1
        assert not (c.capture / rid / "native.mp4").exists()
        assert (c.capture / rid / "admission.json").exists()
        log = c.proof / "queue/evictions.jsonl"
        assert len(log.read_bytes().splitlines()) == 1
        receipt = rt.read(c.proof / "originals" / (rid + ".done"))
        assert receipt["observed_absent"]
        assert receipt["queue_receipt"]["recording"] == rid
        assert len(receipt["queue_receipt"]["files"]) == 2
        data = v4_receive.export(
            runner.rig.home,
            runner.key,
            runner.spec["run"],
            runner.spec["commit"],
            c.slug,
        )
        output = runner.rig.home / ("received-" + c.name)
        v4_receive.stage(output, data)
        checked = v4_receive.verify(output, runner.spec, runner.key, c.slug, store)
        assert checked == runner.records[i + 1]
        timing = rt.read(output / "timing.json")
        assert sum(p["seconds"] for p in timing["partitions"]) == pytest.approx(
            timing["seconds"]
        )
        assert len(timing["failed_storage_attempts"]) == int(i == 0)
        mirrors.append(output)
    report = v4_receive.campaign_performance(runner.spec, mirrors)
    # A one-clip cap scales capture by 1/73 and keeps the full storage hour.
    per_cycle = 3600 + 3600 / 73
    assert report["launch"]["archive"]["seconds"] == [round(2 * per_cycle, 2)] * 3
    assert report["cycles"][0]["score"]["closure"]["seconds"] == [
        round(per_cycle, 2)
    ] * 3
    assert (
        report["verified"] == 2
        and report["before_deadline"]
        and report["shortfall"] == 0
    )
    assert sum(report["phase_seconds"].values()) == pytest.approx(
        report["seconds"], abs=0.01
    )
    assert sum(r["failed_storage_attempts"] for r in report["cycles"]) == 1
    assert report["closure"]["actual_seconds"] == report["seconds"]
    initial = rt.read(runner.folder / "started.json")
    assert report["launch_recorded_by_runner"] and report["launch"] == initial["launch"]
    assert report["pace"]["goal_per_hour"] == 147
    assert report["pace"]["over_budget_seconds"] == round(
        report["seconds"] - 2 * 3600 / 147, 3
    )
    rt.replace(mirrors[0] / "started.json", dict(initial, launch={"archive": 1}))
    with pytest.raises(rt.Blocked, match="original launch estimate"):
        v4_receive.campaign_performance(runner.spec, mirrors)
    rt.replace(mirrors[0] / "started.json", initial)
    with pytest.raises(rt.Blocked):
        v4_receive.campaign_performance(runner.spec, mirrors[::-1])
    rt.replace(mirrors[0] / "estimate.json", {"seconds": 1})
    with pytest.raises(rt.Blocked):
        v4_receive.campaign_performance(runner.spec, mirrors)
    assert not runner.rig.marker.exists()
    assert len(
        [event for event, *_ in runner.watch.events if event == "blocked"]
    ) == len(cuts)


@pytest.mark.parametrize("action", ["capture", "copy", "verify"])
def test_done_before_marker_rename_recovers_the_original_release(
    pipeline, monkeypatch, action
):
    create, store, counts, _, ids = pipeline
    runner = create()
    rig = runner.rig
    target = runner.make_cycle(1)
    rename = Path.rename
    stopped = []

    def interrupt(path, destination):
        if path != rig.marker:
            return rename(path, destination)
        location = destination.parent
        selected = (
            location == target.desk
            if action == "capture"
            else (
                location.parent == target.proof
                and location.name.startswith(action + "-")
            )
        )
        if selected:
            assert destination.name == "released-marker"
            booking = rt.read(rig.board)["requests"][-1]
            assert booking["status"] == "done"
            lease = rt.read(location / "rig-lease.json")
            assert booking["v4_token"] == lease["v4_token"]
            stopped.append((location, booking))
            raise RuntimeError("lost power before marker rename")
        return rename(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(RuntimeError, match="before marker rename"):
            runner.run()
    ((location, done),) = stopped
    owner = location / "owner"
    assert owner.samefile(rig.marker) and not (location / "released-marker").exists()
    before = store.files.copy()
    if action != "capture":
        assert not (target.directory / (action + "-1.exit")).exists()

    resumed = create()
    assert resumed.run(resume=True)["verified"] == 2
    assert resumed.status()["completed"] == 2 and not rig.marker.exists()
    assert owner.samefile(location / "released-marker")
    assert [
        row for row in rt.read(rig.board)["requests"]
        if row.get("v4_token") == done["v4_token"]
    ] == [done]
    assert rt.released(rig, location, done["who"], done["v4_token"]) == done["done_at"]
    assert counts["round4b", "capture"] == counts["round4c", "capture"] == 1
    assert counts["round4c", "copy"] == 1 + int(action == "copy")
    assert counts["round4c", "verify"] == 1 + int(action == "verify")
    if action == "capture":
        collector = resumed.records[-1]["collector"]
        assert collector["collector_released_at"] == done["done_at"]
    else:
        assert store.files == before
    for i, rid in enumerate(ids):
        cycle = resumed.make_cycle(i)
        assert not (cycle.capture / rid / "native.mp4").exists()
        evictions = cycle.proof / "queue/evictions.jsonl"
        assert len(evictions.read_bytes().splitlines()) == 1


@pytest.mark.parametrize("action", ["copy", "verify"])
def test_running_storage_booking_requires_review(pipeline, monkeypatch, action):
    create, _, counts, *_ = pipeline
    runner = create()
    rig = runner.rig
    target = runner.make_cycle(0)
    write = rt.write

    def interrupt(path, data, **options):
        if path == rig.board:
            row = data["requests"][-1]
            if row["status"] == "done" and row["need"] == "Closed V4 " + action:
                raise RuntimeError("lost power before board release")
        return write(path, data, **options)

    with monkeypatch.context() as patch:
        patch.setattr(rt, "write", interrupt)
        with pytest.raises(RuntimeError, match="before board release"):
            runner.run()
    booking = rt.read(rig.board)["requests"][-1]
    assert booking["status"] == "running"
    (location,) = [
        p.parent
        for p in target.proof.glob(action + "-*/rig-lease.json")
        if rt.read(p) == booking
    ]
    assert rig.marker.samefile(location / "owner")
    calls, reports = counts.copy(), runner.watch.events.copy()
    with pytest.raises(rt.Blocked):
        create().run(resume=True)
    assert rt.read(rig.board)["requests"][-1] == booking
    assert rig.marker.samefile(location / "owner")
    assert counts == calls and runner.watch.events == reports


@pytest.mark.parametrize("action", ["copy", "verify"])
def test_missing_exit_cannot_override_a_permanent_storage_failure(
    pipeline, monkeypatch, action
):
    create, store, counts, _, ids = pipeline
    runner = create()
    target = runner.make_cycle(0)
    listing = store.list

    def rejected():
        raise RuntimeError("immutable remote conflict")

    def incomplete(*args, **kwargs):
        if (target.proof / "storage-result.json").is_file():
            return []
        return listing(*args, **kwargs)

    with monkeypatch.context() as patch:
        if action == "copy":
            patch.setattr(store, "after_copy", rejected)
        else:
            patch.setattr(store, "list", incomplete)
        failure = "incomplete recording upload" if action == "copy" else "Drive listing"
        with pytest.raises(rt.Blocked, match=failure):
            runner.run()
    status = rt.read(target.proof / "storage-status.json")
    assert status["phase"] == "failed" and status["retryable"] is False
    assert status["action"] == action and not runner.rig.marker.exists()
    assert not (target.directory / (action + "-1.exit")).exists()
    calls, reports = counts.copy(), runner.watch.events.copy()
    with pytest.raises(rt.Blocked, match="unresolved Drive failure"):
        create().run(resume=True)
    assert counts == calls and runner.watch.events == reports
    assert not (target.directory / (action + "-2.json")).exists()
    assert (target.capture / ids[0] / "native.mp4").is_file()
