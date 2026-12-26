"""Offline terminal pilot preservation. The second arm has its own clock and debit."""

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import run_timed_pico_capture_ahead as ahead
import supervise_recursive_bulk as bulk
import v4_cycle
import v4_failed as recovery
import v4_prepare
import v4_release
import v4_schedule
from test_v4_exclusions import failed
from test_v4_failed import withheld_video
from test_v4_handback import batch
from v4_device import withheld
from v4_eta import effective, observation, when
from v4_exclusions import PAIR, exclusions, on_rig, validation_cells
from v4_preflight import tree
from v4_runtime import Blocked, digest, encode, read, replace, write

__all__ = ["failed", "withheld_video", "batch"]


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    return write(path, data)


def stamp(minutes):
    return f"2026-12-14T05:{minutes:02d}:00Z"


def manifest(i):
    cell = dict(park=PAIR[i][0], skateboard=2)
    return {
        "quotas": [dict(cell, clips=73)],
        "recordings": [dict(cell, id=f"recursive-v2-3m155-2000{i}{n}") for n in range(3)],
    }


def paris_release(evidence, folder, batch, spec, key):
    """Use a real sealed handback, including immutable capture and ledger bytes."""
    slug = spec["cycles"][0]["tranche"]
    root = evidence / ("M1-RECURSIVE-" + slug.upper())
    result, gate, _, _ = batch
    ids = [row["id"] for row in spec["preview"]["recordings"]]
    pin = put(root / "manifest.json", spec["preview"])
    ledger = put(root / "captures/campaign.json", {
        "manifest_sha256": pin, "pending_exports": [],
        "recordings": {ids[0]: "admitted"},
    })
    put(root / "captures/PAUSE", b"")
    h = result["handoff"]
    h.update(manifest_sha256=pin, ledger_sha256=ledger, recording_ids=ids[:1],
             reserved_ids=ids, manifest=str(root / "manifest.json"),
             capture=str(root / "captures"), bundle_root=str(root / "closed/bundle"))
    h["admitted"][0]["id"] = ids[0]
    put(root / "closed/handoff.json", h)
    result.update(collector_release_commit=spec["commit"], collector_released_at=stamp(8))
    gate.update(mode="reclaim", released_at=stamp(10), tranche=slug,
                manifest_sha256=pin, ledger_sha256=ledger)
    item = dict(collector=result, storage=gate, tranche=slug, started=stamp(1))
    phase = folder / "round4i"
    put(phase / "verified.json", item)
    put(phase / "start.json", dict(key=key, tranche=slug, utc=stamp(1)))
    put(phase / "collector-result.json", result)
    put(evidence / ("IDM-DRIVE-TRANCHE-" + slug.upper()) / "storage-handback.json", gate)
    return item


@pytest.fixture
def stopped(tmp_path, monkeypatch, failed, withheld_video, batch):
    def make(i, retry=False, lost_finish=False, setup=None, ordinary=False):
        run = "c" * 32
        folder = tmp_path / ("V4-RUN-" + run)
        tag = ("round4i", "round4j")[i]
        packet = tmp_path / "packet"
        phase = folder / tag
        prior = [dict(tranche="round4h-20261213", collector=dict(handoff=dict(capture=str(tmp_path / "A/captures"))))]
        spec = dict(
            run=run, commit="1" * 40, archive_sha256="2" * 64, rolling_pair=True,
            failures=[failed], reclamation="reclaim", prior=prior, preview=manifest(0),
            cycles=[dict(limit=73, tranche="round4" + t + "-20261214") for t in "ij"],
            hours=4, prepared=stamp(0), launch_before=stamp(5),
            indexes={}, teachers={}, parks={},
        )
        big = None
        if ordinary:
            del spec["rolling_pair"]
            cell = dict(park=PAIR[0][0], skateboard=2)
            big = dict(quotas=[dict(cell, clips=365)],
                       recordings=[dict(cell, id=f"recursive-v2-3m155-2010{n}") for n in range(9)])
            spec["preview"] = big
        plans = {
            row["id"]: digest(encode(row)) for n in range(2)
            for row in manifest(n)["recordings"] + (big["recordings"] if big else [])
        }
        spec["indexes"] = {k + ".json": p for k, p in plans.items()}
        old = dict(spec, commit="3" * 40)
        old_path = tmp_path / ("v4-campaign-" + old["commit"][:10] + "-" + run[:10])
        if retry:
            old_key = put(old_path / "campaign.json", old)
            spec.update(prepared=stamp(4), launch_before=stamp(25),
                        previous_setup=dict(scene_retry="newark-current",
                                            package=old_path.name, key=old_key))
        key = put(packet / "campaign.json", spec)
        rig = SimpleNamespace(evidence=tmp_path, runtime=tmp_path, idle=lambda holds: None,
                              releases=tmp_path)
        c = v4_cycle.Cycle(rig, packet, spec, i, phase)
        first = paris_release(tmp_path, folder, batch, spec, key) if i else None
        history = [*prior, first] if i else prior
        reserved = set(first["collector"]["handoff"]["reserved_ids"]) if i else set()

        def choose(root, sources, indexes, parks, teachers, limit, *, cell):
            assert sources == history and cell == PAIR[i] and root == c.root
            m = manifest(i)
            return m, {}, {r["id"]: plans[r["id"]] for r in m["recordings"]}

        monkeypatch.setattr(v4_schedule, "choose", choose)
        monkeypatch.setattr(v4_schedule, "history", lambda rows, ev: (rows, reserved.copy()))
        monkeypatch.setattr(v4_prepare, "previous", lambda pool, tag: history)
        monkeypatch.setattr(v4_release, "campaign", lambda p, k: read(p / "campaign.json", k))
        monkeypatch.setattr(v4_cycle, "quiet", lambda root: None)
        monkeypatch.setattr(withheld, "disarmed", lambda path: None)
        monkeypatch.setattr(bulk, "restore_verified", lambda *args: "restored")
        monkeypatch.setattr(recovery, "released", lambda *args: stamp(29))
        if ordinary:
            m, pins, held = big, {r["id"]: plans[r["id"]] for r in big["recordings"]}, []
        else:
            m, pins, held = recovery.rolling_plan(spec, packet, first)
        opening = stamp(11 if i else 1)
        book = dict(
            owner=c.owner, release_commit=spec["commit"], release_tar_sha256=spec["archive_sha256"],
            manifest_sha256=put(c.root / "manifest.json", m), token="token", target=73,
            reserved_ids=held, plans=pins, rolling_pair=True,
            prior_tranche=first["tranche"] if i else "round4h-20261213",
            physical_deadline=when(stamp(59)).timestamp(),
        )
        if ordinary:
            book.pop("rolling_pair")
            book["target"] = 365
        put(c.root / "v4-owner.json", c.identity)
        put(phase / "dispatch.json", dict(booking=put(c.desk / "booking.json", book),
                                         token="token", utc=stamp(12)))
        put(phase / "start.json", dict(key=key, utc=opening, tranche=c.slug))
        put(phase / "gui-exit.json", dict(returncode=0))
        started = dict(key=key, run=run, commit=spec["commit"],
                       started=stamp(0), deadline="2026-12-14T09:00:00Z")
        if retry:
            audit = folder / "setup-without-recording"
            put(audit / "started.json", dict(started, key=old_key, commit=old["commit"]))
            started["previous"] = old_key
            put(audit / "collector/manifest.json", old["preview"])
            put(audit / "collector/controller/events.jsonl", encode(dict(utc=stamp(2), phase="heal")))
            put(audit / "cycle/start.json", dict(key=old_key, utc=stamp(1)))
            intent = put(audit / "intent.json", dict(key=old_key, replacement=key,
                cycle_start=stamp(1), released_at=stamp(3),
                deadline=started["deadline"], manifest=digest(encode(old["preview"])),
                files=tree(audit / "collector"), control=tree(audit / "cycle")))
            put(audit / "preserved.json", dict(intent=intent, physical_attempts=0))
        put(folder / "started.json", started)
        put(folder / "state.json", dict(run=run, completed=i, status="blocked", tranche=c.slug,
            incident="capture", observed=[observation(first)] if i else [], utc=stamp(30)))
        put(folder / "events.jsonl", encode(dict(event="blocked", phase="capture",
            tranche=c.slug, utc=stamp(30))))
        progress = dict(clips=0, smoke=True, complete=False, recordings=3, stop=None)
        status = dict(stage="settle", status="blocked", restoration="restored",
                      wrapper_returncode=0, progress=progress)
        put(c.desk / "rig-lease.json", dict(v4_token="token"))
        put(c.desk / "status.json", status)
        put(c.desk / "result.json", dict(status=status, collector_release_commit=spec["commit"],
            token="token", safe_to_release=True, handoff=None,
            error="RuntimeError('no admitted clips for handoff')"))
        txn = c.root / "batch-01/restore-transaction"
        put(txn / "persistent-label-worker/worker-status.json", dict(status="stopped"))
        put(txn / "events.jsonl", encode(dict(utc=stamp(15), phase="capture")))
        put(c.desk / "events.jsonl", encode(dict(utc=stamp(13), phase="collect"))
            + encode(dict(utc=stamp(26), phase="settle")))
        for name in ("campaign.lock", "offline-label-worker.lock", "attachment-transition.lock", "PAUSE"):
            put(c.capture / name, b"")
        for n, row in enumerate(m["recordings"], 1):
            rid = row["id"]
            take = c.capture / rid
            shutil.copytree(withheld_video, take)
            put(c.root / "plans" / (rid + ".json"), row)
            put(take / "plan.json", row)
            put(take / "recording.json", dict(uuid=rid))
            put(take / "events.jsonl", encode(dict(event="game-reentry-foreground",
                recording_uuid=rid, host_s=1)) + encode(dict(event="player-started", host_s=5)))
            shot = take / "cadence-prelude/rolling-shot.png"
            put(shot.with_suffix(".json"), dict(recording_uuid=rid, screenshot=shot.name,
                screenshot_sha256=put(shot, b"shot"), guard_start_host_s=2,
                request_start_host_s=2.1, reply_end_host_s=3, guard_end_host_s=4))
            put(txn / f"tunnel-batch-{n:03d}/result.json", dict(status="stopped",
                reason=ahead.HANDOFF, attempts=1, returncode=0))
        ledger = dict(manifest_sha256=book["manifest_sha256"], pending_exports=[],
            retry_clean_faults=3, capture_failures={},
            recordings=dict.fromkeys(pins, "withheld independent timing evidence"))
        put(c.capture / "campaign.json", ledger)
        monkeypatch.setattr(ahead, "rows_for", lambda *a: [])
        monkeypatch.setattr(ahead, "snapshot", lambda *a, **k: dict(state=ledger, pending=[], faults=[]))
        monkeypatch.setattr(ahead, "consecutive_fault_cap", lambda *a: False)
        monkeypatch.setattr(bulk, "quotas", lambda *a: {})
        monkeypatch.setattr(bulk, "campaign_progress", lambda *a: progress)
        if setup:
            setup(c, progress, ledger)
        saved = {p.name: digest(encode(tree(p))) for p in (folder, c.root)}
        status = dict(run=run, cycle=tag, next=None, delivered=1, seq=5,
                      incident=dict(id="s", sent=True), closed=False)

        def close(*args):
            assert args == ("finish", "done", tag) and not status["closed"]
            status.update(seq=6, closed=True)
            if lost_finish:
                raise ConnectionError("finish acknowledgment lost")

        watch = SimpleNamespace(run=run, call=status.copy, report=close, phone=SimpleNamespace(
            state=lambda: dict(sequence="s", status="sent"), pending=lambda: None))

        def preserve(apply=False):
            published = recovery.published_first(tmp_path, spec, tag) if spec.get("rolling_pair") else None
            return recovery.preserve(rig, packet, key, watch, saved, apply,
                published_pin=digest(encode(published)) if published else None)

        return c, first, preserve

    return make


@pytest.mark.parametrize("i", [0, 1])
@pytest.mark.parametrize("retry", [False, True])
def test_terminal_rolling_closure_and_replay(stopped, tmp_path, i, retry):
    c, first, preserve = stopped(i, retry)
    original = tmp_path / c.spec["previous_setup"]["package"] if retry else None
    preview, _ = preserve()
    assert c.root.exists()
    key = c.identity["campaign"]
    recovery.check_receipt(preview, c.spec, key, package=c.package, published=first, original=original)
    receipt, timing = preserve(True)
    assert (receipt, timing) == preserve(True)
    assert not c.root.exists()
    assert receipt["rolling_cycle"] == i
    assert receipt["clips"] == 0
    assert set(receipt["spent_plans"]) == set(receipt["reserved_ids"])
    assert not {"validation_after", "remaining_plans"}.intersection(receipt)
    assert len(timing["attempts"]) == 1
    assert sum(timing["phase_seconds"].values()) == (19 if i else 30) * 60
    assert ("heal" in timing["phase_seconds"]) == (retry and i == 0)
    recovery.check_receipt(receipt, c.spec, key, package=c.package, published=first, original=original)
    failures = [*c.spec["failures"], receipt]
    assert len(exclusions(failures, set())) == 6
    on_rig(tmp_path, failures)
    with pytest.raises(Blocked):
        validation_cells(failures, receipt["run"])
    if first:
        row = observation(first)
        effective([row], [receipt], None, stamp(45), total=1000)
        assert read(c.directory.parent / "round4i/verified.json") == first


@pytest.mark.parametrize("wrong", [
    "tranche", "early", "elapsed", "first", "unpublished", "wrong-commit",
    "wrong-shot", "late-shot", "moved-shot", "pending", "spare", "setup", "backup",
])
def test_wrong_pilot_stop_keeps_all_originals(stopped, tmp_path, wrong):
    c, first, preserve = stopped(1, retry=True)
    folder = c.directory.parent
    phase = folder / "round4i"
    rid = manifest(1)["recordings"][0]["id"]
    shot = c.capture / rid / "cadence-prelude/rolling-shot.json"
    if wrong == "tranche":
        replace(folder / "state.json", dict(read(folder / "state.json"), completed=0))
    if wrong == "early":
        replace(c.directory / "start.json", dict(read(c.directory / "start.json"), utc=stamp(8)))
    if wrong == "elapsed":
        replace(folder / "started.json", dict(read(folder / "started.json"), deadline=stamp(59)))
    if wrong == "first":
        replace(phase / "verified.json", dict(first, started=stamp(3)))
    if wrong == "unpublished":
        import v4_prepare
        from unittest.mock import patch
        with patch.object(v4_prepare, "previous", return_value=c.spec["prior"]):
            with pytest.raises(Blocked, match="publish the verified"):
                preserve(True)
        assert c.root.exists() and not (folder / "STOP").exists()
        return
    if wrong == "wrong-commit":
        first["collector"]["collector_release_commit"] = "f" * 40
    if wrong == "wrong-shot":
        replace(shot, dict(read(shot), recording_uuid="other"))
    if wrong == "late-shot":
        replace(shot, dict(read(shot), guard_end_host_s=6))
    if wrong == "moved-shot":
        replace(shot.with_suffix(".png"), b"changed")
    if wrong == "pending":
        ledger = c.capture / "campaign.json"
        replace(ledger, dict(read(ledger), pending_exports=[rid]))
    if wrong == "spare":
        replace(c.root / "plans" / (rid + ".json"), dict(changed=True))
    if wrong == "setup":
        old = folder / "setup-without-recording/preserved.json"
        replace(old, dict(read(old), physical_attempts=1))
    if wrong == "backup":
        put(folder / "after-backup", b"changed")
    with pytest.raises(Blocked):
        preserve(True)
    assert c.root.exists() and not (folder / "failed-cycle").exists()
    assert not (folder / "STOP").exists()


def test_receipt_can_never_mint_a_continuation(stopped):
    c, first, preserve = stopped(1)
    receipt, _ = preserve(True)
    plans = dict.fromkeys(receipt["reserved_ids"], "9" * 64)
    for change in (
        dict(validation_after=c.spec["failures"][0]["run"]), dict(remaining_plans=plans),
        dict(rolling_cycle=0), dict(rolling_cycle=True), dict(mode="retain"),
        dict(previous_verified=None), dict(spent_plans={}), dict(gameplay=1),
        dict(schema="v4-failed-1"), dict(recorders=2),
    ):
        with pytest.raises(Blocked):
            exclusions([*c.spec["failures"], dict(receipt, **change)], set())
    for change in (dict(spent_plans=plans), dict(previous_verified="b" * 64),
                   dict(manifest_sha256="e" * 64), dict(started=stamp(3))):
        with pytest.raises(Blocked):
            recovery.check_receipt(dict(receipt, **change), c.spec, c.identity["campaign"],
                                   package=c.package, published=first)
    with pytest.raises(Blocked):
        exclusions([receipt], set(receipt["reserved_ids"]))


def test_lost_finish_keeps_only_the_current_arm_in_the_audit(stopped):
    c, first, preserve = stopped(1, retry=True, lost_finish=True)
    folder = c.directory.parent
    with pytest.raises(ConnectionError):
        preserve(True)
    assert not c.root.exists() and not (folder / "failed.json").exists()
    assert read(folder / "round4i/verified.json") == first
    receipt, _ = preserve(True)
    assert read(folder / "failed.json") == receipt
    assert receipt["delivered"] == 1
    assert read(folder / "state.json")["status"] == "blocked"
    assert not (folder / "finished.json").exists()


def disk_closed(c, progress, ledger, recorded=1):
    """Rewrite the stop as the collector's disk guard closing after `recorded` takes."""
    ids = [p.name for p in sorted(c.capture.iterdir()) if p.is_dir()]
    txn = c.root / "batch-01/restore-transaction"
    for n, rid in enumerate(ids, 1):
        if n > recorded:
            shutil.rmtree(c.capture / rid)
            shutil.rmtree(txn / f"tunnel-batch-{n:03d}")
    ledger["recordings"] = {rid: ledger["recordings"][rid] for rid in ids[:recorded]}
    replace(c.capture / "campaign.json", ledger)
    progress["recordings"] = recorded
    status = read(c.desk / "status.json")
    status["progress"]["recordings"] = recorded
    status["free_gib"] = 66.24
    replace(c.desk / "status.json", status)
    replace(c.desk / "result.json", dict(read(c.desk / "result.json"), status=status))
    put(c.root / "batch-01/wrapper.log", (
        f"Finalized stopped recording {ids[recorded - 1]}\n{recovery.DISK_CLOSE}\n"
        "Original image verified and disarmed\n").encode())
    return ids


def test_disk_guard_close_spends_all_three_plans_and_counts_one_recording(stopped, monkeypatch):
    ids = []
    c, first, preserve = stopped(0, setup=lambda *a: ids.extend(disk_closed(*a)))
    receipt, timing = preserve(True)
    assert receipt["reason"] == "disk-closed"
    assert receipt["recorders"] == receipt["gameplay"] == 1
    assert receipt["unrecorded_ids"] == ids[1:]
    assert set(receipt["spent_plans"]) == set(receipt["reserved_ids"]) == set(ids)
    recovery.check_receipt(receipt, c.spec, c.identity["campaign"], package=c.package)
    exclusions([*c.spec["failures"], receipt], set())
    for change in (dict(unrecorded_ids=ids[:2]), dict(unrecorded_ids=[]), dict(recorders=3),
                   dict(gameplay=2), dict(reason="timing-withheld"),
                   dict(unrecorded_ids=ids[1:], recorders=2, gameplay=2)):
        with pytest.raises(Blocked):
            exclusions([*c.spec["failures"], dict(receipt, **change)], set())


@pytest.mark.parametrize("wrong", ["no-log", "before-last", "twice", "gap"])
def test_partial_block_without_a_disk_guard_close_stays_open(stopped, wrong):
    def setup(c, progress, ledger):
        ids = disk_closed(c, progress, ledger, recorded=2 if wrong == "gap" else 1)
        log = c.root / "batch-01/wrapper.log"
        if wrong == "no-log":
            log.unlink()
        if wrong == "before-last":
            replace(log, f"{recovery.DISK_CLOSE}\nFinalized stopped recording {ids[0]}\n".encode())
        if wrong == "twice":
            replace(log, (log.read_text() + recovery.DISK_CLOSE + "\n").encode())
        if wrong == "gap":
            shutil.rmtree(c.capture / ids[0])

    c, first, preserve = stopped(0, setup=setup)
    reason = {"no-log": "attempt ledger", "before-last": "attempt ledger",
              "twice": "attempt ledger", "gap": "attempt ledger"}[wrong]
    with pytest.raises(Blocked, match=reason):
        preserve(True)
    assert c.root.exists() and not (c.directory.parent / "failed-cycle").exists()


def setup_stop(c, progress, ledger, wrong=None):
    """Rewrite the stop as the collector failing to select its park, before any recorder."""
    ids = [p.name for p in sorted(c.capture.iterdir()) if p.is_dir()]
    for rid in ids:
        if wrong != "take" or rid != ids[0]:
            shutil.rmtree(c.capture / rid)
    for name in ("offline-label-worker.lock", "attachment-transition.lock"):
        if wrong != "lock":
            (c.capture / name).unlink()
    if wrong != "transaction":
        shutil.rmtree(c.root / "batch-01/restore-transaction")
    put(c.root / "batch-01/heal.log", b"scene selection failed\n")
    ledger.update(recordings={ids[0]: "admitted"} if wrong == "ledger" else {})
    replace(c.capture / "campaign.json", ledger)
    status = dict(stage="heal", status="blocked", progress=None,
                  restoration="restored" if wrong == "restoration" else None)
    replace(c.desk / "status.json", status)
    error = "RuntimeError('no admitted clips for handoff')" if wrong == "error" else recovery.SETUP_ERROR
    replace(c.desk / "result.json", dict(read(c.desk / "result.json"), status=status, error=error))
    replace(c.desk / "events.jsonl", encode(dict(utc=stamp(13), phase="heal")))
    folder = c.directory.parent
    replace(folder / "state.json", dict(read(folder / "state.json"), incident="scene", phase="capture"))
    return ids


def test_setup_stop_spends_all_three_plans_without_a_recorder(stopped, tmp_path):
    ids = []
    c, first, preserve = stopped(0, setup=lambda *a: ids.extend(setup_stop(*a)))
    preview, _ = preserve()
    assert c.root.exists() and preview["reason"] == recovery.SETUP
    receipt, timing = preserve(True)
    assert (receipt, timing) == preserve(True)
    assert not c.root.exists()
    assert receipt["recorders"] == receipt["gameplay"] == receipt["clips"] == 0
    assert receipt["unrecorded_ids"] == receipt["reserved_ids"] == ids
    assert set(receipt["spent_plans"]) == set(ids) and timing["attempts"] == []
    key = c.identity["campaign"]
    recovery.check_receipt(receipt, c.spec, key, package=c.package)
    failures = [*c.spec["failures"], receipt]
    assert len(exclusions(failures, set())) == 6
    on_rig(tmp_path, failures)
    for change in (dict(unrecorded_ids=ids[1:]), dict(recorders=1), dict(gameplay=1),
                   dict(rolling_cycle=1, previous_verified="b" * 64), dict(reason="disk-closed"),
                   dict(failure_proofs=dict.fromkeys(ids, "9" * 64))):
        with pytest.raises(Blocked):
            exclusions([*c.spec["failures"], dict(receipt, **change)], set())


@pytest.mark.parametrize("wrong", ["take", "lock", "transaction", "ledger", "restoration", "error"])
def test_setup_stop_refuses_any_sign_of_a_recorder(stopped, wrong):
    c, first, preserve = stopped(0, setup=lambda *a: setup_stop(*a, wrong=wrong))
    with pytest.raises(Blocked, match="not a setup stop"):
        preserve(True)
    assert c.root.exists() and not (c.directory.parent / "failed-cycle").exists()


def test_setup_stop_is_only_for_the_first_arm(stopped):
    c, first, preserve = stopped(1, setup=setup_stop)
    with pytest.raises(Blocked, match="setup stop"):
        preserve(True)
    assert c.root.exists()


@pytest.mark.parametrize("index", [0, 1])
def test_setup_stop_closes_an_ordinary_cycle(stopped, tmp_path, index):
    ids = []
    c, first, preserve = stopped(index, setup=lambda *a: ids.extend(setup_stop(*a)), ordinary=True)
    receipt, timing = preserve(True)
    assert (receipt, timing) == preserve(True) and not c.root.exists()
    assert receipt["tranche"] == c.spec["cycles"][index]["tranche"]
    # A later cycle starts at its own opening, after the verified cycle's release.
    opened = read(c.directory / "start.json")["utc"] if index else read(c.directory.parent / "started.json")["started"]
    assert receipt["started"] == opened and timing["attempts"] == []
    assert receipt["schema"] == "v4-failed-1" and receipt["reason"] == recovery.SETUP
    assert receipt["unrecorded_ids"] == receipt["reserved_ids"] == ids and len(ids) == 9
    assert receipt["recorders"] == receipt["gameplay"] == receipt["clips"] == 0
    assert receipt["spent_plans"] == {rid: c.spec["indexes"][rid + ".json"] for rid in ids}
    recovery.check_receipt(receipt, c.spec, c.identity["campaign"], package=c.package)
    failures = [*c.spec["failures"], receipt]
    assert exclusions(failures, set()) >= set(ids)
    for change in (dict(unrecorded_ids=ids[1:]), dict(recorders=1), dict(gameplay=1),
                   dict(spent_plans={}), dict(reason="deck-rejected"), dict(mode="other"),
                   dict(validation_after="d" * 32), dict(reserved_ids=ids + ids[:1]),
                   dict(reserved_ids=ids[:2], unrecorded_ids=ids[:2],
                        spent_plans={rid: receipt["spent_plans"][rid] for rid in ids[:2]})):
        with pytest.raises(Blocked):
            exclusions([*c.spec["failures"], dict(receipt, **change)], set())


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("wrong", ["take", "ledger", "error"])
def test_ordinary_setup_stop_refuses_any_sign_of_a_recorder(stopped, wrong, index):
    c, first, preserve = stopped(index, setup=lambda *a: setup_stop(*a, wrong=wrong), ordinary=True)
    with pytest.raises(Blocked, match="not a setup stop"):
        preserve(True)
    assert c.root.exists()


def connection_stop(c, progress, ledger, wrong=None):
    """Rewrite the stop as the wrapper failing to open the XR2 tunnel, before any take."""
    ids = [p.name for p in sorted(c.capture.iterdir()) if p.is_dir()]
    for rid in ids:
        if wrong != "take" or rid != ids[0]:
            shutil.rmtree(c.capture / rid)
    for name in ("offline-label-worker.lock", "attachment-transition.lock"):
        (c.capture / name).unlink(missing_ok=True)
    txn = c.root / "batch-01/restore-transaction"
    for p in list(txn.iterdir()):
        if wrong != "batch" or not p.name.startswith("tunnel-batch-"):
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    put(txn / "events.jsonl", encode(dict(utc=stamp(14), phase="install"))
        + encode(dict(utc=stamp(15), phase="capture" if wrong == "capture" else "restore")))
    put(txn / "phone/connection/wda.log", b"")
    log = ["Traceback (most recent call last):", "  File \"run_comparison.py\", line 73, in connection",
           "    raise RuntimeError(ready[\"error\"])", "RuntimeError: TimeoutError: "]
    put(c.root / "batch-01/wrapper.log", ("\n".join(log[:-1] if wrong == "log" else log) + "\n").encode())
    ledger.update(recordings={ids[0]: "admitted"} if wrong == "ledger" else {})
    replace(c.capture / "campaign.json", ledger)
    status = dict(stage="verify-stop", status="blocked", progress=None, restoration="restored")
    replace(c.desk / "status.json", status)
    replace(c.desk / "result.json", dict(read(c.desk / "result.json"), status=status,
                                         error=recovery.CONNECT_ERROR))
    replace(c.desk / "events.jsonl", encode(dict(utc=stamp(13), phase="collect"))
            + encode(dict(utc=stamp(16), phase="verify-stop")))
    folder = c.directory.parent
    replace(folder / "state.json", dict(read(folder / "state.json"), incident="stop", phase="capture"))
    return ids


def test_connection_stop_closes_a_later_ordinary_cycle(stopped, tmp_path):
    ids = []
    c, first, preserve = stopped(1, setup=lambda *a: ids.extend(connection_stop(*a)), ordinary=True)
    receipt, timing = preserve(True)
    assert (receipt, timing) == preserve(True) and not c.root.exists()
    assert receipt["tranche"] == c.spec["cycles"][1]["tranche"]
    # It starts at its own cycle's opening, after the verified cycle's release.
    assert receipt["started"] == read(c.directory / "start.json")["utc"] != read(c.directory.parent / "started.json")["started"]
    assert receipt["reason"] == recovery.SETUP and receipt["setup"] == "connection"
    assert receipt["unrecorded_ids"] == receipt["reserved_ids"] == ids
    assert receipt["recorders"] == receipt["gameplay"] == receipt["clips"] == 0
    assert receipt["spent_plans"] == {rid: c.spec["indexes"][rid + ".json"] for rid in ids}
    # The one wrapper installed and restored the Pico image; it never captured.
    assert len(timing["attempts"]) == 1 and timing["rejection"]["error"].startswith("RuntimeError:")
    recovery.check_receipt(receipt, c.spec, c.identity["campaign"], package=c.package)
    with pytest.raises(Blocked):
        recovery.check_receipt(dict(receipt, tranche="round4z-20261214"), c.spec, c.identity["campaign"], package=c.package)
    assert exclusions([*c.spec["failures"], receipt], set()) >= set(ids)


@pytest.mark.parametrize("wrong", ["take", "ledger", "log", "batch", "capture"])
def test_connection_stop_refuses_any_sign_of_a_take(stopped, wrong):
    c, first, preserve = stopped(1, setup=lambda *a: connection_stop(*a, wrong=wrong), ordinary=True)
    # A physical batch sends the stop to the ordinary closure, which then lacks its worker locks.
    with pytest.raises(FileNotFoundError if wrong == "batch" else Blocked):
        preserve(True)
    assert c.root.exists()


def before_take_stop(c, progress, ledger, wrong=None):
    """The first tunnel opened and its link check passed, then the batch loop
    failed before any capture command (run 733889bf)."""
    ids = connection_stop(c, progress, ledger)
    txn = c.root / "batch-01/restore-transaction"
    batch = txn / "tunnel-batch-001"
    put(batch / "connection/tunnel.log", b"")
    put(batch / "connection/wda.log", b"")
    put(batch / "timing.json", encode({"minutes": 3}))
    put(batch / "link-check.json", encode({"status": "slow" if wrong == "link" else "ok"}))
    if wrong == "result":
        put(batch / "result.json", encode({"status": "blocked"}))
    put(txn / "phone/named-usb.json", encode({}))
    put(txn / "persistent-label-worker/worker-status.json", encode({"status": "stopped"}))
    put(txn / "command-base.json", encode([]))
    (c.capture / "offline-label-worker.lock").touch()
    replace(txn / "events.jsonl", encode(dict(utc=stamp(14), phase="install"))
        + encode(dict(utc=stamp(14), phase="capture" if wrong == "capture" else "tunnel", batch=1))
        + encode(dict(utc=stamp(15), phase="restore")))
    last = "RuntimeError: other" if wrong == "log" else recovery.BEFORE_TAKE_LOG
    replace(c.root / "batch-01/wrapper.log", ("Traceback (most recent call last):\n" + last + "\n").encode())
    replace(c.desk / "result.json", dict(read(c.desk / "result.json"), error=recovery.BEFORE_TAKE_ERROR))
    return ids


@pytest.mark.parametrize("index", [0, 1])
def test_fault_after_the_link_check_closes_with_no_take(stopped, index):
    ids = []
    c, first, preserve = stopped(index, setup=lambda *a: ids.extend(before_take_stop(*a)), ordinary=True)
    receipt, timing = preserve(True)
    assert (receipt, timing) == preserve(True) and not c.root.exists()
    assert receipt["reason"] == recovery.SETUP and receipt["setup"] == "before-take"
    assert receipt["unrecorded_ids"] == receipt["reserved_ids"] == ids
    assert receipt["recorders"] == receipt["gameplay"] == receipt["clips"] == 0
    assert timing["rejection"]["error"] == recovery.BEFORE_TAKE_LOG
    recovery.check_receipt(receipt, c.spec, c.identity["campaign"], package=c.package)
    assert exclusions([*c.spec["failures"], receipt], set()) >= set(ids)


@pytest.mark.parametrize("wrong", ["link", "log", "capture", "result"])
def test_fault_after_the_link_check_refuses_anything_else(stopped, wrong):
    c, first, preserve = stopped(0, setup=lambda *a: before_take_stop(*a, wrong=wrong), ordinary=True)
    # A batch with a result goes to the ordinary closure, which lacks its worker locks.
    with pytest.raises(FileNotFoundError if wrong == "result" else Blocked):
        preserve(True)
    assert c.root.exists()


def test_batch_loop_helpers_never_shadow_its_own_names():
    """Run 733889bf stopped because a nested helper reused the disk-room count's name."""
    import ast

    path = Path(__file__).resolve().parents[1] / "scripts/ops/v4_device/transaction.py"
    main = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "main")
    helpers = {n.name for n in ast.walk(main) if isinstance(n, ast.FunctionDef) and n is not main}
    assigned = {t.id for n in ast.walk(main) if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)}
    assert not helpers & assigned


def test_no_whole_take_after_the_link_wait_ends_the_batch_cleanly():
    """A slow reopen inside the link check can use the time fits_after left for a
    take. The batch then closes as at the deadline, never on a ValueError."""
    import ast

    from round_batch_timing import batch_timing
    from v4_device import transaction

    finish = 10_000.0
    assert transaction.take_timing(3, 1800, finish, now=lambda: 0.0) == batch_timing(
        3, 1800, remaining_seconds=finish - 180)
    assert transaction.take_timing(3, 1800, finish, now=lambda: finish - 300) is None
    with pytest.raises(ValueError):
        transaction.take_timing(4, 1800, finish, now=lambda: 0.0)
    # Inside the link-checked block, timing comes only from take_timing.
    path = Path(__file__).resolve().parents[1] / "scripts/ops/v4_device/transaction.py"
    main = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "main")
    block = next(n for n in ast.walk(main) if isinstance(n, ast.With)
                 and any(isinstance(i.context_expr, ast.Call) and getattr(i.context_expr.func, "id", "") == "linked"
                         for i in n.items))
    calls = {n.func.id for b in block.body for n in ast.walk(b)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    assert "take_timing" in calls and "batch_timing" not in calls


def test_take_timing_counts_tunnel_time_already_spent():
    """A slow link polled on one tunnel for minutes uses that tunnel's lifetime;
    the take must still end inside it."""
    from round_batch_timing import DRAIN_S, SAFETY_S, batch_timing
    from v4_device import transaction

    far = 1e9
    fresh = transaction.take_timing(3, 1800, far, 0.0, now=lambda: 0.0, clock=lambda: 0.0)
    assert fresh == batch_timing(3, 1800)
    late = transaction.take_timing(3, 1800, far, 0.0, now=lambda: 0.0, clock=lambda: 540.0)
    assert late == batch_timing(3, 1800, remaining_seconds=1800 - DRAIN_S - SAFETY_S - 540)
    assert late["minutes"] == fresh["minutes"] - 9
    assert transaction.take_timing(3, 1800, far, 0.0, now=lambda: 0.0, clock=lambda: 1500.0) is None
    # The cycle deadline still applies when it is the nearer limit.
    assert transaction.take_timing(3, 1800, 1000.0, 0.0, now=lambda: 0.0, clock=lambda: 540.0) == batch_timing(
        3, 1800, remaining_seconds=1000 - 180)


def test_a_batch_ended_after_its_link_check_leaves_the_tunnel_batch_series(tmp_path):
    """Closures and settlement read result.json in the last tunnel-batch folder.
    A batch that ran no capture moves to link-deadline-NNN once its tunnel closed,
    so the cycle reads as one that met its deadline before a batch."""
    path = Path(__file__).resolve().parents[1] / "scripts/ops/v4_device/transaction.py"
    source = path.read_text()
    branch = source[source.index("if timing is None:"):source.index("run = list(cmd)")]
    assert "late_deadline = batchdir" in branch and branch.rstrip().endswith("break")
    after = source[source.index('if worker["status"] == "complete":'):source.index("    finally:\n        try:")]
    assert 'late_deadline.rename(txn / late_deadline.name.replace("tunnel-batch", "link-deadline"))' in after
    # The readers' view: the series ends at the last batch with a capture result.
    txn = tmp_path / "restore-transaction"
    (txn / "tunnel-batch-001").mkdir(parents=True)
    (txn / "tunnel-batch-001/result.json").write_text("{}")
    (txn / "link-deadline-002/connection").mkdir(parents=True)
    batches = sorted(txn.glob("tunnel-batch-*"))
    assert batches == [txn / "tunnel-batch-001"] and (batches[-1] / "result.json").is_file()
