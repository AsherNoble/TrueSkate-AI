"""Synthetic post-cap archive only. No live phone, watch or dispatch."""
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))

import run_timed_pico_capture_ahead as ahead
import recover_timed_capture_retry as retry
import supervise_recursive_bulk as bulk
from v4_device import withheld
import v4_failed as failed_ops
import v4_guard_stop
from test_v4_rolling_stop import stopped, put, stamp, failed, withheld_video, batch
from v4_exclusions import exclusions, on_rig, validation_cells
from v4_preflight import tree
from v4_runtime import Blocked, digest, encode, read, released, replace, sha, require

__all__ = ["stopped", "failed", "withheld_video", "batch"]
SNAPSHOT = ahead.snapshot
AT_CAP = ahead.consecutive_fault_cap
RESTORE = bulk.restore_verified
DISARMED = withheld.disarmed
PROBE = dict(summary=dict(status="passed", received=8, armed=False))
GUARD = "lost helper foreground"


def stopped_take(take, row, n):
    uid = str(UUID(int=n)).upper()
    park = row["park"]
    put(take / "plan.json", row)
    put(take / "start-intent.json", {"attachment_directory": "tmp/Attachments"})
    put(take / "recording.json", {"uuid": uid})
    put(take / "stop.json", dict(uuid=uid, confirmed=True))
    put(take / "clock-postflight.json", PROBE)
    put(take / "retry-recovery/clock-retry.json", PROBE)
    pin = put(take / "native.mp4", bytes([n]))
    put(take / "export.json", dict(bytes=1, uuid=uid, sha256=pin))
    put(take / "native-clock.json", dict(width=828, height=1792, pts=[0, 1], time_base="1/60"))
    put(take / "native_pts.json", [0, 1/60])
    put(take / "cleanup-intent.json", dict(uuid=uid, directory="tmp/Attachments", sha256=pin))
    for name in ("attachments-before", "cleanup"):
        put(take / (name + ".json"), {"remaining_uuids": []})
    ref = put(take / "park-reference.png", b"ref")
    picture = put(take / "before.png", b"before")
    scene = put(take / "scene.json", dict(park=dict(
        park=park, screenshot_sha256=picture, reference_sha256=ref)))
    shot = take / "cadence-prelude/rolling-shot.png"
    put(shot.with_suffix(".json"), dict(
        recording_uuid=uid, screenshot=shot.name, screenshot_sha256=put(shot, b"shot"),
        guard_start_host_s=2, request_start_host_s=2.1, reply_end_host_s=3, guard_end_host_s=4))
    events = [dict(event="start-intent", host_s=0), dict(event="start-confirmed", host_s=.1, uuid=uid),
              dict(event="game-reentry-foreground", host_s=1, recording_uuid=uid)]
    if n < 3:
        put(take / "receipts.json", {"summary": dict(error_type="RuntimeError", error=GUARD)})
        events += [
            dict(event="dispatch-scene", host_s=4.2, verified=True),
            dict(event="player-started", host_s=5),
            dict(event="motion-guard-stopped", reason="guard-read-timeout", host_s=9.1),
            dict(event="foreground-read-counts", host_s=9.2, polls=2, completed=1,
                 max_completed_ms=100, omitted_poll_times=0, poll_host_monotonic_s=[[6, 6.1], [7, None]],
                 poll_http_host_monotonic_s=[[6.01, 6.08, 6.09], [7.01, None, None]])]
    else:
        intent = dict(recording_uuid=uid, park=park, unlabelled=True,
                      coordinate=[207, 50], duration_s=.05, reference_sha256=ref,
                      screenshot_sha256=put(take / "cadence-reset-before.png", b"reset"))
        put(take / "cadence-reset-intent.json", intent)
        events += [
            dict(event="cadence-reset-intent", host_s=5, **intent),
            dict(event="cadence-reset-acknowledged", host_s=6, recording_uuid=uid)]
    events += [dict(event="verified-export", host_s=10, uuid=uid, frames=2),
               dict(event="stopped", host_s=11, error=GUARD if n < 3 else "timed out")]
    evidence = put(take / "events.jsonl", b"".join(map(encode, events)))
    pin = put(take / "retry-recovery/proof.json", dict(status="clean-failed-capture",
        recording_uuid=uid, events_sha256=evidence, scene_sha256=scene))
    return dict(status="permanently withheld", proof_sha256=pin)


@pytest.fixture
def cap(stopped, tmp_path, monkeypatch):
    c, _, _ = stopped(0, retry=True)
    key = c.identity["campaign"]
    root, folder = c.root, c.directory.parent
    monkeypatch.setattr(bulk, "restore_verified", RESTORE)
    monkeypatch.setattr(withheld, "disarmed", DISARMED)
    monkeypatch.setattr(failed_ops, "released", released)
    def idle(holds=()):
        require(not any(p.exists() for p in holds), "operator hold")
    c.rig.idle = idle
    c.rig.board = tmp_path / "board.json"
    requests = []
    def completed(desk, token, minute):
        put(desk / "owner", (c.owner + "\n").encode())
        (desk / "released-marker").hardlink_to(desk / "owner")
        requests.append(dict(v4_token=token, who=c.owner, exclusive=True, status="done",
                             earliest=stamp(0), done_at=stamp(minute)))
    completed(c.desk, "token", 29)
    restore = root / "batch-01/restore.json"
    clock = root / "batch-01/restore-clock.json"
    put(restore, dict(restored=True))
    put(clock, PROBE)
    book = read(c.desk / "booking.json")
    book["selector_root"] = str(c.selector)
    status = dict(read(c.desk / "status.json"), stage="verify-stop", progress=None,
                  wrapper_returncode=1, restoration=RESTORE(restore, clock))
    replace(c.desk / "status.json", status)
    put(c.desk / "gui-started.json", {"token": book["token"]})
    replace(c.desk / "result.json", dict(read(c.desk / "result.json"), status=status,
        error="ValueError('unexpected physical stop requires inspection')"))
    replace(folder / "state.json", dict(read(folder / "state.json"), phase="capture",
            incident="stop", incident_detail=None))
    replace(folder / "events.jsonl", encode(dict(event="blocked", phase="capture", code="stop",
            reason="physical safety check requires inspection", tranche=c.slug, utc=stamp(30))))
    txn = root / "batch-01/restore-transaction"
    for i in [2, 3]:
        (txn / f"tunnel-batch-{i:03d}").rename(tmp_path / f"unused-{i}")
    tunnel = txn / "tunnel-batch-001"
    reason = "consecutive hardware fault cap"
    replace(tunnel / "result.json", dict(status="blocked", reason=reason, attempts=1, returncode=2))
    profile = c.selector / "release/config/xr2_fixed_selector_round4.json"
    qualification = c.selector / "qualification/qualification.json"
    book["selector_qualification_sha256"] = put(qualification, {})
    monkeypatch.setattr(retry,"profile_digest",lambda p: "profile")
    monkeypatch.setattr(retry,"verify_selection",lambda *a: {
        "profile_sha256": "profile", "qualification_sha256": sha(qualification)})
    monkeypatch.setattr(ahead, "snapshot", SNAPSHOT)
    monkeypatch.setattr(ahead, "consecutive_fault_cap", AT_CAP)
    rows = read(root / "manifest.json")["recordings"]
    ids = [r["id"] for r in rows]
    forward = ["--selector-profile", str(profile), "--selector-qualification", str(qualification),
               "--rig-owner", c.owner, "--retry-clean-faults", "3", "--attachment-directory", "tmp/Attachments"]
    put(tunnel / "capture-ahead/supervisor.json", dict(
        config=dict(manifest_sha256=book["manifest_sha256"], forward=forward),
        status="blocked", reason=reason, attempts=1, invocations=[dict(
            status="returned", returncode=0, before_clips=0, after_clips=0, new_capture_ids=ids[-1:])]))
    trace = [b'  File "source", line 123, in '+name+b'\n' for name in (
        b"main run_capture _run_capture verify_dispatched_scene http urlopen open "
        b"_open _call_chain http_open do_open getresponse begin _read_status readinto").split()]
    put(tunnel / "capture-ahead/campaign-0001.log", b"".join(trace) +
        b"encoded = http(phone+'/screenshot',timeout=min(2.,remaining))\nTimeoutError: timed out")
    ledger = read(c.capture / "campaign.json")
    for n, row in enumerate(rows, 1):
        rid = row["id"]
        take = c.capture / rid
        take.rename(tmp_path / ("unused-" + rid))
        ledger["capture_failures"][rid] = stopped_take(take, row, n)
        ledger["recordings"][rid] = "failed capture; recovered clean; permanently withheld"
        if n == 3:
            continue
        audit = v4_guard_stop.guard_folder(c, n)
        old = audit / "collector"
        for prior in ids[:n]:
            shutil.copytree(c.capture / prior, old / "captures" / prior)
        put(old / "controller/booking.json", dict(token=f"old-{n}"))
        completed(old / "controller", f"old-{n}", 7+n)
        put(old / "controller/events.jsonl", encode(dict(utc=stamp(5+n),phase="collect"))
            +encode(dict(utc=stamp(7+n),phase="verify-stop")))
        put(old / "batch-01/restore-transaction/events.jsonl", encode(dict(utc=stamp(6+n),phase="capture")))
        put(audit / "cycle/start.json", {"key": key})
        pin = put(audit / "intent.json", dict(key=key, replacement=key,
            earlier=ids[:n-1], withheld=rid, recorded=True, manifest=book["manifest_sha256"],
            physical_deadline=book["physical_deadline"], released_at=stamp(7+n),
            files=tree(old), control=tree(audit / "cycle")))
        put(audit / "preserved.json", dict(physical_attempts=1, intent=pin))
    put(c.rig.board, dict(requests=requests))
    replace(c.capture / "campaign.json", ledger)
    start = c.directory / "start.json"
    replace(start, dict(read(start), guard_intent=pin))
    book["withheld"] = v4_guard_stop.active(c)
    launch = c.directory / "dispatch.json"
    replace(launch, dict(read(launch), booking=replace(c.desk / "booking.json", book)))
    state = dict(run=c.spec["run"], cycle=c.name, next=None, delivered=1, seq=6,
                 phase="capture", incident=dict(id="alert", reason="stop", sent=True), closed=False)
    test = SimpleNamespace(c=c, state=state, ids=ids, reports=[], lose=False, tunnel=tunnel)
    def close(*args):
        test.reports.append(args)
        state.update(closed=True, phase="done", incident=None, seq=7)
        if test.lose:
            raise ConnectionError("lost reply")
    watch = SimpleNamespace(run=c.spec["run"], call=state.copy, report=close, phone=SimpleNamespace(
        state=lambda: dict(sequence="alert", status="sent"), pending=lambda: None))
    test.watch = watch
    test.pins = {p.name: digest(encode(tree(p))) for p in (root, folder)}
    test.preserve = lambda apply=False: failed_ops.preserve(c.rig, c.package, key, watch, test.pins, apply)
    return test


@pytest.mark.parametrize("lost", [True, False])
def test_cap_held_and_idempotent(cap, tmp_path, lost):
    c, folder = cap.c, cap.c.directory.parent
    old = c.rig.releases / c.spec["previous_setup"]["package"]
    receipt, detail = cap.preserve()
    assert not cap.reports and c.root.is_dir() and not (folder / "STOP").exists()
    assert len(detail["attempts"]) == receipt["recorders"] == 3
    assert len(detail["rejection"]["guards"]) == receipt["gameplay"] == 2
    assert receipt["reason"] == "predispatch-timeout-cap" and receipt["clips"] == 0
    if lost:
        cap.lose = True
        with pytest.raises(ConnectionError):
            cap.preserve(True)
        assert not (folder / "failed.json").exists()
    final, timing = cap.preserve(True)
    assert cap.preserve(True) == (final, timing)
    assert cap.reports == [("finish","done", c.name)]
    assert read(folder / "state.json")["status"] == "blocked"
    assert read(folder / "STOP") == cap.pins
    assert not (folder / "round4j").exists() and not (folder / (c.name + "-guard-03")).exists()
    assert (folder / "failed-cycle/collector/captures/PAUSE").exists() and not c.root.exists()
    failed_ops.check_receipt(final, c.spec, c.identity["campaign"], package=c.package, original=old)
    failures = [*c.spec["failures"], final]
    assert set(cap.ids) <= exclusions(failures, set())
    on_rig(tmp_path, failures)
    with pytest.raises(Blocked):
        validation_cells(failures, final["run"])
    for change in (dict(gameplay=3), dict(clips=1), dict(failure_proofs={}),
                   dict(reason="timing-withheld"), dict(remaining_plans={}),dict(rolling_cycle=1)):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())


@pytest.mark.parametrize("wrong", ["earlier-partial", "earlier-late", "last-reply", "last-headers",
                                   "earlier-order", "max", "omitted", "wrong-error"])
def test_guard_needs_exact_poll_history(cap, wrong):
    take = cap.c.capture / cap.ids[0]
    path = take / "events.jsonl"
    rows = failed_ops.events(path)
    stats = next(e for e in rows if e["event"]=="foreground-read-counts")
    polls = stats["poll_host_monotonic_s"]
    steps = stats["poll_http_host_monotonic_s"]
    if wrong=="earlier-partial": steps[0][1]=None
    if wrong=="earlier-late": polls[0][1]=8.1
    if wrong=="earlier-order": steps[0][2]=6.07
    if wrong=="last-reply": polls[-1][1]=9.05
    if wrong=="last-headers": steps[-1][1]=8
    if wrong=="max": stats["max_completed_ms"]=0
    if wrong=="omitted": stats["omitted_poll_times"]=1
    if wrong=="wrong-error": rows[-1]["error"]="other"
    replace(path,b"".join(map(encode, rows)))
    with pytest.raises(Blocked):
        failed_ops.timeout_trace(take)


@pytest.mark.parametrize("late", [False, True])
def test_guard_read_that_never_connected_is_the_same_timeout(cap, late):
    """A Wi-Fi drop can leave the last read without even a connection."""
    take = cap.c.capture / cap.ids[0]
    path = take / "events.jsonl"
    rows = failed_ops.events(path)
    stats = next(e for e in rows if e["event"]=="foreground-read-counts")
    stats["poll_http_host_monotonic_s"][-1][0] = None
    if late:
        # Still bounded: the read must have started at least 2 s before the guard stopped.
        stopped = next(e for e in rows if e["event"]=="motion-guard-stopped")
        stats["poll_host_monotonic_s"][-1][0] = stopped["host_s"] - 1
    replace(path,b"".join(map(encode, rows)))
    if late:
        with pytest.raises(Blocked):
            failed_ops.timeout_trace(take)
    else:
        assert failed_ops.timeout_trace(take)["event"] == "verified-export"


@pytest.mark.parametrize("wrong",["dispatch","player","ledger","intent","log","pending","worker","bad-proof",
    "wrong-stop","guard-03","hold","missing-delivery","other-alert","closed","backup","active-attachment",
    "preexisting-pause","pending-alert","not-released","old-release","bad-disarm","bad-retry-probe",
    "unknown-start","stop-unconfirmed","wrong-command","late-shot","cap-increased","operator-hold"])
def test_changed_cap_does_not_move_or_close(cap, wrong):
    c = cap.c
    take = c.capture / cap.ids[-1]
    folder = c.directory.parent
    if wrong in ("dispatch","player"):
        path=take/"events.jsonl"
        rows=failed_ops.events(path)
        rows.insert(-2,dict(event="dispatch-scene" if wrong=="dispatch" else "player-started"))
        replace(path,b"".join(map(encode,rows)))
        with pytest.raises(Blocked):
            failed_ops.predispatch_timeout(take,cap.tunnel/"capture-ahead/campaign-0001.log","SLS 2025 Paris")
    if wrong=="ledger": put(take/"receipts.json", {})
    if wrong=="intent": replace(take/"cadence-reset-intent.json",{})
    if wrong=="log": replace(cap.tunnel/"capture-ahead/campaign-0001.log",b"other")
    if wrong=="pending":
        p=c.capture/"campaign.json"
        replace(p,dict(read(p),pending_exports=[cap.ids[-1]]))
    if wrong=="worker": replace(cap.tunnel.parent/"persistent-label-worker/worker-status.json",dict(status="active"))
    if wrong=="bad-proof": replace(take/"retry-recovery/proof.json",{})
    if wrong=="wrong-stop":
        path=cap.tunnel/"result.json"
        replace(path,dict(read(path),reason=ahead.CONCURRENT_FAULT))
    if wrong=="guard-03": (folder/(c.name+"-guard-03")).mkdir()
    if wrong=="hold": put(folder/"STOP",{"operator":True})
    if wrong=="missing-delivery": cap.state["incident"]["sent"]=False
    if wrong=="other-alert": cap.state["incident"]["reason"]="missed"
    if wrong=="closed": cap.state["closed"]=True
    if wrong=="backup": cap.pins[c.root.name]="c"*64
    if wrong=="active-attachment": replace(take/"cleanup.json",dict(remaining_uuids=["other"]))
    if wrong=="preexisting-pause": put(folder/"PAUSE",b"hold")
    if wrong=="pending-alert": cap.watch.phone.pending=lambda:5
    if wrong in ("not-released","old-release"):
        board=read(c.rig.board)
        board["requests"][int(wrong=="old-release")]["status"]="running"
        replace(c.rig.board,board)
    if wrong=="bad-disarm": replace(c.root/"batch-01/restore-clock.json",dict(summary=dict(armed=True,status="passed")))
    if wrong=="bad-retry-probe": replace(take/"retry-recovery/clock-retry.json",dict(summary=dict(armed=True,status="passed")))
    if wrong=="unknown-start": replace(take/"recording.json",dict(read(take/"recording.json"),recovered_start=True))
    if wrong=="stop-unconfirmed": replace(take/"stop.json",dict(read(take/"stop.json"),confirmed=False))
    if wrong=="wrong-command":
        p=cap.tunnel/"capture-ahead/supervisor.json"
        supervisor=read(p)
        supervisor["config"]["forward"]+=["--rig-owner", c.owner]
        replace(p,supervisor)
    if wrong=="late-shot":
        p=take/"cadence-prelude/rolling-shot.json"
        replace(p,dict(read(p),guard_end_host_s=5.5))
    if wrong=="cap-increased":
        p=c.capture/"campaign.json"
        replace(p,dict(read(p),retry_clean_faults=4))
    if wrong=="operator-hold":
        p=c.desk/"status.json"
        status=dict(read(p),operator_hold=True)
        replace(p,status)
        replace(c.desk/"result.json",dict(read(c.desk/"result.json"),status=status))
    if wrong not in ("hold", "backup"):
        cap.pins.update({p.name:digest(encode(tree(p))) for p in (c.root, folder)})
    with pytest.raises((Blocked,ValueError,FileNotFoundError)):
        cap.preserve(True)
    assert c.root.exists() and not cap.reports
    assert not (folder/"failed.json").exists()
    if wrong=="hold": assert read(folder/"STOP")=={"operator":True}
    if wrong=="preexisting-pause": assert (folder/"PAUSE").read_bytes()==b"hold"


@pytest.mark.parametrize("wrong",["proof","monitor","timing","previous"])
def test_lost_response_cannot_hide_corruption(cap,wrong):
    cap.lose = True
    with pytest.raises(ConnectionError):
        cap.preserve(True)
    folder = cap.c.directory.parent
    audit = folder / "failed-cycle"
    if wrong=="proof": replace(audit/"collector/captures"/cap.ids[-1]/"retry-recovery/proof.json",{})
    if wrong=="monitor": replace(audit/"incident.json",dict(read(audit/"incident.json"),delivered=0))
    if wrong=="timing": replace(audit/"timing.json",{})
    if wrong=="previous": replace(v4_guard_stop.guard_folder(cap.c,1)/"collector/controller/booking.json",{})
    with pytest.raises((Blocked, ValueError)):
        cap.preserve(True)
    assert len(cap.reports)==1 and not (folder / "failed.json").exists()


@pytest.mark.parametrize("wrong", ["receipt", "timing", "prior", "closure", "ledger"])
def test_reply_replay_after_receipt_still_checks_original_archive(cap, wrong):
    cap.preserve(True)
    folder=cap.c.directory.parent
    audit=folder/"failed-cycle"
    if wrong=="receipt":
        path=folder/"failed.json"
        replace(path,dict(read(path),gameplay=3))
    if wrong=="timing": replace(audit/"timing.json",{})
    if wrong=="prior": replace(v4_guard_stop.guard_folder(cap.c,2)/"collector/controller/booking.json",{})
    if wrong=="closure":
        path=audit/"watch-closed.json"
        replace(path,dict(read(path),incident={"sent":False}))
    if wrong=="ledger":
        path=audit/"collector/captures/campaign.json"
        replace(path,dict(read(path),pending_exports=[cap.ids[-1]]))
    with pytest.raises((Blocked,ValueError)):
        cap.preserve(True)
    assert len(cap.reports)==1 and (folder/"STOP").is_file()


@pytest.mark.parametrize("wrong", [None, "sha", "remaining", "no-failed-export", "collector-export",
                                   "uuid", "intent", "frames", "undecodable"])
def test_operator_export_completes_a_timeout_whose_link_was_lost(cap, wrong, monkeypatch):
    """Run c12b4927 cycle P: the XR2 link dropped with the foreground read, so the
    collector never exported the stopped movie; the operator pulled and deleted it."""
    import hashlib
    import json

    def decoded(movie):
        assert movie.name == "native.mp4" and movie.parent.name == failed_ops.RECOVERED
        if wrong == "undecodable":
            raise Blocked("operator export does not decode: damaged frame")
        return 5350 if wrong == "frames" else 5351

    monkeypatch.setattr(failed_ops, "decoded_frames", decoded)

    take = cap.c.capture / cap.ids[0]
    path = take / "events.jsonl"
    rows = failed_ops.events(path)
    uid = next(e for e in rows if e["event"] == "start-confirmed")["uuid"].upper()
    at = next(e for e in rows if e["event"] == "verified-export")["host_s"]
    rows = [e for e in rows if e["event"] != "verified-export"]
    if wrong != "no-failed-export":
        rows.insert(-1, {"event": "cleanup-failed", "host_s": at,
                         "stage": "native export and validation", "error": "Connection refused"})
    replace(path, b"".join(map(encode, rows)))
    for name in ("native.mp4", "export.json", "cleanup.json"):
        if (take / name).exists() and wrong != "collector-export":
            (take / name).unlink()
    if wrong == "collector-export":
        (take / "native.mp4").write_bytes(b"partial")
    folder = take / failed_ops.RECOVERED
    folder.mkdir()
    movie = b"movie"
    (folder / "native.mp4").write_bytes(movie)
    digest_ = hashlib.sha256(movie).hexdigest()
    (folder / "export.json").write_text(json.dumps(dict(
        uuid=uid[:-1] + ("B" if uid[-1] == "A" else "A") if wrong == "uuid" else uid, bytes=len(movie),
        sha256="0" * 64 if wrong == "sha" else digest_, frames=5351)))
    (folder / "cleanup-intent.json").write_text(json.dumps(dict(
        uuid=uid, directory="Attachments" if wrong == "intent" else "tmp/Attachments", sha256=digest_)))
    (folder / "cleanup.json").write_text(json.dumps(dict(
        asked=1, after=int(wrong == "remaining"), remaining_uuids=[uid] if wrong == "remaining" else [])))
    if wrong:
        with pytest.raises(Blocked):
            failed_ops.timeout_trace(take)
    else:
        assert failed_ops.timeout_trace(take) == {"uuid": uid, "frames": 5351}


def test_operator_export_frames_come_from_a_strict_decode(tmp_path):
    """The closure decodes the operator's movie itself; a damaged one refuses."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("needs ffmpeg and ffprobe")
    movie = tmp_path / "native.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=60",
                    "-frames:v", "30", "-pix_fmt", "yuv420p", str(movie)], check=True)
    assert failed_ops.decoded_frames(movie) == 30
    data = bytearray(movie.read_bytes())
    data[len(data) // 2:len(data) // 2 + 400] = bytes(400)
    movie.write_bytes(bytes(data))
    with pytest.raises(Blocked):
        failed_ops.decoded_frames(movie)
