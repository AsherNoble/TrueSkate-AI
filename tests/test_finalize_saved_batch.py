from contextlib import contextmanager
import fcntl
from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/ops"))
import finalize_saved_batch as batch
import run_timed_pico_capture_ahead as ahead
import collect_timed_pico_capture as collector
from collect_timed_pico_capture import file_hash, load, save


def test_fresh_connection_only_finalizes_named_stopped_movie(tmp_path,monkeypatch):
    capture=tmp_path/"captures"
    capture.mkdir()
    for rid in ("done","saved"):
        (capture/rid).mkdir()
    lease=tmp_path/"lease"
    lease.write_text("collector")
    monkeypatch.setattr(batch,"LEASE",lease)
    manifest=tmp_path/"manifest.json"
    save(manifest,{"recordings":[{"id":rid} for rid in ("done","saved")]})
    save(capture/"campaign.json",{"manifest_sha256":file_hash(manifest),"recordings":dict.fromkeys(("done","saved"),batch.PENDING),
                                  "pending_exports":[{"id":"done"},{"id":"saved"}]})
    save(capture/"done/capture.json",{"status":"captured"})
    save(capture/"saved/raw-acquisition.json",{"rig_owner":"collector"})
    cfg=tmp_path/"cfg.json"
    save(cfg,{"rig_owner":"collector","rsd":["expired","1"],"phone_ip":"phone","tunnel_python":"pmd"})
    base=tmp_path/"command.json"
    save(base,["--manifest",str(manifest),"--out",str(capture),"--","--rig-owner","collector",
               "--phone-ip","phone","--tunnel-python","pmd","--runner","runner"])
    observed=[]
    @contextmanager
    def connect(args,out):
        assert args.rsd is None and args.runner=="runner"
        yield "fresh",2
    monkeypatch.setattr(batch,"connection",connect)
    monkeypatch.setattr(batch,"finalize",lambda folder,config:observed.append((folder.name,config["rsd"])))
    monkeypatch.setattr(batch,"verify_deferred_finalization",lambda folder:observed.append(folder.name))
    batch.finish_saved(capture,manifest,cfg,base,"collector",tmp_path/"fresh")
    assert observed==[("saved",["fresh","2"]),"saved"]
    state=load(capture/"campaign.json")
    state["recordings"]["saved"]="admitted"
    save(capture/"campaign.json",state)
    with pytest.raises(ValueError,match="pending"):
        batch.finish_saved(capture,manifest,cfg,base,"collector",tmp_path/"never")
    lease.write_text("another")
    with pytest.raises(ValueError,match="lease"):
        batch.finish_saved(capture,manifest,cfg,base,"collector",tmp_path/"never")
    assert not (tmp_path/"never").exists()


@pytest.fixture
def pair(tmp_path, monkeypatch):
    control = tmp_path / "first-batch/capture-ahead"
    control.mkdir(parents=True)
    (control / "offline-worker.lock").touch()
    capture = tmp_path / "captures"
    capture.mkdir()
    lease = tmp_path / "lease"
    lease.write_text("collector")
    monkeypatch.setattr(batch, "LEASE", lease)
    manifest = tmp_path / "manifest.json"
    entries = [dict(id=rid, park="park", skateboard=0) for rid in ("earlier", "last", "next")]
    save(manifest, dict(recordings=entries, quotas=[dict(clips=219)]))
    identity = file_hash(manifest)
    labels = tmp_path / "labels"
    labels.mkdir()
    save(labels / "worker-status.json", dict(worker_token="token", status="running",
                                             manifest_sha256=identity, proof_backlog=24))
    config = dict(manifest_sha256=identity, worker_threads=2, native_capacity_wait=True, worker_pack=True,
                  native_handoff=True, defer_native_export=True, max_new_captures=2, proof_backlog=24,
                  label_worker_control=str(labels), label_worker_token="token")
    calls = [dict(status="returned", returncode=0, new_capture_ids=[r["id"]]) for r in entries[:2]]
    stop = dict(status="stopped", reason=ahead.HANDOFF, attempts=2)
    save(control / "supervisor.json", dict(**stop, config=config, invocations=calls))
    save(control.parent / "result.json", dict(**stop, returncode=0))
    save(control / "native-export-config.json", dict(rig_owner="collector", attachment_directory="Attachments"))
    save(capture / "campaign.json", dict(manifest_sha256=identity,
        pending_exports=[dict(r, reserved_clips=73) for r in entries[:2]],
        recordings={"earlier": batch.PENDING, "last": batch.PENDING}))
    for name in ("earlier", "last"):
        (capture / name).mkdir()
    save(capture / "earlier/capture.json", dict(status="captured"))
    last = capture / "last"
    save(last / "raw-acquisition.json", dict(recording_uuid="saved", rig_owner="collector",
                                            attachment_directory="Attachments"))
    monkeypatch.setattr(collector, "validate_raw_acquisition", lambda folder: load(folder/"raw-acquisition.json"))
    (last / "native.mp4").write_bytes(b"movie")
    save(last / "export.json", dict(uuid="saved", bytes=5, sha256=file_hash(last / "native.mp4")))
    return dict(capture=capture, manifest=manifest, control=control, owner="collector",
                room=2, remaining_seconds=2400)


def test_last_saved_movie_can_move_only_to_next_ordinary_native_worker(pair):
    ledger = pair["capture"] / "campaign.json"
    before = ledger.read_bytes()
    assert batch.next_batch_movie(**pair) == "last"
    assert ledger.read_bytes() == before
    assert not (pair["capture"] / "last/cleanup-intent.json").exists()
    assert not (pair["capture"] / "last/capture.json").exists()


@pytest.mark.parametrize("change", ["pause", "full", "fault", "time", "space", "attempts", "threads",
                                    "drained", "backlog", "stopping", "two-still-pending"])
def test_ineligible_overlap_drains_separately(pair, change):
    root, control = pair["capture"], pair["control"]
    report, campaign = control / "supervisor.json", root / "campaign.json"
    supervisor, ledger = load(report), load(campaign)
    if change == "pause":
        (root / "PAUSE").touch()
    if change == "full":
        ledger["pending_exports"][0]["reserved_clips"] = 146
    if change == "fault":
        ledger["capture_failures"] = {"earlier": {}}
    if change == "time":
        pair["remaining_seconds"] = 1799
    if change == "space":
        pair["room"] = 1
    if change == "attempts":
        supervisor["attempts"] = 1
    if change == "threads":
        supervisor["config"]["worker_threads"] = 3
    if change == "drained":
        save(root / "last/capture.json", dict(status="captured"))
    if change == "backlog":
        (root / "next").mkdir()
        save(root / "next/capture.json", dict(status="captured"))
        ledger["recordings"]["next"] = batch.PENDING
        ledger["pending_exports"].append(dict(id="next", reserved_clips=1, park="park", skateboard=0))
    if change == "stopping":
        (Path(supervisor["config"]["label_worker_control"]) / "STOP").touch()
    if change == "two-still-pending":
        (root / "earlier/capture.json").unlink()
        save(root / "earlier/raw-acquisition.json", dict(recording_uuid="previous"))
    save(report, supervisor)
    save(campaign, ledger)
    assert batch.next_batch_movie(**pair) is None


@pytest.mark.parametrize("change", ["bytes", "uuid", "cleanup", "manifest", "last", "lease", "owner",
                                    "label", "returncode", "wrong-result", "raw"])
def test_bad_handoff_stops_before_next_capture(pair, change, monkeypatch):
    control, last = pair["control"], pair["capture"] / "last"
    path = control / "supervisor.json"
    report = load(path)
    if change == "bytes":
        (last / "native.mp4").write_bytes(b"other")
    if change == "uuid":
        save(last / "export.json", dict(load(last / "export.json"), uuid="different"))
    if change == "cleanup":
        (last / "cleanup-intent.json").touch()
    if change == "manifest":
        report["config"]["manifest_sha256"] = "changed"
    if change == "last":
        report["invocations"][-1]["new_capture_ids"] = ["earlier"]
    if change == "lease":
        batch.LEASE.write_text("other")
    if change == "owner":
        save(last / "raw-acquisition.json", dict(load(last / "raw-acquisition.json"), rig_owner="other"))
    if change == "label":
        report["config"]["label_worker_token"] = "dead"
    if change == "returncode":
        report["invocations"][0]["returncode"] = 1
    if change == "wrong-result":
        save(control.parent / "result.json", dict(returncode=1))
    if change == "raw":
        def reject(_):
            raise ValueError("invalid raw acquisition")
        monkeypatch.setattr(collector, "validate_raw_acquisition", reject)
    save(path, report)
    with pytest.raises((ValueError, RuntimeError)):
        batch.next_batch_movie(**pair)


def test_live_native_worker_excludes_handoff(pair):
    with (pair["control"] / "offline-worker.lock").open("a") as worker:
        fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            batch.next_batch_movie(**pair)
