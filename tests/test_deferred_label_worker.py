"""Persistent label process has no phone dependencies or quota mutation."""
import fcntl
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
import deferred_label_worker as worker
from collect_timed_pico_capture import file_hash,load,save
import run_timed_pico_campaign as campaign


def fixture(tmp_path):
    root=tmp_path/'capture';root.mkdir()
    control=tmp_path/'label-control';control.mkdir()
    receiver=tmp_path/'receiver';receiver.mkdir()
    manifest=tmp_path/'manifest.json'
    rows=[dict(id=rid,park='Inbound',skateboard=0,plan=rid+'.json') for rid in ('native-pending','complete','unreserved')]
    save(manifest,dict(recordings=rows));identity=file_hash(manifest)
    pending=[dict(id=r['id'],park=r['park'],skateboard=r['skateboard'],reserved_clips=10) for r in rows[:2]]
    state=dict(manifest_sha256=identity,pending_exports=pending,
               recordings={r['id']:worker.PENDING for r in rows[:2]})
    save(root/'campaign.json',state)
    for r in rows:
        folder=root/r['id'];folder.mkdir()
        if r['id']!='unreserved':save(folder/'raw-acquisition.json',dict(status='raw-acquired'))
        if r['id']!='native-pending':save(folder/'capture.json',dict(status='captured'))
    return manifest,root,control,receiver,state


def test_worker_finishes_ordinary_proof_and_pack_across_unrelated_native_stop(tmp_path,monkeypatch):
    manifest,root,control,receiver,state=fixture(tmp_path)
    before=(root/'campaign.json').read_bytes();operations=[]
    (tmp_path/'native-renewal').mkdir();(tmp_path/'native-renewal'/'STOP').touch()
    monkeypatch.setattr(worker.os,'nice',lambda _:None)
    monkeypatch.setattr(campaign,'matching_receivers',lambda folder,receivers:[receiver])
    def verified(folder):operations.append(('finalized',folder.name))
    def publish(folder,first,max_time,max_pos,other):
        assert first==receiver and max_time==5000 and max_pos==.02 and not other
        assert load(control/'worker-status.json')['active_action']=='publish'
        operations.append(('proof',folder.name))
        save(folder/'labels.json',dict(exact=True));save(folder/'clock-evidence.json',dict(status='passed'))
        return dict(status='passed')
    def pack(m,r,entry,ledger,reservation):
        assert (m,r)==(manifest,root) and entry['id']=='complete' and ledger==state
        assert reservation==state['pending_exports'][1]
        assert load(control/'worker-status.json')['active_action']=='pack'
        operations.append(('pack',entry['id']))
        save(root/entry['id']/'worker-registration.json',dict(status='admitted'))
        (control/'STOP').touch()
        return dict(status='admitted')
    result=worker.run(manifest,root,control,[receiver],time.time()+30,10,'test-token',
                      publish_fn=publish,pack_fn=pack,verify_final=verified)
    assert operations==[('finalized','complete'),('proof','complete'),('finalized','complete'),('pack','complete')]
    assert result['status']=='stopped' and result['processed']=={'complete':'admitted'}
    assert result['worker_token']=='test-token' and result['pid']>0 and result['heartbeat_epoch_s']>0
    assert (root/'campaign.json').read_bytes()==before
    assert not (root/'native-pending'/'clock-evidence.json').exists()
    assert not (root/'unreserved'/'clock-evidence.json').exists()


def test_only_exact_reserved_complete_native_work(tmp_path):
    manifest,root,_,_,state=fixture(tmp_path);rows=worker.manifest_rows(manifest)
    args=(manifest,root,rows,file_hash(manifest),24)
    chosen=worker.choose_work(*args,pack_pending=True)
    assert chosen[0]=='complete' and chosen[-1]=='publish'
    save(root/'complete'/'clock-evidence.json',dict(status='withheld'))
    assert worker.choose_work(*args,pack_pending=True) is None
    save(root/'complete'/'labels.json',dict(conflict=True))
    with pytest.raises(ValueError,match='conflicts'):
        worker.choose_work(*args,pack_pending=True)
    state['pending_exports'][1]['reserved_clips']=21;save(root/'campaign.json',state)
    with pytest.raises(ValueError,match='not exact'):
        worker.choose_work(*args,pack_pending=True)


def test_root_scoped_lock_prevents_two_persistent_workers(tmp_path,monkeypatch):
    manifest,root,control,receiver,_=fixture(tmp_path)
    monkeypatch.setattr(worker.os,'nice',lambda _:None)
    with (root/'offline-label-worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            worker.run(manifest,root,control,[receiver],time.time()+30,10,'second-token')


def test_manifest_change_and_excess_backlog_fail_closed(tmp_path):
    manifest,root,_,_,state=fixture(tmp_path);rows=worker.manifest_rows(manifest);identity=file_hash(manifest)
    with pytest.raises(ValueError,match='exceeds bounded'):
        worker.choose_work(manifest,root,rows,identity,1,pack_pending=True)
    manifest.write_text(manifest.read_text()+'\n')
    with pytest.raises(ValueError,match='manifest changed'):
        worker.choose_work(manifest,root,rows,identity,24,pack_pending=True)


def test_settle_requires_finished_native_and_matching_paused_owner(tmp_path,monkeypatch):
    import settle_v4_tranche as batch
    manifest,root,_,receiver,_=fixture(tmp_path)
    lease=tmp_path/'lease';lease.write_text('collector')
    monkeypatch.setattr(batch,'LEASE',lease)
    cmd=tmp_path/'command.json'
    save(cmd,['python','-u','run_timed_pico_capture_ahead.py','--out',str(root),'--manifest',str(manifest),
              '--receiver',str(receiver),'--','--rig-owner','collector'])
    with pytest.raises(ValueError,match='paused'):
        batch.settle(manifest,root,cmd,'collector',tmp_path/'audit')
    (root/'PAUSE').touch()
    with pytest.raises(ValueError,match='unfinished native'):
        batch.settle(manifest,root,cmd,'collector',tmp_path/'audit')
    assert not (root/'complete'/'clock-evidence.json').exists()


def test_settle_consumes_withhold_via_admission_only_while_paused(tmp_path,monkeypatch):
    import settle_v4_tranche as batch
    manifest,root,_,receiver,state=fixture(tmp_path)
    lease=tmp_path/'lease';lease.write_text('collector')
    monkeypatch.setattr(batch,'LEASE',lease)
    (root/'PAUSE').touch()
    save(root/'native-pending'/'capture.json',{'status':'captured'})
    for row in state['pending_exports']:
        save(root/row['id']/'clock-evidence.json',{'status':'withheld'})
    cmd=tmp_path/'command.json'
    save(cmd,['python','-u','run_timed_pico_capture_ahead.py','--out',str(root),'--manifest',str(manifest),
              '--receiver',str(receiver),'--','--rig-owner','collector'])
    def admission(args,**kwargs):
        assert (root/'PAUSE').exists() and args[-1]=='--admission-only' and '--receiver' not in args
        assert '--pending-worker-pack' in args and '--defer-native-export' in args and kwargs['check']
        fresh=load(root/'campaign.json')
        fresh['pending_exports']=[]
        save(root/'campaign.json',fresh)
    monkeypatch.setattr(batch.subprocess,'run',admission)
    batch.settle(manifest,root,cmd,'collector',tmp_path/'audit')
    assert load(tmp_path/'audit'/'ledger-before.json')==state
    assert load(tmp_path/'audit'/'ledger-after.json')['pending_exports']==[]


def test_paused_callback_replays_interrupted_quota_count_even_after_queue_settles(tmp_path,monkeypatch):
    import settle_v4_tranche as batch
    import supervise_recursive_bulk as supervisor
    from trueskate_ai.collection.skateboards import PARKS
    manifest,root,_,receiver,state=fixture(tmp_path)
    data=load(manifest)
    data["quotas"]=[dict(park=PARKS[0],skateboard=0,clips=30)]
    save(manifest,data)
    # Quota replay requires a completed native receipt even after queue drain.
    save(root/"native-pending"/"capture.json", {"status":"captured"})
    state.update(manifest_sha256=file_hash(manifest),pending_exports=[],quota_progress=[])
    save(root/'campaign.json',state)
    (root/'PAUSE').touch()
    lease=tmp_path/'lease';lease.write_text('collector')
    monkeypatch.setattr(batch,'LEASE',lease)
    def partial(*_):
        if not load(root/"campaign.json")["quota_progress"]:
            raise supervisor.CampaignQuotaReconciliation("partial count")
    monkeypatch.setattr(supervisor,"campaign_progress",partial)
    cmd=tmp_path/'command.json'
    save(cmd,['python','-u','run_timed_pico_capture_ahead.py','--out',str(root),'--manifest',str(manifest),
              '--receiver',str(receiver),'--','--rig-owner','collector'])
    calls=[]
    def admission(args,**kwargs):
        assert (root/'PAUSE').exists() and args[-1]=='--admission-only'
        fresh=load(root/'campaign.json')
        fresh['quota_progress']=[dict(park=PARKS[0],skateboard=0,clips=12)]
        save(root/'campaign.json',fresh)
        calls.append(args)
    monkeypatch.setattr(batch.subprocess,'run',admission)
    batch.settle(manifest,root,cmd,'collector',tmp_path/'audit')
    assert len(calls)==1
    assert load(tmp_path/'audit'/'ledger-after.json')['quota_progress'][0]['clips']==12


@pytest.fixture
def stopped_batch(tmp_path, monkeypatch):
    import recover_timed_capture_retry as recovery
    import settle_v4_tranche as batch

    manifest, root, control, _, state = fixture(tmp_path)
    lease = tmp_path/"lease"
    lease.write_text("collector")
    monkeypatch.setattr(batch, "LEASE", lease)
    (root/"PAUSE").touch()
    save(root/"native-pending"/"capture.json", {"status": "captured"})
    failed = root/"unreserved"
    (failed/"capture.json").unlink()
    proof = failed/"retry-recovery"/"proof.json"
    proof.parent.mkdir()
    save(proof, dict(status="clean-failed-capture", events_sha256="events"))
    state["retry_clean_faults"] = 3
    state["recordings"][failed.name] = "failed capture; recovered clean; permanently withheld"
    state["capture_failures"] = {failed.name: dict(proof_sha256=file_hash(proof))}
    save(root/"campaign.json", state)
    folder = control/"tunnel-batch-001"
    (folder/"capture-ahead").mkdir(parents=True)
    stop = dict(status="blocked", reason=batch.CONCURRENT_FAULT)
    save(folder/"result.json", dict(stop, returncode=2))
    config = dict(manifest_sha256=file_hash(manifest), forward=[
        "--rig-owner", "collector", "--retry-clean-faults", "3", "--selector-profile", "profile",
        "--selector-qualification", "qualification", "--attachment-directory", "tmp/Attachments"])
    last = dict(status="returned", returncode=0, new_capture_ids=[failed.name])
    save(folder/"capture-ahead"/"supervisor.json", dict(stop, config=config, invocations=[last]))

    def verify(path, park, slot, profile, qualification, **kwargs):
        assert path == failed and park == "Inbound" and slot == 0
        assert profile == Path("profile") and qualification == Path("qualification")
        assert kwargs == dict(rig_owner="collector", attachment_directory="tmp/Attachments")
        return dict(events_sha256="events")

    monkeypatch.setattr(recovery, "failed_capture_evidence", verify)
    return manifest, root, control, "collector"


def test_clean_stop_verifies_earlier_exports_without_modifying_the_campaign(stopped_batch):
    import settle_v4_tranche as batch

    _, root, _, _ = stopped_batch
    before = (root/"campaign.json").read_bytes()
    result = batch.verified_recovered_stop(*stopped_batch)
    assert result["recording"] == "unreserved" and result["reason"] == batch.CONCURRENT_FAULT
    assert (root/"PAUSE").exists() and (root/"campaign.json").read_bytes() == before


@pytest.mark.parametrize("fault", ["other-stop", "proof", "native", "cap", "identity", "unpaused", "wrong-owner"])
def test_reconciliation_refuses_unresolved_or_changed_stop(stopped_batch, fault):
    import settle_v4_tranche as batch

    manifest, root, control, owner = stopped_batch
    state = load(root/"campaign.json")
    if fault == "other-stop":
        save(control/"tunnel-batch-001"/"result.json", dict(status="blocked", reason="recorder cap", returncode=2))
    elif fault == "proof":
        state["capture_failures"]["unreserved"]["proof_sha256"] = "different"
    elif fault == "native":
        (root/"native-pending"/"capture.json").unlink()
    elif fault == "cap":
        state["retry_clean_faults"] = 1
    elif fault == "identity":
        path = root/"unreserved"/"retry-recovery"/"proof.json"
        save(path, dict(status="clean-failed-capture", events_sha256="different"))
        state["capture_failures"]["unreserved"]["proof_sha256"] = file_hash(path)
    elif fault == "unpaused":
        (root/"PAUSE").unlink()
    elif fault == "wrong-owner":
        owner = "other"
    save(root/"campaign.json", state)
    with pytest.raises(ValueError):
        batch.verified_recovered_stop(manifest, root, control, owner)


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("fault", ["preflight", "missing", "bad-proof", "symlink", "raw"])
def test_settlement_refuses_unresolved_later_attempt_before_writes(tmp_path, monkeypatch, empty, fault):
    import settle_v4_tranche as batch
    import supervise_recursive_bulk as supervisor
    from trueskate_ai.collection.skateboards import PARKS

    manifest, root, _, receiver, state = fixture(tmp_path)
    lease = tmp_path / "lease"
    lease.write_text("collector")
    monkeypatch.setattr(batch, "LEASE", lease)
    (root / "PAUSE").touch()
    data = load(manifest)
    data["quotas"] = [dict(park=PARKS[0], skateboard=0, clips=30)]
    save(manifest, data)
    state["manifest_sha256"] = file_hash(manifest)
    save(root / "native-pending" / "capture.json", {"status":"captured"})
    for row in state["pending_exports"]:
        save(root / row["id"] / "clock-evidence.json", {"status":"withheld"})
        if empty:
            state["recordings"][row["id"]] = "withheld independent timing evidence"
    if empty:
        state["pending_exports"] = []
    folder = root / "unreserved"
    (folder / "capture.json").unlink()
    state["recordings"]["unreserved"] = "incomplete preflight; preserve evidence"
    expected = "unreconciled partial physical capture"
    if fault == "missing":
        folder.rmdir()
        expected = "unresolved settlement disposition"
    elif fault == "symlink":
        folder.rmdir()
        folder.symlink_to(receiver, target_is_directory=True)
        expected = "invalid settlement recording directory"
    elif fault == "raw":
        save(folder / "raw-acquisition.json", {"status":"raw-acquired"})
        expected = "deferred raw"
    elif fault == "bad-proof":
        proof = folder / "retry-recovery" / "proof.json"
        proof.parent.mkdir()
        save(proof, {"status":"clean-failed-capture"})
        state["recordings"]["unreserved"] = "failed capture; recovered clean; permanently withheld"
        state["capture_failures"] = {"unreserved":dict(status="permanently withheld", proof_sha256="0"*64)}
        expected = "failed capture proof changed"
    save(root / "campaign.json", state)
    cmd = tmp_path / "command.json"
    save(cmd, ["python","-u","run_timed_pico_capture_ahead.py","--out",str(root),"--manifest",str(manifest),
               "--receiver",str(receiver),"--","--rig-owner","collector"])
    def forbidden(*a, **k):
        pytest.fail("partial settlement advanced")
    monkeypatch.setattr(batch, "choose_work", forbidden)
    monkeypatch.setattr(batch.subprocess, "run", forbidden)
    monkeypatch.setattr(supervisor, "campaign_progress", forbidden)
    before = (root / "campaign.json").read_bytes()
    with pytest.raises((RuntimeError, ValueError), match=expected):
        batch.settle(manifest, root, cmd, "collector", tmp_path / "audit")
    assert (root / "campaign.json").read_bytes() == before
    assert (root / "PAUSE").exists() and not (tmp_path / "audit").exists()


def test_preflight_preserves_exact_prior_withhold_and_empty_spare(tmp_path):
    import settle_v4_tranche as batch
    manifest, root, _, _, state = fixture(tmp_path)
    save(root / "native-pending" / "capture.json", {"status":"captured"})
    failed = root / "unreserved"
    (failed / "capture.json").unlink()
    proof = failed / "retry-recovery" / "proof.json"
    proof.parent.mkdir()
    save(proof, {"status":"clean-failed-capture"})
    data = load(manifest)
    data["recordings"].append(dict(id="spare", park="Inbound", skateboard=0, plan="spare.json"))
    save(manifest, data)
    state["manifest_sha256"] = file_hash(manifest)
    state["recordings"]["spare"] = "quota filled"
    state["recordings"]["unreserved"] = "failed capture; recovered clean; permanently withheld"
    state["capture_failures"] = {"unreserved":dict(status="permanently withheld", proof_sha256=file_hash(proof))}
    save(root / "campaign.json", state)
    batch._reject_unresolved_rows(manifest, root)
    assert load(root / "campaign.json") == state and not (root / "spare").exists()


def test_settlement_detects_late_partial_before_callback(tmp_path, monkeypatch):
    import settle_v4_tranche as batch
    manifest, root, _, receiver, state = fixture(tmp_path)
    lease = tmp_path / "lease"
    lease.write_text("collector")
    monkeypatch.setattr(batch, "LEASE", lease)
    (root / "PAUSE").touch()
    save(root / "native-pending" / "capture.json", {"status":"captured"})
    cmd = tmp_path / "command.json"
    save(cmd, ["python","-u","run_timed_pico_capture_ahead.py","--out",str(root),"--manifest",str(manifest),
               "--receiver",str(receiver),"--","--rig-owner","collector"])
    def lose_capture(*a, **k):
        (root / "unreserved" / "capture.json").unlink()
    monkeypatch.setattr(batch, "choose_work", lose_capture)
    monkeypatch.setattr(batch.subprocess, "run", lambda *a, **k: pytest.fail("callback started"))
    with pytest.raises(RuntimeError, match="unreconciled partial physical capture"):
        batch.settle(manifest, root, cmd, "collector", tmp_path / "audit")
    assert load(root / "campaign.json") == state
    assert (tmp_path / "audit" / "ledger-before.json").is_file()
    assert not (tmp_path / "audit" / "ledger-after.json").exists()
