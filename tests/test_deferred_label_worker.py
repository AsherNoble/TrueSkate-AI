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
