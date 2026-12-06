from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import recover_connection_only_preflight as recovery
from collect_timed_pico_capture import save,load,file_hash


@pytest.fixture
def failed(tmp_path,monkeypatch):
    root=tmp_path/'run';root.mkdir();manifest=tmp_path/'manifest.json'
    source=tmp_path/'plan.json';save(source,{})
    save(manifest,dict(recordings=[dict(id='failed',plan=str(source))]))
    folder=root/'failed';connection=folder/'connection-123456';connection.mkdir(parents=True)
    (connection/'tunnel.log').write_text('network connection ended')
    log=tmp_path/'failure.log';log.write_text('OSError [Errno 51] Network is unreachable')
    state=dict(manifest_sha256=file_hash(manifest),
        recordings={'old':'admitted','pending':'awaiting ordered independent admission','failed':recovery.DISPOSITION},
        pending_exports=[dict(id='pending',park='park',skateboard=1,reserved_clips=20)],
        capture_failures={'old-fault':{'proof_sha256':'unchanged'}},retry_clean_faults=2,
        quota_progress=[dict(park='park',skateboard=0,clips=12)],
        prior_pilot_smoke=dict(bulk_plan_sha256={'failed':file_hash(source)}))
    save(root/'campaign.json',state)
    monkeypatch.setattr(recovery,'verify_plan',lambda *a:None)
    return manifest,root,folder,log,state


def test_connection_only_recovery_archives_exact_nonphysical_attempt_and_keeps_pending(failed):
    manifest,root,folder,log,old=failed
    result=recovery.recover(manifest,root,'failed',failure_log=log)
    assert not folder.exists()
    audit=root/result['audit_dir'];assert (audit/'raw'/'connection-123456'/'tunnel.log').read_bytes()==b'network connection ended'
    state=load(root/'campaign.json')
    assert state['recordings']=={'old':'admitted','pending':'awaiting ordered independent admission'}
    assert {k:v for k,v in state.items() if k not in ('recordings','preflight_retry_recoveries')}=={k:v for k,v in old.items() if k!='recordings'}
    assert load(audit/'campaign-before.json')==old and load(audit/'campaign-after.json')==state
    assert recovery.validate_record(root,result)['status']=='committed'
    assert recovery.recover(manifest,root,'failed',failure_log=log)==result


@pytest.mark.parametrize('name',['start-intent.json','recording.json','receipts.json','scene.json','before.png','plan.json','clock-menu-preflight.json'])
def test_any_physical_or_scene_evidence_refuses_connection_only_recovery(failed,name):
    manifest,root,folder,log,old=failed
    (folder/name).write_text('{}')
    before=(root/'campaign.json').read_bytes()
    with pytest.raises(ValueError,match='nonconnection evidence'):recovery.recover(manifest,root,'failed',failure_log=log)
    assert folder.exists() and (root/'campaign.json').read_bytes()==before
