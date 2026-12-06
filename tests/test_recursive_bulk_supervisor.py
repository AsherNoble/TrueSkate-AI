import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import supervise_recursive_bulk as supervisor
from collect_timed_pico_capture import file_hash,save,load
from trueskate_ai.collection.skateboards import PARKS,quotas,pilot_quotas
from build_recursive_pico_campaign import targets


def manifest(phase):
    goals=targets(phase)
    rows=[]
    for q in goals:
        n=q['clips']
        while n:
            count=min(n,3)
            rows.append(dict(id=f'{phase}-{len(rows)}',park=q['park'],skateboard=q['skateboard'],sample_count=count))
            n-=count
    return dict(schema='pico-timed-capture-campaign-v1',quotas=goals,recordings=rows)


def admit(manifest_path,root,limit=None):
    source=load(manifest_path)
    expected=quotas(source['quotas'])
    progress=dict.fromkeys(expected,0)
    statuses={}
    for row in source['recordings'][:limit]:
        folder=root/row['id']; folder.mkdir(parents=True,exist_ok=True)
        (folder/'receipts.json').write_bytes(b'physical receipt')
        (folder/'labels.json').write_bytes(b'independent labels')
        save(folder/'capture.json',dict(status='captured'))
        save(folder/'clock-evidence.json',dict(status='passed',video_sha256='a'*64))
        episodes=[[0,120],[120,300],[420,600]][:row['sample_count']]
        save(folder/'admission.json',dict(schema='pico-timed-capture-admission-v1',status='admitted',id=row['id'],
            episodes=episodes,video_sha256='a'*64,receipts_sha256=file_hash(folder/'receipts.json'),
            labels_sha256=file_hash(folder/'labels.json'),clock_evidence_sha256=file_hash(folder/'clock-evidence.json')))
        statuses[row['id']]='admitted'
        progress[row['park'],row['skateboard']]+=len(episodes)
    ledger=dict(manifest_sha256=file_hash(manifest_path),recordings=statuses,
                  quota_progress=[dict(park=p,skateboard=s,clips=n) for (p,s),n in progress.items()])
    if sum(expected.values())==550:ledger['prior_pilot_smoke']={'fixture':True}
    save(root/'campaign.json',ledger)


def restore(receipt,clock):
    save(receipt,{'restored':True}); save(clock,{'summary':{'status':'passed','received':8,'armed':False}})


def clean_diagnostic(attempt,park,reference):
    folder=attempt/f'park-{PARKS.index(park):02d}'; folder.mkdir(parents=True)
    uid=str(uuid.uuid4())
    (folder/'native.mp4').write_bytes(b'native backup')
    save(folder/'start-intent.json',{'attachment_directory':'tmp/Attachments'}); save(folder/'recording.json',{'uuid':uid})
    save(folder/'export.json',{'uuid':uid,'bytes':13,'sha256':file_hash(folder/'native.mp4')})
    save(folder/'cleanup-intent.json',{'uuid':uid,'directory':'tmp/Attachments','sha256':file_hash(folder/'native.mp4')})
    save(folder/'attachments-before.json',{'remaining_uuids':[]}); save(folder/'cleanup.json',{'remaining_uuids':[]})
    save(folder/'native-clock.json',{}); save(folder/'native_pts.json',[])
    (folder/'events.jsonl').write_text(json.dumps({'event':'verified-export','uuid':uid})+'\n')
    (folder/'switch-instruments').mkdir(); (folder/'switch-instruments'/'display.ktrace').write_bytes(b'trace')
    save(folder/'qualification.json',dict(park=park,recording_uuid=uid,reference_sha256=file_hash(reference),
                                     display_sha256=file_hash(folder/'switch-instruments'/'display.ktrace'),hitches=2,matched_frames=20))
    save(attempt/'park-inputs.json',{park:dict(park_reference=str(reference),display_cadence_qualification=str(folder))})
    save(attempt/'diagnostic-status.json',dict(complete=True,passed=[park]))


@pytest.fixture
def setup(tmp_path,monkeypatch):
    from xr2_timed_paths.frame_witness import cadence
    import prior_pilot_smoke
    monkeypatch.setattr(prior_pilot_smoke,'validate_binding',lambda manifest,proof:proof)
    monkeypatch.setattr(cadence,'qualify_diagnostic',lambda *a,**kw:dict(park=PARKS[0],hitches=2))
    pilot_manifest=tmp_path/'pilot.json'; save(pilot_manifest,manifest('pilot'))
    pilot_root=tmp_path/'pilot'; pilot_root.mkdir(); admit(pilot_manifest,pilot_root)
    restore(tmp_path/'pilot-restore.json',tmp_path/'pilot-clock.json')
    references={}
    for i,p in enumerate(PARKS):
        ref=tmp_path/f'{i}.png'; ref.write_bytes(b'park source'+bytes([i])); references[p]=str(ref)
    save(tmp_path/'references.json',references)
    raw=tmp_path/'inbound'; raw.mkdir()
    save(tmp_path/'inbound.json',{PARKS[0]:dict(park_reference=references[PARKS[0]],display_cadence_qualification=str(raw))})
    save(tmp_path/'index.json',{})
    monkeypatch.setattr(supervisor,'build',lambda *a,**kw:manifest('bulk'))
    config=dict(schema=supervisor.SCHEMA,root='supervisor',pilot_manifest='pilot.json',pilot_root='pilot',
        pilot_restore_receipt='pilot-restore.json',pilot_restore_clock='pilot-clock.json',inbound_inputs='inbound.json',
        references='references.json',schedule_index='index.json',bulk_root='bulk',deadline_epoch_s=time.time()+7200,
        diagnostic_command=['diag','{park}','{attempt_root}','{minutes}','{pause_file}'],
        campaign_command=['bulk','{manifest}','{capture_root}','{minutes}','{restore_receipt}','{restore_clock}'])
    return config,references,tmp_path/'config.json'


def test_exact_pilot_quota_checks_admitted_receipts(setup):
    config,_,path=setup
    root=path.parent/config['pilot_root']; manifest_path=path.parent/config['pilot_manifest']
    progress=supervisor.campaign_progress(manifest_path,root,quotas(pilot_quotas()))
    assert progress['complete'] and progress['clips']==50
    rid=load(manifest_path)['recordings'][0]['id']
    (root/rid/'labels.json').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='changed'):
        supervisor.campaign_progress(manifest_path,root,quotas(pilot_quotas()))


def test_supervisor_clean_diagnostic_retry_and_two_bounded_bulk_callbacks(setup,monkeypatch):
    config,refs,path=setup; seen=[]
    def callback(cmd,log):
        seen.append(cmd)
        if cmd[0]=='diag':
            park,attempt=cmd[1],Path(cmd[2])
            if park==PARKS[1] and attempt.name.endswith('01'):
                attempt.mkdir()
                return 1  # completed callback, never started recorder
            clean_diagnostic(attempt,park,Path(refs[park])); return 0
        manifest_path,root=Path(cmd[1]),Path(cmd[2])
        admit(manifest_path,root,limit=1 if sum(x[0]=='bulk' for x in seen)==1 else None)
        restore(Path(cmd[4]),Path(cmd[5]));return 0
    monkeypatch.setattr(supervisor,'callback',callback)
    state=supervisor.Supervisor(config,path).run()
    assert state['status']=='complete' and state['clips']==600
    assert len(state['diagnostics'][PARKS[1]])==2
    assert state['diagnostics'][PARKS[1]][0]['cleanup']['kind']=='no-start-intent'
    assert sum(x[0]=='diag' for x in seen)==5 and sum(x[0]=='bulk' for x in seen)==2
    assert state['bulk']['clips']==550
    # Restart of an already complete same task cannot actuate again, even
    # after its original deadline has expired.
    config['deadline_epoch_s']=time.time()-5
    assert supervisor.Supervisor(config,path).run()['status']=='complete'
    assert len(seen)==7


def test_ambiguous_diagnostic_start_never_auto_retries(setup,monkeypatch):
    config,_,path=setup; seen=[]
    def callback(cmd,log):
        seen.append(cmd)
        folder=Path(cmd[2])/f'park-{PARKS.index(cmd[1]):02d}'
        folder.mkdir(parents=True); save(folder/'start-intent.json',{})
        return 1  # lost UUID; no export/cleanup evidence
    monkeypatch.setattr(supervisor,'callback',callback)
    with pytest.raises(FileNotFoundError): supervisor.Supervisor(config,path).run()
    assert len(seen)==1
    with pytest.raises(RuntimeError,match='interruption'):
        supervisor.Supervisor(config,path).run()
    assert len(seen)==1


def test_supervisor_never_starts_diagnostic_before_verified_original_restore(setup,monkeypatch):
    config,_,path=setup
    save(path.parent/config['pilot_restore_clock'],{'summary':{'status':'failed'}})
    monkeypatch.setattr(supervisor,'callback',lambda *a:pytest.fail('unrestored pilot launched motion'))
    with pytest.raises(ValueError,match='restoration'):
        supervisor.Supervisor(config,path).run()


def test_diagnostic_retry_requires_exact_cleanup_directory_and_uuid(tmp_path):
    reference=tmp_path/'reference.png'; reference.write_bytes(b'park')
    attempt=tmp_path/'attempt'; park=PARKS[1]
    clean_diagnostic(attempt,park,reference)
    folder=attempt/'park-01'
    assert supervisor.exact_cleanup(folder)['kind']=='exact-owned-export-clean'
    intent=load(folder/'cleanup-intent.json'); intent['directory']='Attachments'; save(folder/'cleanup-intent.json',intent)
    with pytest.raises(ValueError,match='cleanup not verified'):
        supervisor.exact_cleanup(folder)


def test_supervisor_uses_already_cleaned_prequalified_park_without_physical_callback(setup,monkeypatch):
    config,refs,path=setup
    from xr2_timed_paths.frame_witness import cadence
    prequalified={}
    for park in PARKS[1:]:
        attempt=path.parent/f'existing-{PARKS.index(park)}'
        clean_diagnostic(attempt,park,Path(refs[park]))
        raw=attempt/f'park-{PARKS.index(park):02d}'
        prequalified[park]=dict(park_reference=refs[park],display_cadence_qualification=str(raw))
    prior=path.parent/'prequalified.json';save(prior,prequalified)
    config['prequalified_park_inputs']=str(prior)
    checked=[]
    def qualify(raw,*,park,reference,cache_dir):
        checked.append(park)
        if park==PARKS[0]:return dict(park=park,hitches=2)
        return load(raw/'qualification.json')
    monkeypatch.setattr(cadence,'qualify_diagnostic',qualify)
    monkeypatch.setattr(supervisor,'callback',lambda *a:pytest.fail('already qualified park was physically recaptured'))
    manager=supervisor.Supervisor(config,path)
    inputs=manager.park_inputs()
    assert list(inputs)==list(PARKS) and checked==list(PARKS)
    assert set(manager.state['prequalified_parks'])==set(PARKS[1:])
    assert all(not rows for rows in manager.state['diagnostics'].values())
    # The stored external source is independently checked again on resume.
    assert supervisor.Supervisor(config,path).park_inputs()==inputs
    raw=Path(prequalified[PARKS[1]]['display_cadence_qualification'])
    save(raw/'cleanup.json',dict(remaining_uuids=['unreconciled']))
    with pytest.raises(ValueError,match='cleanup not verified'):
        supervisor.Supervisor(config,path).park_inputs()


def test_waiting_supervisor_tolerates_transient_pilot_rescan_until_restored(setup,monkeypatch):
    config,_,path=setup
    receipt=path.parent/config['pilot_restore_receipt'];clock=path.parent/config['pilot_restore_clock']
    receipt.unlink();clock.unlink()
    original=supervisor.campaign_progress
    calls=[]
    def progress(*a):
        calls.append(receipt.exists())
        if not receipt.exists():raise supervisor.CampaignQuotaReconciliation('campaign quota ledger disagrees with actual admitted receipts')
        return original(*a)
    monkeypatch.setattr(supervisor,'campaign_progress',progress)
    manager=supervisor.Supervisor(config,path)
    def wait(_):
        assert load(manager.state_path)['status']=='reconciling-pilot'
        restore(receipt,clock)
    monkeypatch.setattr(supervisor.time,'sleep',wait)
    assert manager.wait_pilot() and calls==[False,True]
    assert load(manager.state_path)['pilot']['clips']==50


def test_after_restore_any_quota_reconciliation_is_a_strict_failure(setup,monkeypatch):
    config,_,path=setup
    monkeypatch.setattr(supervisor,'campaign_progress',lambda *a:(_ for _ in ()).throw(supervisor.CampaignQuotaReconciliation('transient not allowed after restore')))
    monkeypatch.setattr(supervisor.time,'sleep',lambda *a:pytest.fail('terminal mismatch should not be polled'))
    with pytest.raises(supervisor.CampaignQuotaReconciliation):
        supervisor.Supervisor(config,path).wait_pilot()


def test_only_old_passive_quota_observer_block_may_reenter_wait(setup,monkeypatch):
    config,_,path=setup
    manager=supervisor.Supervisor(config,path)
    manager.stop('campaign quota ledger disagrees with actual admitted receipts',blocked=True)
    monkeypatch.setattr(manager,'wait_pilot',lambda:False)
    assert manager.run()['status']=='stopped'
    assert manager.state['previous_observer_block']=='campaign quota ledger disagrees with actual admitted receipts'
    manager.stop('campaign quota ledger disagrees with actual admitted receipts',blocked=True)
    manager.state['invocations']=[{'status':'returned'}];manager.store()
    with pytest.raises(RuntimeError,match='supervisor blocked'):manager.run()
