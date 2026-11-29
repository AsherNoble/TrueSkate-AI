from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import migrate_recursive_physical_epoch as migration
import physical_profile_epoch as epoch
from collect_timed_pico_capture import load,save,file_hash
from supervise_recursive_bulk import campaign_progress
from trueskate_ai.collection.skateboards import PARKS,pilot_quotas,quotas
from trueskate_ai.control import pico_timed_path as timed
from test_recursive_cell_manifest_extension import established
from test_recursive_smoke_manifest_migration import fixture


def test_epoch_requires_positive_firmware_summary(tmp_path):
    path=tmp_path/'summary.json';save(path,{'qualified':False})
    with pytest.raises(ValueError,match='not positive'):
        epoch.qualification(path)


def test_retime_exact_only_unused_plans_and_append_each_unfinished_cell(established,monkeypatch):
    manifest,root,out,fresh,rows=established
    summary=out.parent/'summary.json';summary.touch()
    qualifier=dict(summary=str(summary),receiver=str(out.parent/'receiver'),stock_smoke_id='isolated',stock_seed=-1)
    monkeypatch.setattr(migration,'qualification',lambda *a,**kw:qualifier)
    monkeypatch.setattr(epoch,'qualification',lambda *a,**kw:qualifier)
    monkeypatch.setattr(migration,'other_pool',lambda *a:([],{'kind':'bulk-index','sha256':'fixture','count':0}))
    old_state=load(root/'campaign.json');old_manifest=manifest.read_bytes()
    paths=[]
    for slot,plan in zip((1,2),fresh):
        path=out.parent/f'extra-{slot}.json'
        save(path,dict(park=PARKS[0],skateboard=slot,recordings=[dict(id=plan.stem,plan=str(plan))]))
        paths.append(path)
    result=migration.migrate(manifest,root,out,out.parent/'5ms',summary,additional_path=paths)
    state=load(root/'campaign.json');source=load(out);descriptor=source['physical_epoch']
    assert manifest.read_bytes()==old_manifest
    assert state['recordings']==old_state['recordings'] and state['quota_progress']==old_state['quota_progress']
    assert state['retry_clean_faults']==old_state['retry_clean_faults']
    assert state['composite_smoke']['recordings']==old_state['composite_smoke']['recordings']
    old=[r for r in source['recordings'] if r['id'] in descriptor['historical_ids']]
    assert old==rows[:6]
    future=[r for r in source['recordings'] if r['id'] not in descriptor['historical_ids']]
    assert all(timed.physical_step(load(Path(r['plan'])),require_version=True)==5000 for r in future)
    assert {r['id']:r['skateboard'] for r in future if r['id'].startswith('asym')}=={fresh[0].stem:1,fresh[1].stem:2}
    assert campaign_progress(out,root,quotas(pilot_quotas()))['clips']==9
    assert migration.migrate(manifest,root,out,out.parent/'5ms',summary,additional_path=paths)==result
    changed=dict(state,retry_clean_faults=3)
    with pytest.raises(ValueError,match='fault cap'):epoch.validate_epoch(out,root,changed)
    path=Path(future[0]['plan']);path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='plan differs'):epoch.validate_epoch(out,root,state)


def test_epoch_preserves_old_faults_but_starts_new_qualified_counter(established,monkeypatch):
    manifest,root,out,fresh,rows=established
    summary=out.parent/'summary.json';summary.touch()
    qualifier=dict(summary=str(summary),receiver=str(out.parent/'receiver'),stock_smoke_id='isolated',stock_seed=-1)
    monkeypatch.setattr(migration,'qualification',lambda *a,**kw:qualifier)
    monkeypatch.setattr(epoch,'qualification',lambda *a,**kw:qualifier)
    monkeypatch.setattr(migration,'other_pool',lambda *a:([],{'kind':'bulk-index','sha256':'fixture','count':0}))
    state=load(root/'campaign.json');source=load(manifest)
    first=next(r for r in rows if r['skateboard']==1)
    extra=dict(first,id='old-extra',plan=str(fresh[0]))
    source['recordings'].insert(rows.index(first)+1,extra);save(manifest,source)
    state['manifest_sha256']=file_hash(manifest)
    state['composite_smoke']['manifest_sha256']=file_hash(manifest)
    save(root/state['composite_smoke']['audit_dir']/'proof.json',state['composite_smoke'])
    for row in (first,extra):
        folder=root/row['id']/'retry-recovery';folder.mkdir(parents=True)
        proof=folder/'proof.json';save(proof,dict(status='clean-failed-capture'))
        state['recordings'][row['id']]='failed capture; recovered clean; permanently withheld'
        state['capture_failures'][row['id']]=dict(proof_sha256=file_hash(proof))
    save(root/'campaign.json',state)
    assert campaign_progress(manifest,root,quotas(pilot_quotas()))['stop']=='consecutive hardware fault cap'
    extra_path=out.parent/'extras.json';save(extra_path,dict(park=PARKS[0],skateboard=1,
        recordings=[dict(id=fresh[1].stem,plan=str(fresh[1]))]))
    migration.migrate(manifest,root,out,out.parent/'5ms',summary,additional_path=extra_path)
    updated=load(root/'campaign.json')
    assert updated['capture_failures']==state['capture_failures'] and updated['retry_clean_faults']==2
    assert campaign_progress(out,root,quotas(pilot_quotas()))['stop'] is None
    (root/first['id']/'retry-recovery'/'proof.json').write_text('{}')
    with pytest.raises(ValueError,match='recovery proof changed'):
        epoch.validate_epoch(out,root,updated)


def test_receivers_are_not_mixed_across_physical_epochs(tmp_path):
    from run_timed_pico_campaign import matching_receivers
    captures=[tmp_path/'capture2',tmp_path/'capture5']
    receivers=[tmp_path/'receiver2',tmp_path/'receiver5']
    for folder,step in zip(captures+receivers,(2000,5000,2000,5000)):
        folder.mkdir();save(folder/'plan.json',dict(report_step_us=step,trajectory_version=timed.trajectory_version(step)))
    assert matching_receivers(captures[0],receivers)==[receivers[0]]
    assert matching_receivers(captures[1],receivers)==[receivers[1]]
    with pytest.raises(ValueError,match='receiver'):
        matching_receivers(captures[1],receivers[:1])


def test_qualification_must_bind_all_layouts_and_ordinary_stock_admission(tmp_path,monkeypatch):
    import prior_pilot_smoke as prior
    import assemble_timed_pico_corpus as assembly
    from xr2_timed_paths import export_game_labels as labels
    candidate='a'*64;original='b'*64
    filenames=('prepared','install_log','restore_log','restore_receipt','restore_clock')
    files={k:tmp_path/k for k in filenames}
    save(files['prepared'],dict(sha256=candidate,bytes=4096))
    files['install_log'].write_text('install verified '+candidate)
    files['restore_log'].write_text('VERIFIED')
    save(files['restore_receipt'],dict(restored=True))
    save(files['restore_clock'],dict(summary=dict(status='passed',received=8,armed=False)))
    receiver=tmp_path/'receiver';receiver.mkdir()
    raw=tmp_path/'raw';raw.mkdir()
    summary=tmp_path/'summary.json'
    save(summary,dict(qualified=True,report_step_us=5000,candidate_sha256=candidate,original_sha256=original,
        original_full_restore_verified=True,receiver=str(receiver),stock_smoke=str(raw),**{k:str(p) for k,p in files.items()}))
    save(raw/'admission.json',dict(schema='pico-timed-capture-admission-v1',status='admitted',id='isolated',
        episodes=[[0,120]],bundle_digest='c'*64))
    save(raw/'scene.json',dict(park=dict(park=PARKS[0]),skateboard=dict(id=0)))
    save(raw/'clock-evidence.json',dict(receiver=str(receiver)))
    save(raw/'receipts.json',{})
    save(raw/'labels.json',dict(contacts=[dict(track=0)]))
    profile=lambda g:dict(ok=True,direct_motion={str(i):{} for i in g},max_speed={str(i):.1 for i in g})
    all_profiles={g:profile(g) for g in epoch.LAYOUTS}
    monkeypatch.setattr(labels,'receiver_capabilities',lambda *a,**kw:all_profiles)
    monkeypatch.setattr(labels,'source_contacts',lambda *a:[dict(finger=i) for i in range(3)])
    monkeypatch.setattr(prior,'stock_capture',lambda *a:({},dict(seed=77)))
    monkeypatch.setattr(prior,'smoke_material',lambda *a,**kw:dict(raw_sha256={}))
    monkeypatch.setattr(epoch,'verify_plan',lambda *a:None)
    monkeypatch.setattr(assembly,'registered',lambda *a:dict(bundle_digest='c'*64))
    proof=epoch.qualification(summary)
    assert proof['delivered_tracks']==[0,1,2] and proof['supported_tracks']==[0]
    assert len(proof['receiver_profiles'])==6
    all_profiles.pop((0,1))
    with pytest.raises(ValueError,match='six calibrated'):epoch.qualification(summary)
    all_profiles[(0,1)]=profile((0,1))
    save(raw/'admission.json',dict(schema='pico-timed-capture-admission-v1',status='withheld',id='isolated',episodes=[]))
    with pytest.raises(ValueError,match='no actual ordinary independently admitted'):epoch.qualification(summary)


def test_same_epoch_spare_extensions_preserve_all_old_sources_and_faults(established,monkeypatch):
    import extend_recursive_cell_manifest as extension
    manifest,root,out,fresh,rows=established
    summary=out.parent/'summary.json';summary.touch()
    qualifier=dict(summary=str(summary),receiver=str(out.parent/'receiver'),stock_smoke_id='isolated',stock_seed=-1)
    monkeypatch.setattr(migration,'qualification',lambda *a,**kw:qualifier)
    monkeypatch.setattr(epoch,'qualification',lambda *a,**kw:qualifier)
    monkeypatch.setattr(migration,'other_pool',lambda *a:([],{'kind':'bulk-index','sha256':'fixture','count':0}))
    migration.migrate(manifest,root,out,out.parent/'5ms',summary)
    initial=load(root/'campaign.json');initial_manifest=out.read_bytes()
    # One failed attempt in the new 5ms epoch remains physically counted.
    first=next(r for r in load(out)['recordings'] if r['skateboard']==1)
    recovery=root/first['id']/'retry-recovery';recovery.mkdir(parents=True)
    proof=recovery/'proof.json';save(proof,dict(status='clean-failed-capture'))
    initial['recordings'][first['id']]='failed capture; recovered clean; permanently withheld'
    initial['capture_failures'][first['id']]=dict(proof_sha256=file_hash(proof))
    save(root/'campaign.json',initial)
    last=out
    for i,p in enumerate(fresh):
        path=out.parent/f'new-5ms-{i}.json';save(path,migration.retimed_plan(p))
        next_version=out.parent/f'pilot-v{3+i}.json'
        row=extension.extend(last,root,next_version,PARKS[0],1,plans=[path])
        state=load(root/'campaign.json');new=load(next_version)
        previous=load(last)
        assert [x for x in new['recordings'] if x['id']!=path.stem]==previous['recordings']
        assert new['physical_epoch']==previous['physical_epoch']
        assert state['capture_failures']==initial['capture_failures'] and state['retry_clean_faults']==2
        assert state['quota_progress']==initial['quota_progress']
        assert state['physical_epoch']['qualification']==initial['physical_epoch']['qualification']
        assert state['physical_epoch']['descriptor']==initial['physical_epoch']['descriptor']
        assert len(state['physical_epoch']['extensions'])==i+1
        assert epoch.validate_epoch(next_version,root,state)==state['physical_epoch']
        assert campaign_progress(next_version,root,quotas(pilot_quotas()))['clips']==9
        assert extension.extend(last,root,next_version,PARKS[0],1,plans=[path])==row
        last=next_version
    assert out.read_bytes()==initial_manifest
    state=load(root/'campaign.json')
    # The earlier 5ms failure is not reset by source-only extension.
    failed_new=next(r for r in load(last)['recordings'] if r['id']=='new-5ms-0')
    recovery=root/failed_new['id']/'retry-recovery';recovery.mkdir(parents=True)
    proof2=recovery/'proof.json';save(proof2,dict(status='clean-failed-capture'))
    state['recordings'][failed_new['id']]='failed capture; recovered clean; permanently withheld'
    state['capture_failures'][failed_new['id']]=dict(proof_sha256=file_hash(proof2))
    save(root/'campaign.json',state)
    assert campaign_progress(last,root,quotas(pilot_quotas()))['stop']=='consecutive hardware fault cap'
    changed=dict(state,capture_failures={})
    with pytest.raises(ValueError,match='cannot erase prior hardware faults'):
        epoch.validate_epoch(last,root,changed)
    old_audit=root/state['physical_epoch']['extensions'][0]['audit_dir']
    (old_audit/'manifest-before.json').write_bytes(b'{}')
    with pytest.raises(ValueError,match='retained audit differs'):
        epoch.validate_epoch(last,root,state)
