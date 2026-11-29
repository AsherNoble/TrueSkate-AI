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
