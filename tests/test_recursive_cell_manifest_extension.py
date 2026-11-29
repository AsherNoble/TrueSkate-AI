from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import extend_recursive_cell_manifest as extension
import prior_pilot_smoke as prior
import qualify_composite_pilot_smoke as composite
from collect_timed_pico_capture import file_hash,load,save
from extend_recursive_smoke_manifest import sha
from run_timed_pico_campaign import smoke_source_binding
from supervise_recursive_bulk import campaign_progress
from trueskate_ai.collection.skateboards import PARKS,pilot_quotas,quotas
from trueskate_ai.control import pico_timed_path as timed
from test_recursive_smoke_manifest_migration import fixture


@pytest.fixture
def established(fixture,monkeypatch):
    manifest,root,out,fresh,rows=fixture
    state=load(root/'campaign.json')
    monkeypatch.setattr(prior,'smoke_material',lambda folder,entry,admission:dict(receipt=file_hash(folder/'admission.json'),profile='exact'))
    first=[r['id'] for r in rows[:3]]
    items=[]
    for i,rid in enumerate(first):
        folder=root/rid;clock=load(folder/'clock-evidence.json');clock['status']='passed';save(folder/'clock-evidence.json',clock)
        save(folder/'labels.json',dict(positive=True));episodes=([[0,600],[600,120],[720,120]] if i==0 else [[0,300],[300,120],[420,120]] if i==1 else [[0,120],[120,120],[240,120]])
        receipt=dict(schema='pico-timed-capture-admission-v1',status='admitted',id=rid,episodes=episodes,
            video_sha256=clock['video_sha256'],receipts_sha256=clock['receipts_sha256'],clock_evidence_sha256=file_hash(folder/'clock-evidence.json'),
            labels_sha256=file_hash(folder/'labels.json'),bundle_digest='b'*64)
        save(folder/'admission.json',receipt)
        state['recordings'][rid]='admitted';state['incomplete_smoke'][rid]['source_sha256']=smoke_source_binding(folder)
        if i<2:items.append(dict(id=rid,episodes=episodes,admission_sha256=file_hash(folder/'admission.json'),material=prior.smoke_material(folder,rows[i],receipt)))
    state['recordings'][rows[3]['id']]='incomplete smoke; quality evidence only'
    for row in rows[4:6]:state['recordings'][row['id']]='quota filled'
    state['quota_progress']=[dict(park=p,skateboard=s,clips=9 if s==0 else 0) for p,s in quotas(pilot_quotas())]
    audit=root/'composite-smoke';audit.mkdir();before=(root/'campaign.json').read_bytes();(audit/'ledger-before.json').write_bytes(before)
    proof=dict(schema=composite.SCHEMA,manifest_sha256=file_hash(manifest),condition=dict(park=PARKS[0],skateboard=0),
        report_step_us=2000,trajectory_version=timed.VERSION,frame_witness_source='game-display-cadence',episode_lengths=[120,300,600],
        clips=6,recordings=items,audit_dir='composite-smoke',ledger_before_sha256=sha(before))
    save(audit/'proof.json',proof);state['composite_smoke']=proof;save(root/'campaign.json',state)
    monkeypatch.setattr(extension,'other_pool',lambda *a:([],{'kind':'bulk-index','sha256':'fixture','count':0}))
    return manifest,root,out,fresh,rows


def extend(source,slot=1):
    manifest,root,out,fresh,_=source
    return extension.extend(manifest,root,out,PARKS[0],slot,plans=fresh)


def test_cell_extension_appends_after_old_block_and_rebinds_same_composite_receipts(established):
    manifest,root,out,fresh,rows=established
    before=(root/'campaign.json').read_bytes();old_state=load(root/'campaign.json');old_manifest=manifest.read_bytes()
    result=extend(established);new=load(out);new_state=load(root/'campaign.json')
    index=max(i for i,row in enumerate(rows) if row['skateboard']==1)+1
    ids=[r.stem for r in fresh]
    assert [r['id'] for r in new['recordings']]==[r['id'] for r in rows[:index]]+ids+[r['id'] for r in rows[index:]]
    assert [r for r in new['recordings'] if r['id'] not in ids]==rows and new['quotas']==load(manifest)['quotas']
    assert new_state['recordings']==old_state['recordings'] and new_state['quota_progress']==old_state['quota_progress']
    assert new_state['retry_clean_faults']==old_state['retry_clean_faults'] and new_state['smoke_attempts_cap']==old_state['smoke_attempts_cap']
    assert new_state['composite_smoke']['recordings']==old_state['composite_smoke']['recordings']
    assert new_state['composite_smoke']['manifest_sha256']==file_hash(out)
    assert composite.validate_composite(out,root,new_state['composite_smoke'])==new_state['composite_smoke']
    assert campaign_progress(out,root,quotas(pilot_quotas()))['clips']==9
    audit=root/result['audit_dir'];assert (audit/'campaign-before.json').read_bytes()==before
    assert (audit/'manifest-before.json').read_bytes()==old_manifest and manifest.read_bytes()==old_manifest
    assert load(audit/'migration.json')['status']=='committed'
    assert extend(established)==result


def test_cell_extension_refuses_ambiguous_raw_and_wrong_current_cell(established):
    manifest,root,out,fresh,rows=established
    with pytest.raises(ValueError,match='current unfinished'):
        extend(established,slot=2)
    current=next(r for r in rows if r['skateboard']==1)
    (root/current['id']).mkdir();save(root/current['id']/'start-intent.json',{})
    with pytest.raises(ValueError,match='not independently finalized'):
        extend(established)
    assert not out.exists()


def test_cell_extension_checks_fresh_ids_against_other_campaign_pool(established,monkeypatch):
    manifest,root,out,fresh,rows=established
    monkeypatch.setattr(extension,'other_pool',lambda *a:([dict(id=fresh[0].stem,plan=str(fresh[0]))],{'kind':'bulk-index'}))
    with pytest.raises(ValueError,match='duplicate source ID'):
        extend(established)
    assert not out.exists()


def test_bulk_carry_rebinding_changes_only_new_manifest_and_fresh_plan_hashes(tmp_path,monkeypatch):
    from copy import deepcopy
    old_manifest=tmp_path/'old';new_manifest=tmp_path/'new';old_manifest.write_text('old');new_manifest.write_text('new')
    old=dict(schema='prior',pilot_manifest='pilot',pilot_root='pilot-root',smoke_kind='composite',
             composite_smoke={'exact':'unchanged'},bulk_manifest_sha256=file_hash(old_manifest),bulk_plan_sha256={'a':'1'})
    state={'prior_pilot_smoke':old};updated=deepcopy(state)
    monkeypatch.setattr(prior,'validate_binding',lambda *a:old)
    new=dict(old,bulk_manifest_sha256=file_hash(new_manifest),bulk_plan_sha256={'a':'1','b':'2'})
    monkeypatch.setattr(prior,'make_binding',lambda *a,**kw:new)
    result=extension.rebind_carry(old_manifest,new_manifest,state,updated)
    assert updated['prior_pilot_smoke']==new and result['before_sha256']!=result['after_sha256']
    monkeypatch.setattr(prior,'make_binding',lambda *a,**kw:dict(new,composite_smoke={'changed':True}))
    with pytest.raises(ValueError,match='prior completed pilot'):
        extension.rebind_carry(old_manifest,new_manifest,state,deepcopy(state))
