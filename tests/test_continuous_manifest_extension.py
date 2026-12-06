from collections import deque
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import extend_recursive_continuous_manifest as continuous
import migrate_recursive_physical_epoch as migration
import physical_profile_epoch as epoch
from collect_timed_pico_capture import load,save,file_hash
from trueskate_ai.collection.skateboards import PARKS,pilot_quotas,quotas
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed
from compact_timed_pico_plan import compact_plan
from supervise_recursive_bulk import campaign_progress
from test_recursive_cell_manifest_extension import established
from test_recursive_smoke_manifest_migration import fixture


def test_allocates_fresh_splits_across_cells_without_reordering_old_rows():
    cells=[('A',0),('A',1),('B',0)]
    old=[dict(id='r0',park='A',skateboard=0,plan='p0'),dict(id='r1',park='A',skateboard=0,plan='p1'),
         dict(id='r2',park='A',skateboard=1,plan='p2'),dict(id='r3',park='B',skateboard=0,plan='p3')]
    pool={s:deque(dict(id=s+str(i),plan='p') for i in range(size)) for s,size in (('train',4),('validation',2),('test',2))}
    assigned=continuous.allocate(pool,cells)
    assert sorted(map(len,assigned.values()))==[2,3,3]
    new,receipt=continuous.insert_continuous(old,{'r0','r1'},assigned)
    assert [r for r in new if r['id'].startswith('r')]==old
    assert receipt[0]['before_index']==receipt[1]['before_index']==2
    assert [r['id'] for r in new[2:5]]==[r['id'] for r in assigned[('A',0)]]
    assert [r['id'] for r in new[5:8]]==[r['id'] for r in assigned[('A',1)]]


@pytest.mark.parametrize('promote',[False,True])
def test_continuous_extension_keeps_epoch_and_prior_receipts(established,monkeypatch,promote):
    manifest,root,out,fresh,rows=established
    summary=out.parent/'summary.json';summary.touch()
    qualifier=dict(summary=str(summary),receiver=str(out.parent/'receiver'),stock_smoke_id='isolated',stock_seed=-1)
    monkeypatch.setattr(migration,'qualification',lambda *a,**kw:qualifier)
    monkeypatch.setattr(epoch,'qualification',lambda *a,**kw:qualifier)
    monkeypatch.setattr(migration,'other_pool',lambda *a:([],{'kind':'bulk-index','sha256':'fixture','count':0}))
    migration.migrate(manifest,root,out,out.parent/'5ms',summary)
    initial=load(root/'campaign.json');initial_manifest=load(out)
    # Use the standard synthetic established pilot fixture as a compact test
    # of the identical multi-cell transaction; production CLI requires bulk.
    actual_quota=pilot_quotas()
    monkeypatch.setattr(continuous,'pilot_quotas',lambda:[dict(park=PARKS[0],skateboard=0,clips=1)])
    monkeypatch.setattr(continuous,'targets',lambda phase:actual_quota)
    monkeypatch.setattr(continuous,'other_pool',lambda *a:([],{'kind':'pilot-fixture','sha256':'fixture','count':0}))
    smoke=dict(raw=str(out.parent/'smoke'),receiver=qualifier['receiver'],id='isolated-continuous',seed=-2,episodes=[[0,120]],material={},admission_sha256='a'*64,park=PARKS[0],skateboard=1)
    monkeypatch.setattr(continuous,'smoke_evidence',lambda raw,*a,**kw:dict(smoke,raw=str(raw)))
    index=out.parent/'index.json';pool={s:[] for s in ('train','validation','test')}
    original=load(fresh[0].parent/'new-source-0.json')
    for i,split in enumerate((*pool,'train') if promote else pool):
        plan=original.copy();plan['seed']=11000+i;plan['split']=split
        # Reassign synthetic source provenance to separate families/videos/recording IDs.
        plan['sequences']=[dict(r,split=split,seed_family=f'{split}-{r.get("seed_family","")}',
            video_sha256=(str(i+4)*64),source_recording=f'{split}-{r.get("source_recording","")}')
            if r['origin']=='human-derived' else r for r in plan['sequences']]
        compact=compact_plan(plan,profile=sched.CONTINUOUS_PROFILE)
        value=timed.retime_plan(compact,5000)
        path=out.parent/f'new-cont-{i}.json';save(path,value)
        pool[split].append(dict(id=path.stem,plan=str(path),seed=value['seed'],split=split,sha256=file_hash(path)))
    save(index,dict(bulk=pool))
    if promote:
        import shutil
        first=pool['train'][0]
        smoke.update(id=first['id'],seed=first['seed'])
        folder=Path(smoke['raw']);shutil.copytree(root/rows[0]['id'],folder)
        shutil.copyfile(first['plan'],folder/'plan.json')
        admission=load(folder/'admission.json');admission.update(id=first['id'],episodes=smoke['episodes'])
        save(folder/'admission.json',admission);smoke['admission_sha256']=file_hash(folder/'admission.json')
    new=out.parent/'priority.json'
    receipt=continuous.extend(out,root,new,index,Path(smoke['raw']),admit_smoke=promote)
    state=load(root/'campaign.json');actual=load(new)
    assert state['physical_epoch']['descriptor']==initial['physical_epoch']['descriptor']
    assert state['physical_epoch']['qualification']==initial['physical_epoch']['qualification']
    if promote:
        assert state['recordings']==dict(initial['recordings'],**{smoke['id']:'admitted'})
        assert sum(q['clips'] for q in state['quota_progress'])==10
        assert (Path(smoke['raw'])/'native.mp4').read_bytes()==(root/smoke['id']/'native.mp4').read_bytes()
        assert receipt['promoted_smoke']['clips']==1
    else:assert state['recordings']==initial['recordings'] and state['quota_progress']==initial['quota_progress']
    assert state['continuous_clips_per_recording']==12 and state['retry_clean_faults']==initial['retry_clean_faults']
    ids=set(receipt['new_ids']);assert len(ids)==3+promote
    assert [r for r in actual['recordings'] if r['id'] not in ids]==initial_manifest['recordings']
    assert actual['quotas']==initial_manifest['quotas']
    assert epoch.validate_epoch(new,root,state)==state['physical_epoch']
    assert campaign_progress(new,root,quotas(actual_quota))['clips']==9+promote
    assert continuous.extend(out,root,new,index,Path(smoke['raw']),admit_smoke=promote)==receipt
    changed=dict(state,continuous_clips_per_recording=8)
    with pytest.raises(ValueError,match='established clip cap'):epoch.validate_epoch(new,root,changed)
