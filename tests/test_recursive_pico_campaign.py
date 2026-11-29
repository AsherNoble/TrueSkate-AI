from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from build_recursive_pico_campaign import build
from trueskate_ai.collection.skateboards import PARKS,SLOTS,quotas


def test_pilot_and_remaining_bulk_form_exact_600_clips_with_unique_plans():
    n=0
    index={}
    for phase,counts in [('pilot',(24,6,6)),('bulk',(240,60,60))]:
        index[phase]={}
        for split,count in zip(('train','validation','test'),counts):
            rows=[]
            for _ in range(count):
                n+=1
                rows.append(dict(id=f'r{n}',seed=n,split=split,plan=f'/p/r{n}.json'))
            index[phase][split]=rows
    inputs={p:dict(park_reference=f'/park/{i}.png',display_cadence_qualification=f'/raw/{i}')
            for i,p in enumerate(PARKS)}
    pilot=build(index,inputs,'pilot',Path('/plans'),validate=False)
    bulk=build(index,inputs,'bulk',Path('/plans'),validate=False)
    assert len(pilot['recordings'])==36 and len(bulk['recordings'])==360
    assert sum(quotas(pilot['quotas']).values())==50
    total=Counter(quotas(pilot['quotas']))+Counter(quotas(bulk['quotas']))
    assert total==Counter({(p,s):20 for p in PARKS for s in SLOTS})
    assert {r['id'] for r in pilot['recordings']}.isdisjoint(r['id'] for r in bulk['recordings'])
    assert {r['park'] for r in pilot['recordings']}=={'Skatepark: Inbound'}
    broad=build(index,inputs,'broad',Path('/plans'),validate=False)
    finish=build(index,inputs,'finish',Path('/plans'),validate=False)
    assert sum(quotas(broad['quotas']).values())==240
    assert sum(quotas(finish['quotas']).values())==310
    assert Counter(quotas(broad['quotas']))+Counter(quotas(finish['quotas']))==Counter(quotas(bulk['quotas']))
    assert {r['id'] for r in broad['recordings']}.isdisjoint(r['id'] for r in finish['recordings'])
    assert {r['id'] for r in broad['recordings']+finish['recordings']}=={r['id'] for r in bulk['recordings']}
    for row in pilot['recordings']+bulk['recordings']:
        assert row['display_cadence_qualification']==inputs[row['park']]['display_cadence_qualification']
        assert Path(row['plan']).parent==Path('/plans')
