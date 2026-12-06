from pathlib import Path
from types import SimpleNamespace
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import qualify_composite_pilot_smoke as composite
import prior_pilot_smoke as prior
import run_timed_pico_campaign as campaign
import supervise_recursive_bulk as supervisor
from collect_timed_pico_capture import file_hash,load,save
from trueskate_ai.collection.skateboards import PARKS,SLOTS,pilot_quotas,quotas
from trueskate_ai.control import pico_timed_path as timed


@pytest.fixture
def source(tmp_path,monkeypatch):
    root=tmp_path/'pilot';root.mkdir();manifest=tmp_path/'pilot.json'
    source=tmp_path/'source.json';save(source,dict(trajectory_version=timed.VERSION))
    rows=[dict(id=n,park=PARKS[0],skateboard=0,plan=str(source)) for n in ('earlier','short','long')]
    rows += [dict(id=f'next-{slot}',park=PARKS[0],skateboard=slot,plan=str(source)) for slot in SLOTS[1:]]
    save(manifest,dict(schema='pico-timed-capture-campaign-v1',quotas=pilot_quotas(),recordings=rows))
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'smoke_source_binding',lambda folder:{'raw':folder.name})
    episodes={'earlier':[[0,120],[120,120],[240,120]],'short':[[0,300],[300,120],[420,120],[540,300]],
              'long':[[0,600],[600,120],[720,120]]}
    incomplete={};records={}
    for rid,chosen in episodes.items():
        folder=root/rid;folder.mkdir()
        save(folder/'capture.json',dict(status='captured',frame_witness_source='game-display-cadence',touch_anchors=True,trajectory_version=timed.VERSION))
        save(folder/'plan.json',dict(trajectory_version=timed.VERSION))
        save(folder/'native_pts.json',[]);save(folder/'labels.json',dict(eligible=chosen))
        (folder/'receipts.json').write_bytes(b'receipts');save(folder/'clock-evidence.json',dict(status='passed',video_sha256='a'*64))
        incomplete[rid]=dict(source_sha256={'raw':rid},eligible_episodes=chosen,eligibility_profile='repeat-short-v1')
        records[rid]='independently evaluated; awaiting three-length smoke'
    save(root/'campaign.json',dict(manifest_sha256=file_hash(manifest),recordings=records,incomplete_smoke=incomplete,
                                  smoke_attempts_cap=6,clips_per_recording=4))
    monkeypatch.setattr(campaign,'choose_episodes',lambda pts,labels,*,smoke,remaining,**kw:labels['eligible'][:remaining])
    monkeypatch.setattr(prior,'smoke_material',lambda folder,entry,admission:dict(receipt=file_hash(folder/'admission.json'),profile=entry['id']))
    registered=[]
    def register(folder,entry,*,smoke,remaining,**opts):
        assert not smoke
        registered.append((entry['id'],remaining))
        result=dict(schema='pico-timed-capture-admission-v1',status='admitted',id=entry['id'],
                    episodes=episodes[entry['id']][:remaining],video_sha256='a'*64,
                    receipts_sha256=file_hash(folder/'receipts.json'),clock_evidence_sha256=file_hash(folder/'clock-evidence.json'),
                    labels_sha256=file_hash(folder/'labels.json'),bundle_digest='b'*64)
        path=folder/'admission.json'
        if path.exists():assert load(path)==result
        else:save(path,result)
        return result
    monkeypatch.setattr(campaign,'register',register)
    return manifest,root,registered


def test_composite_registers_long_first_and_counts_only_actual_admission_receipts(source):
    manifest,root,calls=source
    before=(root/'campaign.json').read_bytes()
    proof=composite.qualify(manifest,root,['long','short'])
    assert calls==[('long',9),('short',6)] and proof['clips']==7 and proof['episode_lengths']==[120,300,600]
    state=load(root/'campaign.json');assert state['quota_progress'][0]['clips']==7
    assert state['recordings']['long']=='admitted' and state['recordings']['short']=='admitted'
    assert (root/'composite-smoke'/'ledger-before.json').read_bytes()==before
    assert composite.validate_composite(manifest,root,proof)==proof
    assert supervisor.campaign_progress(manifest,root,quotas(pilot_quotas()))['smoke'] is True
    assert composite.qualify(manifest,root,['long','short'])==proof and len(calls)==2


def test_composite_does_not_claim_candidates_or_a_wrong_length_order(source):
    manifest,root,calls=source
    with pytest.raises(ValueError,match='long-first'):
        composite.qualify(manifest,root,['short','long'])
    assert calls==[] and not (root/'long'/'admission.json').exists()
    with pytest.raises(ValueError,match='distinct incomplete'):
        composite.qualify(manifest,root,['long','long'])


def test_composite_precounts_long_before_earlier_deferred_promotion(source,monkeypatch):
    manifest,root,calls=source
    composite.qualify(manifest,root,['long','short'])
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:pytest.fail('no new motion during offline admission'))
    campaign.run(SimpleNamespace(manifest=manifest,out=root,minutes=10,max_captures=1,admission_only=True))
    assert calls==[('long',9),('short',6),('earlier',2)]
    state=load(root/'campaign.json');assert state['quota_progress'][0]['clips']==9
    assert state['recordings']['earlier']=='admitted'
    assert 600 in {n for _,n in load(root/'long'/'admission.json')['episodes']}
    campaign.run(SimpleNamespace(manifest=manifest,out=root,minutes=10,max_captures=1,admission_only=True))
    assert calls[-1]==('earlier',2)


def test_tampered_actual_composite_registration_rejected(source):
    manifest,root,calls=source
    proof=composite.qualify(manifest,root,['long','short'])
    admission=root/'long'/'admission.json';row=load(admission);row['episodes'][0][1]=300;save(admission,row)
    with pytest.raises(ValueError,match='registration or source bytes changed'):
        composite.validate_composite(manifest,root,proof)


def test_interrupted_unpacked_composite_can_explicitly_upgrade_pixel_transform(source,monkeypatch):
    manifest,root,calls=source
    register=campaign.register
    monkeypatch.setattr(campaign,'register',lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('interrupted before immutable pack')))
    with pytest.raises(RuntimeError,match='interrupted'):
        composite.qualify(manifest,root,['long','short'])
    audit=root/'composite-smoke';before=(audit/'intent.json').read_bytes();forwarded=[]
    def new_register(*args,**kw):
        forwarded.append(kw);return register(*args,**kw)
    monkeypatch.setattr(campaign,'register',new_register)
    result=composite.qualify(manifest,root,['long','short'],selected_only_pack=True,frame_transform='pyav-area-rgb24-128x288-v1')
    assert result['clips']==7 and all(k['selected_only_pack'] and k['frame_transform']=='pyav-area-rgb24-128x288-v1' for k in forwarded)
    old,=audit.glob('intent-prior-*.json');assert old.read_bytes()==before
    assert load(root/'campaign.json')['selected_only_pack'] is True
