from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import reanalyze_withheld_pico_capture as post
import reanalyze_recursive_smoke as reanalysis
import run_timed_pico_campaign as campaign
from collect_timed_pico_capture import file_hash,load,save
from trueskate_ai.collection.skateboards import PARKS
from trueskate_ai.control import pico_timed_path as timed
from xr2_timed_paths.frame_witness import cadence
from test_recursive_smoke_reanalysis import setup


@pytest.fixture
def withheld(setup,monkeypatch):
    manifest,root,raw,options=setup
    row=load(manifest)['recordings'][0]
    monkeypatch.setattr(post,'read_campaign',lambda _: [row])
    monkeypatch.setattr(post,'campaign_progress',lambda *a:dict(smoke=True,stop=None))
    save(raw/'capture.json',dict(status='captured',frame_witness_source='game-display-cadence',touch_anchors=True,trajectory_version=timed.VERSION))
    save(raw/'plan.json',dict(trajectory_version=timed.VERSION))
    old=load(raw/'clock-evidence.json');old['status']='withheld';save(raw/'clock-evidence.json',old)
    (raw/'labels.json').unlink()
    state=load(root/'campaign.json');state.pop('incomplete_smoke');state['recordings']={'older':'admitted','r0':'withheld independent timing evidence'}
    state['quota_progress']=[dict(park=PARKS[0],skateboard=0,clips=6)];state['repeat_short_windows']=True
    save(root/'campaign.json',state)
    def compute(stage,*a):
        assert load(stage/cadence.MANIFEST)['alignment_profile']==cadence.ABSOLUTE_BOOKENDS_PROFILE
        return dict(old,status='passed',updated=True),dict(eligible=[[0,600],[600,120]],full=False)
    monkeypatch.setattr(reanalysis.export,'compute',compute)
    return manifest,root,raw


def test_post_smoke_positive_reanalysis_preserves_other_admissions_and_counts_only_on_resume(withheld):
    manifest,root,raw=withheld
    old=(raw/'clock-evidence.json').read_bytes();before=reanalysis.physical_fingerprint(raw);ledger=(root/'campaign.json').read_bytes()
    result,=post.reanalyze(manifest,root,cadence.ABSOLUTE_BOOKENDS_PROFILE,['r0'])
    assert result['eligible']==2 and reanalysis.physical_fingerprint(raw)==before
    state=load(root/'campaign.json');saved=state['post_smoke_reanalyses']['r0']
    assert state['recordings']=={'older':'admitted','r0':post.READY}
    assert state['quota_progress'][0]['clips']==6  # no preemptive admission
    assert saved['max_eligible_clips']==2 and not (raw/'admission.json').exists()
    audit=root/saved['audit_dir'];assert (audit/'before'/'clock-evidence.json').read_bytes()==old
    assert (audit/'before'/'campaign.json').read_bytes()==ledger and not (audit/'before'/'labels.json').exists()
    assert post.validate_post_reanalysis(root,'r0',saved)==saved


def test_post_smoke_reanalysis_does_not_claim_existing_pending_reservation(withheld,monkeypatch):
    manifest,root,raw=withheld
    state=load(root/'campaign.json');state['pending_exports']=[dict(id='later',park=PARKS[0],skateboard=0,reserved_clips=2)];save(root/'campaign.json',state)
    monkeypatch.setattr(post,'qualify_candidate',lambda *a:pytest.fail('no quota left, no analysis'))
    result,=post.reanalyze(manifest,root,cadence.ABSOLUTE_BOOKENDS_PROFILE,['r0'])
    assert result['status']=='unchanged' and 'reserved' in result['reason']
    assert load(raw/'clock-evidence.json')['status']=='withheld'


def test_post_smoke_reanalysis_cap_cannot_crowd_later_immutable_admission(tmp_path,monkeypatch):
    root=tmp_path/'runs';root.mkdir();manifest=tmp_path/'manifest.json'
    rows=[dict(id=rid,park=PARKS[0],skateboard=0) for rid in ('smoke','old-withheld','later')]
    save(manifest,dict(quotas=[dict(park=PARKS[0],skateboard=0,clips=8)],recordings=rows))
    for row in rows:
        folder=root/row['id'];folder.mkdir();save(folder/'capture.json',dict(status='captured'))
    state=dict(manifest_sha256=file_hash(manifest),recordings={'smoke':'admitted','later':'admitted','old-withheld':post.READY},
        post_smoke_reanalyses={'old-withheld':dict(max_eligible_clips=2,eligibility_profile='repeat-short-v1')},clips_per_recording=4)
    save(root/'campaign.json',state)
    monkeypatch.setattr(campaign,'read_campaign',lambda _:rows)
    monkeypatch.setattr(campaign,'export_pending',lambda *a:True)
    monkeypatch.setattr(post,'validate_post_reanalysis',lambda *a:True)
    monkeypatch.setattr(campaign.subprocess,'run',lambda *a,**kw:pytest.fail('offline admission actuated'))
    calls=[]
    def register(folder,entry,*,smoke,remaining,**kw):
        calls.append((entry['id'],smoke,remaining))
        if entry['id']=='old-withheld':assert remaining==2 and kw['repeat_short_windows']
        n=2 if entry['id']=='old-withheld' else 3
        return dict(status='admitted',episodes=[[120*i,120] for i in range(n)])
    monkeypatch.setattr(campaign,'register',register)
    campaign.run(SimpleNamespace(manifest=manifest,out=root,minutes=10,max_captures=1,admission_only=True))
    assert calls==[('smoke',True,8),('old-withheld',False,2),('later',False,3)]
    assert load(root/'campaign.json')['quota_progress'][0]['clips']==8
