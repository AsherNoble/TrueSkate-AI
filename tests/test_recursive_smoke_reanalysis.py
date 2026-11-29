import json
from pathlib import Path
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import reanalyze_recursive_smoke as reanalysis
from collect_timed_pico_capture import file_hash,load,save
from run_timed_pico_campaign import InsufficientSmokeCoverage,smoke_source_binding
from trueskate_ai.collection.skateboards import PARKS
from xr2_timed_paths.frame_witness import cadence


@pytest.fixture
def setup(tmp_path,monkeypatch):
    root=tmp_path/'campaign';root.mkdir();raw=root/'r0';raw.mkdir()
    receiver=root/'receiver';receiver.mkdir()
    reference=tmp_path/'park.png';reference.write_bytes(b'park')
    manifest=tmp_path/'pilot.json'
    row=dict(id='r0',park=PARKS[0],skateboard=0,plan='original.json',park_reference=str(reference))
    save(manifest,dict(quotas=[dict(park=PARKS[0],skateboard=0,clips=8)],recordings=[row]))
    monkeypatch.setattr(reanalysis,'read_campaign',lambda _: [row])
    uid=str(uuid.uuid4());(raw/'native.mp4').write_bytes(b'raw movie');(raw/'receipts.json').write_bytes(b'raw receipts')
    save(raw/'capture.json',dict(status='captured'));save(raw/'cleanup.json',dict(remaining_uuids=[]))
    save(raw/'recording.json',dict(uuid=uid));save(raw/'export.json',dict(uuid=uid,bytes=9,sha256=file_hash(raw/'native.mp4')))
    save(raw/'plan.json',{});save(raw/'native_pts.json',[0.,.1]);save(raw/cadence.MANIFEST,dict(schema='old-profile'))
    for stage in ('preflight','postflight'):save(raw/f'clock-{stage}.json',dict(summary=dict(status='passed')))
    saved_proof=dict(status='passed',receiver='../receiver',max_time_us=5000,max_position_error=.02,
                     video_sha256=file_hash(raw/'native.mp4'),receipts_sha256=file_hash(raw/'receipts.json'))
    save(raw/'clock-evidence.json',saved_proof);save(raw/'labels.json',dict(eligible=[[10,120]]))
    state=dict(manifest_sha256=file_hash(manifest),recordings={'r0':'independently evaluated; awaiting three-length smoke'},
        incomplete_smoke={'r0':dict(source_sha256=smoke_source_binding(raw),eligible_episodes=[[10,120]],reason='no complete smoke')},
        smoke_attempts_cap=6,clips_per_recording=4)
    save(root/'campaign.json',state)
    options={'eligible':[[10,300],[400,120]],'full':False}
    def compute(stage,receiver,max_time_us,max_xy,additional):
        assert stage!=raw and stage.parent==root and receiver==root/'receiver'
        assert load(stage/cadence.MANIFEST)['alignment_profile']==cadence.ABSOLUTE_PROFILE
        assert file_hash(stage/'native.mp4')==file_hash(raw/'native.mp4')
        return dict(saved_proof,reanalysed=True),dict(eligible=options['eligible'],full=options['full'])
    def episodes(pts,labels,*,smoke,**kwargs):
        if smoke:
            if not labels.get('full'): raise InsufficientSmokeCoverage('not enough')
            return [[0,120],[120,300],[420,600]]
        return labels['eligible']
    monkeypatch.setattr(reanalysis.export,'compute',compute)
    monkeypatch.setattr(reanalysis,'choose_episodes',episodes)
    return manifest,root,raw,options


def run(setup):
    manifest,root,*_=setup
    return reanalysis.reanalyze(manifest,root,cadence.ABSOLUTE_PROFILE)


def test_positive_reanalysis_archives_original_bytes_and_updates_bound_partial_only(setup):
    manifest,root,raw,_=setup
    before=reanalysis.snapshot(raw);physical=reanalysis.physical_fingerprint(raw);ledger=(root/'campaign.json').read_bytes()
    row,=run(setup)
    assert row['status']=='reanalysed' and row['new_eligible']==2 and not row['reconsidered_smoke']
    assert reanalysis.physical_fingerprint(raw)==physical
    state=load(root/'campaign.json')
    assert state['incomplete_smoke']['r0']['eligible_episodes']==[[10,300],[400,120]]
    assert state['incomplete_smoke']['r0']['source_sha256']==smoke_source_binding(raw)
    assert state['recordings']['r0']!='admitted' and state['smoke_attempts_cap']==6
    audit=root/row['audit']
    for name,data in before.items():assert (audit/'before'/name).read_bytes()==data
    assert (audit/'before'/'campaign.json').read_bytes()==ledger
    assert (audit/'after'/'campaign.json').read_bytes()==(root/'campaign.json').read_bytes()
    assert load(audit/'reanalysis.json')['status']=='committed'
    assert run(setup)[0]['status']=='unchanged'


def test_reanalysis_does_not_publish_equal_count_or_touch_existing_receipts(setup):
    manifest,root,raw,options=setup
    options['eligible']=[[20,300]]  # longer but same count: no replacement
    before=reanalysis.snapshot(raw); ledger=(root/'campaign.json').read_bytes()
    row,=run(setup)
    assert row['status']=='unchanged' and row['previous_eligible']==row['new_eligible']==1
    assert reanalysis.snapshot(raw)==before and (root/'campaign.json').read_bytes()==ledger
    assert not (root/'smoke-reanalysis').exists()


def test_exact_same_raw_full_smoke_is_reconsidered_without_replaying(setup):
    _,root,raw,options=setup
    options['eligible']=[[0,120],[120,300],[420,600]];options['full']=True
    result,=run(setup)
    assert result['reconsidered_smoke']
    state=load(root/'campaign.json')
    assert 'r0' not in state['incomplete_smoke']
    assert state['recordings']['r0']=='same-raw independent three-length smoke eligible'
    assert state['smoke_reanalyses'][0]['previous_eligible']==1
    assert not (raw/'admission.json').exists()


def test_interrupted_reanalysis_recovers_exact_prepared_transaction(setup,monkeypatch):
    manifest,root,raw,_=setup
    real=reanalysis.replace
    def interrupted(path,data):
        if path.name=='labels.json':raise RuntimeError('simulated power loss')
        return real(path,data)
    monkeypatch.setattr(reanalysis,'replace',interrupted)
    with pytest.raises(RuntimeError,match='power loss'):run(setup)
    audit,=(root/'smoke-reanalysis').glob('*/reanalysis.json')
    assert load(audit)['status']=='prepared'
    assert load(raw/cadence.MANIFEST)['alignment_profile']==cadence.ABSOLUTE_PROFILE
    monkeypatch.setattr(reanalysis,'replace',real)
    run(setup)
    assert load(audit)['status']=='committed'
    assert load(root/'campaign.json')['incomplete_smoke']['r0']['source_sha256']==smoke_source_binding(raw)


def test_reanalysis_refuses_any_already_admitted_campaign(setup):
    manifest,root,raw,_=setup
    state=load(root/'campaign.json');state['recordings']['other']='admitted';save(root/'campaign.json',state)
    with pytest.raises(ValueError,match='already admitted'):run(setup)


def test_existing_positive_proof_can_increase_repeated_short_eligibility_without_byte_changes(setup,monkeypatch):
    manifest,root,raw,_=setup
    old_proof=load(raw/'clock-evidence.json');old_labels=load(raw/'labels.json')
    (raw/'clock-evidence.json').write_bytes(reanalysis.export.serialize(old_proof))
    (raw/'labels.json').write_bytes(reanalysis.export.serialize(old_labels))
    state=load(root/'campaign.json');state['incomplete_smoke']['r0']['source_sha256']=smoke_source_binding(raw);save(root/'campaign.json',state)
    before=reanalysis.snapshot(raw)
    def compute(stage,*args):
        assert (stage/cadence.MANIFEST).read_bytes()==before[cadence.MANIFEST]
        return old_proof,old_labels
    monkeypatch.setattr(reanalysis.export,'compute',compute)
    def episodes(pts,labels,*,smoke,repeat_short_windows=False,**kw):
        if smoke:raise InsufficientSmokeCoverage('no 600')
        return [[10,300],[400,120],[600,120]] if repeat_short_windows else [[10,120]]
    monkeypatch.setattr(reanalysis,'choose_episodes',episodes)
    result,=reanalysis.reanalyze(manifest,root,reanalysis.EXISTING_PROFILE,repeat_short=True)
    assert result['new_eligible']==3 and reanalysis.snapshot(raw)==before
    saved=load(root/'campaign.json')['incomplete_smoke']['r0']
    assert saved['eligibility_profile']==reanalysis.REPEAT_PROFILE and saved['eligible_episodes']==[[10,300],[400,120],[600,120]]
    assert saved['source_sha256']==smoke_source_binding(raw)


def test_bidirectional_profile_can_be_independently_reanalysed(setup,monkeypatch):
    manifest,root,raw,options=setup
    old_proof=load(raw/'clock-evidence.json')
    def compute(stage,*args):
        assert load(stage/cadence.MANIFEST)['alignment_profile']==cadence.BIDIRECTIONAL_PROFILE
        return dict(old_proof,reanalysed=True),dict(eligible=options['eligible'],full=False)
    monkeypatch.setattr(reanalysis.export,'compute',compute)
    result,=reanalysis.reanalyze(manifest,root,cadence.BIDIRECTIONAL_PROFILE,repeat_short=True)
    assert result['new_eligible']==2
    assert load(raw/cadence.MANIFEST)['alignment_profile']==cadence.BIDIRECTIONAL_PROFILE


def test_equal_elapsed_pair_profile_can_reconsider_exact_full_smoke(setup,monkeypatch):
    manifest,root,raw,options=setup
    old_proof=load(raw/'clock-evidence.json')
    options['eligible']=[[0,120],[120,300],[420,600]];options['full']=True
    def compute(stage,*args):
        assert load(stage/cadence.MANIFEST)['alignment_profile']==cadence.ABSOLUTE_EQUAL_PAIR_PROFILE
        return dict(old_proof,reanalysed=True),dict(eligible=options['eligible'],full=True)
    monkeypatch.setattr(reanalysis.export,'compute',compute)
    result,=reanalysis.reanalyze(manifest,root,cadence.ABSOLUTE_EQUAL_PAIR_PROFILE)
    assert result['new_eligible']==3 and result['reconsidered_smoke']
    assert load(raw/cadence.MANIFEST)['alignment_profile']==cadence.ABSOLUTE_EQUAL_PAIR_PROFILE
    state=load(root/'campaign.json')
    assert not state['incomplete_smoke'] and state['recordings']['r0']=='same-raw independent three-length smoke eligible'
