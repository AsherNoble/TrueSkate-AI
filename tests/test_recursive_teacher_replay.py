from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import recursive_teacher_replay as recursive
from plan_timed_teacher_replay import load_sources
from compact_timed_pico_plan import compact_plan
from test_timed_teacher_replay import campaign, contact
from test_pico_training_schedule import parents
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.idm.timed_contacts import SPIN_XY


def reviewed_template(seed=17):
    rows=parents()
    for row in rows:
        row['roles']=['index','middle']
        row['role_details']=[dict(role_source='manual',geometry_status='as_proposed')]*2
        row.update(seed_family=row['source_id'],video_sha256='1'*64)
    return sched.make_schedule(seed,'train',rows,human_percent=50,reviewed_only=True,
                               contact_profile='two-active')


def fake_source(ident, split, source_class='varied_play'):
    return dict(source_id=ident,source_recording=ident,seed_family=ident,
                video_sha256='video-'+ident,video_path='/evidence/'+ident+'.mov',
                source_collection='originals',source_class=source_class,origin='human',split=split)


def test_additional_manifest_keeps_splits_and_excludes_used_families():
    old=dict(schema=recursive.USED_SCHEMA,prior_bundle='v1',families={'p':'train'},videos={},
             admitted_plan_seeds=[['train',17]])
    catalog=[fake_source('p','train'),fake_source('q','train'),fake_source('r','train','kickflip_routine'),
             fake_source('v','validation'),fake_source('t','test'),
             dict(fake_source('excluded','train'),seed_eligible=False)]
    result=recursive.prepare_manifest(catalog,old,train=1,validation=1)
    assert [(p['id'],p['split']) for p in result['recordings']]==[('q','train'),('v','validation')]
    assert result['recordings'][0]['video']=='/evidence/q.mov'
    assert result==recursive.prepare_manifest(catalog,old,train=1,validation=1)
    with pytest.raises(ValueError,match='additional train'):
        recursive.prepare_manifest(catalog,old,train=3,validation=1)
    leak=deepcopy(catalog);leak[0]['split']='test'
    with pytest.raises(ValueError,match='disagree on split'):
        recursive.prepare_manifest(leak,old,train=1,validation=1)


def test_used_families_from_admitted_coverage_only(tmp_path):
    plan=reviewed_template()
    path=tmp_path/'actual-plan.json';path.write_text(json.dumps(plan))
    coverage=tmp_path/'coverage.json';coverage.write_text(json.dumps(dict(bundle_sha256='v1',
        source_plans={'measured':'actual-plan.json'},pending_recordings={'never-admitted':'rejected'})))
    used=recursive.used_families(coverage)
    assert used['prior_bundle']=='v1'
    assert used['admitted_plan_seeds']==[('train',17)]
    assert set(used['families'])=={s['seed_family'] for s in plan['sequences'] if s['origin']=='human-derived'}


def test_candidate_intervals_keep_whole_components_and_reject_triples(campaign):
    recordings,export,_,_,lo=campaign
    labels,source=load_sources(recordings,export)['human']
    # The first 78 ms flick is valid; the overlapping three-contact component is not.
    assert recursive.candidate_intervals(labels)==[(lo,lo+78_000)]
    labels['contacts'].pop(2) # leave a real two-contact board/spin overlap
    spans=recursive.candidate_intervals(labels)
    assert (lo+150_000,lo+770_000) in spans
    assert (lo+490_000,lo+720_000) not in spans # do not split overlap
    labels['valid_intervals_us']=[[lo,lo+100_000]]
    assert recursive.candidate_intervals(labels)==[(lo,lo+78_000)]


def test_recursive_adapter_preserves_review_truth_and_physical_tracks(campaign):
    recordings,export,_,_,lo=campaign
    labels,source=load_sources(recordings,export)['human']
    labels['contacts'].pop(2) # two-active overlap with spin
    sources={'human':(labels,source,[(lo+150_000,lo+770_000)])}
    original=reviewed_template()
    plan,rejected=recursive.adapt_template(original,sources,set(),template_sha256='a'*64,
                                          replace_count=1,prior_bundle=source['teacher']['training_bundle'])
    assert plan and not original.get('recursive_replay')
    assert original['reviewed_only'] and not plan['reviewed_only']
    assert Counter(s['origin'] for s in plan['sequences'])=={'human-derived':5,'procedural':5}
    changed=next(s for s in plan['sequences'] if s.get('label_origin')=='model1-prediction')
    assert changed['video_sha256']==source['video_sha256'] and changed['seed_family']==source['seed_family']
    assert changed['teacher']==labels['source'] and changed['source_interval_us']==[lo+150_000,lo+770_000]
    contacts=[g for g in plan['gestures'] if g['sequence_id']==changed['sequence_id']]
    assert [(g['finger'],g['role'],g['role_source']) for g in contacts]==[
        (0,'unknown','unassigned'),(2,'spin','fixed_spin')]
    assert all(g['source_geometry_status']=='unreviewed' for g in contacts)
    assert all(g['replay_fidelity']['max_xy_error']<=.002 for g in contacts)
    assert all(g['role_source']=='manual' for g in plan['gestures'] if g.get('family')=='teacher-waypoints')
    assert {w['frame_count'] for w in compact_plan(plan)['preflight']['nominal_60hz_windows']}=={120,300,600}
    board=timed.compile_path(plan['gestures'],1_000_000+sched.BOARD_PHASE_US)
    assert max(bin(state.mask).count('1') for state in
               (board.state_at(t) for t in range(board.first_slot_us,board.lift_slot_us,2000)))<=2


def test_propose_binds_checkpoint_used_bundle_and_fresh_seed(campaign,tmp_path):
    recordings,export,_,_,lo=campaign
    data=json.loads(recordings.read_text())
    data.update(schema=recursive.SOURCE_SCHEMA,prior_bundle='test-bundle',prior_families=[],prior_videos=[],
                admitted_plan_seeds=[])
    recordings.write_text(json.dumps(data))
    plan=reviewed_template()
    p=tmp_path/'template.json';p.write_text(json.dumps(plan))
    index=tmp_path/'index.json';index.write_text(json.dumps({'pilot':{'train':[dict(seed=17,plan=str(p))]}}))
    result=recursive.propose(recordings,export,index,tmp_path/'new-plans',replace_count=1)
    assert result['accepted/train']==1
    row=json.loads((tmp_path/'new-plans/index.json').read_text())['pilot']['train'][0]
    saved=json.loads(Path(row['plan']).read_text());assert saved['recursive_replay']['prior_bundle']=='test-bundle'
    with pytest.raises(ValueError,match='repeats a used seed'):
        recursive.propose(recordings,export,index,tmp_path/'topup-duplicate',
                          prior_proposals=tmp_path/'new-plans/index.json')
    data['prior_bundle']='other';recordings.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='not trained on'):
        recursive.propose(recordings,export,index,tmp_path/'wrong-bundle')
    data['prior_bundle']='test-bundle';data['admitted_plan_seeds']=[['train',17]]
    recordings.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='repeats a used seed'):
        recursive.propose(recordings,export,index,tmp_path/'duplicate')


def test_used_report_accepts_only_same_corpus_compact_lineage(tmp_path,monkeypatch):
    from trueskate_ai.idm import timed_dataset
    plan=reviewed_template()
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    coverage=tmp_path/'coverage.json';coverage.write_text(json.dumps(dict(bundle_sha256='raw',
        source_plans={'measured':'plan.json'})))
    compact=tmp_path/'compact.json';compact.write_text(json.dumps(dict(compact_of='raw')))
    monkeypatch.setattr(timed_dataset,'load_bundle',lambda *a:('compact',[({'id':'measured'},None,None,None)]))
    result=recursive.used_families(coverage,compact)
    assert result['prior_bundle']=='compact' and result['assembled_bundle']=='raw'
    compact.write_text(json.dumps(dict(compact_of='other')))
    with pytest.raises(ValueError,match='not this assembled corpus'):
        recursive.used_families(coverage,compact)
    compact.write_text(json.dumps(dict(compact_of='raw')))
    monkeypatch.setattr(timed_dataset,'load_bundle',lambda *a:('compact',[({'id':'different'},None,None,None)]))
    with pytest.raises(ValueError,match='membership differ'):
        recursive.used_families(coverage,compact)


def test_mixed_variation_and_jittered_spin_are_seeded_and_recorded(campaign):
    from trueskate_ai.data.control_hitboxes import SPIN_TAP_REGION_HID
    recordings,export,_,_,lo=campaign
    labels,source=load_sources(recordings,export)['human']
    labels['contacts'].pop(2) # two-active overlap with spin
    sources={'human':(labels,source,[(lo+150_000,lo+770_000)])}
    rows=parents()
    for row in rows:
        row['roles']=['index','middle']
        row['role_details']=[dict(role_source='manual',geometry_status='as_proposed')]*2
        row.update(seed_family=row['source_id'],video_sha256='1'*64)
    template=sched.make_schedule(17,'train',rows,human_percent=50,reviewed_only=True,
                                 contact_profile='two-active',spin_jitter=True)
    def adapt():
        return recursive.adapt_template(template,sources,set(),template_sha256='a'*64,replace_count=1,
                                        prior_bundle=source['teacher']['training_bundle'],variation='mixed')[0]
    plan=adapt()
    assert plan==adapt()
    replaced=plan['recursive_replay']['replaced'][0]
    assert replaced['variation'] in recursive.MIXED_VARIATION
    changed=next(s for s in plan['sequences'] if s.get('label_origin')=='model1-prediction')
    assert changed['variation']==replaced['variation'] and changed['perturbation']['time_scale']!=1
    spin=[g for g in plan['gestures'] if g['sequence_id']==changed['sequence_id'] and g['finger']==2]
    assert spin
    x0,y0,x1,y1=SPIN_TAP_REGION_HID
    for g in spin:
        assert len(set(g['xs']))==1 and len(set(g['ys']))==1
        assert x0<=round(g['xs'][0]*10000)<=x1 and y0<=round(g['ys'][0]*10000)<=y1


def test_physical_candidate_attempts_cover_different_movies():
    a, b, c = [('a',i,i+1) for i in range(3)]
    d = ('d',0,1)
    assert list(recursive.interleave_sources([a,b,c,d],{a},Counter(d=1))) == [b,d,c]


def test_excerpts_with_a_short_same_finger_gap_are_dropped_not_repaired(campaign):
    from plan_timed_teacher_replay import replace_sequence
    recordings,export,template,sid,lo=campaign
    labels,source=load_sources(recordings,export)['human']
    labels['contacts'].pop(2)                       # board + spin overlap, as in the adapter test
    replace_sequence(template,sid,labels,source,lo,lo+770_000,'exact')   # 72 ms gap: fine
    close=deepcopy(labels)
    close['contacts'][1]['down_us']=lo+88_000       # same board track lifted for only 10 ms
    close['contacts'][1]['samples'][0][0]=lo+88_000
    spans=recursive.candidate_intervals(close)
    assert (lo,lo+78_000) in spans and not any(a==lo and b>lo+78_000 for a,b in spans)
    assert all(not (a<lo+78_000 and b>lo+88_000) for a,b in spans)
    with pytest.raises(ValueError,match='under 25 ms'):
        replace_sequence(template,sid,close,source,lo,lo+770_000,'exact')
