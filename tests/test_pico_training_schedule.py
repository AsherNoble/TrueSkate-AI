import json
from pathlib import Path

import pytest

from trueskate_ai.collection import pico_seed_library as seeds
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control.live_touch import SPIN_POINT


def parents():
    rows = []
    for outcome in ('failed', 'nominal-success'):
        rows.append(dict(source_id=outcome, source_recording=outcome, split='train',
            source_outcome=outcome, roles=['middle',None],
            gestures=[dict(onset_s=1., release_s=1.2, points=[[.5,.5],[.65,.55]], times_ms=[0,200]),
                      dict(onset_s=1.5, release_s=1.8, points=[[.68,.57],[.57,.63]], times_ms=[0,300])]))
    return rows


def test_reproducible_realistic_mix_and_calibration():
    plan = sched.make_schedule(34, 'train', parents())
    assert plan == sched.make_schedule(34, 'train', parents())
    assert plan['duration_ms'] < 60000
    human = [s for s in plan['sequences'] if s['origin'] == 'human-derived']
    assert sorted(s['source_outcome'] for s in human) == ['failed','nominal-success']
    assert len(plan['sequences']) == 10
    assert all(sorted({g['purpose'] for g in plan['gestures'] if g['sequence_id']==s['sequence_id']})
               == ['training'] for s in plan['sequences'])
    checks = [g for g in plan['gestures'] if g['purpose']=='clock_check']
    anchors = [g for g in plan['gestures'] if g['purpose']=='clock_fit']
    assert len(checks) == 6 and len(anchors) == 12
    for group in (checks, anchors):
        assert {int(g['onset_ms']//(plan['duration_ms']/3)) for g in group} == {0,1,2}
    assert set(g['finger'] for g in plan['gestures']) == {0,1,2}
    relative = lambda g: g['times_ms'][-1]
    for s in plan['sequences']:
        contacts = [g for g in plan['gestures'] if g['sequence_id']==s['sequence_id']]
        if s['origin']=='human-derived':
            assert contacts[0]['finger']==1 and contacts[0]['role_source']=='operator'
            assert contacts[1]['role_source']=='unassigned'
        if s.get('layout')=='dual-spin':
            assert max(g['onset_ms'] for g in contacts) < min(map(sched.end_ms,contacts))
            for g in contacts:
                if g['finger']==2:
                    assert list(zip(g['xs'],g['ys'])) == [SPIN_POINT]*2 and relative(g)>=400
    windows = plan['preflight']['nominal_60hz_windows']
    assert {w['frame_count'] for w in windows}=={120,300,600}
    for i,w in enumerate(windows):
        assert w['end_frame']-w['start_frame']==w['frame_count']
        for v in windows[:i]:
            assert w['end_frame']<=v['start_frame'] or w['start_frame']>=v['end_frame']


def test_phase_capacity_controls_and_spin_stagger():
    def line(finger,onset,points):
        return dict(finger=finger,onset_ms=onset,times_ms=[0,600],xs=[p[0] for p in points],ys=[p[1] for p in points])
    with pytest.raises(ValueError,match='protected|region'):
        sched.preflight([line(0,0,[(.5,.5),(.5,.09)])],1000)
    first=line(0,0,[(.35,.48),(.55,.50)])
    with pytest.raises(ValueError,match='stagger'):
        sched.preflight([first,line(2,100,[SPIN_POINT]*2)],1000)
    sched.preflight([first,line(2,130,[SPIN_POINT]*2)],1000)
    curve=dict(finger=0,onset_ms=250,times_ms=list(range(0,56,5)),xs=[.5,.51]*6,ys=[.5]*12)
    with pytest.raises(ValueError,match='density'):
        sched.preflight([curve],500)
    with pytest.raises(ValueError,match='split'):
        sched.make_schedule(1,'validation',parents())


def test_review_binds_both_identities_and_original_index():
    record=dict(source_recording='demo',video_sha256='video',gesture_sha256='gesture')
    strokes=parents()[0]['gestures']
    review=dict(record,gestures=[dict(gesture_index=1,onset_s=1.5,release_s=1.8,role='index')])
    assert seeds._roles_for(record,review,strokes)==[None,'index']
    with pytest.raises(ValueError,match='different source'):
        seeds._roles_for(record,dict(review,video_sha256='other'),strokes)
    review['gestures'][0]['release_s']=1.7
    with pytest.raises(ValueError,match='times changed'):
        seeds._roles_for(record,review,strokes)


def test_operator_rule_provenance_and_geometry_exclusions():
    import random
    p=parents()[0]
    p['role_details']=[dict(role_source='operator_rule',phase='flick',geometry_status='original'),
                       dict(role_source='unassigned')]
    g,_=sched._human_sequence(random.Random(2),p,'exact')
    assert g[0]['role_source']=='operator_rule' and g[0]['source_phase']=='flick'
    assert g[0]['finger']==1 and g[0]['source_geometry_status']=='original'
    p['seed_geometry_status']='needs_geometry_review'
    with pytest.raises(ValueError,match='source geometry'):
        sched._human_sequence(random.Random(2),p,'exact')
