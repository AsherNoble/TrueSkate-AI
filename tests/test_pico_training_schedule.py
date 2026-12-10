import json
from pathlib import Path

import pytest

from trueskate_ai.collection import pico_seed_library as seeds
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control.live_touch import SPIN_POINT


def parents():
    rows = []
    for outcome in ('failed', 'nominal-success','unrated'):
        rows.append(dict(source_id=outcome, source_recording=outcome, split='train',
            source_class='varied_play' if outcome=='unrated' else 'kickflip_routine',
            source_groups=[dict(id='group',indices=[0,1],verdict='usable',boundaries_checked=True,reviewer='human')],
            source_outcome=outcome, roles=['middle',None],
            gestures=[dict(onset_s=1., release_s=1.2, points=[[.5,.5],[.65,.55]], times_ms=[0,200]),
                      dict(onset_s=1.5, release_s=1.8, points=[[.68,.57],[.57,.63]], times_ms=[0,300])]))
    return rows


def test_reproducible_realistic_mix_and_calibration():
    plan = sched.make_schedule(34, 'train', parents())
    assert plan == sched.make_schedule(34, 'train', parents())
    assert plan['duration_ms'] < 60000
    human = [s for s in plan['sequences'] if s['origin'] == 'human-derived']
    assert sorted(s['source_outcome'] for s in human) == ['nominal-success','unrated']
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
        if s['origin']=='human-derived' and s['source_class']=='kickflip_routine':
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


def test_varied_excerpt_stays_in_one_original_group_and_never_bridges_a_bad_stroke():
    import random
    parent=parents()[-1]
    base=parent['gestures'][0]
    parent['gestures']=[dict(base,onset_s=i*.45,release_s=i*.45+.20) for i in range(5)]
    parent['roles']=[None]*5
    parent['unplayable_indices']=[1]
    parent['source_groups']=[dict(id='bad',indices=[0],verdict='incorrect'),
        dict(id='allowed',indices=[1,2,3,4],verdict='usable',boundaries_checked=True,reviewer='human')]
    seen=[]
    for n in range(20):
        try:
            contacts,meta=sched._human_sequence(random.Random(n),parent,'exact')
        except ValueError as e:
            assert 'no complete original strokes' in str(e)
            continue
        idx=[g['source_gesture_index'] for g in contacts]
        assert meta['source_episode_id']=='allowed' and idx==list(range(idx[0],idx[-1]+1))
        assert min(idx)>=2 and meta['source_start_s']==parent['gestures'][idx[0]]['onset_s']
        seen.extend(idx)
    assert set(seen)=={2,3,4}


def test_video_copies_and_fragments_share_most_protected_source_split():
    def r(source, digest, split):
        return dict(source_recording=source,video_sha256=digest*64,source_split=split)
    original=r('part-a','a','train')
    alias=r('part-b','a','train')
    sibling=r('part-b','b','validation')
    other=r('elsewhere','c','train')
    rows=seeds._group_splits([original,alias,sibling,other])
    assert all(row['split']=='validation' for row in rows[:3])
    assert len({row['seed_family'] for row in rows[:3]})==1
    assert other['seed_family']!=original['seed_family']


def test_half_human_mix_preserves_varied_sources_random_layouts_and_nominal_windows():
    from collections import Counter
    plan = sched.make_schedule(0, 'train', parents(), human_percent=50)
    assert plan == sched.make_schedule(0, 'train', parents(), human_percent=50)
    assert plan['requested_mix'] == {'human-derived': .5, 'procedural': .5}
    assert Counter(row['origin'] for row in plan['sequences']) == {'human-derived': 5, 'procedural': 5}
    human = [row for row in plan['sequences'] if row['origin'] == 'human-derived']
    assert Counter(row['source_outcome'] for row in human) == {'unrated': 3, 'failed': 1, 'nominal-success': 1}
    assert {row['layout'] for row in plan['sequences'] if row['origin']=='procedural'} == set(sched.CONTACT_MIX)
    assert {row['frame_count'] for row in plan['preflight']['nominal_60hz_windows']} == {120,300,600}
    with pytest.raises(ValueError, match='share'):
        sched.make_schedule(0, 'train', parents(), human_percent=80)


def test_two_active_includes_board_overlap_and_spin_but_refuses_a_third_contact():
    plan = sched.make_schedule(5, 'train', parents(), human_percent=50, contact_profile='two-active')
    assert {s['layout'] for s in plan['sequences'] if s['origin'] == 'procedural'} == {
        'single', 'dual', 'finger-spin'}
    def contact(finger, down, up):
        return dict(finger=finger, onset_ms=down, times_ms=[0, up-down])

    index, middle = contact(0, 0, 500), contact(1, 140, 720)
    sched.check_contact_profile([index, middle, contact(2, 500, 900)], 'two-active')
    with pytest.raises(ValueError, match='third simultaneous'):
        sched.check_contact_profile([index, middle, contact(2, 498, 900)], 'two-active')


def test_reviewed_parent_runs_preserve_original_indices_and_geometry_status():
    varied = parents()[-1]
    varied['gestures'] *= 3
    varied['roles'] = ['middle', 'invalid', 'index', 'middle', 'index', 'middle']
    varied['role_details'] = [dict(role_source='manual', geometry_status='as_proposed') for _ in range(6)]
    varied['role_details'][4]['geometry_status'] = 'possible_split'
    varied['source_groups'][0].update(indices=list(range(6)), verdict='unchecked')
    # A routine with an unassigned final contact must not become a partial routine.
    routine = dict(varied, source_class='kickflip_routine')
    filtered = sched.reviewed_parents([routine, varied])
    assert len(filtered) == 1
    assert [g['indices'] for g in filtered[0]['source_groups']] == [[0], [2,3], [5]]
    assert all(g['verdict'] == 'unchecked' for g in filtered[0]['source_groups'])
    assert varied['source_groups'][0]['indices'] == list(range(6))


@pytest.mark.parametrize('profile,layouts', [('solo-board', {'single'}), ('board-pair', {'single','dual'})])
def test_board_profiles_constrain_human_and_procedural_training(profile, layouts, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))
    from collect_timed_pico_capture import verify_plan
    rows = parents()
    for row in rows:
        row['roles'] = ['index','middle']
        row['role_details'] = [dict(role_source='manual', geometry_status='as_proposed') for _ in range(2)]
    plan = sched.make_schedule(7,'train',rows,human_percent=50,reviewed_only=True,contact_profile=profile)
    assert plan['reviewed_only'] and plan['contact_profile'] == profile
    assert {s['layout'] for s in plan['sequences'] if s['origin']=='procedural'} == layouts
    assert set(g['finger'] for g in plan['gestures']) == {0,1}
    assert verify_plan(plan) == plan['preflight']['nominal_60hz_windows']
    human = next(g for g in plan['gestures'] if g['role_source']=='manual')
    human['finger'] = 1 - human['finger']
    with pytest.raises(ValueError, match='unverified'):
        verify_plan(plan)


def test_reviewed_only_missing_varied_test_parent_uses_explicit_routine_fallback():
    rows = [r for r in parents() if r['source_class'] == 'kickflip_routine']
    for row in rows:
        row['split'] = 'test'
        row['roles'] = ['index', 'middle']
        row['role_details'] = [dict(role_source='manual', geometry_status='as_proposed') for _ in range(2)]
    with pytest.raises(ValueError, match='no varied human parents'):
        sched.make_schedule(7, 'test', rows, human_percent=50, reviewed_only=True)
    plan = sched.make_schedule(7, 'test', rows, human_percent=50, reviewed_only=True,
                               contact_profile='two-active', allow_reviewed_routine_fallback=True)
    human = [s for s in plan['sequences'] if s['origin'] == 'human-derived']
    assert len(human) == 5
    assert all(s['split'] == 'test' and s['source_class'] == 'kickflip_routine' for s in human)
    assert sorted(s['source_outcome'] for s in human) == ['failed'] + ['nominal-success']*4
    assert plan['human_mix_fallback'] == 'no-reviewed-varied-parent-in-split'
    assert plan['five_seed_human_mix'] == {'varied':0.,'failed':.20,'nominal-success':.80}
    assert all(g['role'] in ('index','middle') for g in plan['gestures'] if g['role_source'] == 'manual')
    with pytest.raises(ValueError, match='reviewed-only'):
        sched.make_schedule(7, 'test', rows, allow_reviewed_routine_fallback=True)


def test_long_continuous_profiles_size_recording_and_omit_sweeps():
    from trueskate_ai.collection import pico_training_schedule as sched
    assert sched.recording_seconds(None) == sched.recording_seconds(sched.CONTINUOUS_PROFILE) == 60
    for profile, (duration, intervals, seconds, _) in sched.LONG_CONTINUOUS_PROFILES.items():
        assert sched.profile_duration_ms(profile) == duration
        assert sched.training_intervals(duration, profile) == intervals
        assert sched.calibration(duration, profile) == []
        # Gameplay fits the native stop (seconds - 1.5) after ~10 s setup and the 4 s reserve.
        assert duration / 1000 <= seconds - 1.5 - 10 - 4
        with pytest.raises(ValueError):
            sched.training_intervals(sched.COMPACT_DURATION_MS, profile)


def test_same_finger_gap_minimum_is_25_ms_authored_and_physical():
    def g(finger, onset, length=100.):
        return dict(finger=finger, onset_ms=onset, times_ms=[0., length])
    sched.check_same_finger_gaps([g(0, 0), g(0, 125)])               # 25 ms: allowed
    sched.check_same_finger_gaps([g(0, 0), g(1, 110), g(2, 101)])    # other finger / spin: not a gap
    with pytest.raises(ValueError, match='under 25 ms'):
        sched.check_same_finger_gaps([g(0, 0), g(0, 110)])           # round-3 clip 35: 10 ms
    with pytest.raises(ValueError, match='under 25 ms'):             # an earlier longer contact still holds
        sched.check_same_finger_gaps([g(1, 0, 500), g(1, 200, 50), g(1, 510)])
    # physical 5 ms report slots: rounding is monotonic, so 25 ms authored stays >= 25 ms
    for phase in (0, 942, 2_400, 4_999):
        sched.check_same_finger_gaps([g(0, 0, 101.3), g(0, 126.3)], report_step_us=5_000, board_phase_us=phase)
        with pytest.raises(ValueError, match='under 25 ms'):
            sched.check_same_finger_gaps([g(0, 0, 101.3), g(0, 111.3)], report_step_us=5_000, board_phase_us=phase)


def test_procedural_and_human_schedules_never_hold_a_short_same_finger_gap():
    for seed in range(40):
        for _ in (0,):
            plan = sched.make_schedule(seed, 'train', parents(), human_percent=50,
                                       contact_profile=('two-active', 'all')[seed % 2], spin_jitter=True)
            sched.check_same_finger_gaps(plan['gestures'])



def test_human_excerpt_with_a_short_same_finger_gap_is_rejected_not_repaired():
    close = parents()
    varied = close[2]                                           # whole routines stay as they are
    varied['roles'] = ['middle', 'middle']                      # same finger, lifted 10 ms
    varied['gestures'][1] = dict(varied['gestures'][1], onset_s=1.21, release_s=1.51)
    seen = 0
    for seed in range(20):
        try:
            plan = sched.make_schedule(seed, 'train', close, human_percent=50)
        except ValueError:
            continue
        sched.check_same_finger_gaps(plan['gestures'])
        seen += any('under 25 ms' in r['reason'] for r in plan['rejections'])
    assert seen
