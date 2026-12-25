from bisect import bisect_right
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import plan_timed_teacher_replay as replay
from test_pico_training_schedule import parents
from test_pico_timed_path import renderer, render_window
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.idm.timed_contacts import SCHEMA, SPIN_XY


def contact(track, down, duration, positions):
    return dict(track=track,down_us=down,up_us=down+duration,
        samples=[[down+i*2000,*p] for i,p in enumerate(positions)],lift_xy=positions[-1])


@pytest.fixture
def campaign(tmp_path):
    origin = 4_000_000
    # 78 ms flick, then a distinct three-contact overlap with staggered downs.
    contacts = [contact(0,origin,78000,[(.35+min(i,36)*.003,.60-min(i,36)*.001) for i in range(39)]),
        contact(0,origin+150000,620000,[(.55,.55),(.551,.552)]),
        contact(1,origin+320000,300000,[(.67,.62),(.671,.625)]),
        contact(2,origin+490000,230000,[SPIN_XY])]
    movie = tmp_path/'human.mov'
    movie.write_bytes(b'unit test human video')
    digest = hashlib.sha256(movie.read_bytes()).hexdigest()
    checkpoint = '3'*64
    labels = dict(schema=SCHEMA,timebase='native-video-us',valid_intervals_us=[[origin,origin+850000]],
        tracks_known=[True]*3,roles_known=[False]*2,contacts=contacts,
        source=dict(kind='model1-prediction',epoch=1,training_bundle='test-bundle',checkpoint=checkpoint,video_sha256=digest))
    label_file = tmp_path/'human.timed-contacts.json'
    label_file.write_text(json.dumps(labels))
    export = tmp_path/'raw.json'
    export.write_text(json.dumps(dict(schema='pico-timed-expert-export-v1',checkpoint=checkpoint,
        gesture_files={'human':str(label_file)})))
    recordings = tmp_path/'recordings.json'
    row = dict(id='human',video=str(movie),origin='human',split='train',source_collection='intake',
               source_recording='original',device='test-phone',park='test-park')
    recordings.write_text(json.dumps(dict(recordings=[row])))
    plan = sched.make_schedule(0,'train',parents(),human_percent=50)
    seq = next(s for s in plan['sequences'] if s.get('source_class')=='varied_play')
    return recordings,export,plan,seq['sequence_id'],origin


@pytest.mark.parametrize('variation',['exact','mild','broad'])
def test_roundtrip_through_complete_capture_plan_and_board_reports(campaign,variation,renderer):
    recordings,export,template,sid,lo = campaign
    labels,source = replay.load_source(recordings,export,'human')
    hi = lo+800000
    plan = replay.replace_sequence(template,sid,labels,source,lo,hi,variation)
    assert replay.verify_plan(plan) == plan['preflight']['nominal_60hz_windows']
    assert template['sequences'] != plan['sequences']
    seq = next(s for s in plan['sequences'] if s['sequence_id']==sid)
    assert seq['source_interval_us']==[lo,hi] and seq['teacher']==labels['source']
    assert seq['source_split']=='train' and seq['label_origin']=='model1-prediction'
    assert sum(s['origin']=='human-derived' for s in plan['sequences'])==5
    assert sum(s['origin']=='procedural' for s in plan['sequences'])==5
    board = timed.compile_path(plan['gestures'],replay.ORIGIN_US)
    placed = [g for g in plan['gestures'] if g['sequence_id']==sid]
    assert [g['finger'] for g in placed]==[0,0,1,2]
    assert [g['role'] for g in placed]==['unknown','unknown','unknown','spin']
    transform = seq['perturbation']
    first = replay.ORIGIN_US+round(placed[0]['onset_ms']*1000)
    def stamp(t):
        return first+round((t-lo)*transform['time_scale'])
    for g,c in zip(placed,labels['contacts'],strict=True):
        finger = g['finger']
        points = [s[1:] for s in c['samples']]
        pts = list(zip(*sched.transform_points(points,transform))) if finger<2 else [SPIN_XY]*len(points)
        assert g['source_track']==finger and (g['source_down_us'],g['source_up_us'])==(c['down_us'],c['up_us'])
        times = [stamp(s[0]) for s in c['samples']]
        start,stop = [timed._nearest_slot(stamp(t)) for t in (c['down_us'],c['up_us'])]
        errors = []
        for slot in range(start,stop,timed.STEP_US):
            state = board.state_at(slot)
            assert state.mask & (1<<finger)
            intended = pts[max(0,bisect_right(times,slot)-1)]
            actual = tuple(v/10000 for v in state.coords[2*finger:2*finger+2])
            errors.append(math.dist(intended,actual))
            if finger==2:
                assert actual==SPIN_XY
        assert max(errors)<=replay.MAX_XY_ERROR
        assert abs(g['replay_fidelity']['down_rounding_us'])<=1000 and abs(g['replay_fidelity']['lift_rounding_us'])<=1000
        assert not (board.state_at(start-2000).mask & (1<<finger) or board.state_at(stop).mask & (1<<finger))
    assert board.state_at(timed._nearest_slot(stamp(lo+510000))).mask==7
    # Send actual wire packets from the planner to the firmware C++ decoder/renderer.
    # Overlapping replacement windows check the same report through every packet seam.
    start_tick = math.floor((first-replay.ORIGIN_US)*60/1e6)-1
    end_tick = math.ceil((stamp(hi)-replay.ORIGIN_US)*60/1e6)+1
    packets,expected = zip(*(render_window(board,replay.ORIGIN_US,tick) for tick in range(start_tick,end_tick)))
    rendered = subprocess.run([renderer],input='\n'.join(packets)+'\n',text=True,
        capture_output=True,check=True).stdout.splitlines()
    assert [list(map(int,line.split())) for line in rendered] == list(expected)
    if variation=='exact':
        assert placed[0]['replay_fidelity']['reports']==39
        assert len(placed[0]['times_ms'])<8


def test_bound_review_swaps_board_roles_and_protects_reviewed_only(campaign):
    recordings,export,template,sid,lo = campaign
    labels,source = replay.load_source(recordings,export,'human')
    hi = lo+800000
    review = replay.review_template(source,lo,hi,replay.excerpt(labels,lo,hi))
    for r in review['contacts']:
        r['role'] = ('middle','index','spin')[r['track']]
        r['geometry_status'] = 'as_proposed'
    for g in template['gestures']:
        if g.get('family')=='teacher-waypoints':
            g.update(role=('index','middle')[g['finger']],role_source='manual',source_geometry_status='original')
    template['reviewed_only'] = True
    plan = replay.replace_sequence(template,sid,labels,source,lo,hi,'exact',review)
    assert [g['finger'] for g in plan['gestures'] if g['sequence_id']==sid] == [1,1,0,2]
    with pytest.raises(ValueError,match='unverified'):
        replay.replace_sequence(template,sid,labels,source,lo,hi,'exact')
    with pytest.raises(ValueError,match='different teacher'):
        replay.replace_sequence(template,sid,labels,source,lo,hi,'exact',dict(review,checkpoint='9'*64))
    review['contacts'][-1]['geometry_status']='unreviewed'
    with pytest.raises(ValueError,match='unverified'):
        replay.replace_sequence(template,sid,labels,source,lo,hi,'exact',review)


def test_infeasible_density_or_lift_and_partial_contact_fail(campaign):
    recordings,export,plan,sid,lo = campaign
    labels,source = replay.load_source(recordings,export,'human')
    high = deepcopy(labels)
    zigzag = [(x,.65) for x in [.4,.7]*24+[.7,.7]]
    high['contacts'] = [contact(0,lo,100000,zigzag)]
    with pytest.raises(ValueError,match='density'):
        replay.replace_sequence(plan,sid,high,source,lo,lo+120000,'exact')
    labels['contacts'][0]['lift_xy'] = [.7,.66]
    with pytest.raises(ValueError,match='pinned'):
        replay.replace_sequence(plan,sid,labels,source,lo,lo+100000,'exact')
    with pytest.raises(ValueError,match='complete contacts'):
        replay.replace_sequence(plan,sid,labels,source,lo+2000,lo+100000,'exact')
    with pytest.raises(ValueError,match='split'):
        replay.replace_sequence(plan,sid,labels,dict(source,split='validation'),lo,lo+100000,'exact')


def test_partial_review_preserves_unknown_overlapping_contact_without_inventing_its_role(campaign):
    recordings,export,plan,sid,lo = campaign
    labels,source = replay.load_source(recordings,export,'human')
    hi = lo+800000
    review = replay.review_template(source,lo,hi,replay.excerpt(labels,lo,hi))
    review['contacts'][1]['role']='middle'
    proposed = replay.replace_sequence(plan,sid,labels,source,lo,hi,'exact',review)
    contacts = [g for g in proposed['gestures'] if g['sequence_id']==sid]
    assert [(g['source_track'],g['finger'],g['role']) for g in contacts]==[
        (0,0,'unknown'),(0,1,'middle'),(1,0,'unknown'),(2,2,'spin')]
    review['contacts'][2]['role']='middle'
    with pytest.raises(ValueError,match='conflicting board fingers'):
        replay.replace_sequence(plan,sid,labels,source,lo,hi,'exact',review)


def test_manifest_leakage_provenance_and_exclusions(campaign):
    recordings,export,_,_,_ = campaign
    parsed = json.loads(recordings.read_text())
    row, = parsed['recordings']
    alias = dict(row,id='duplicate',source_recording='other',split='test')
    recordings.write_text(json.dumps(dict(recordings=[row,alias])))
    with pytest.raises(ValueError,match='crosses manifest splits'):
        replay.load_source(recordings,export,'human')
    recordings.write_text(json.dumps(dict(parsed,excluded=[dict(id='human')])))
    with pytest.raises(ValueError,match='included human'):
        replay.load_source(recordings,export,'human')
    recordings.write_text(json.dumps(parsed))
    Path(row['video']).write_bytes(b'different movie')
    with pytest.raises(ValueError,match='original human video'):
        replay.load_source(recordings,export,'human')


def test_cli_exports_review_and_collectible_schedule(campaign,tmp_path):
    recordings,export,template,sid,lo = campaign
    plan = tmp_path/'base.json'
    plan.write_text(json.dumps(template))
    command = [sys.executable,replay.__file__,'--plan',str(plan),'--recordings',str(recordings),
        '--export',str(export),'--source','human','--from-us',str(lo),'--to-us',str(lo+100000),'--sequence',sid]
    review = tmp_path/'review.json'
    subprocess.run(command+['--write-review',str(review)],check=True)
    reviewed = json.loads(review.read_text())
    assert len(reviewed['contacts'])==1
    reviewed['contacts'][0].update(role='middle',geometry_status='as_proposed')
    review.write_text(json.dumps(reviewed))
    target = tmp_path/'new-plan.json'
    subprocess.run(command+['--review',str(review),'--out',str(target)],check=True)
    result = json.loads(target.read_text())
    replay.verify_plan(result)
    g, = [g for g in result['gestures'] if g['sequence_id']==sid]
    assert g['finger']==1 and g['source_track']==0 and g['role_source']=='manual'


def staircase(duration=120_000):
    """A curved flick as V3 decodes it: 1% holds with jitter, and a lift head that disagrees slightly."""
    path = [(.4+.25*f, .7-.3*f*f) for f in (i/200 for i in range(201))]
    samples, last = [[0, *path[0]]], path[0]
    for i, p in enumerate(path):
        if math.dist(p, last) >= .01:
            last = p
            samples.append([round(i/200*duration), p[0]+.002*(-1)**i, p[1]])
    return samples, [.655, .4]


def test_smooth_replay_accepts_a_v3_staircase_the_exact_copy_cannot_send():
    samples, lift = staircase()
    raw = dict(finger=1,onset_ms=100.,times_ms=[],xs=[s[1] for s in samples]+[lift[0]],ys=[s[2] for s in samples]+[lift[1]])
    times = [replay.ORIGIN_US+100_000+s[0] for s in samples]+[replay.ORIGIN_US+220_000]
    with pytest.raises(ValueError,match='beyond the replay bound'):
        replay.compact_contact(raw,times,replay.MAX_XY_ERROR)
    g = replay.compact_contact(raw,times,replay.MAX_XY_ERROR,smooth=True)
    sched.replay_shift_5ms([dict(g,sequence_id='s')],0)
    assert g['times_ms'][0]==0 and g['times_ms'][-1]==120
    assert (g['xs'][0],g['ys'][0])==tuple(samples[0][1:]) and [g['xs'][-1],g['ys'][-1]]==lift
    assert 3<=len(g['xs'])<=6 and min(b-a for a,b in zip(g['times_ms'],g['times_ms'][1:]))>=33
    assert g['replay_fidelity']['method']=='smoothed' and g['replay_fidelity']['max_path_error']<.02


def test_smooth_replay_keeps_short_and_spin_contacts_exact_and_refuses_a_jump():
    def fit(finger,duration,points):
        n = len(points)-1
        times = [replay.ORIGIN_US+100_000+round(duration*i/n) for i in range(n+1)]
        raw = dict(finger=finger,onset_ms=100.,times_ms=[],xs=[p[0] for p in points],ys=[p[1] for p in points])
        return replay.compact_contact(raw,times,replay.MAX_XY_ERROR,smooth=True)
    for g in (fit(0,8000,[(.5,.5)]*2), fit(2,60_000,[SPIN_XY]*2)):
        assert 'method' not in g['replay_fidelity']
    with pytest.raises(ValueError,match='position bound'):
        fit(0,60_000,[(.3,.5),(.3,.5),(.75,.5),(.75,.5)])
    with pytest.raises(ValueError,match='leaves the source path'):
        fit(0,20_000,[(.5,.5),(.5,.6),(.5,.5)])  # there and back faster than the vertex gap
    assert fit(0,100_000,[(.5,.8-.08*i) for i in range(7)])['replay_fidelity']['max_path_error']<.01


def test_pool_of_near_still_replays_is_refused():
    def plan(moving):
        return dict(sequences=[dict(sequence_id='r',label_origin='model1-prediction'),dict(sequence_id='h')],
            gestures=[dict(sequence_id='r',finger=1,xs=[.5,.6 if i<moving else .501],ys=[.5,.5]) for i in range(30)]
                +[dict(sequence_id='h',finger=0,xs=[.1,.9],ys=[.5,.5]),dict(sequence_id='r',finger=2,xs=[.2,.2],ys=[.5,.5])])
    assert sched.replay_movement([plan(7)])==(7,30)
    with pytest.raises(ValueError,match='only 7 of 30'):
        sched.check_replay_movement(7,30)
    sched.check_replay_movement(14,30)
    with pytest.raises(ValueError):
        sched.check_replay_movement(14,30,source_share=.66)
    sched.check_replay_movement(0,5)


def test_footage_the_operator_excluded_is_never_replayed(campaign, monkeypatch):
    from trueskate_ai import excluded_footage
    recordings, export, _, _, _ = campaign
    movie = Path(json.loads(recordings.read_text())['recordings'][0]['video'])
    assert list(replay.load_sources(recordings, export)) == ['human']
    monkeypatch.setitem(excluded_footage.EXCLUDED, hashlib.sha256(movie.read_bytes()).hexdigest(),
                        dict(bytes=movie.stat().st_size, reason='side camera'))
    assert replay.load_sources(recordings, export) == {}
    with pytest.raises(ValueError, match='included human'):
        replay.load_source(recordings, export, 'human')
