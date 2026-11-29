"""Regressions through the real producer, compression, receiver clock and targets."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import random
import numpy as np
import pytest
from trueskate_ai.collection import pico_gestures as pg, pico_motion_alignment as ma
from trueskate_ai.collection.pico_trajectory import reconstruct, VERSION, SAMPLER, METHOD
from trueskate_ai.control.pico_timed_path import VERSION as TIMED_VERSION
from trueskate_ai.model2.execution_trace import Submission, receiver_slot_us
from trueskate_ai.model1 import pico_clips as pc


def production_meta(gestures, seconds=2.5, reset=False):
    knots, lead = pg.knots(gestures,seconds,reset=reset)
    path=Path(__file__).resolve().parents[1]/'scripts/ops/collect_pico_gestures.py'
    fn=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='transitions')
    ns={'Submission':Submission};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    receipts=[Submission(1,i,receiver_slot_us(0,i),tuple((bool(k.mask>>f&1),k.coords[2*f],k.coords[2*f+1]) for f in range(3))) for i,k in enumerate(knots)]
    return dict(player=dict(origin_board_us=0,first_tick=0,status='passed',submitted=len(receipts),completed=len(receipts)),first_gesture_tick=lead,knot_count=len(knots),
                gestures=gestures,transitions=ns['transitions'](receipts))


def hold():
    return dict(finger=0,family='hold',onset_ms=100.,times_ms=[0.,800.,840.],xs=[.2,.2,.8],ys=[.4,.4,.4])


@pytest.mark.parametrize('record_version,player_version', [
    (None, None), (VERSION, None), (None, VERSION), (VERSION, VERSION),
    (TIMED_VERSION, None), (None, TIMED_VERSION), (VERSION, TIMED_VERSION),
    (TIMED_VERSION, VERSION), (TIMED_VERSION, TIMED_VERSION),
])
def test_legacy_reconstruction_checks_both_version_fields(record_version, player_version):
    meta = production_meta([hold()])
    if record_version is not None:
        knots, _ = pg.knots(meta['gestures'], 2.5, reset=False)
        meta.update(trajectory_version=record_version, scheduled_knots=[[k.mask, *k.coords] for k in knots])
    if player_version is not None:
        meta['player']['trajectory_version'] = player_version
    if all(version in (None, VERSION) for version in (record_version, player_version)):
        assert reconstruct(meta)[3]['version'] == VERSION
    else:
        with pytest.raises(ValueError, match='unsupported trajectory version'):
            reconstruct(meta)


def test_compressed_hold_reconstructs_without_smearing_through_training_targets():
    meta=production_meta([hold()]);pts=np.arange(150)/60
    t,s,c,d=reconstruct(meta)
    sampled=ma.aligned_states(meta,pts,0,0)
    assert np.allclose(sampled[6:55,0,1],.2)
    starts=pc.clip_starts(sampled,pts,contacts=c)
    assert starts
    clip=pc.clip_meta(sampled,pts,starts[0],recording='hold')
    targets=pc.targets(clip,sampled[starts[0]:starts[0]+120])
    # Review rings use command_points, the exact same positions as training.
    ring=np.array(clip['strokes'][0]['command_points'])
    assert np.array_equal(ring,targets['xy'][targets['mask']])
    assert d['max_execution_error_us']==0


@pytest.mark.parametrize('family',list(pg.FAMILIES))
def test_generated_families_and_overlapping_fingers_roundtrip(family):
    rng=random.Random(18)
    g=pg.sample_gesture(rng,family=family)|dict(onset_ms=100.)
    h=pg.sample_gesture(rng,finger=1,family='tap')|dict(onset_ms=305.)
    meta=production_meta([g,h],reset=True)
    t,s,c,d=reconstruct(meta)
    assert len(c)==3 # reset and both gestures
    assert np.allclose(ma.aligned_states(meta,t,0,0),s)


@pytest.mark.parametrize('problem',['truncated','duplicate','badstate','missingchange','late','ticks','version','execution'])
def test_incomplete_or_ambiguous_evidence_refused(problem):
    m=production_meta([hold()])
    if problem=='truncated':m['transitions'].pop()
    if problem=='duplicate':m['transitions'].insert(1,m['transitions'][0])
    if problem=='badstate':m['transitions'][1][2]=15000
    if problem=='missingchange':m['transitions'].pop(2)
    if problem=='late':m['transitions'][2][0]+=501
    if problem=='ticks':m['gestures'][0]['up_tick']+=1
    if problem=='version':m['trajectory_version']='unknown'
    if problem=='execution':m['player'].pop('completed')
    with pytest.raises(ValueError):reconstruct(m)


def test_hidden_second_finger_and_unsampled_first_finger_refuse_clip():
    g=dict(finger=0,family='straight',onset_ms=100.,times_ms=[0.,500.],xs=[.2,.6],ys=[.4,.4])
    h=dict(finger=1,family='tap',onset_ms=305.,times_ms=[0.,20.],xs=[.7,.7],ys=[.6,.6])
    pts=np.delete(np.arange(121)/60+.002,19)
    m=production_meta([g,h]);kt,ks,c,_=reconstruct(m)
    states=ma.aligned_states(m,pts,0,0)
    assert not states[:,1].any()
    assert pc.clip_starts(states,pts)==[0]
    assert pc.clip_starts(states,pts,contacts=c)==[]
    # A whole first-finger tap between frames is also rejected.
    c=c.copy();c[1,0]=0;c[1,1:]=[.702,.710]
    assert pc.clip_starts(states,pts,contacts=c)==[]


def observations(offsets=None):
    rows=[]
    for g in range(10):
        for j in range(4):
            v=1+g*3+j/60
            o=.8 if offsets is None else offsets(g,j)
            rows.append(dict(gesture=g,video_s=v,board_s=v-o,offset_s=o))
    return rows


def test_motion_fit_rejects_contradictions_static_tracks_and_poor_coverage():
    assert ma.fit_motion_offset(observations(),duration_s=30)['ok']
    for rows in [observations(lambda g,j:.76 if j%2 else .84),
                 observations(lambda g,j:.8 if g%2 else .9)]:
        f=ma.fit_motion_offset(rows,duration_s=30)
        assert not f['ok'] and f['reason'] != 'ok'
    rows=observations()
    for r in rows:r['board_s']=r['gesture']*3+.2
    assert not ma.fit_motion_offset(rows,duration_s=30)['ok']
    assert not ma.fit_motion_offset(observations(),duration_s=300)['ok']


def test_speed_change_or_hold_is_not_a_spatial_anchor():
    t=np.arange(0,.501,1/60)
    x=np.where(t<.2,t*.5,.1+(t-.2)*2)
    xy=np.column_stack([x,np.full(len(t),.5)])
    assert ma.moving_tip(np.full((896,414),100.),t,xy,.2) is None


def write_bundle(root, split='train'):
    root.mkdir();(root/'frames').mkdir();(root/'labels').mkdir()
    m=production_meta([hold()]);pts=np.arange(150)/60;s=ma.aligned_states(m,pts,0,0);kt,ks,c,_=reconstruct(m)
    np.savez_compressed(root/'frames/r.npz',frames=np.zeros((150,pc.IMAGE_HEIGHT,pc.IMAGE_WIDTH,3),np.uint8))
    from trueskate_ai.collection import pico_timing as timing
    mapping=dict(ok=True,alignment_version=timing.VERSION,drift=0.,excluded_intervals=[],regions=[
        dict(id=0,offset_s=0.,board_start_s=0.,board_end_s=float(kt[-1]),video_start_s=0.,video_end_s=float(kt[-1]),
             anchor_gestures=[1,2,3,4,5,6,7,8],empirical_error=dict(gestures=8,observations=24,p90_s=0.,max_s=0.))])
    spatial=dict(method='independent-native-edge-v1',source_video_identity='b'*64,measurements=[dict(region=0,gesture=10+j%2,
        frame=j,video_s=j/60,spatial_error_normalized=0.,timing_error_s=0.,speed_normalized_s=100.) for j in range(4)])
    payload=timing.mapped_payload(kt,ks,c,pts,mapping,spatial_evidence=spatial)
    np.savez_compressed(root/'labels/r.npz',**payload,
                        target_version='complete-source-v1',decoder_version='pico-path-v1',trajectory_version=VERSION,
                        sampler_version=SAMPLER,alignment_method=METHOD,source_identity='a'*64,source_video_identity='b'*64)
    provenance=pc.read_labels(root/'labels/r.npz')[-1]
    entry=dict(recording='r',split=split,starts=pc.admitted_starts(s,pts,c,*pc.source_labels(root/'labels/r.npz'))[0],frames='frames/r.npz',labels='labels/r.npz',
               provenance=provenance,labels_sha256=pc.file_hash(root/'labels/r.npz'),frames_sha256=pc.frame_hash(root/'frames/r.npz')[0])
    (root/'bundle.json').write_text(json.dumps(dict(kind=pc.KIND,version=pc.VERSION,stride=60,
        image_height=pc.IMAGE_HEIGHT,image_width=pc.IMAGE_WIDTH,recordings=[entry])))
    return root


def test_bundle_expand_cpu_loader_and_label_tamper(tmp_path):
    root=write_bundle(tmp_path/'store');identity=pc.bundle_hash(root)
    local=pc.expand(root,tmp_path/'expanded')
    assert pc.bundle_hash(local)==identity
    dataset=pc.PicoClipDataset(local,'train');item=dataset[0]
    assert item['video'].shape==(120,3,pc.IMAGE_HEIGHT,pc.IMAGE_WIDTH)
    with np.load(local/'labels/r.npz') as d:data={k:d[k] for k in d.files}
    data['states'][10,0,1]=.8;np.savez(local/'labels/r.npz',**data)
    with pytest.raises(ValueError,match='changed label|mapping-derived'):pc.bundle_hash(local)
    with pytest.raises(ValueError):pc.PicoClipDataset(local,'train')
    index=json.loads((local/'bundle.json').read_text())
    index['recordings'][0]['labels_sha256']=pc.file_hash(local/'labels/r.npz')
    (local/'bundle.json').write_text(json.dumps(index))
    with pytest.raises(ValueError,match='mapping-derived|admission changed'): pc.bundle_hash(local)
    assert pc.file_hash(local/'bundle.json')!=identity


@pytest.mark.parametrize('problem',['frame','duplicate','menu','legacy'])
def test_bundle_content_and_admission_guards(tmp_path,problem):
    root=write_bundle(tmp_path/'store');p=root/'bundle.json';index=json.loads(p.read_text())
    if problem=='frame':np.savez(root/'frames/r.npz',frames=np.zeros((149,pc.IMAGE_HEIGHT,pc.IMAGE_WIDTH,3),np.uint8))
    if problem=='duplicate':index['recordings'].append(index['recordings'][0]|dict(split='validation'))
    if problem=='menu':(root/'.menu').touch()
    if problem=='legacy':index.pop('version')
    p.write_text(json.dumps(index))
    with pytest.raises(ValueError):pc.bundle_hash(root)


def test_checkpoint_resume_binds_corrected_bundle_identity(tmp_path):
    from trueskate_ai.model1.trick.training import Recipe, train
    root=write_bundle(tmp_path/'store');p=root/'bundle.json';index=json.loads(p.read_text())
    second=dict(index['recordings'][0],recording='other',split='validation',labels='labels/other.npz')
    with np.load(root/'labels/r.npz') as d:payload={k:d[k] for k in d.files}
    payload['source_video_identity']=np.array('c'*64)
    spatial=json.loads(str(payload['spatial_evidence_json']));spatial['source_video_identity']='c'*64
    payload['spatial_evidence_json']=json.dumps(spatial)
    np.savez(root/second['labels'],**payload)
    second['provenance']=pc.read_labels(root/second['labels'])[-1]
    second['labels_sha256']=pc.file_hash(root/second['labels'])
    index['recordings'].append(second);p.write_text(json.dumps(index))
    local=pc.expand(root,tmp_path/'local')
    recipe=Recipe(epochs=1,base_channels=4,batch_size=1)
    train(local,tmp_path/'run',recipe=recipe,pico=True)
    # A different, internally valid bundle cannot resume the first checkpoint.
    q=local/'bundle.json';index=json.loads(q.read_text());index['note']='new processing identity'
    q.write_text(json.dumps(index))
    with pytest.raises(ValueError,match='config|identity|differ|recipe'):
        train(local,tmp_path/'run',recipe=recipe,pico=True,resume=True)


def test_identical_static_orange_image_never_becomes_moving_evidence():
    from trueskate_ai.collection.pico_labels import WIDTH, HEIGHT
    yy=np.arange(HEIGHT)[:,None];xs=np.arange(WIDTH)
    profile=sum(np.exp(-age/.09)*np.exp(-(xs-(20+1000*(.18-age)))**2/(2*5**2))
                for age in np.arange(0,.8,.001))
    profile*=100/profile.max()
    score=np.exp(-(yy-HEIGHT*.5)**2/(2*5**2))*profile[None,:]
    bgr=np.stack([np.full_like(score,40),40+score*.5,40+score],axis=-1).astype(np.uint8)
    static=ma.colour_score(bgr);rows=[]
    for g in range(8):
        local=np.arange(0,.351,.002);times=g+local
        xy=np.column_stack([(20+1000*local)/WIDTH,np.full(len(local),.5)])
        for centre in g+np.array([.18,.196666667,.213333333]):
            tip=ma.moving_tip(static,times,xy,centre)
            if tip:rows.append(dict(gesture=g,video_s=centre+.8,offset_s=centre+.8-tip['board_s'],**tip))
    assert len(rows)>=24 # Fails for observed progression, not absent detections.
    fit=ma.fit_motion_offset(rows,duration_s=9.)
    assert not fit['ok'] and fit['rejected_observations']


@pytest.mark.parametrize('v0,v1',[(1200,300),(600,2400),(0,1200),(1200,0)])
def test_rendered_speed_change_bias_reproduction_is_excluded(v0,v1):
    from trueskate_ai.collection.pico_labels import WIDTH, HEIGHT
    truth=.2;change=.19;t=np.arange(0,.401,.001);xs=np.arange(WIDTH);yy=np.arange(HEIGHT)[:,None]
    def pos(q):
        return 200+v0*np.minimum(q,change)+v1*np.maximum(q-change,0)-(v0*min(truth,change)+v1*max(truth-change,0))
    xy=np.column_stack([pos(t)/WIDTH,np.full(len(t),.5)])
    profile=sum(np.exp(-age/.09)*np.exp(-(xs-pos(truth-age))**2/(2*8**2)) for age in np.arange(0,.8,.001))
    profile*=100/profile.max();score=np.exp(-(yy-HEIGHT*.5)**2/(2*8**2))*profile[None,:]
    assert ma.moving_tip(score,t,xy,truth) is None


def test_normal_bundle_builder_decodes_exact_counts_and_rejects_source_markers(tmp_path):
    import importlib.util
    import subprocess
    path=Path(__file__).resolve().parents[1]/'scripts/model1/build_pico_bundle.py'
    spec=importlib.util.spec_from_file_location('corrected_pico_builder',path)
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    store=write_bundle(tmp_path/'fixture')
    source=tmp_path/'soak';source.mkdir();label=source/'segment-1.labels.npz'
    with np.load(store/'labels/r.npz') as d:payload={k:d[k] for k in d.files}
    video=source/'segment-1.mp4'
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',
                    f'color=c=black:s={pc.IMAGE_WIDTH}x{pc.IMAGE_HEIGHT}:r=60',
                    '-frames:v','151','-c:v','libx264','-threads','1',str(video)],check=True)
    payload['source_video_identity']=np.array(pc.file_hash(video))
    spatial=json.loads(str(payload['spatial_evidence_json']));spatial['source_video_identity']=pc.file_hash(video)
    payload['spatial_evidence_json']=json.dumps(spatial);np.savez(label,**payload)
    out=tmp_path/'out';(out/'frames').mkdir(parents=True);(out/'labels').mkdir()
    # More decoded frames than timestamps is also a mismatch, never truncate it.
    with pytest.raises(ValueError,match='decoded frames'):builder.one((label,out,60,False))
    (source/'.menu').touch()
    with pytest.raises(ValueError,match='contamination'):builder.one((label,out,60,True))


def test_upload_rejects_unversioned_bundle_before_any_cloud_import(tmp_path):
    import importlib.util
    path=Path(__file__).resolve().parents[1]/'scripts/model1/train_trick_modal.py'
    spec=importlib.util.spec_from_file_location('pico_upload_contract',path)
    wrapper=importlib.util.module_from_spec(spec);spec.loader.exec_module(wrapper)
    (tmp_path/'bundle.json').write_text(json.dumps(dict(kind=pc.KIND,recordings=[])))
    with pytest.raises(ValueError,match='legacy'):wrapper.upload_pico(tmp_path)


def test_cold_onset_initialization_writes_only_new_run_and_no_failed_labels(tmp_path):
    import importlib.util
    import subprocess
    path=Path(__file__).resolve().parents[1]/'scripts/ops/align_pico_motion.py'
    spec=importlib.util.spec_from_file_location('pico_cold_alignment',path)
    aligner=importlib.util.module_from_spec(spec);spec.loader.exec_module(aligner)
    segment=tmp_path/'segment.json';segment.write_text(json.dumps(production_meta([hold()])))
    subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=black:s=128x288:r=60',
                    '-frames:v','150','-c:v','libx264','-threads','1',str(segment.with_suffix('.mp4'))],check=True)
    before=segment.read_bytes()
    assert not aligner.align(segment,tmp_path/'new',0.)
    assert segment.read_bytes()==before and not segment.with_suffix('.onsets.json').exists()
    assert (tmp_path/'new/onsets.json').exists() and not (tmp_path/'new/labels.npz').exists()
    report=json.loads((tmp_path/'new/alignment.json').read_text())
    assert report['fit']['ok'] is False and 'onset initialization' in report['fit']['reason']


def test_eight_of_fifteen_agreeing_gestures_cannot_discard_the_rest():
    rows=[]
    for g in range(15):
        offset=.8 if g%2==0 else .9
        for j in range(3):
            video=1+g*2+j/60
            rows.append(dict(gesture=g,video_s=video,board_s=video-offset,offset_s=offset))
    fit=ma.fit_motion_offset(rows,duration_s=30)
    assert fit['gestures']==8 and fit['retained_fraction']==8/15
    assert not fit['ok'] and fit['reason']=='fewer than 80% retained anchor gestures'


def test_within_gesture_scatter_cannot_be_hidden_by_consistent_medians():
    rows=[]
    for g in range(10):
        for j in range(4):
            # Net observed progression agrees; internal residuals still disagree.
            video=1+g*3+j*.3;offset=.76 if j%2 else .84
            rows.append(dict(gesture=g,video_s=video,board_s=video-offset,offset_s=offset))
    fit=ma.fit_motion_offset(rows,duration_s=30)
    assert not fit['ok']
    assert all(t['p90_observation_residual_ms']>39 for t in fit['track_diagnostics'])


def test_separate_plans_without_an_executed_lift_are_ambiguous():
    first=dict(finger=0,onset_ms=100.,times_ms=[0.,20.],xs=[.2,.3],ys=[.4,.4])
    second=dict(finger=0,onset_ms=125.,times_ms=[0.,20.],xs=[.7,.8],ys=[.4,.4])
    meta=production_meta([first,second])
    with pytest.raises(ValueError,match='distinct executed lift'):reconstruct(meta)


def test_review_export_preserves_native_times_and_training_coordinates(tmp_path,monkeypatch):
    import importlib.util
    import sys
    path=Path(__file__).resolve().parents[1]/'scripts/model1/pico_review_clips.py'
    spec=importlib.util.spec_from_file_location('corrected_pico_review',path)
    reviewer=importlib.util.module_from_spec(spec);spec.loader.exec_module(reviewer)
    store=write_bundle(tmp_path/'fixture');source=tmp_path/'soak';source.mkdir()
    video=source/'segment.mp4';video.write_bytes(b'synthetic native video fixture')
    with np.load(store/'labels/r.npz') as d:payload={k:d[k] for k in d.files}
    payload['source_video_identity']=np.array(pc.file_hash(video))
    spatial=json.loads(str(payload['spatial_evidence_json']));spatial['source_video_identity']=pc.file_hash(video)
    payload['spatial_evidence_json']=json.dumps(spatial)
    np.savez(source/'segment.labels.npz',**payload)
    def export(command,**kwargs):Path(command[-1]).write_bytes(b'synthetic review clip')
    monkeypatch.setattr(reviewer.subprocess,'run',export)
    monkeypatch.setattr(sys,'argv',['pico_review_clips',str(source),'--out',str(tmp_path/'review'),'--count','1'])
    reviewer.main()
    meta=json.loads(next((tmp_path/'review').glob('recordings/*/*/meta.json')).read_text())
    states,pts,contacts,_=pc.read_labels(source/'segment.labels.npz')
    start=meta['source_start_frame'];expected=pc.clip_meta(states,pts,start,recording=meta['recording'],source=pc.source_labels(source/'segment.labels.npz')[0])
    assert meta['strokes'][0]['times_ms']==expected['strokes'][0]['times_ms']
    target=pc.targets(meta,states[start:start+120])
    row=meta['strokes'][0]
    at=np.array(meta['frame_times_s'])[target['mask']]-row['onset_s']
    points=np.array(row['command_points'])
    ring=np.column_stack([np.interp(at,np.array(row['times_ms'])/1000,points[:,axis]) for axis in (0,1)])
    assert np.allclose(ring,target['xy'][target['mask']],atol=1e-6)
    assert meta['run_kind']=='pico-corrected-review'
    assert json.loads(next((tmp_path/'review').glob('recordings/*/admission.json')).read_text())['review_only']
