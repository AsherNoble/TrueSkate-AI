from pathlib import Path
import sys
from uuid import uuid4
import json

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths.frame_witness import cadence
from xr2_timed_paths.frame_witness.cadence_pixels import associate


def series():
    dt=np.ones(150)
    dt[34]=3
    dt[52]=6
    game=1100+np.r_[0,np.cumsum(dt)]/60
    first=12
    native=np.r_[np.arange(first)/60,(game-game[0])+first/60]
    motion=np.ones((len(native)-1,4))*3
    return native,game,motion


def test_two_physical_repeat_lengths_identify_clock_without_timestamp_prior():
    native,game,motion=series()
    result=associate(native,game,[34,52],motion,lambda _:True)
    assert result['shift']==12
    assert (result['first'],result['last'])==(12,162)
    assert result['max_difference_ms']<1e-7 and result['opposite_anchor_ms']<1e-7
    assert [r['refreshes'] for r in result['anchors']]==[3,6]
    # A recorder-only dropout splits the supported region even with perfect anchor fits.
    result=associate(np.delete(native,110),game,[34,52],np.delete(motion,110,axis=0),lambda _:True)
    assert result['last']==109


@pytest.mark.parametrize('bad',['stationary','transition','repeated-motif','no-physical-repeat','single-duration'])
def test_absent_or_ambiguous_display_fingerprint_has_no_clock(bad):
    native,game,motion=series()
    holds=[34,52]
    layout=lambda _:True
    if bad=='stationary':motion[:]=.005
    if bad=='transition':layout=lambda _:False
    if bad=='repeated-motif':
        native=np.r_[native,native+native[-1]+1.]
        motion=np.ones((len(native)-1,4))*3
    if bad=='no-physical-repeat':holds=[]
    if bad=='single-duration':holds=[34]
    with pytest.raises(ValueError,match='one distinctive'):
        associate(native,game,holds,motion,layout)


def test_training_export_excludes_wda_only_clock_probe(tmp_path):
    from xr2_timed_paths.export_game_labels import compute
    (tmp_path/'switch-instruments').mkdir()
    proof,labels=compute(tmp_path,tmp_path)
    assert labels is None and proof['status']=='withheld'


def test_qualification_requires_same_original_verified_game_push(tmp_path):
    from hashlib import sha256
    uid=uuid4()
    (tmp_path/'before-dispatch.png').write_bytes(b'original scene')
    intent=dict(gesture={'name':'push','transport':'wda_perform_trick_gestures'},recording_uuid=str(uid),
                scene={'park':{'park':'Workshop','screenshot_sha256':sha256(b'original scene').hexdigest()}})
    (tmp_path/'push-intent.json').write_text(json.dumps(intent))
    (tmp_path/'push-response.json').write_text(json.dumps(dict(recording_uuid=str(uid),acknowledged=True)))
    cadence.check_prelude(tmp_path,uid)
    (tmp_path/'before-dispatch.png').write_bytes(b'wrong')
    with pytest.raises(ValueError,match='warm-up'):
        cadence.check_prelude(tmp_path,uid)



def test_new_park_diagnostic_is_bound_to_its_own_settled_reference(tmp_path,monkeypatch):
    from hashlib import sha256
    uid=uuid4()
    reference=tmp_path/'reference.png'
    reference.write_bytes(b'inbound park reference')
    (tmp_path/'before-dispatch.png').write_bytes(b'original scene')
    (tmp_path/'recording.json').write_text(json.dumps(dict(uuid=str(uid))))
    intent=dict(gesture={'name':'push','transport':'wda_perform_trick_gestures'},recording_uuid=str(uid),
                scene={'park':{'park':'Skatepark: Inbound',
                               'reference_sha256':sha256(reference.read_bytes()).hexdigest(),
                               'screenshot_sha256':sha256(b'original scene').hexdigest()}})
    (tmp_path/'push-intent.json').write_text(json.dumps(intent))
    (tmp_path/'push-response.json').write_text(json.dumps(dict(recording_uuid=str(uid),acknowledged=True)))
    monkeypatch.setattr('collect_pico_gestures.verify_workshop',lambda *a,**k:None)
    monkeypatch.setattr(cadence,'measure',lambda folder:dict(recording_uuid=str(uid),match={'anchors':[1,2]},
          matched_frames=500,display_evidence_sha256={'display.ktrace':'a'*64}))
    result=cadence.qualify_diagnostic(tmp_path,park='Skatepark: Inbound',reference=reference)
    assert result['park']=='Skatepark: Inbound'
    with pytest.raises(ValueError,match='guarded park'):
        cadence.qualify_diagnostic(tmp_path,park='SLS 2016 Newark',reference=reference)
    reference.write_bytes(b'different reference')
    with pytest.raises(ValueError,match='guarded park'):
        cadence.qualify_diagnostic(tmp_path,park='Skatepark: Inbound',reference=reference)


def test_game_coast_banner_can_use_authenticated_same_recording_pre_dispatch_layout(tmp_path,monkeypatch):
    import cv2
    from hashlib import sha256
    uid=uuid4()
    rng=np.random.default_rng(20261129)
    stable=rng.integers(0,256,size=(448,207),dtype=np.uint8)
    covered=stable.copy()
    covered[:60,:]=24
    shot=tmp_path/'game-coast-opening.png'
    before=tmp_path/'before-dispatch.png'
    cv2.imwrite(str(shot),covered)
    cv2.imwrite(str(before),stable)
    intent=dict(gesture={'name':'push','transport':'wda_perform_trick_gestures'},recording_uuid=str(uid),
                scene={'park':{'park':'Skatepark: Inbound','screenshot_sha256':sha256(before.read_bytes()).hexdigest()}})
    (tmp_path/'push-intent.json').write_text(json.dumps(intent))
    (tmp_path/'push-response.json').write_text(json.dumps(dict(recording_uuid=str(uid),acknowledged=True)))
    native,game,motion=series()
    frames=np.repeat(stable[None,:,:],len(native),axis=0)
    monkeypatch.setattr(cadence,'scenery_differences',lambda _:motion)
    assert not cadence.layout_matches(stable,covered)
    assert cadence.layout_matches(stable,stable)
    result=cadence.associate_layout(tmp_path,uid,shot,native,game,[34,52],frames)
    assert result['shift']==12 and [r['refreshes'] for r in result['anchors']]==[3,6]
    # An altered screenshot cannot support the fallback.
    cv2.imwrite(str(before),covered)
    with pytest.raises(ValueError,match='warm-up'):
        cadence.associate_layout(tmp_path,uid,shot,native,game,[34,52],frames)


def test_successful_or_ambiguous_historical_layout_never_tries_another_reference(tmp_path,monkeypatch):
    import cv2
    rng=np.random.default_rng(1)
    stable=rng.integers(0,256,size=(448,207),dtype=np.uint8)
    shot=tmp_path/'game-coast-opening.png'
    cv2.imwrite(str(shot),stable)
    native,game,motion=series()
    frames=np.repeat(stable[None,:,:],len(native),axis=0)
    monkeypatch.setattr(cadence,'scenery_differences',lambda _:motion)
    monkeypatch.setattr(cadence,'check_prelude',lambda *a,**k:pytest.fail('unexpected alternate layout'))
    assert cadence.associate_layout(tmp_path,uuid4(),shot,native,game,[34,52],frames)==associate(
        native,game,[34,52],motion,lambda _:True)
    monkeypatch.setattr(cadence,'associate',lambda *a,**k:(_ for _ in ()).throw(
        ValueError('expected one distinctive moving-game display alignment, observed 2')))
    with pytest.raises(ValueError,match='observed 2'):
        cadence.associate_layout(tmp_path,uuid4(),shot,native,game,[34,52],frames)


def test_raw_diagnostic_fingerprint_requires_unique_match_after_both_layouts_fail(tmp_path,monkeypatch):
    import cv2
    from hashlib import sha256
    uid=uuid4()
    stable=np.random.default_rng(17).integers(0,256,size=(448,207),dtype=np.uint8)
    blank=np.full_like(stable,24)
    shot=tmp_path/'game-coast-opening.png'
    before=tmp_path/'before-dispatch.png'
    cv2.imwrite(str(shot),blank)
    cv2.imwrite(str(before),blank)
    (tmp_path/'game-coast.json').write_text('{}')
    intent=dict(gesture={'name':'push','transport':'wda_perform_trick_gestures'},recording_uuid=str(uid),
                scene={'park':{'park':'Skatepark: Inbound','screenshot_sha256':sha256(before.read_bytes()).hexdigest()}})
    (tmp_path/'push-intent.json').write_text(json.dumps(intent))
    (tmp_path/'push-response.json').write_text(json.dumps(dict(recording_uuid=str(uid),acknowledged=True)))
    native,game,motion=series()
    frames=np.repeat(stable[None,:,:],len(native),axis=0)
    monkeypatch.setattr(cadence,'scenery_differences',lambda _:motion)
    result=cadence.associate_layout(tmp_path,uid,shot,native,game,[34,52],frames)
    assert result['layout_evidence']=='authenticated-coast-anchor-bracket' and result['shift']==12
    # Raw fallback remains disabled for stock motion.
    with pytest.raises(ValueError,match='observed 0'):
        cadence.associate_layout(tmp_path,uid,shot,native,game,[34,52],frames,stock=True)
    # Raw repeated fingerprints cannot choose a scope-favouring alignment.
    native=np.r_[native,native+native[-1]+1.]
    motion=np.ones((len(native)-1,4))*3
    frames=np.repeat(stable[None,:,:],len(native),axis=0)
    with pytest.raises(ValueError,match='observed 2'):
        cadence.associate_layout(tmp_path,uid,shot,native,game,[34,52],frames)


@pytest.fixture
def authenticated_scope(tmp_path,monkeypatch):
    import cv2
    from hashlib import sha256
    from types import SimpleNamespace
    from xr2_timed_paths.replaykit import game_scope
    from record_pico_kickflips import GAME
    uid=str(uuid4())
    run='diagnostic'
    gray=np.random.default_rng(2).integers(0,256,size=(896,414),dtype=np.uint8)
    def screenshot(phase,begin,end):
        path=tmp_path/f'game-coast-{phase}.png'
        cv2.imwrite(str(path),gray)
        return dict(image=path.name,sha256=sha256(path.read_bytes()).hexdigest(),host_begin_s=begin,host_end_s=end)
    (tmp_path/'game-coast.json').write_text(json.dumps(dict(run=run,recording_uuid=uid,game=GAME,
        opening=screenshot('opening',1.5,3.5),closing=screenshot('closing',8.5,9.5),checks=[4.5,6.0,7.5])))
    # Clock fitting is independently covered; isolate the screenshot/authenticated
    # bracket on a simple positive affine map with nonzero uncertainty here.
    exchanges=[dict(run=run,stage=stage,host_send_s=i,phone_receive_s=i,phone_send_s=i,
                    host_receive_s=i+.001,holdout=False)
               for i,stage in enumerate(('opening','closing'))]
    (tmp_path/'phone-clock.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in exchanges))
    monkeypatch.setattr(game_scope,'fit',lambda _:SimpleNamespace(
        metrics={'heldout_centerline_max_violation_ms':0},bounds=lambda t:(t-.0005,t+.0005),support=(0,12)))
    h,w=gray.shape
    xs=(w*(.08+.84*(np.arange(80)+.5)/80)).astype(int)
    ys=(h*(.18+.70*(np.arange(128)+.5)/128)).astype(int)
    cells=((gray[np.ix_(ys,xs)].reshape(32,4,20,4).sum(axis=(1,3))+8)//16).ravel()
    pts=np.arange(12,dtype=float)
    grids=np.repeat(cells[None,:],len(pts),axis=0)
    model=dict(phone_origin_s=0.,native_origin_s=0.,phone_seconds_per_video_second=1.,heldout_max_absolute_ms=1.)
    return game_scope,run,uid,pts,grids,model


def test_authenticated_raw_anchor_inside_opening_request_does_not_expand_normal_game_scope(tmp_path,authenticated_scope):
    module,*args=authenticated_scope
    anchors=[dict(native_frame=2,refreshes=3),dict(native_frame=5,refreshes=2)]
    assert module.game_frame_bounds(tmp_path,*args,coast_anchors=anchors)==(4,8)
    assert module.game_frame_bounds(tmp_path,*args)==(4,8)


@pytest.mark.parametrize('bad_anchor',[0,1,8,9,11])
def test_raw_anchor_requires_both_full_endpoint_intervals_inside_diagnostic_bracket(tmp_path,authenticated_scope,bad_anchor):
    module,*args=authenticated_scope
    anchors=[dict(native_frame=bad_anchor,refreshes=3),dict(native_frame=5,refreshes=2)]
    with pytest.raises(ValueError,match='anchor endpoints exceed'):
        module.game_frame_bounds(tmp_path,*args,coast_anchors=anchors)


def test_raw_diagnostic_scope_rejects_altered_or_invisible_screenshot(tmp_path,authenticated_scope):
    module,run,uid,pts,grids,model=authenticated_scope
    anchors=[dict(native_frame=2,refreshes=3),dict(native_frame=5,refreshes=2)]
    with pytest.raises(ValueError,match='not seen'):
        module.game_frame_bounds(tmp_path,run,uid,pts,np.zeros_like(grids),model,coast_anchors=anchors)
    (tmp_path/'game-coast-opening.png').write_bytes(b'tampered')
    with pytest.raises(ValueError,match='screenshot content'):
        module.game_frame_bounds(tmp_path,run,uid,pts,grids,model,coast_anchors=anchors)


def test_opt_in_prior_diagnostic_cache_rehashes_raw_scene_code_and_positive_result(tmp_path,monkeypatch):
    from hashlib import sha256
    uid=uuid4()
    folder=tmp_path/'raw'
    folder.mkdir()
    reference=tmp_path/'reference.png'
    reference.write_bytes(b'independent reference')
    (folder/'before-dispatch.png').write_bytes(b'guarded push scenery')
    (folder/'recording.json').write_text(json.dumps(dict(uuid=str(uid))))
    intent=dict(gesture={'name':'push','transport':'wda_perform_trick_gestures'},recording_uuid=str(uid),
                scene={'park':{'park':'Skatepark: Inbound',
                               'reference_sha256':sha256(reference.read_bytes()).hexdigest(),
                               'screenshot_sha256':sha256(b'guarded push scenery').hexdigest()}})
    (folder/'push-intent.json').write_text(json.dumps(intent))
    (folder/'push-response.json').write_text(json.dumps(dict(recording_uuid=str(uid),acknowledged=True)))
    (folder/'marker-bookends.json').write_text(json.dumps(dict(phone_log='signed-phone.jsonl')))
    for name in ('export.json','native.mp4','native_pts.json','phone-clock.jsonl','signed-phone.jsonl',
                 'game-coast.json','game-coast-opening.png','game-coast-closing.png'):
        (folder/name).write_bytes(name.encode())
    (folder/'game-coast.json').write_text('{}')
    trace=folder/'switch-instruments'
    trace.mkdir()
    for name in ('display.ktrace','status.json','graphics-codes.json','timebase.json','timebase-after.json'):
        (trace/name).write_bytes(name.encode())
    calls=[]
    code=['v1']
    monkeypatch.setattr(cadence,'_diagnostic_code_identity',lambda:dict(code=code[0]))
    monkeypatch.setattr('collect_pico_gestures.verify_workshop',lambda *a,**k:calls.append('scene'))
    def measure(path):
        calls.append('raw measure')
        return dict(recording_uuid=str(uid),match={'anchors':[1,2]},matched_frames=500,
                    display_evidence_sha256={'display.ktrace':sha256((trace/'display.ktrace').read_bytes()).hexdigest()})
    monkeypatch.setattr(cadence,'measure',measure)
    cache=tmp_path/'cache'
    kwargs=dict(park='Skatepark: Inbound',reference=reference,cache_dir=cache)
    first=cadence.qualify_diagnostic(folder,**kwargs)
    assert calls==['scene','raw measure']
    assert cadence.qualify_diagnostic(folder,**kwargs)==first
    assert calls==['scene','raw measure','scene']
    # The raw consumed phone and trace files cannot be altered under a hit.
    (folder/'signed-phone.jsonl').write_text('changed input')
    assert cadence.qualify_diagnostic(folder,**kwargs)==first
    assert calls.count('raw measure')==2
    code[0]='v2'
    cadence.qualify_diagnostic(folder,**kwargs)
    assert calls.count('raw measure')==3
    path,=cache.glob('*.json')
    corrupt=json.loads(path.read_text())
    corrupt['result']['hitches']=100000
    path.write_text(json.dumps(corrupt))
    assert cadence.qualify_diagnostic(folder,**kwargs)==first
    assert calls.count('raw measure')==4
    # Wrong park/reference never consult or recompute a purported positive.
    with pytest.raises(ValueError,match='guarded park'):
        cadence.qualify_diagnostic(folder,**(kwargs|dict(park='SLS 2016 Newark')))
    reference.write_bytes(b'wrong reference')
    with pytest.raises(ValueError,match='guarded park'):
        cadence.qualify_diagnostic(folder,**kwargs)
    reference.write_bytes(b'independent reference')
    (folder/'before-dispatch.png').write_bytes(b'tampered screenshot')
    with pytest.raises(ValueError,match='guarded park'):
        cadence.qualify_diagnostic(folder,**kwargs)
    assert calls.count('raw measure')==4


def test_untrusted_prior_diagnostic_cache_path_cannot_supply_a_receipt(tmp_path,monkeypatch):
    folder=tmp_path/'diagnostic'
    folder.mkdir()
    scene=dict(park='Skatepark: Inbound')
    monkeypatch.setattr(cadence,'_diagnostic_scene',lambda *a:(uuid4(),scene))
    reference=tmp_path/'reference.png'
    reference.touch()
    cache=tmp_path/'cache'
    cache.mkdir()
    cache.chmod(0o777)
    with pytest.raises(ValueError,match='trusted local'):
        cadence.qualify_diagnostic(folder,park=scene['park'],reference=reference,cache_dir=cache)


def test_stock_raw_fingerprint_is_unique_and_only_provisional(tmp_path,monkeypatch):
    import cv2
    stable=np.random.default_rng(17).integers(0,256,size=(448,207),dtype=np.uint8)
    prelude=tmp_path/'cadence-prelude'; prelude.mkdir()
    shot=prelude/'before-dispatch.png'
    cv2.imwrite(str(shot),np.full_like(stable,24))
    native,game,motion=series()
    frames=np.repeat(stable[None,:,:],len(native),axis=0)
    monkeypatch.setattr(cadence,'scenery_differences',lambda _:motion)
    match=cadence.associate_layout(tmp_path,uuid4(),shot,native,game,[34,52],frames,stock=True)
    assert match['layout_evidence']=='authenticated-stock-reentry-anchor-bracket' and match['shift']==12
    # No candidate must still be rejected, and two identical raw patterns
    # must not be disambiguated by selecting the candidate inside scope.
    with pytest.raises(ValueError,match='observed 0'):
        cadence.associate_layout(tmp_path,uuid4(),shot,native,game,[34],frames,stock=True)
    native=np.r_[native,native+native[-1]+1.]
    motion=np.ones((len(native)-1,4))*3
    frames=np.repeat(stable[None,:,:],len(native),axis=0)
    with pytest.raises(ValueError,match='observed 2'):
        cadence.associate_layout(tmp_path,uuid4(),shot,native,game,[34,52],frames,stock=True)


@pytest.fixture
def authenticated_stock_scope(tmp_path,authenticated_scope):
    module,run,uid,pts,grids,model=authenticated_scope
    (tmp_path/'game-coast.json').unlink()
    shot=tmp_path/'before-dispatch.png'
    shot.write_bytes((tmp_path/'game-coast-opening.png').read_bytes())
    scene={'before_dispatch':{'park':{'screenshot_sha256':cadence.digest(shot)}}}
    (tmp_path/'scene.json').write_text(json.dumps(scene))
    events=[dict(event='start-confirmed',host_s=.1,uuid=uid),
            dict(event='opening-helper-ready',host_s=.9,recording_uuid=uid),
            dict(event='game-reentry-begin',host_s=1.,recording_uuid=uid),
            dict(event='game-activation-settled',host_s=1.59),
            dict(event='game-reentry-foreground',host_s=1.6,recording_uuid=uid),
            dict(event='cadence-reset-intent',host_s=3.3,recording_uuid=uid),
            dict(event='cadence-reset-acknowledged',host_s=3.4,recording_uuid=uid),
            dict(event='dispatch-scene',host_s=4.4,verified=True,screenshot=shot.name,
                 request_start_host_s=3.5,reply_end_host_s=4.3),
            dict(event='player-started',host_s=4.5),
            dict(event='board-disarmed',host_s=8.5)]
    def write_events():
        (tmp_path/'events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in events))
    write_events()
    return module,(run,uid,pts,grids,model),events,write_events


def test_stock_raw_reentry_anchors_do_not_expand_dispatched_scope(tmp_path,authenticated_stock_scope):
    module,args,_,_=authenticated_stock_scope
    anchors=[dict(native_frame=2,refreshes=3),dict(native_frame=5,refreshes=2)]
    assert module.game_frame_bounds(tmp_path,*args,stock_anchors=anchors)==(5,8)
    assert module.game_frame_bounds(tmp_path,*args)==(5,8)


@pytest.mark.parametrize('bad',[0,1,8,9,11])
def test_stock_raw_rejects_anchor_outside_reentry_disarm(tmp_path,authenticated_stock_scope,bad):
    module,args,_,_=authenticated_stock_scope
    anchors=[dict(native_frame=bad,refreshes=3),dict(native_frame=5,refreshes=2)]
    with pytest.raises(ValueError,match='anchor endpoints exceed authenticated stock'):
        module.game_frame_bounds(tmp_path,*args,stock_anchors=anchors)


@pytest.mark.parametrize('fault',['uuid','switch','duplicate','chronology','tamper'])
def test_stock_raw_requires_unchanged_authenticated_reentry_and_dispatch(tmp_path,authenticated_stock_scope,fault):
    module,args,events,write_events=authenticated_stock_scope
    anchors=[dict(native_frame=2,refreshes=3),dict(native_frame=5,refreshes=2)]
    if fault=='uuid':
        events[4]['recording_uuid']=str(uuid4())
    elif fault=='switch':
        events.insert(5,dict(event='helper-activated',host_s=2.7))
    elif fault=='duplicate':
        events.insert(5,dict(events[4],host_s=2.7))
    elif fault=='chronology':
        events[6]['host_s']=3.2
    else:
        (tmp_path/'before-dispatch.png').write_bytes(b'tampered')
    write_events()
    with pytest.raises(ValueError):
        module.game_frame_bounds(tmp_path,*args,stock_anchors=anchors)


def test_anchored_extension_never_pairs_extra_frame_and_splits_missing_physical_index():
    from xr2_timed_paths.frame_witness.cadence_pixels import extend_anchored_match
    pts=np.array([0,.016,.032,.048,.064,.080,.112,.128])
    phys=100+np.array([0,.016,.032,.064,.080,.096,.112])
    anchored=dict(first=0,last=2,first_game=0,last_game=2,offset_s=100.,max_difference_ms=.0001,anchors=[1,2])
    extended=extend_anchored_match(pts,phys,anchored,.005)
    assert extended['last']==6 and extended['last_game']==6
    assert extended['offset_s']==anchored['offset_s'] and extended['anchors']==anchored['anchors']
    assert extended['excluded_native_frames']==[3]  # no physical drawable at this movie PTS
    assert extended['split_before_native_frames']==[4,6]  # one extra movie frame, one missing game drawable
    assert extended['max_difference_ms']<=.001
    assert extended['extension']=='unique-injective-anchored-physical-timestamps'


def test_anchored_extension_stops_when_physical_pair_is_ambiguous():
    from xr2_timed_paths.frame_witness.cadence_pixels import extend_anchored_match
    pts=np.array([0,.016,.032,.048,.064])
    phys=100+np.array([0,.016,.032,.046,.050,.064])
    anchored=dict(first=0,last=2,first_game=0,last_game=2,offset_s=100.,max_difference_ms=.0001)
    assert extend_anchored_match(pts,phys,anchored,.005)==anchored
    with pytest.raises(ValueError,match='budget'):
        extend_anchored_match(pts,phys,anchored,.006)


def test_bidirectional_extension_proves_earlier_and_later_matches_without_refitting():
    from xr2_timed_paths.frame_witness.cadence_pixels import extend_anchored_match_bidirectional
    # Prefix extra native 1 and absent physical presentation between native 2,3;
    # suffix extra native 6 and absent native of physical index 8.
    pts=np.array([0,.016,.032,.064,.080,.096,.112,.128,.160])
    phys=100+np.array([0,.032,.048,.064,.080,.096,.128,.144,.160])
    anchored=dict(first=3,last=5,first_game=3,last_game=5,offset_s=100.,max_difference_ms=.001,anchors=[3,5])
    result=extend_anchored_match_bidirectional(pts,phys,anchored,.005)
    assert (result['first'],result['first_game'],result['last'],result['last_game'])==(0,0,8,8)
    assert result['excluded_native_frames']==[1,6]
    assert result['split_before_native_frames']==[2,3,7,8]
    assert result['offset_s']==anchored['offset_s'] and result['anchors']==anchored['anchors']
    assert result['max_difference_ms']==anchored['max_difference_ms']


def test_bidirectional_extension_rejects_ambiguous_prefix_but_retains_proven_suffix():
    from xr2_timed_paths.frame_witness.cadence_pixels import extend_anchored_match_bidirectional
    pts=np.array([0,.016,.032,.048,.064,.080]); phys=100+np.array([0,.014,.018,.032,.048,.064,.080])
    anchored=dict(first=2,last=3,first_game=3,last_game=4,offset_s=100.,max_difference_ms=.001)
    result=extend_anchored_match_bidirectional(pts,phys,anchored,.005)
    assert (result['first'],result['last'])==(2,5)
    assert result['excluded_native_frames']==[]


def test_absolute_clock_allows_recorder_skips_but_rejects_other_phases():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period=1/60
    steps=np.ones(160,dtype=int)
    holds=(17,41,78,123)
    steps[list(holds)]=[2,3,2,4]
    physical=1000+np.r_[0,np.cumsum(steps)]*period
    bounds={j:(physical[j]-period,physical[j+1]) for j in holds}
    keep=np.delete(np.arange(len(physical)),[30,60,96])
    pts=physical[keep]-999
    delta=np.ones((len(pts)-1,4))
    def scope(lo,hi):
        # Independent foreground screenshot bounds exclude remote matches,
        # while deliberately allowing several nearby refresh phases.
        return (0,len(pts)-1) if lo<999.15 and hi>998.85 else None
    result=absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001)
    assert result['offset_s']==pytest.approx(999)
    assert result['phase_components']['survived']==1
    assert len(result['anchors'])==4 and len(result['heldout_game_indices'])==2
    assert result['opposite_anchor_ms']<.001
    assert result['split_before_native_frames']==[30,59,94]
    assert result['excluded_native_frames']==[]


def test_absolute_same_duration_irregular_spacing_and_ambiguity():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period=1/60
    steps=np.ones(90,dtype=int)
    holds=(15,37,65)
    steps[list(holds)]=2
    physical=1000+np.r_[0,np.cumsum(steps)]*period
    bounds={j:(physical[j]-period,physical[j+1]) for j in holds}
    pts=physical-999
    delta=np.ones((len(pts)-1,4))
    result=absolute_phase_match(pts,physical,bounds,delta,lambda lo,hi:(0,len(pts)-1),.0049,.0001)
    assert result['offset_s']==pytest.approx(999)
    assert [r['refreshes'] for r in result['anchors']]==[2,2,2]
    # A second identical physical temporal pattern can support a second
    # phase. No motion contradiction exists when the proven scope has
    # insufficient coverage of either held-swap interval.
    full=np.r_[physical,physical+3]
    repeated=dict(bounds)
    repeated.update({j+len(physical):(a+3,b+3) for j,(a,b) in bounds.items()})
    with pytest.raises(ValueError,match='observed 2'):
        absolute_phase_match(pts,full,repeated,delta,lambda lo,hi:(0,len(pts)-1),.0049,.0001)

def test_diagnostic_absolute_profile_is_explicit_bound_and_never_rewrites_prior(tmp_path,monkeypatch):
    from xr2_timed_paths.frame_witness import cadence
    uid=uuid4()
    (tmp_path/'recording.json').write_text(json.dumps({'uuid':str(uid)}))
    assert cadence.diagnostic_profile(tmp_path,uid) is None
    calls=[]
    def fake(folder,**kwargs):
        calls.append(kwargs)
        return dict(recording_uuid=str(uid),match=dict(anchors=[{},{}]),matched_frames=12,
                    display_evidence_sha256={'display.ktrace':'a'*64})
    monkeypatch.setattr(cadence,'measure',fake)
    scene={'park':'Skateboard GB 2024','reference_sha256':'b'*64}
    old=cadence._diagnostic_result(tmp_path,uid,scene)
    assert 'alignment_profile' not in old and calls==[{}]
    cadence.opt_in_diagnostic_profile(tmp_path)
    new=cadence._diagnostic_result(tmp_path,uid,scene)
    assert new['alignment_profile']==cadence.DIAGNOSTIC_EQUAL_PAIR_PROFILE
    assert calls[-1]=={'alignment_profile':cadence.DIAGNOSTIC_EQUAL_PAIR_PROFILE}
    with pytest.raises(ValueError,match='mismatched'):
        cadence.diagnostic_profile(tmp_path,uuid4())
    with pytest.raises(FileExistsError):
        cadence.opt_in_diagnostic_profile(tmp_path)
    (tmp_path/'qualification.json').write_text('{}')
    with pytest.raises(ValueError,match='already-qualified'):
        cadence.opt_in_diagnostic_profile(tmp_path)


def test_candidate_scope_reuses_screenshots_without_changing_any_phase_decision(tmp_path,authenticated_scope,monkeypatch):
    module,run,uid,pts,grids,model=authenticated_scope
    from xr2_timed_paths.clock_envelope import Clock
    clock=Clock(0.,0.,np.array([[-.0005,0.],[.0005,0.]]),(0,12),
                {'heldout_centerline_max_violation_ms':0})
    monkeypatch.setattr(module,'fit',lambda _:clock)
    cache=module.CandidateScopeCache(tmp_path,run,uid,grids)
    def outcome(m,cache=None):
        try:
            return module.game_frame_bounds(tmp_path,run,uid,pts,grids,m,candidate_cache=cache)
        except ValueError as exc:
            return str(exc)
    for offset in (-20.,-1.,-.016,0.,.016,1.,20.):
        for pad in (.1,1.,4.,10.):
            candidate=dict(model,phone_origin_s=offset,heldout_max_absolute_ms=pad)
            assert outcome(candidate,cache)==outcome(candidate)
    assert len(cache.distances)==2
    cache.verify_unchanged()
    (tmp_path/'game-coast-opening.png').write_bytes(b'changed after candidate proof')
    with pytest.raises(ValueError,match='evidence changed'):
        cache.verify_unchanged()


def test_vector_affine_clock_bounds_identical_to_scalar():
    from xr2_timed_paths.clock_envelope import Clock
    rng=np.random.default_rng(612)
    clock=Clock(170312.5,66743.2,rng.normal(size=(12,2))*np.array([1e-3,1e-5]),
                (170312.,170500.),{},event_pad=.0001)
    times=170312.5+rng.uniform(-100,100,2048)
    scalar=np.array([clock.bounds(t) for t in times])
    assert np.array_equal(clock.bounds_many(times),scalar)


def test_two_equal_hold_elapsed_separation_unique_and_original_profile_refuses():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period=1/60
    steps=np.ones(120,dtype=int)
    holds=(17,73)
    steps[list(holds)]=2
    physical=1000+np.r_[0,np.cumsum(steps)]*period
    bounds={j:(physical[j]-period,physical[j+1]) for j in holds}
    pts=np.delete(physical,42)-999
    delta=np.ones((len(pts)-1,4))
    scope=lambda lo,hi:(0,len(pts)-1)
    with pytest.raises(ValueError,match='observed 0'):
        absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001)
    result=absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001,allow_equal_pair=True)
    proof=result['equal_duration_elapsed_pair']
    assert proof['physical_hold_indices']==list(holds)
    assert proof['eligible_native_gaps']==[17,41,72]
    assert proof['considered_ordered_pairs']==3 and proof['compatible_pairs']==1
    assert proof['elapsed_error_ms']<.001
    assert result['heldout_game_indices']==[73] and result['opposite_anchor_ms']<.001
    assert result['offset_s']==pytest.approx(999)
    assert result['split_before_native_frames']==[42]
    # A profile with only one foreground-qualified physical hold cannot use
    # the second unscoped hold to infer the clock.
    with pytest.raises(ValueError,match='observed 0'):
        absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001,
                             eligible_holds={17},allow_equal_pair=True)


def test_two_equal_hold_elapsed_candidates_never_pick_best_support():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period=1/60
    steps=np.ones(100,dtype=int)
    steps[[15,35]]=2
    physical=1000+np.r_[0,np.cumsum(steps)]*period
    bounds={j:(physical[j]-period,physical[j+1]) for j in (15,35)}
    native_steps=steps.copy()
    native_steps[55]=2
    pts=1+np.r_[0,np.cumsum(native_steps)]*period
    delta=np.ones((len(pts)-1,4))
    with pytest.raises(ValueError,match='equal-duration elapsed-separation pair, observed 2'):
        absolute_phase_match(pts,physical,bounds,delta,lambda lo,hi:(0,len(pts)-1),
                             .0049,.0001,allow_equal_pair=True)

def test_diagnostic_v1_sidecar_keeps_old_profile(tmp_path,monkeypatch):
    uid=uuid4()
    (tmp_path/'recording.json').write_text(json.dumps({'uuid':str(uid)}))
    path=tmp_path/cadence.DIAGNOSTIC_PROFILE_FILE
    old=dict(schema='xr2-diagnostic-alignment-profile-v1',recording_uuid=str(uid),
             alignment_profile=cadence.DIAGNOSTIC_ABSOLUTE_PROFILE)
    path.write_text(json.dumps(old))
    raw=path.read_bytes()
    assert cadence.diagnostic_profile(tmp_path,uid)==cadence.DIAGNOSTIC_ABSOLUTE_PROFILE
    with pytest.raises(FileExistsError):
        cadence.opt_in_diagnostic_profile(tmp_path)
    assert path.read_bytes()==raw


def test_equal_pair_diagnostic_scope_still_checks_both_endpoint_intervals(tmp_path,authenticated_scope):
    module,*args=authenticated_scope
    anchors=[dict(native_frame=2,game_index=10,refreshes=2),
             dict(native_frame=5,game_index=30,refreshes=2)]
    with pytest.raises(ValueError,match='distinct refresh'):
        module.game_frame_bounds(tmp_path,*args,coast_anchors=anchors)
    assert module.game_frame_bounds(tmp_path,*args,coast_anchors=anchors,
                                    anchor_profile='equal-elapsed-pair')==(4,8)
    bad=[anchors[0],dict(anchors[1],native_frame=9)]
    with pytest.raises(ValueError,match='anchor endpoints exceed'):
        module.game_frame_bounds(tmp_path,*args,coast_anchors=bad,anchor_profile='equal-elapsed-pair')


def test_single_hold_phase_requires_unique_scoped_candidate_not_best_score():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period=1/60
    steps=np.ones(140,dtype=int);steps[70]=2
    physical=1000+np.r_[0,np.cumsum(steps)]*period
    bounds={70:(physical[70]-period,physical[71])}
    pts=np.delete(physical,25)-999
    delta=np.ones((len(pts)-1,4))
    with pytest.raises(ValueError,match=r'observed 0 .*physical_holds=1, eligible_holds=1, native_gaps=2, '
                                       r'matched_pairs=2, assessed=0, out_of_scope=0, contradicted=0'):
        absolute_phase_match(pts,physical,bounds,delta,lambda a,b:(0,len(pts)-1),.0049,.0001)
    with pytest.raises(ValueError,match=r'observed 0 .*assessed=2, out_of_scope=2, contradicted=0'):
        absolute_phase_match(pts,physical,bounds,delta,lambda a,b:None,.0049,.0001,
                             allow_single_hold=True)
    with pytest.raises(ValueError,match=r'observed 2 .*assessed=2, out_of_scope=0, contradicted=0'):
        absolute_phase_match(pts,physical,bounds,delta,lambda a,b:(0,len(pts)-1),.0049,.0001,
                             allow_single_hold=True)
    # Independent screenshot evidence excludes the entire alternative offset.
    def scope(a,b):
        return (0,len(pts)-1) if a<=999<=b else None
    match=absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001,allow_single_hold=True)
    assert match['single_hold_phase']['eligible_native_gaps']==[24,69]
    assert match['single_hold_phase']['native_gap_index']==69
    assert match['phase_components']==dict(assessed=2,contradicted=0,out_of_scope=1,survived=1)
    assert match['heldout_game_indices']==[]  # game hold alone is provisional
    assert match['offset_s']==pytest.approx(999)
    # A prefetch hook sees every candidate range but cannot alter acceptance.
    prepared=[];assessed=[]
    def prefetch(components):prepared.extend(components)
    def recheck(a,b):
        assessed.append((a,b));return scope(a,b)
    assert absolute_phase_match(pts,physical,bounds,delta,recheck,.0049,.0001,
                                allow_single_hold=True,prepare_scope=prefetch)==match
    assert prepared==assessed and len(prepared)==2


def test_single_hold_independent_bookends_and_all_visible_marker_checks():
    from xr2_timed_paths.frame_witness.cadence import check_single_hold_bookends
    period=1/60
    off=1000.
    def block(base,phase=0.):
        result=[]
        for i in range(15):
            pts=base+i*period
            shown=pts+off+phase
            # A code already on screen when native movie begins: valid
            # first observation one refresh late, inside its actual span.
            if i==0:
                shown-=period
            following=pts+off+phase+period
            result.append((i,pts,i,shown,following))
        return result
    checks=[dict(count=15,max_ms=.02)]*2
    result=check_single_hold_bookends((block(1),block(50,.0003)),off,checks,.15,5000,.0001)
    assert [r['heldout_codes'] for r in result['bookends']]==[5,5]
    assert result['bound_before_game_trace_ms']<1
    # A one-refresh change confined to a separate bookend cannot be hidden
    # by fitting a smooth affine clock between the two.
    with pytest.raises(ValueError,match='bookends disagree'):
        check_single_hold_bookends((block(1),block(50,period)),off,checks,.15,5000,.0001)
    bad=block(1)
    i,pts,code,shown,following=bad[0]
    bad[0]=(i,pts+2*period,code,shown,following)
    with pytest.raises(ValueError,match='bookends disagree'):
        check_single_hold_bookends((bad,block(50,.0003)),off,checks,.15,5000,.0001)
    # Also check repeated appearances of the same code, not just its first sight.
    bad=block(1)
    i,pts,code,shown,following=bad[0]
    bad.insert(1,(i+1,pts+.05,code,shown,following))
    with pytest.raises(ValueError,match='bookends disagree'):
        check_single_hold_bookends((bad,block(50,.0003)),off,checks,.15,5000,.0001)


def test_single_hold_final_stock_scope_requires_proven_endpoints(tmp_path,authenticated_stock_scope):
    module,args,events,write_events=authenticated_stock_scope
    anchor=dict(native_frame=2,game_index=10,refreshes=2)
    with pytest.raises(ValueError,match='distinct refresh-duration'):
        module.game_frame_bounds(tmp_path,*args,stock_anchors=[anchor])
    assert module.game_frame_bounds(tmp_path,*args,stock_anchors=[anchor],
                                    anchor_profile='single-hold-bookends')==(5,8)
    with pytest.raises(ValueError,match='anchor endpoints exceed'):
        module.game_frame_bounds(tmp_path,*args,stock_anchors=[dict(anchor,native_frame=0)],
                                anchor_profile='single-hold-bookends')


def _marker_case(extra_inside_hold=True):
    # Holds 17 (2 refreshes) and 41 (3) match the movie; in hold 78 the recorder
    # kept a frame the panel skipped, which the v3 rule reads as a contradiction.
    period=1/60
    steps=np.ones(160,dtype=int)
    holds=(17,41,78)
    steps[list(holds)]=[2,3,2]
    physical=1000+np.r_[0,np.cumsum(steps)]*period
    bounds={j:(physical[j]-period,physical[j+1]) for j in holds}
    pts=physical-999
    if extra_inside_hold:
        pts=np.sort(np.r_[pts,physical[78]+period-999])
    delta=np.ones((len(pts)-1,4))
    return period,physical,bounds,pts,delta


def test_marker_phase_accepts_when_moving_video_contradicts_a_held_panel():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period,physical,bounds,pts,delta=_marker_case()
    scope=lambda lo,hi:(0,len(pts)-1)
    with pytest.raises(ValueError,match='expected one independently supported'):
        absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001)
    result=absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001,marker_offset=999.0004)
    assert result['offset_s']==pytest.approx(999)
    assert result['marker_phase']['physical_holds']==[17,41]
    assert result['marker_phase']['ordinary_survivors']==0
    assert result['max_difference_ms']<.01


@pytest.mark.parametrize('shift',[-2,-1,1,2])
def test_marker_phase_refuses_markers_one_or_two_refreshes_off(shift):
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period,physical,bounds,pts,delta=_marker_case()
    with pytest.raises(ValueError):
        absolute_phase_match(pts,physical,bounds,delta,lambda lo,hi:(0,len(pts)-1),.0049,.0001,
                             marker_offset=999+shift*period)


def test_marker_phase_refuses_random_marker_offsets():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period,physical,bounds,pts,delta=_marker_case()
    rng=np.random.default_rng(7)
    # Within ~7 ms the marker still names the true phase (the bookend check limits it).
    for shift in rng.uniform(.01,.5,40)*rng.choice([-1,1],40):
        with pytest.raises(ValueError):
            absolute_phase_match(pts,physical,bounds,delta,lambda lo,hi:(0,len(pts)-1),.0049,.0001,
                                 marker_offset=999+shift)


def test_marker_phase_respects_screenshot_scope():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period,physical,bounds,pts,delta=_marker_case()
    with pytest.raises(ValueError,match='screenshot scope'):
        absolute_phase_match(pts,physical,bounds,delta,lambda lo,hi:None,.0049,.0001,marker_offset=999.)


def test_marker_phase_never_changes_an_ordinary_v3_phase():
    from xr2_timed_paths.frame_witness.cadence_pixels import absolute_phase_match
    period=1/60
    steps=np.ones(160,dtype=int)
    holds=(17,41,78,123)
    steps[list(holds)]=[2,3,2,4]
    physical=1000+np.r_[0,np.cumsum(steps)]*period
    bounds={j:(physical[j]-period,physical[j+1]) for j in holds}
    pts=np.delete(physical,[30,60,96])-999
    delta=np.ones((len(pts)-1,4))
    scope=lambda lo,hi:(0,len(pts)-1) if lo<999.15 and hi>998.85 else None
    plain=absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001)
    for offset in (999.,999+1/60,990.):
        assert absolute_phase_match(pts,physical,bounds,delta,scope,.0049,.0001,marker_offset=offset)==plain


def test_marker_phase_group_rules():
    from xr2_timed_paths.frame_witness.cadence_pixels import marker_phase_group
    p=1/60
    def pair(j,k,offset):
        return (offset-.004,offset+.004,k,j,offset,offset)
    ok=[pair(1,10,5.),pair(2,40,5.001),pair(3,70,9.)]
    lo,hi,group=marker_phase_group(ok,None,p,5.0005,{1,2,3})
    assert [g[3] for g in group]==[1,2] and lo<=5.0005<=hi
    with pytest.raises(ValueError,match='refreshes away'):
        marker_phase_group(ok+[pair(3,71,5.+p)],None,p,5.,{1,2,3})
    with pytest.raises(ValueError,match='ambiguous'):
        marker_phase_group(ok+[pair(1,11,5.002)],None,p,5.,{1,2,3})
    with pytest.raises(ValueError,match='two physical holds'):
        marker_phase_group(ok[:1],None,p,5.,{1})
    with pytest.raises(ValueError,match='share one offset'):
        marker_phase_group([pair(1,10,5.),pair(2,40,5.010)],None,p,5.005,{1,2})
    # A hold outside the eligible (foreground) set is ignored entirely.
    assert len(marker_phase_group(ok+[pair(4,90,5.+p)],None,p,5.,{1,2,3})[2])==2


def test_marker_offset_uses_first_sighting_of_each_code_in_both_bookends():
    from xr2_timed_paths.frame_witness import cadence
    def block(offset):
        rows=[]
        for code in range(16):
            rows.append((code,code*.05,code,code*.05+offset,code*.05+offset+.016))
            rows.append((code,code*.05+.016,code,code*.05+offset+.5,code*.05+offset+.6))  # later sighting ignored
        return rows
    assert cadence.marker_offset([block(10.),block(10.002)])==pytest.approx(10.001)
    with pytest.raises(ValueError,match='twelve codes'):
        cadence.marker_offset([block(10.)[:8],block(10.)])
    assert cadence._marker_offset_or_none([block(10.)]) is None


def test_new_recordings_use_marker_profiles_and_old_bt709_still_verifies():
    from xr2_timed_paths.frame_witness import cadence
    assert cadence.stock_profile({})==cadence.MARKER_PROFILE
    bt709=dict(alignment_profile=cadence.DIAGNOSTIC_BT709_PROFILE,park='Paris',reference_sha256='a'*64)
    assert cadence.stock_profile(bt709)==cadence.MARKER_BT709_PROFILE
    assert cadence.STOCK_BT709_BOOKENDS_PROFILE in cadence.STOCK_BT709_PROFILES
    assert set(cadence.MARKER_PROFILES)<=set(cadence.BOOKENDS_PROFILES)
