"""Render known Metal codes into a real native movie with independent main marker bookends."""
import json
from pathlib import Path
import shutil
import sys
import uuid

import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths import pip_clock as clock
from xr2_timed_paths.pip_probe import verify_push_clear
from xr2_timed_paths.workshop_bookends import lifecycle_windows


def marker(code):
    image = np.full((64,160,3),16,dtype=np.uint8)
    image[16:48,8:16] = (255,0,255)
    image[16:48,144:152] = (255,255,0)
    for j in range(16):
        a = 8*(j+2)
        high = (code>>j)&1
        image[16:32,a:a+8] = 248 if high else 8
        image[32:48,a:a+8] = 8 if high else 248
    return image


def save(path,data):
    path.write_text(json.dumps(data))


def write_rows(path,rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def test_color_guards_complements_geometry_ambiguity_and_bgra():
    image = np.zeros((220,290,3),dtype=np.uint8)
    native = marker(0x8224)
    image[82:146,53:213] = native
    good = clock.decode_marker(cv2.cvtColor(image,cv2.COLOR_BGR2BGRA))
    assert good == dict(frame_id=0x8224,guard_box=[61,98,205,130],window_box=[53,82,213,146])
    small = cv2.resize(image,None,fx=.70,fy=.70,interpolation=cv2.INTER_AREA)
    decoded = clock.decode_marker(small)
    assert decoded['frame_id'] == 0x8224 and abs(decoded['window_box'][0]-53*.7)<2
    assert clock.decode_marker(cv2.resize(native,(120,89)))['frame_id'] == 0x8224
    assert clock.decode_marker(np.fliplr(image)) is None
    image[0:64,:160] = native
    assert clock.decode_marker(image) is None
    native[32:48,16:24] = native[16:32,16:24]
    assert clock.decode_marker(native) is None


def capture(folder, moving, *, media=False):
    av = pytest.importorskip('av')
    run, uid = 'pip-test', str(uuid.uuid4())
    helper='com.trueskate.research.touchtimeline'
    pts=np.arange(160)/60
    log=[dict(kind='started'),dict(kind='active',uptime_s=98.998),
         dict(kind='pip_state',state='active',uptime_s=98.999)]
    scenes=[]
    yy,xx=np.indices((432,200))
    movie_path=folder/'native.mp4'
    with av.open(str(movie_path),'w') as movie:
        stream=movie.add_stream('libx264',rate=60)
        stream.width,stream.height,stream.pix_fmt=200,432,'yuv444p'
        stream.options={'crf':'0','preset':'ultrafast'}
        for i,t in enumerate(pts):
            if i in (20,140):
                log.append(dict(kind='inactive' if i==20 else 'active',uptime_s=99+t-.001))
            i_game=20<=i<140
            gray=np.where(((xx+(i*5 if moving and i_game else 0))//10+yy//12)%2,158,72)
            image=np.repeat(gray.astype(np.uint8)[:,:,None],3,axis=2)
            band=311 if media else 52
            image[band-2:band+18]=30
            if not i_game:
                for k,v in enumerate([255]+[255 if i&(1<<j) else 0 for j in range(16)]+[0]):
                    image[band:band+15,10+10*k:20+10*k]=v
                log.append(dict(kind='presented',frame_id=i,presented_uptime_s=99+t))
            top=110 if media else 320
            image[top:top+64,12:172]=marker(i+1)
            log.append(dict(kind='pip_presented',frame_id=i+1,presented_uptime_s=99+t))
            if i in (8,28,132,150):
                role={8:'opening',28:'game',132:'game-end',150:'closing'}[i]
                path=folder/f'pip-{role}.png'
                assert cv2.imwrite(str(path),image)
                scenes.append(dict(phase=role,bundle=clock.GAME if i_game else helper,
                                   recording_uuid=uid,run=run,screenshot=path.name,sha256=clock.digest(path),
                                   host_begin_s=44+t,host_end_s=44+t+.08))
            for packet in stream.encode(av.VideoFrame.from_ndarray(image,format='bgr24')):
                movie.mux(packet)
        for packet in stream.encode(): movie.mux(packet)
    log.extend([dict(kind='pip_state',state='stopped',uptime_s=102.),dict(kind='inactive',uptime_s=102.01)])
    write_rows(folder/'phone.jsonl',[dict(r,run=run) for r in log])
    save(folder/'recording.json',dict(uuid=uid))
    save(folder/'marker-intent.json',dict(run=run,helper=helper))
    save(folder/'stop.json',dict(uuid=uid,confirmed=True))
    save(folder/'export.json',dict(uuid=uid,bytes=movie_path.stat().st_size,sha256=clock.digest(movie_path)))
    save(folder/'native_pts.json',pts.tolist())
    save(folder/'marker-bookends.json',dict(schema='timed-helper-marker-bookends-v1',run=run,recording_uuid=uid,
                                            windows=lifecycle_windows(folder/'phone.jsonl',run)))
    save(folder/'pip-scenes.json',scenes)
    polls=np.linspace(44+pts[28]+.10,44+pts[132]-.10,5)
    save(folder/'pip-game-foreground.json',dict(run=run,recording_uuid=uid,expected_seconds=1.5,
         samples=[dict(begin_s=t,end_s=t+.001,bundle=clock.GAME) for t in polls]))
    write_rows(folder/'phone-clock.jsonl',[dict(run=run,seq=i,stage='opening' if i<8 else 'closing',
               holdout=i%4==1,phone_receive_s=t,phone_send_s=t+.00001,
               host_send_s=t-55-.001,host_receive_s=t-55+.001)
               for i,t in enumerate(np.r_[np.linspace(98.1,98.9,8),np.linspace(102.1,102.9,8)])])
    dispatch=folder/'before-dispatch.png'
    shutil.copy(folder/'pip-game.png',dispatch)
    gesture=dict(name='push',transport='wda_perform_trick_gestures',points=[[.4,.56],[.4,.62]])
    proof=dict(park=dict(park='Workshop'),deck=dict(screenshot_sha256=clock.digest(dispatch)),
               pip=verify_push_clear(dispatch,gesture))
    save(folder/'push-intent.json',dict(gesture=gesture,scene=proof,recording_uuid=uid))
    save(folder/'push-response.json',dict(acknowledged=True,recording_uuid=uid))


@pytest.fixture(scope='module')
def good(tmp_path_factory):
    folder=tmp_path_factory.mktemp('pip-valid')
    capture(folder,True)
    return folder


def test_independent_bookends_score_real_encoded_movie_and_expose_seekable_transitions(good):
    result=clock.analyze(good)
    assert result['diagnostic_pass'],result['reasons']
    assert result['training_admission'] is False and result['native_frames']==160
    assert result['moving_game_transitions']>45 and result['worst_empirical_ms']<.001
    assert min(result['transitions_by_phase'].values())>=17
    assert all(e['frame_id']==e['frame']+1 and e['pts_s']==pytest.approx(e['frame']/60)
               for e in result['transitions'])
    assert set(result['screenshots'])=={'opening','game','game-end','closing'}
    assert result['verified_game_interval']['anchors']=={'game':28,'game-end':132}


def test_overlay_only_changes_cannot_qualify_game_motion(tmp_path):
    capture(tmp_path,False)
    result=clock.analyze(tmp_path)
    assert result['moving_game_transitions']==0 and result['transitions_by_phase']['game']>45
    assert not result['diagnostic_pass'] and 'moving game' in str(result['reasons'])
    (tmp_path/'pip-scenes.json').unlink()
    (tmp_path/'push-intent.json').unlink()
    result=clock.analyze(tmp_path,feasibility=True)
    assert result['decoded_frames']==160 and result['status']=='feasibility only'
    assert not result['diagnostic_pass'] and 'foreground screenshots' in str(result['reasons'])


def test_unadjusted_source_clock_shift_and_missing_stops_rejected(good,tmp_path):
    folder=tmp_path/'capture'
    shutil.copytree(good,folder)
    log=folder/'phone.jsonl'
    rows=[json.loads(line) for line in log.read_text().splitlines()]
    rows=[r for r in rows if r.get('state')!='stopped']
    for r in rows:
        if r['kind']=='pip_presented': r['presented_uptime_s']+=.012
    write_rows(log,rows)
    (folder/'stop.json').unlink()
    r=clock.analyze(folder)
    assert not r['diagnostic_pass'] and r['worst_empirical_ms']==pytest.approx(12,abs=.001)
    assert 'native stop' in str(r['reasons']) and 'PiP active/stopped' in str(r['reasons'])


def test_duplicate_callbacks_and_clock_reversal_rejected():
    log=[dict(kind='pip_presented',frame_id=i,presented_uptime_s=float(i)) for i in range(1,4)]
    with pytest.raises(ValueError,match='duplicate'): clock._read_presentations(log+[log[0]])
    with pytest.raises(ValueError,match='order'):
        clock._read_presentations([log[0],dict(log[1],presented_uptime_s=.99)])
    times,zero=clock._read_presentations([log[0],dict(log[1],presented_uptime_s=0),log[2]])
    assert times=={1:1.,3:3.} and zero==1


def test_old_pixels_across_visibility_gap_and_pts_gaps_are_never_new_evidence():
    model=dict(phone_origin_s=100,native_origin_s=0,phone_seconds_per_video_second=1,heldout_max_absolute_ms=0)
    windows=[dict(end_uptime_s=100.2),dict(start_uptime_s=102.)]
    pts=np.arange(120)/60
    found=[dict(frame=i,pts_s=pts[i],frame_id=code,moving=True,guard_box=[5,6,20,8],window_box=[4,5,21,9])
           for i,code in [(0,1),(1,2),(3,1),(4,4)]]
    times={i+1:100+t for i,t in enumerate(pts)}
    edges,_,reversed_ids,_=clock._score(found,pts,model,times,[(0,),(9,)],[(100,),(119,)],windows)
    assert reversed_ids==1 and [r['frame'] for r in edges]==[1,4]
    pts[1]=.03
    found[1]['pts_s']=pts[1]
    edges,*_=clock._score(found,pts,model,times,[(0,),(9,)],[(100,),(119,)],windows)
    assert [r['frame'] for r in edges]==[4]


def test_mismatched_export_identity_or_timeline_refused(good,tmp_path):
    folder=tmp_path/'capture'
    shutil.copytree(good,folder)
    uid=clock.load(folder/'export.json')
    save(folder/'export.json',dict(uid,uuid=str(uuid.uuid4())))
    assert 'identity' in str(clock.analyze(folder)['reasons'])
    save(folder/'export.json',uid)
    pts=clock.load(folder/'native_pts.json')
    pts[10]+=.003
    save(folder/'native_pts.json',pts)
    assert 'timestamps differ' in str(clock.analyze(folder)['reasons'])


def test_real_game_scope_requires_nonoverlay_pixels_and_continuous_foreground(good,tmp_path):
    folder=tmp_path/'capture'
    shutil.copytree(good,folder)
    checks=clock.load(folder/'pip-game-foreground.json')
    checks['samples'][2]['bundle']='elsewhere'
    save(folder/'pip-game-foreground.json',checks)
    assert 'foreground-game telemetry' in str(clock.analyze(folder)['reasons'])
    shutil.copy2(good/'pip-game-foreground.json',folder/'pip-game-foreground.json')
    shot=folder/'pip-game-end.png'
    im=cv2.imread(str(shot)); im[:300]=255
    assert cv2.imwrite(str(shot),im) and clock.decode_marker(im)['frame_id']==133
    scenes=clock.load(folder/'pip-scenes.json')
    next(s for s in scenes if s['phase']=='game-end')['sha256']=clock.digest(shot)
    save(folder/'pip-scenes.json',scenes)
    assert 'screenshot missing from original native pixels' in str(clock.analyze(folder)['reasons'])


def test_foreground_control_proof_rejects_the_real_run_11_preactive_order(tmp_path):
    uid=uuid.uuid4()
    save(tmp_path/'pip-button-intent.json',dict(run='r',recording_uuid=str(uid),button='xr2.pip.start',
                                                element='button',opening_clock_seq=7,host_s=90.))
    save(tmp_path/'pip-button-result.json',dict(run='r',recording_uuid=str(uid),status='clicked'))
    write_rows(tmp_path/'phone-clock.jsonl',[dict(seq=i,run='r',stage='opening',phone_receive_s=80+i,
               phone_send_s=80.1+i,host_send_s=40+i,host_receive_s=40.2+i) for i in range(8)])
    request=dict(kind='pip_state',state='start_requested',uptime_s=81585.180451,application_state='active',
                 inline_window=True,inline_key_window=True,button_enabled=True,possible=True,
                 active=False,suspended=False,inline_points=[160,64])
    opening=dict(kind='active',uptime_s=81585.217593)
    with pytest.raises(ValueError,match='before the active'): clock._button_proof(tmp_path,uid,'r',[request,opening])
    later=dict(request,uptime_s=opening['uptime_s']+.5)
    assert clock._button_proof(tmp_path,uid,'r',[opening,later])['opening_active_to_request_ms']==500.
    assert clock._button_proof(tmp_path,uid,'r',[opening,dict(later,inline_window=1)])['status']=='clicked'
    with pytest.raises(ValueError,match='single native'):
        clock._button_proof(tmp_path,uid,'r',[opening,later,later])
