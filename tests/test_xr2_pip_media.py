import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths import pip_media as media
from xr2_touch_timeline.pip_media_asset import encode
from test_xr2_pip_clock import capture, save, write_rows


@pytest.fixture(scope='module')
def movie(tmp_path_factory):
    if not shutil.which('ffmpeg'):
        pytest.skip('requires ffmpeg to encode the staged ordinary media clip')
    pytest.importorskip('av')
    folder=tmp_path_factory.mktemp('pip-media')
    capture(folder,True,media=True)
    for name in ('push-intent.json','push-response.json'): (folder/name).unlink()
    asset=folder/'pip-media-asset.mp4'
    encode(asset)
    run='pip-test'
    uid=media.load(folder/'recording.json')['uuid']
    save(folder/'pip-button-intent.json',dict(run=run,recording_uuid=uid,button='xr2.pip.start',
         element='button',opening_clock_seq=7,host_s=43.9985))
    save(folder/'pip-button-result.json',dict(run=run,recording_uuid=uid,status='clicked'))
    log=folder/'phone.jsonl'
    rows=[json.loads(l) for l in log.read_text().splitlines()]
    rows=[r for r in rows if r['kind']!='pip_presented']
    for r in rows:
        if r['kind']=='pip_state': r['source']='bounded-avplayer'
    request=dict(kind='pip_state',state='start_requested',uptime_s=98.9985,application_state='active',
                 inline_window=1,inline_key_window=True,button_enabled=True,possible=True,
                 active=False,suspended=False,inline_points=[160,64],source='bounded-avplayer',run=run)
    rows.insert(2,request)
    rows+= [dict(kind='pip_media_asset',fps=60,frames=3600,first_code=1,sha256=media.digest(asset),run=run),
            dict(kind='geometry',height=432,marker_top_fraction=.72,run=run)]
    time=lambda value:[round(value*1000000),1000000,1,0]
    for uptime in np.linspace(98.999,102.,12):
        rows.append(dict(kind='pip_media_anchor',uptime_bracket_s=[uptime-.00001,uptime+.00001],
                         host_now=time(uptime-37),item_anchor=time(0),host_anchor=time(62),rate=1.,
                         status=0,time_control=2,item_status=1,run=run))
    write_rows(log,rows)
    return folder


def test_signed_finite_playback_media_clock_on_observed_game_interior(movie):
    result=media.analyze(movie)
    assert result['status']=='coded video advanced over verified gameplay',result['reasons']
    assert result['training_admission'] is False
    assert result['verified_game_interval']['anchors']=={'game':28,'game-end':132}
    assert result['visually_bracketed_game']['advancing_thirds']==[0,1,2]
    game=result['phases']['game']
    assert game['advancing_thirds']==[0,1,2] and game['adjacent_advances']>80
    assert game['max_abs_native_minus_schedule_ms']<.001 and game['max_anchor_spread_ms']<.03
    assert result['main_marker_clock']['heldout_max_absolute_ms']<.001
    assert result['fixed_schedule_offset_check']['within_5ms']
    assert result['native_and_item_pts_check']['worst_game_using_either_bookend_ms']<.001


def test_asset_identity_and_no_write_mode_are_required(movie,tmp_path):
    identity=dict(fps=60,frames=3600,first_code=1,sha256='wrong')
    with pytest.raises(ValueError,match='asset differ'):
        media.verify_asset(movie/'pip-media-asset.mp4',identity)
    save(tmp_path/'push-intent.json',{})
    report=media.analyze(tmp_path)
    assert not report['training_admission'] and 'zero game' in str(report['reasons'])


def test_movie_can_show_real_gameplay_when_native_bookend_timing_fails(movie,monkeypatch):
    def reject(*args,**kwargs):
        raise ValueError('independent bookend clock failed')
    monkeypatch.setattr(media,'fit_bookends',reject)
    report=media.analyze(movie)
    assert report['visually_bracketed_game']['adjacent_advances']>80
    assert report['status']=='unqualified' and not report['training_admission']
    assert report['reasons']==['independent bookend clock failed']


def test_banner_hides_code_without_losing_clock_bracketed_scene_identity(movie,tmp_path):
    folder=tmp_path/'capture'
    shutil.copytree(movie,folder)
    manifest=media.load(folder/'pip-scenes.json')
    path=folder/'pip-game.png'
    shot=cv2.imread(str(path))
    shot[110:174]=40
    assert media.decode_marker(shot) is None

    def analyze_shot():
        assert cv2.imwrite(str(path),shot)
        manifest[1]['sha256']=media.digest(path)
        save(folder/'pip-scenes.json',manifest)
        return media.analyze(folder)

    report=analyze_shot()
    assert report['status']=='coded video advanced over verified gameplay',report['reasons']
    assert report['screenshots']['game'] is None and 'visually_bracketed_game' not in report
    obs=report['verified_game_interval']['observations']
    assert obs['game']['mode']=='scene pixels below obscured marker'
    assert obs['game-end']['mode']=='scene and visible marker ID'
    shot[190:390]=255-shot[190:390]//2
    rejected=analyze_shot()
    assert rejected['status']=='unqualified' and 'screenshot missing' in str(rejected['reasons'])


def test_player_startup_is_identified_and_interior_pause_refused():
    def row(t,status,rate):
        stamp=[t,1,1,0]
        return dict(kind='pip_media_anchor',uptime_bracket_s=[t,t],time_control=2,
                    host_anchor=stamp,item_anchor=stamp,host_now=stamp,
                    item_status=status,rate=rate,status=0)
    data=[row(1,0,0),row(2,1,1.),row(3,1,1.)]
    assert len(media.schedules(data))==2
    with pytest.raises(ValueError,match='invalid unpaused'):
        media.schedules(data+[row(4,0,0)])
    with pytest.raises(ValueError,match='out of order'):
        media.schedules(data+[row(2,1,1.)])


def test_media_holds_and_frame_reversals_are_measured_inside_given_game_scope():
    pts=np.arange(400)/60
    rows=[dict(frame=i,pts_s=t,frame_id=(i+1 if i<45 or i>=340 else 45)) for i,t in enumerate(pts)]
    params=dict(phone_origin_s=100.,native_origin_s=0.,phone_seconds_per_video_second=1.)
    anchors=np.array([[99.,99.,100.,100.,1.],[107.,107.,100.,100.,1.]])
    result=media.measure(rows,pts,params,[(0,),(20,)],[(370,),(399,)],
                         dict(first_frame=60,last_frame=310),anchors)
    assert result['game']['longest_visible_hold_s']>4 and result['game']['adjacent_advances']==0
    assert result['opening']['adjacent_advances']==20 and result['closing']['adjacent_advances']==29
    with pytest.raises(ValueError,match='bracket'):
        media.measure(rows,pts,params,[(0,),(20,)],[(370,),(399,)],
                      dict(first_frame=60,last_frame=310),anchors[:1])
