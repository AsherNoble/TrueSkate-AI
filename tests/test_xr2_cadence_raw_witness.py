"""A coded helper, rolling scene and same-recording physical trace must agree."""
import json
import shutil
from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import pytest

from test_xr2_dvt_display import CODES, HANDLER, LAYER, ON_GLASS, REPEAT, header, record, seconds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from test_xr2_acquisition_clock import ledger_fixture
from xr2_timed_paths import direct_touch_clock, export_game_labels as export
from xr2_timed_paths.frame_witness import cadence, display_events
from xr2_timed_paths.workshop_bookends import lifecycle_windows


RUN = 'synthetic-same-recording-display'
OPENING, CLOSING, LENGTH = 24, 122, 146
PHONE, HOST = 100., 101.


def save(path, data):
    path.write_text(json.dumps(data))


def log(path, rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def native_movie(folder, ticks, dispatch, *, bt709=False):
    av = pytest.importorskip('av')
    rng = np.random.default_rng(1647)
    scenery = rng.integers(20,230,size=(108,50),dtype=np.uint8).repeat(4,axis=0).repeat(4,axis=1)
    lifecycle = [dict(kind='started'),dict(kind='active',uptime_s=PHONE-.01)]
    with av.open(str(folder/'native.mp4'),mode='w') as movie:
        stream = movie.add_stream('libx264',rate=60)
        stream.width,stream.height,stream.pix_fmt = 200,432,'yuv444p'
        if bt709:
            stream.pix_fmt='yuvj420p'
            ctx=stream.codec_context
            ctx.color_range,ctx.colorspace,ctx.color_primaries,ctx.color_trc=2,1,1,13
        stream.time_base = stream.codec_context.time_base = Fraction(1,60)
        stream.options = dict(crf='0',preset='ultrafast',bf='0')
        for i,tick in enumerate(ticks):
            phone_s = PHONE+tick/60
            if i in (OPENING,CLOSING):
                lifecycle.append(dict(kind='inactive' if i==OPENING else 'active',uptime_s=phone_s-.001))
            if OPENING<=i<CLOSING:
                # The top controls and left HUD stay still as the whole scenery rolls.
                pixels = np.roll(scenery,2*i,axis=1)
                pixels[:128] = scenery[:128]
                pixels[50:70] = 80
                if i==OPENING+2:
                    assert cv2.imwrite(str(folder/'cadence-prelude'/'before-dispatch.png'),pixels)
                if dispatch>OPENING+2 and i>=dispatch:
                    pixels[:128] = 255-pixels[:128]
                if i==dispatch:
                    if bt709:
                        from PIL import Image, PngImagePlugin
                        info=PngImagePlugin.PngInfo()
                        info.add(b'sRGB',bytes((0,)))
                        Image.fromarray(pixels).convert('RGB').save(folder/'before-dispatch.png',pnginfo=info)
                    else:
                        assert cv2.imwrite(str(folder/'before-dispatch.png'),pixels)
            else:
                pixels = np.full((432,200),80,dtype=np.uint8)
                cells = [255]+[255 if i & (1<<j) else 0 for j in range(16)]+[0]
                for k,v in enumerate(cells):
                    pixels[52:67,10+10*k:20+10*k] = v
                lifecycle.append(dict(kind='presented',frame_id=i,presented_uptime_s=phone_s))
            frame = av.VideoFrame.from_ndarray(np.repeat(pixels[:,:,None],3,axis=2),format='rgb24')
            if bt709:
                frame=frame.reformat(format='yuvj420p')
                frame.color_range,frame.colorspace,frame.color_primaries,frame.color_trc=2,1,1,13
            frame.pts,frame.time_base = int(tick),Fraction(1,60)
            for packet in stream.encode(frame):
                movie.mux(packet)
        for packet in stream.encode():
            movie.mux(packet)
    lifecycle.append(dict(kind='inactive',uptime_s=PHONE+ticks[-1]/60+.01))
    log(folder/'phone.jsonl',[dict(row,run=RUN) for row in lifecycle])
    save(folder/'native_pts.json',(ticks/60).tolist())


def display_trace(folder, uid, ticks):
    out = folder/'switch-instruments'
    out.mkdir()
    raw = bytearray(header())
    # The device timebase is one ns per tick; display payloads use a separate
    # epoch. Emit every physical refresh, including repeats not saved in native.
    by_tick = {t:i for i,t in enumerate(ticks)}
    for tick in range(int(ticks[-1])+1):
        phone_s = PHONE+tick/60
        stamp = round(phone_s*1e9)
        payload = stamp+(1<<35)
        fresh = tick in by_tick
        if fresh:
            i = by_tick[tick]
            swap = 5000+i
            raw.extend(record(stamp-100000,LAYER,swap,140+i%3))
        if tick==ticks[OPENING+65]:
            mutated_offset = len(raw)
        raw.extend(record(stamp+100000,ON_GLASS if fresh else REPEAT,swap,0,payload>>32,payload&0xffffffff))
        if fresh and OPENING<=i<CLOSING:
            raw.extend(record(stamp+1000000,HANDLER,i+100,2,seconds(phone_s),thread=100))
    (out/'display.ktrace').write_bytes(raw)
    save(out/'graphics-codes.json',CODES)
    for name,t in [('timebase.json',PHONE-1),('timebase-after.json',PHONE+ticks[-1]/60+1)]:
        save(out/name,dict(numer=1,denom=1,mach_absolute_time=round(t*1e9)))
    save(out/'status.json',dict(recording_uuid=uid,bytes=len(raw),kernel_loss_notices=0))
    return out/'display.ktrace',mutated_offset


def recording(folder, *, dispatch=OPENING+2, bt709=False):
    uid = str(uuid4())
    steps = np.ones(LENGTH-1,dtype=int)
    steps[OPENING+20],steps[OPENING+38] = 3,5
    ticks = np.r_[0,np.cumsum(steps)]
    prelude = folder/'cadence-prelude'
    prelude.mkdir()
    native_movie(folder,ticks,dispatch,bt709=bt709)
    movie = folder/'native.mp4'
    save(folder/'recording.json',dict(uuid=uid))
    save(folder/'export.json',dict(uuid=uid,bytes=movie.stat().st_size,sha256=cadence.digest(movie)))
    save(folder/'marker-bookends.json',dict(schema='timed-helper-marker-bookends-v1',recording_uuid=uid,run=RUN,
                                           windows=lifecycle_windows(folder/'phone.jsonl',RUN)))
    t_shot = HOST+ticks[dispatch]/60
    park = dict(park='Workshop',screenshot_sha256=cadence.digest(folder/'before-dispatch.png'))
    save(folder/'scene.json',dict(park={'park':'Workshop','reference_sha256':'b'*64},before_dispatch=dict(park=park)))
    log(folder/'events.jsonl',[
        dict(event='start-confirmed',host_s=HOST,uuid=uid),
        dict(event='dispatch-scene',verified=True,request_start_host_s=t_shot-.002,reply_end_host_s=t_shot+.002,
             screenshot='before-dispatch.png'),
        dict(event='player-started',host_s=t_shot+.005),
        dict(event='board-disarmed',host_s=HOST+ticks[CLOSING-2]/60+.005)])
    clock_times = list(np.arange(8)*.01)+list(ticks[-1]/60+np.arange(8)*.01)
    log(folder/'phone-clock.jsonl',[
        dict(run=RUN,stage='opening' if i<8 else 'closing',holdout=i%5==2,host_send_s=HOST+t-.0005,
             phone_receive_s=PHONE+t,phone_send_s=PHONE+t+.00001,host_receive_s=HOST+t+.0005)
        for i,t in enumerate(clock_times)])
    save(folder/'capture.json',dict(status='captured',touch_anchors=True,frame_witness_source=cadence.SOURCE))
    save(folder/cadence.MANIFEST,dict(schema=cadence.SCHEMA,recording_uuid=uid,run=RUN,moving_diagnostic=dict(
        recording_uuid=str(uuid4()),hitches=2,matched_frames=16,display_sha256='a'*64)))
    prelude_park=dict(park='Workshop',reference_sha256='b'*64,screenshot_sha256=cadence.digest(prelude/'before-dispatch.png'))
    save(prelude/'push-intent.json',dict(recording_uuid=uid,scene=dict(park=prelude_park),
                                       gesture=dict(name='push',transport='wda_perform_trick_gestures')))
    save(prelude/'push-response.json',dict(recording_uuid=uid,acknowledged=True))
    return display_trace(folder,uid,ticks)


def test_rolling_hitches_and_later_dispatch_have_separate_verified_hud_images(tmp_path,monkeypatch):
    dispatch=OPENING+45
    recording(tmp_path,dispatch=dispatch)
    prelude=tmp_path/'cadence-prelude'/'before-dispatch.png'
    training=tmp_path/'before-dispatch.png'
    assert cadence.digest(prelude)!=cadence.digest(training)
    from trueskate_ai.collection import native_video
    original_frames=native_video.native_frames
    decoded=[]
    def track_decode(path):
        decoded.append(path)
        return original_frames(path)
    monkeypatch.setattr(native_video,'native_frames',track_decode)
    witness=cadence.verify_stock(tmp_path,5000)
    assert decoded==[tmp_path/'native.mp4']
    assert witness['game_frames']==[dispatch+1,CLOSING-2]
    assert [a['refreshes'] for a in witness['match']['anchors']]==[3,5]

    original=prelude.read_bytes()
    prelude.write_bytes(training.read_bytes())
    with pytest.raises(ValueError,match='guarded park warm-up'):
        cadence.verify_stock(tmp_path,5000)
    prelude.write_bytes(original)
    training.write_bytes(original)
    with pytest.raises(ValueError,match='game screenshot content'):
        cadence.verify_stock(tmp_path,5000)


def independent_touch_fixture(folder,monkeypatch):
    """Isolate the frame-clock contract from separate physical touch calibration tests."""
    plan,ledger = ledger_fixture()
    save(folder/'plan.json',plan)
    save(folder/'receipts.json',ledger)
    save(folder/'scene.json',dict(cadence.load(folder/'scene.json'),park={'park':'Workshop','reference_sha256':'b'*64},deck={'id':'example'}))
    receiver = folder/'receiver'
    receiver.mkdir()
    clock_files = ('phone-clock.jsonl','clock-preflight.json','clock-preflight.bin','clock-postflight.json','clock-postflight.bin')
    for name in clock_files[1:]:
        (folder/name).write_bytes(b'synthetic board clock')
    for name in (*clock_files,'plan.json','player.json','receipts.json','phone.jsonl'):
        (receiver/name).write_bytes(b'synthetic receiver')
    for part in ('anchors-before','anchors-after'):
        shutil.copytree(receiver,folder/part)
    save(folder/'touch-anchors.json',{})
    clock = SimpleNamespace(metrics={'heldout_centerline_max_violation_ms':0.}, covers=lambda _:True,
                            bounds=lambda t:(t,t),inverse=lambda t:(PHONE+t,PHONE+t))
    monkeypatch.setattr(export,'fit',lambda *args:clock)
    monkeypatch.setattr(export,'usb_exchanges',lambda *args:[])
    monkeypatch.setattr(export,'phone_exchanges',lambda *args:[])
    monkeypatch.setattr(direct_touch_clock,'score_stock_brackets',lambda _:dict(board_origin_s=1.,
        phone_sample_origin_s=PHONE+1.0002,slope=1.,supported_board_s=[.8,1.3],worst_absolute_ms=.02,
        anchor_residuals_ms=[0.,.02]))
    monkeypatch.setattr(export,'receiver_capabilities',lambda *args,direct,expected_report_step_us:{(0,):dict(ok=True,max_speed={'0':20},
        time_us=[-300,300],position_error=.0002,direct_motion={'0':dict(max_speed=20.,worst_residual_us=50)})})
    return receiver


def test_stock_witness_replays_native_movie_and_every_fresh_physical_swap(tmp_path,monkeypatch):
    trace,change_at = recording(tmp_path)
    witness = cadence.verify_stock(tmp_path,5000)
    assert witness['method']==cadence.SOURCE and witness['matched_frames']==CLOSING-OPENING
    assert witness['match']['shift']==OPENING
    assert [a['refreshes'] for a in witness['match']['anchors']]==[3,5]
    assert witness['game_frames']==[OPENING+3,CLOSING-2]
    assert [(r['first_frame'],r['last_frame']) for r in witness['regions']]==[
        (OPENING+3,OPENING+20),(OPENING+21,OPENING+38),(OPENING+39,CLOSING-2)]
    assert witness['marker_fit']['all_unique_max_absolute_ms']<.001
    assert witness['display_evidence_sha256']['display.ktrace']==cadence.digest(trace)

    receiver = independent_touch_fixture(tmp_path,monkeypatch)
    assert export.publish(tmp_path,receiver,5000,.02)['status']=='passed'
    contact, = export.verify_export(tmp_path)['contacts']
    assert contact['role']=='index' and contact['lift_xy']==[.41,.51]
    assert contact['down_interval_us'][0]<contact['down_us']<contact['down_interval_us'][1]
    # At 1.0026 s, the two missing native refreshes before this frame mean
    # it is movie frame 58, while the display has physically refreshed 60 times.
    assert contact['candidate_frame_ranges'][0]==[58,58]

    # Retain every timestamp, drawable callback, byte count, anchor and image.
    # Change just one ordinary fresh physical swap inside the longest region
    # to an actual repeat of its predecessor. It no longer shows that drawable.
    raw = bytearray(trace.read_bytes())
    event = list(display_events.EVENT.unpack_from(raw,change_at))
    assert event[6]==ON_GLASS
    event[1] -= 1
    event[6] = REPEAT
    display_events.EVENT.pack_into(raw,change_at,*event)
    trace.write_bytes(raw)
    with pytest.raises(ValueError,match='repeated physical display swap'):
        cadence.verify_stock(tmp_path,5000)
    with pytest.raises(ValueError,match='does not reproduce'):
        export.verify_export(tmp_path)


def test_positive_stock_witness_cache_reuses_decode_only_and_rechecks_everything_else(tmp_path,monkeypatch):
    from xr2_timed_paths.frame_witness import stock_cache
    raw=tmp_path/'raw'; raw.mkdir()
    cache_dir=tmp_path/'trusted-cache'
    monkeypatch.setenv(stock_cache.ENV,str(cache_dir))
    trace,change_at=recording(raw)
    receiver=independent_touch_fixture(raw,monkeypatch)
    original=cadence.verify_stock
    decodes=[]
    def tracked(folder,max_time_us):
        decodes.append(folder)
        return original(folder,max_time_us)
    monkeypatch.setattr(cadence,'verify_stock',tracked)
    assert export.publish(raw,receiver,5000,.02)['status']=='passed'
    assert decodes==[raw]
    cache,=cache_dir.glob('*.json')
    assert cache.stat().st_mode&0o077==0
    proof=(raw/'clock-evidence.json').read_bytes(); labels=(raw/'labels.json').read_bytes()
    assert export.serialize(export.verify_export(raw))==labels
    assert decodes==[raw]  # publish already witnessed all exact pixels and PTS
    assert (raw/'clock-evidence.json').read_bytes()==proof
    # Receiver bytes are deliberately not in the frame-only memo. Full fresh
    # receiver/label verification must still detect this changed source.
    phone=receiver/'phone.jsonl'; old=phone.read_bytes(); phone.write_bytes(b'changed receiver')
    with pytest.raises(ValueError,match='does not reproduce'):
        export.verify_export(raw)
    assert decodes==[raw]
    phone.write_bytes(old)
    # Unchanged outputs are still reproduced, but code/library identity change
    # forces real independent witness decoding instead of trusting old data.
    identity=cadence._diagnostic_code_identity()
    monkeypatch.setattr(cadence,'_diagnostic_code_identity',lambda:dict(identity,decoder_version='changed'))
    assert export.serialize(export.verify_export(raw))==labels
    assert decodes==[raw,raw]
    # Tamper an ordinary fresh physical swap; raw content changes invalidate
    # the cache before the original witness gate catches the forged repeat.
    data=bytearray(trace.read_bytes()); event=list(display_events.EVENT.unpack_from(data,change_at))
    event[1]-=1; event[6]=REPEAT
    display_events.EVENT.pack_into(data,change_at,*event); trace.write_bytes(data)
    with pytest.raises(ValueError,match='does not reproduce'):
        export.verify_export(raw)
    assert decodes==[raw,raw,raw]


def test_new_stock_alignment_profile_requires_authenticated_reentry_and_preserves_legacy(tmp_path):
    recording(tmp_path)
    legacy=cadence.verify_stock(tmp_path,5000)
    assert 'alignment_profile' not in legacy['match']
    manifest=cadence.load(tmp_path/cadence.MANIFEST)
    save(tmp_path/cadence.MANIFEST,dict(manifest,alignment_profile='unknown'))
    with pytest.raises(ValueError,match='unsupported stock display alignment profile'):
        cadence.verify_stock(tmp_path,5000)
    save(tmp_path/cadence.MANIFEST,dict(manifest,alignment_profile=cadence.BIDIRECTIONAL_PROFILE))
    with pytest.raises(ValueError,match='missing same-recording game scope evidence'):
        cadence.verify_stock(tmp_path,5000)
    events=[json.loads(r) for r in (tmp_path/'events.jsonl').read_text().splitlines()]
    uid=manifest['recording_uuid']
    events[1]['host_s']=events[1]['reply_end_host_s']+.001
    events[1:1]=[dict(event='opening-helper-ready',host_s=HOST+.1,recording_uuid=uid),
                 dict(event='game-reentry-begin',host_s=HOST+.2,recording_uuid=uid),
                 dict(event='game-activation-settled',host_s=HOST+.3),
                 dict(event='game-reentry-foreground',host_s=HOST+.35,recording_uuid=uid)]
    log(tmp_path/'events.jsonl',events)
    profiled=cadence.verify_stock(tmp_path,5000)
    assert profiled['match']['alignment_profile']==cadence.BIDIRECTIONAL_PROFILE
    assert profiled['game_frames']==legacy['game_frames'] and profiled['regions']==legacy['regions']
    # Removing the profile restores the historical alignment semantics exactly.
    save(tmp_path/cadence.MANIFEST,manifest)
    assert cadence.verify_stock(tmp_path,5000)==legacy


def test_bt709_stock_requires_its_own_park_qualification_and_full_scope(tmp_path,monkeypatch):
    dispatch=OPENING+45
    recording(tmp_path,dispatch=dispatch,bt709=True)
    manifest=cadence.load(tmp_path/cadence.MANIFEST)
    uid=manifest['recording_uuid']
    prior=manifest['moving_diagnostic']
    assert cadence.stock_profile(prior)==cadence.MARKER_PROFILE
    qualified=dict(prior,alignment_profile=cadence.DIAGNOSTIC_BT709_PROFILE)
    with pytest.raises(ValueError,match='park-specific reference'):
        cadence.stock_profile(qualified)
    qualified.update(park='Workshop',reference_sha256='b'*64)
    profile=cadence.stock_profile(qualified)
    assert profile==cadence.MARKER_BT709_PROFILE
    with pytest.raises(ValueError,match='unsupported stock'):
        cadence.measure(tmp_path,stock=False,alignment_profile=profile)
    save(tmp_path/cadence.MANIFEST,dict(manifest,alignment_profile=profile))
    with pytest.raises(ValueError,match='matching moving diagnostic'):
        cadence.verify_stock(tmp_path,5000)
    save(tmp_path/cadence.MANIFEST,dict(manifest,moving_diagnostic=qualified,alignment_profile=profile))
    events=[json.loads(r) for r in (tmp_path/'events.jsonl').read_text().splitlines()]
    events[1]['host_s']=events[1]['reply_end_host_s']+.001
    events[1:1]=[dict(event='opening-helper-ready',host_s=HOST+.1,recording_uuid=uid),
                 dict(event='game-reentry-begin',host_s=HOST+.2,recording_uuid=uid),
                 dict(event='game-activation-settled',host_s=HOST+.3),
                 dict(event='game-reentry-foreground',host_s=HOST+.35,recording_uuid=uid)]
    log(tmp_path/'events.jsonl',events)
    witness=cadence.verify_stock(tmp_path,5000)
    assert witness['match']['alignment_profile']==profile
    assert witness['game_frames']==[dispatch+1,CLOSING-2]
    assert [a['refreshes'] for a in witness['match']['anchors']]==[3,5]
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    assert cadence.verify_stock(tmp_path,5000)==witness
    # Recordings saved under the v3 BT.709 profile still verify the same way.
    save(tmp_path/cadence.MANIFEST,dict(manifest,moving_diagnostic=qualified,
                                       alignment_profile=cadence.STOCK_BT709_BOOKENDS_PROFILE))
    old=cadence.verify_stock(tmp_path,5000)
    assert old['game_frames']==witness['game_frames'] and old['match']['anchors']==witness['match']['anchors']
    save(tmp_path/cadence.MANIFEST,dict(manifest,moving_diagnostic=qualified,alignment_profile=profile))
    # Give the wrong picture a consistent digest. The fixed request window must reject it.
    from PIL import Image, PngImagePlugin
    info=PngImagePlugin.PngInfo()
    info.add(b'sRGB',bytes((0,)))
    shot=tmp_path/'before-dispatch.png'
    Image.new('RGB',(200,432),(0,0,0)).save(shot,pnginfo=info)
    scene=cadence.load(tmp_path/'scene.json')
    scene['before_dispatch']['park']['screenshot_sha256']=cadence.digest(shot)
    save(tmp_path/'scene.json',scene)
    with pytest.raises(ValueError,match='display phase|not seen|screenshot scope'):
        cadence.verify_stock(tmp_path,5000)


@pytest.mark.parametrize('profile',[None,cadence.ABSOLUTE_BOOKENDS_PROFILE])
def test_lazy_scope_decodes_exact_original_pixels_and_preserves_complete_witness(tmp_path,monkeypatch,profile):
    recording(tmp_path,dispatch=OPENING+45)
    manifest=cadence.load(tmp_path/cadence.MANIFEST)
    if profile:
        uid=manifest['recording_uuid']
        events=[json.loads(r) for r in (tmp_path/'events.jsonl').read_text().splitlines()]
        events[1]['host_s']=events[1]['reply_end_host_s']+.001
        events[1:1]=[dict(event='opening-helper-ready',host_s=HOST+.1,recording_uuid=uid),
                     dict(event='game-reentry-begin',host_s=HOST+.2,recording_uuid=uid),
                     dict(event='game-activation-settled',host_s=HOST+.3),
                     dict(event='game-reentry-foreground',host_s=HOST+.35,recording_uuid=uid)]
        log(tmp_path/'events.jsonl',events)
        save(tmp_path/cadence.MANIFEST,dict(manifest,alignment_profile=profile))
    eager=cadence.verify_stock(tmp_path,5000)
    _,pts,small,grids=cadence.read_cadence_movie(tmp_path,5000)
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    assert cadence.verify_stock(tmp_path,5000)==eager
    _,lazy_pts,lazy_small,deferred=cadence.read_cadence_movie(tmp_path,5000)
    assert np.array_equal(lazy_pts,pts) and np.array_equal(lazy_small,small)
    mask=np.zeros(len(pts),dtype=bool);mask[[0,11,65]]=True
    assert not deferred.cache
    deferred.prefetch([2,11,64])
    assert np.array_equal(deferred[mask],grids[mask])
    assert set(deferred.cache)=={0,2,11,64,65}
    deferred.verify_unchanged()
    (tmp_path/'native_pts.json').write_text(json.dumps(pts.tolist())+'\n')
    with pytest.raises(ValueError,match='source changed'):
        deferred.verify_unchanged()


def test_lazy_scope_rejects_changed_decoded_timestamp(tmp_path,monkeypatch):
    from trueskate_ai.collection import native_video
    recording(tmp_path)
    monkeypatch.setenv('TRUESKATE_LAZY_SCOPE_GRIDS','1')
    _,_,_,deferred=cadence.read_cadence_movie(tmp_path,5000)
    original=native_video.native_frames
    def mismatched(path):
        for i,(t,f) in enumerate(original(path)):
            yield (t+.01 if i==4 else t),f
    monkeypatch.setattr(native_video,'native_frames',mismatched)
    with pytest.raises(ValueError,match='decoded PTS differs'):
        deferred.prefetch([8])
    def resized(path):
        for i,(t,f) in enumerate(original(path)):
            yield t,SimpleNamespace(height=f.height,width=f.width+1) if i==4 else f
    monkeypatch.setattr(native_video,'native_frames',resized)
    with pytest.raises(ValueError,match='native frame size changed'):
        deferred.prefetch([8])
