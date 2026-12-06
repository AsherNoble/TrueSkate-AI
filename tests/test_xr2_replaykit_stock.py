"""Stock ReplayKit admission replays physical-source packets and the independent native movie."""
import base64
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths import export_game_labels as export
from xr2_timed_paths.replaykit import live, stock
from xr2_timed_paths.workshop_bookends import lifecycle_windows


def save(path, value):
    path.write_text(json.dumps(value))


def write_log(path, rows):
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))


def synthetic_capture(folder):
    # Build the input RGB images and independent source observations together.
    # The verifier must recover their correspondence from the encoded native movie.
    av = pytest.importorskip('av')
    rng = np.random.default_rng(8229)
    (folder/'broadcast').mkdir()
    uid, stream = str(uuid.uuid4()), str(uuid.uuid4())
    events = [dict(kind='started'), dict(kind='active',uptime_s=98.99)]
    packets = [dict(kind='start',schema='xr2-replaykit-pts-v1',sequence=0,stream=stream,uptime=98.9)]
    pts = np.arange(114)/60
    with av.open(str(folder/'native.mp4'), mode='w') as movie:
        video = movie.add_stream('libx264', rate=60)
        video.width, video.height, video.pix_fmt = 200, 432, 'yuv444p'
        video.options = {'crf':'0','preset':'ultrafast'}
        yy, xx = np.indices((432,200))
        grid_x = np.clip(np.floor((xx/200-.08)*20/.84),0,19).astype(int)
        grid_y = np.clip(np.floor((yy/432-.18)*32/.70),0,31).astype(int)
        for i,t in enumerate(pts):
            if i == 22: events.append(dict(kind='inactive',uptime_s=99+t-.001))
            if i == 92: events.append(dict(kind='active',uptime_s=99+t-.001))
            grid = rng.integers(24,230,size=(32,20),dtype=np.uint8)
            image = grid[grid_y,grid_x]
            pilot = bytes(18)
            image[50:70] = 30
            if i < 22 or i >= 92:
                pilot = bytes([255]+[255 if i&(1<<j) else 0 for j in range(16)]+[0])
                for k,v in enumerate(pilot):
                    image[52:67,10+10*k:20+10*k] = v
                events.append(dict(kind='presented',frame_id=i,presented_uptime_s=99+t))
            frame = av.VideoFrame.from_ndarray(np.repeat(image[:,:,None],3,axis=2),format='rgb24')
            if i==23:
                import cv2
                assert cv2.imwrite(str(folder/'before-dispatch.png'),image)
            for packet in video.encode(frame):
                movie.mux(packet)
            # Sample the uncompressed original with the extension's sample centers.
            x = (200*(.08+.84*(np.arange(80)+.5)/80)).astype(int)
            y = (432*(.18+.70*(np.arange(128)+.5)/128)).astype(int)
            cells = ((image[np.ix_(y,x)].reshape(32,4,20,4).sum((1,3))+8)//16).astype(np.uint8)
            packets.append(dict(kind='video',sequence=i+1,stream=stream,pts=i+420,scale=60,epoch=0,
                                flags=1,callback_uptime_s=99+t+.018,cells=base64.b64encode(pilot+cells.tobytes()).decode()))
        for packet in video.encode():
            movie.mux(packet)
    events.append(dict(kind='inactive',uptime_s=101.1))
    packets.append(dict(kind='end',sequence=len(pts)+1,stream=stream))
    write_log(folder/'phone.jsonl',[dict(e,run='signed-stock-test') for e in events])
    write_log(folder/'broadcast/samples.jsonl',packets)
    save(folder/'recording.json',dict(uuid=uid))
    save(folder/'export.json',dict(uuid=uid,bytes=(folder/'native.mp4').stat().st_size,
                                   sha256=stock.digest(folder/'native.mp4')))
    save(folder/'marker-bookends.json',dict(schema='timed-helper-marker-bookends-v1',recording_uuid=uid,
         run='signed-stock-test',windows=lifecycle_windows(folder/'phone.jsonl','signed-stock-test')))
    save(folder/'native_pts.json',pts.tolist())
    # Authenticated rig observations bracket a settled stock scene. App switches
    # also produce unique pixels and therefore cannot delimit a game by themselves.
    shot=folder/'before-dispatch.png'
    scene={'park':{'park':'Workshop','screenshot_sha256':stock.digest(shot)}}
    save(folder/'scene.json',dict(before_dispatch=scene))
    write_log(folder/'events.jsonl',[
        dict(event='start-confirmed',host_s=100.,uuid=uid),
        dict(event='dispatch-scene',verified=True,request_start_host_s=100+22.5/60,
             reply_end_host_s=100+23.5/60,screenshot=shot.name),
        dict(event='player-started',host_s=100+24.5/60),
        dict(event='board-disarmed',host_s=100+90.5/60)])
    write_log(folder/'phone-clock.jsonl',[
        dict(run='signed-stock-test',stage='opening' if i<8 else 'closing',holdout=i%5==2,
             host_send_s=100+t-.0005,phone_receive_s=99+t,phone_send_s=99+t+.00001,
             host_receive_s=100+t+.0005) for i,t in enumerate(list(np.arange(8)*.01)+list(2+np.arange(8)*.01))])
    save(folder/'capture.json',dict(status='captured',touch_anchors=True,frame_witness_source=stock.SOURCE))
    prior = dict(recording_uuid=str(uuid.uuid4()),stream=str(uuid.uuid4()),moving_transitions=5,supported_spans=3)
    save(folder/stock.MANIFEST,dict(schema=stock.SCHEMA,recording_uuid=uid,run='signed-stock-test',
                                    stream=stream,moving_diagnostic=prior))
    return packets


def test_revisited_marker_pixels_reject_an_apparently_precise_clock(tmp_path):
    from xr2_timed_paths.replaykit.analyze import analyze

    packets = synthetic_capture(tmp_path)
    # PTS and packet sequence keep advancing while one closing frame replays older pixels.
    packets[108]['cells'] = packets[106]['cells']
    path = tmp_path/'broadcast/samples.jsonl'
    write_log(path, packets)
    report = analyze(path, tmp_path/'phone.jsonl')
    assert report['source_clock']['heldout_max_ms'] < .001
    assert report['source_clock']['marker_reversals'] == {'opening': 0, 'closing': 1}
    assert 'older marker pixels' in report['status']
    with pytest.raises(ValueError, match='older marker pixels'):
        stock.verify_stock(tmp_path, 5000)


def test_original_movie_and_source_packets_required_and_missing_intervals_removed(tmp_path):
    packets = synthetic_capture(tmp_path)
    reference = stock.verify_stock(tmp_path,5000)
    assert len(reference['game_transitions']) > 55
    assert abs(reference['source_to_native_rate']-1) < .000001
    assert reference['source_observed_fps']==pytest.approx(60)
    assert reference['native_observed_fps']==pytest.approx(60)
    assert reference['covered_seconds']>1
    assert any(r['native_start_s']<=1<=r['native_end_s'] for r in reference['regions'])
    path = tmp_path/'broadcast/samples.jsonl'
    write_log(path, [row for row in packets if row['sequence'] != 61])
    missing = stock.verify_stock(tmp_path,5000)
    assert missing['stream']['missing_packets'] == 1
    assert not any(r['native_start_s']<=1<=r['native_end_s'] for r in missing['regions'])
    # One contradictory unambiguous source frame invalidates the calibration.
    shifted = packets.copy()
    shifted[61] = dict(packets[61],pts=packets[61]['pts']*100+42,scale=6000)
    write_log(path,shifted)
    with pytest.raises(ValueError, match='contradict'):
        stock.verify_stock(tmp_path,5000)
    write_log(path,[dict(row,kind='pause') if row['sequence']==40 else row for row in packets])
    with pytest.raises(ValueError,match='paused'):
        stock.verify_stock(tmp_path,5000)
    write_log(path,packets)
    uid = json.loads((tmp_path/'recording.json').read_text())['uuid']
    save(tmp_path/'push-intent.json',dict(gesture={'name':'push','transport':'wda_perform_trick_gestures'},
         scene={'park':{'park':'Workshop'}},recording_uuid=uid))
    save(tmp_path/'push-response.json',dict(acknowledged=False,recording_uuid=uid))
    with pytest.raises(ValueError,match='acknowledged'):
        stock.qualify_diagnostic(tmp_path)
    save(tmp_path/'push-response.json',dict(acknowledged=True,recording_uuid=uid))
    positive = stock.qualify_diagnostic(tmp_path)
    assert positive['moving_transitions']==len(reference['game_transitions'])
    base = json.loads((tmp_path/stock.MANIFEST).read_text())
    save(tmp_path/stock.MANIFEST,dict(base,moving_diagnostic=positive))
    with pytest.raises(ValueError,match='distinct'):
        stock.verify_stock(tmp_path,5000)
    save(tmp_path/stock.MANIFEST,dict(base,stream=str(uuid.uuid4())))
    with pytest.raises(ValueError,match='identity'):
        stock.verify_stock(tmp_path,5000)
    assert export.compute(tmp_path,tmp_path)[1] is None


def test_source_deadline_counts_consent_delay_and_rejects_unrelated_helper(tmp_path):
    log = tmp_path/'clock.jsonl'
    write_log(log,[dict(stage='opening',run='test',host_send_s=110,phone_receive_s=100.05,phone_send_s=100.1),
                   dict(stage='opening',run='test',timeout=True)])
    assert live.source_deadline(dict(uptime=92),log,'test') == pytest.approx(161.8)
    with pytest.raises(ValueError,match='remaining broadcast'):
        live.source_deadline(dict(uptime=150),log,'test')
    with pytest.raises(ValueError,match='remaining broadcast'):
        live.source_deadline(dict(uptime=92),log,'other')


def test_switch_animation_pixels_cannot_qualify_as_game(tmp_path):
    synthetic_capture(tmp_path)
    ref=stock.verify_stock(tmp_path,5000)
    first,last=ref['game_frames']
    assert (first,last)==(25,90)
    assert all(first<=r['native_frame']-1<r['native_frame']<=last for r in ref['game_transitions'])
    events=tmp_path/'events.jsonl'
    rows=[json.loads(line) for line in events.read_text().splitlines()]
    write_log(events,[r for r in rows if r['event']!='board-disarmed'])
    with pytest.raises(ValueError,match='game scope'):
        stock.verify_stock(tmp_path,5000)
    write_log(events,rows)
    (tmp_path/'before-dispatch.png').write_bytes(b'not the original screen')
    with pytest.raises(ValueError,match='screenshot content'):
        stock.verify_stock(tmp_path,5000)


def test_native_and_source_refresh_holes_and_widely_separated_transitions_leave_no_span():
    pts = np.arange(420)/60
    samples = [dict(seq=i+1,pts_s=float(t)) for i,t in enumerate(pts)]
    rows = [dict(native_frame=i,packet=i+1,clock_difference_ms=0.) for i in (6,320,330)]
    src = dict(phone_origin_s=0.,pts_origin_s=0.,rate=1.,heldout_max_ms=.02)
    nat = dict(phone_origin_s=0.,native_origin_s=0.,phone_seconds_per_video_second=1.,heldout_max_absolute_ms=.02)
    def check():
        return stock.regions_from_matches(rows,samples,pts,(2,415),[],src,nat,5000)
    edges, regions = check()
    assert len(edges)==3 and [(r['native_start_s'],r['native_end_s']) for r in regions]==[(pts[320],pts[330])]
    samples[325]['pts_s'] += .012
    with pytest.raises(ValueError,match='no supported'):
        check()
    samples[325]['pts_s'] = pts[325]
    pts[325] += .012
    with pytest.raises(ValueError,match='no supported'):
        check()


def test_export_and_pack_recompute_every_same_recording_source_pixel(tmp_path,monkeypatch):
    import shutil
    from test_xr2_acquisition_clock import ledger_fixture
    from xr2_timed_paths import direct_touch_clock
    folder, receiver = tmp_path/'stock',tmp_path/'receiver'
    folder.mkdir()
    receiver.mkdir()
    packets = synthetic_capture(folder)
    plan,ledger = ledger_fixture()
    save(folder/'plan.json',plan)
    save(folder/'receipts.json',ledger)
    save(folder/'scene.json',dict(stock.load(folder/'scene.json'),park={'park':'Workshop'},deck={'id':'example'}))
    save(folder/'touch-anchors.json',{})
    clocks = ('phone-clock.jsonl','clock-preflight.json','clock-postflight.json','clock-preflight.bin','clock-postflight.bin')
    for name in clocks[1:]:
        (folder/name).write_bytes(b'synthetic clock')
    for name in (*clocks,'plan.json','player.json','receipts.json','phone.jsonl'):
        (receiver/name).write_bytes(b'synthetic isolated helper')
    for part in ('anchors-before','anchors-after'):
        shutil.copytree(receiver,folder/part)
    class Clock:
        metrics = {'heldout_centerline_max_violation_ms':0.}
        def covers(self,t): return True
        def bounds(self,t): return [t,t]
        def inverse(self,t): return [t+99,t+99]
    monkeypatch.setattr(export,'fit',lambda *args: Clock())
    monkeypatch.setattr(export,'usb_exchanges',lambda *args:[])
    monkeypatch.setattr(export,'phone_exchanges',lambda *args:[])
    monkeypatch.setattr(direct_touch_clock,'score_stock_brackets',lambda _:dict(board_origin_s=1.,
        phone_sample_origin_s=100.0002,slope=1.,supported_board_s=[.8,1.3],worst_absolute_ms=.02,
        anchor_residuals_ms=[0.,.02]))
    monkeypatch.setattr(export,'receiver_capabilities',lambda *args,direct,expected_report_step_us: {(0,):dict(ok=True,
        max_speed={'0':20},time_us=[-300,300],position_error=.0002,
        direct_motion={'0':dict(max_speed=20.,worst_residual_us=50)})})
    assert export.publish(folder,receiver,5000,.02)['status']=='passed'
    labels = export.verify_export(folder)
    contact, = labels['contacts']
    assert contact['lift_xy']==[.41,.51] and contact['down_interval_us'][0]<contact['down_us']<contact['down_interval_us'][1]
    # A raw observation changed but remains visually indistinguishable to the matcher.
    # Rebuilding both the witness and proof digest from the source still catches it.
    path = folder/'broadcast/samples.jsonl'
    grid = bytearray(base64.b64decode(packets[70]['cells']))
    grid[-1] ^= 1
    packets[70]['cells'] = base64.b64encode(grid).decode()
    write_log(path,packets)
    with pytest.raises(ValueError,match='reproduce'):
        export.verify_export(folder)
    (folder/'frame-witnesses.json').write_text('{}')
    (folder/stock.MANIFEST).unlink()
    report,labels = export.compute(folder,receiver)
    assert labels is None and stock.MANIFEST in report['reason']


@pytest.mark.parametrize('exit_code',[0,1])
@pytest.mark.parametrize('operator_switched',[True,False])
def test_stock_picker_uses_only_bounded_receiver_then_returns_to_game(tmp_path,monkeypatch,exit_code,operator_switched):
    from types import SimpleNamespace
    args = SimpleNamespace(out=tmp_path,replaykit_config='private-config',phone_ip='registered',
                           in_app_picker=True,operator_wait=120,pause_file=tmp_path/'PAUSE')
    fg=[live.GAME]
    steps=[]
    def http(url, *body, **kwargs):
        assert not url.endswith('/session'), 'picker must reuse the stock capture session'
        if url.endswith('launch'):
            fg[0]=body[0]['bundleId']
            steps.append('picker foreground')
        return dict(value={'bundleId':fg[0]})
    def activate(app):
        fg[0]=app
        steps.append('game foreground')
    marks=SimpleNamespace(base='phone/session/owner',helper='helper',foreground=lambda:fg[0],activate=activate)
    monkeypatch.setattr(live,'http',http)
    class Receiver:
        finished=False
        def poll(self):
            return exit_code if self.finished else None
        def wait(self,timeout):
            self.finished=True
            return exit_code
    receiver=Receiver()
    def popen(command):
        assert command[-2:]==['--wait-seconds','120']
        return receiver
    monkeypatch.setattr(live.subprocess,'Popen',popen)
    def consent(folder,process,pause,deadline):
        assert fg[0]=='helper' and process is receiver and deadline-live.time.monotonic()>119
        manifest=tmp_path/'picker-session.json'
        assert json.loads(manifest.read_text())==dict(schema='xr2-broadcast-picker-session-v1',session_id='owner',helper='helper')
        assert manifest.stat().st_mode & 0o077 == 0
        steps.append('consent')
        if operator_switched: fg[0]=live.GAME
        return {'kind':'start'}
    monkeypatch.setattr(live,'wait_for_broadcast',consent)
    def run():
        with live.stock_broadcast(args,'phone',marks,lambda *args:None,'owner') as (process,start):
            assert not (tmp_path/'picker-session.json').exists()
            assert process is receiver and start['kind']=='start' and fg[0]==live.GAME
    if exit_code:
        with pytest.raises(RuntimeError,match='complete source stream'):
            run()
    else:
        run()
    assert steps==['picker foreground','consent']+([] if operator_switched else ['game foreground'])


def test_failed_picker_removes_private_manifest(tmp_path):
    path=tmp_path/'picker-session.json'
    with pytest.raises(TimeoutError):
        with live.picker_session(tmp_path,'owner','helper'):
            assert path.is_file()
            raise TimeoutError('operator window elapsed')
    assert not path.exists() and not list(tmp_path.iterdir())
