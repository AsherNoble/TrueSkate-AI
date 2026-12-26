import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths import touch_anchors
from xr2_timed_paths import analyze
from trueskate_ai.control.pico_timed_path import VERSION as PHYSICAL_VERSION


def test_anchor_plan_is_solo_safe_complete_and_distinguishes_both_fingers():
    from trueskate_ai.collection import pico_training_schedule as sched
    plan = touch_anchors.build()
    paths = plan['gestures']
    assert plan['seconds']==3 and [g['finger'] for g in paths]==[0,1,0,1]
    assert len({(g['xs'][0],g['ys'][0]) for g in paths}) == len(paths)
    assert all(len(set(g['xs']))==len(set(g['ys']))==1 for g in paths)
    sched.check_contact_profile(paths,'solo-board')
    sched.preflight(paths,3000)


def test_anchor_dispatch_retains_verified_pairing_and_refuses_existing_run(tmp_path, monkeypatch):
    args=SimpleNamespace(out=tmp_path,marker_helper='signed-test-helper',phone_ip='phone',port='UART',
                         pause_file=tmp_path/'PAUSE',tunnel_python='tunnel-python')
    args.pause_file.touch()
    with pytest.raises(ValueError,match='unpaused'):
        touch_anchors.capture(args,('target','port'),'before')
    assert not (tmp_path/'anchors-before-plan.json').exists()
    args.pause_file.unlink()
    boot=73
    def run(command,**kwargs):
        assert '--phase-anchors' in command and '--qualification' not in command
        assert command[command.index('--expected-boot')+1]==str(boot)
        assert command[command.index('--path-mode')+1]=='timed'
        assert command[command.index('--wda-session')+1]=='owner'
        folder=Path(command[command.index('--out')+1])
        folder.mkdir()
        (folder/'player.json').write_text(json.dumps(dict(board_boot_challenge=boot)))
    monkeypatch.setattr(touch_anchors.subprocess,'run',run)
    checked=dict(usb_matches_schedule=True,raw_lifts_match=True,phone_endpoints_within_tolerance=True,
                 all_usb_positions_resolved=True,observations=[])
    monkeypatch.setattr(analyze,'analyze_trace',lambda _:checked)
    clocks=[]
    monkeypatch.setattr(touch_anchors,'usb_exchanges',lambda files,expected_boot:clocks.append((files,expected_boot)))
    assert touch_anchors.capture(args,('target','port'),'after',expected_boot=boot,session_id='owner')==boot
    assert clocks[0][1]==boot and len(clocks[0][0])==2
    assert (tmp_path/'anchors-after/anchor-check.json').exists()
    with pytest.raises(FileExistsError):
        touch_anchors.capture(args,('target','port'),'after',expected_boot=boot,session_id='owner')
    checked['raw_lifts_match']=False
    with pytest.raises(ValueError,match='verification'):
        touch_anchors.capture(args,('target','port'),'before',expected_boot=boot,session_id='owner')
    assert not (tmp_path/'anchors-before/anchor-check.json').exists()


@pytest.mark.parametrize('interrupted',[False,True])
@pytest.mark.parametrize('mode',['none','screenshots','cadence','replaykit','short-broadcast','late-markers',
                                 'missing-markers','missing-native-markers'])
def test_only_successful_stock_motion_is_bracketed_and_all_anchor_touches_are_outside_movie(
        tmp_path,monkeypatch,interrupted,mode):
    from contextlib import contextmanager
    import threading
    import collect_timed_pico_capture as cap
    from xr2_timed_paths import clock_envelope
    from xr2_timed_paths.replaykit import live, marker_liveness, stock
    import uuid
    witnesses = mode=='screenshots'
    cadence_mode = mode=='cadence'
    broadcast = mode not in ('none','screenshots','cadence')
    recording_id = str(uuid.uuid4())
    from xr2_timed_paths.frame_witness import capture as images, distributed
    out=tmp_path/'capture'
    out.mkdir()
    park=tmp_path/'park.png'
    park.write_bytes(b'park')
    plan=tmp_path/'plan.json'
    plan.write_text(json.dumps(dict(duration_ms=42000 if cadence_mode else 52000,split='train',trajectory_version=PHYSICAL_VERSION,
                                    scheduled_training_intervals_ms=[[6700,22650],[29050,45000]])))
    args=SimpleNamespace(out=out,recover=False,plan=plan,pause_file=tmp_path/'PAUSE',phone_ip='phone',
                         park_reference=park,park='Workshop',deck_reference=None,deck=None,touch_anchors=True,
                         marker_helper='signed',ffprobe='ffprobe',attachment_directory=None,
                         frame_witnesses=witnesses)
    if broadcast:
        args.replaykit_config = tmp_path/'config'
        args.replaykit_qualification = tmp_path/'diagnostic'
    recording=[False]
    steps=[]
    sessions=[]
    def http(url,*a,**kwargs):
        path=url.removeprefix('http://phone:8100')
        if path=='/session':
            assert not sessions, 'stock operations must reuse their owning WDA session'
            sessions.append('test')
        values={'/wda/locked':False,'/session':{'sessionId':'test'},'/wda/activeAppInfo':{'bundleId':cap.GAME},
                '/screenshot':'c2hvdA==','/wda/video':{} if recording[0] else None}
        return {'value':values[path]}
    monkeypatch.setattr(cap,'http',http)
    monkeypatch.setattr(cap,'verify_plan',lambda _:None)
    monkeypatch.setattr(cap,'validate_scene',lambda *a:{'park':{}})
    monkeypatch.setattr(cap,'verify_dispatched_scene',lambda *a:{'park':{}})
    monkeypatch.setattr(cap,'verify_gameplay',lambda *a:None)
    monkeypatch.setattr(cap,'service_for',lambda *a:lambda _:dict(remaining_uuids=[]))
    monkeypatch.setattr(cap,'board_probe',lambda args,stage:observed.append('board-'+stage) if broadcast else None)
    source_process = SimpleNamespace(poll=lambda:None)
    marker_proof = dict(run='bookends',marker_samples=[1,2,3,4])
    if cadence_mode:
        from xr2_timed_paths.frame_witness import cadence,stock_capture
        args.display_cadence_qualification=tmp_path/'independent-rolling-diagnostic'
        prior=dict(recording_uuid=str(uuid.uuid4()),hitches=2,matched_frames=675,display_sha256='a'*64)
        monkeypatch.setattr(cadence,'qualify_diagnostic',lambda path,**kw:prior)
        @contextmanager
        def observe(args,rsd,event,*,seconds=59):
            assert not recording[0] and steps==['before']
            observed.append('trace')
            try: yield source_process
            finally: observed.append('end-trace')
        monkeypatch.setattr(stock_capture,'observer',observe)
        def prelude(args,phone,marks,rec,proc,latest,stop,expired,event):
            assert recording[0] and steps==['before','record'] and proc is source_process
            assert stop-latest==46.0
            observed.append('unlabelled-push')
            marks.prepare()
        monkeypatch.setattr(stock_capture,'prepare_reentry',prelude)
    if broadcast:
        prior = dict(recording_uuid=str(uuid.uuid4()),stream=str(uuid.uuid4()),moving_transitions=10,supported_spans=9)
        monkeypatch.setattr(stock,'qualify_diagnostic',lambda path:prior)
        now = [1000.0]
        monkeypatch.setattr(cap,'time',SimpleNamespace(monotonic=lambda:now[0],sleep=lambda _:None))
        def source_deadline(*args):
            return now[0]+{'short-broadcast':55,'late-markers':57}.get(mode,59)
        monkeypatch.setattr(live,'source_deadline',source_deadline)
        def check_markers(folder,run,receiver,pause,deadline):
            assert (folder,run,receiver,pause)==(out,'bookends',source_process,args.pause_file)
            if recording[0]:
                assert observed==['board-preflight','consent','prepare-broadcast','live-markers']
                assert deadline==now[0]+2.5
                observed.append('native-live-markers')
                if mode=='missing-native-markers':
                    raise TimeoutError('new native recording lacks live markers')
                return dict(run='bookends',marker_samples=[5,6,7,8])
            assert observed==['board-preflight','consent','prepare-broadcast'] and deadline==now[0]+3
            observed.append('live-markers')
            if mode=='missing-markers':
                raise TimeoutError('no fresh sequence of changing helper markers')
            if mode=='late-markers':
                now[0]+=2
            return marker_proof
        monkeypatch.setattr(marker_liveness,'wait_for_live_markers',check_markers)
        @contextmanager
        def operator(*args):
            assert not recording[0] and steps==['before'] and observed==['board-preflight']
            observed.append('consent')
            try: yield source_process, dict(stream=str(uuid.uuid4()))
            finally: observed.append('end-source')
        monkeypatch.setattr(live,'stock_broadcast',operator)
    monkeypatch.setattr(clock_envelope,'usb_exchanges',lambda *a,expected_boot:None)
    observed=[]
    monkeypatch.setattr(images,'check_route',lambda phone:observed.append('route'))
    class Shots:
        def __init__(self,folder,uid,run):
            assert uid==recording_id and run=='bookends'
        def collect(self,phone,stage,bundle,count,timeout):
            assert recording[0] and count==2 and timeout>0
            observed.append(stage)
        def timing(self,budget):
            assert budget==5000
            return {}
    monkeypatch.setattr(images,'Witnesses',Shots)
    @contextmanager
    def game(shots,phone,intervals,pause):
        assert recording[0] and intervals==[[6700,22650],[29050,45000]]
        observed.append('game')
        try: yield 'worker'
        finally: observed.append('end-game')
    monkeypatch.setattr(distributed,'during_playback',game)
    def anchor(args,rsd,stage,expected_boot=None,session_id=None,report_step_us=None):
        assert session_id=='test' and report_step_us==2000
        assert not recording[0] and expected_boot==(391 if stage=='after' else None)
        steps.append(stage)
        return 391
    monkeypatch.setattr(touch_anchors,'capture',anchor)
    def start(*a):
        if broadcast:
            assert cap.load(out/'live-source-markers.json')==marker_proof
        steps.append('record')
        recording[0]=True
        return {'uuid':recording_id}
    monkeypatch.setattr(cap,'start_recording',start)
    @contextmanager
    def stop(*a):
        try:
            yield threading.Event()
        finally:
            recording[0]=False
            steps.append('stop')
    monkeypatch.setattr(cap,'recorder_deadline',stop)
    def player(*a,expected_boot,witness_worker=None,after_disarm=None,broadcast_receiver=None,session=None):
        assert session=='test'
        assert broadcast_receiver is (source_process if broadcast or cadence_mode else None)
        assert recording[0] and expected_boot==391
        assert witness_worker==('worker' if witnesses else None)
        steps.append('stock')
        if interrupted:
            raise RuntimeError('stock guard stopped')
        if witnesses or broadcast or cadence_mode:
            after_disarm()
            assert not recording[0]
            observed.append('serializing-ledger')
    monkeypatch.setattr(cap,'run_player',player)
    class Markers:
        helper='signed'
        run='bookends'
        launched=True
        def __init__(self,*a):pass
        def foreground(self):return cap.GAME
        def preterminate(self):assert cadence_mode and not recording[0] and observed==['trace']
        def prepare(self):assert not broadcast and recording[0] is cadence_mode
        def prepare_broadcast(self):
            assert broadcast and not recording[0]
            observed.append('prepare-broadcast')
        def opening(self,collect_screenshots=None):
            assert recording[0]
            if broadcast:
                paired=cap.load(out/'live-source-markers-native.json')
                assert paired==dict(run='bookends',recording_uuid=recording_id,marker_samples=[5,6,7,8])
            if collect_screenshots: collect_screenshots()
        def closing(self):assert recording[0]
        def export(self,record):
            assert not recording[0]
            return {}
    monkeypatch.setattr(cap,'Bookends',Markers)
    def finish(*a):
        assert not recording[0]
        steps.append('export')
        cap.save(out/'native_pts.json',[i/60 for i in range(3150)])
        return {}
    monkeypatch.setattr(cap,'finish_recording',finish)
    before_native=['board-preflight','consent','prepare-broadcast','live-markers']
    if mode in ('short-broadcast','late-markers','missing-markers'):
        error,reason=(TimeoutError,'no fresh sequence') if mode=='missing-markers' else (RuntimeError,'one-minute ReplayKit')
        with pytest.raises(error,match=reason):
            cap.run_capture(args,('target','port'),lambda *a,**k:None)
        wanted = before_native[:-1] if mode=='short-broadcast' else before_native
        assert steps==['before'] and observed==wanted+['end-source']
        assert not (out/'start-intent.json').exists()
        assert (out/'live-source-markers.json').exists() is (mode=='late-markers')
        return
    after_start=before_native+['native-live-markers']
    if mode=='missing-native-markers':
        with pytest.raises(TimeoutError,match='new native recording lacks live markers'):
            cap.run_capture(args,('target','port'),lambda *a,**k:None)
        assert steps==['before','record','stop','export']
        assert observed==after_start+['board-postflight','end-source']
        assert not (out/'live-source-markers-native.json').exists()
        return
    if interrupted:
        with pytest.raises(RuntimeError,match='stock guard'):
            cap.run_capture(args,('target','port'),lambda *a,**k:None)
        assert steps==['before','record','stock','stop','export']
        assert not (out/'touch-anchors.json').exists()
        assert observed==(['trace','unlabelled-push','end-trace'] if cadence_mode else ['route','opening','game','end-game'] if witnesses else
                          after_start+['board-postflight','end-source'] if broadcast else [])
    else:
        result=cap.run_capture(args,('target','port'),lambda *a,**k:None)
        assert result['status']=='captured' and result['touch_anchors']
        assert result['frame_witnesses'] is witnesses
        assert steps==['before','record','stock','stop','after','export']
        assert observed==(['trace','unlabelled-push','serializing-ledger','end-trace'] if cadence_mode else ['route','opening','game','end-game','closing','serializing-ledger']
                          if witnesses else after_start+['serializing-ledger','board-postflight','end-source']
                          if broadcast else [])
        assert cap.load(out/'touch-anchors.json')['recording_uuid']==recording_id
        if broadcast:
            assert result['frame_witness_source']==stock.SOURCE
            assert cap.load(out/stock.MANIFEST)['moving_diagnostic']==prior
        if cadence_mode:
            assert result['frame_witness_source']==cadence.SOURCE
            assert cap.load(out/cadence.MANIFEST)==dict(schema=cadence.SCHEMA,run='bookends',
                recording_uuid=recording_id,moving_diagnostic=prior,prelude='cadence-prelude',
                alignment_profile=cadence.ABSOLUTE_BOOKENDS_PROFILE)


def test_helper_anchor_reuses_owner_session_and_standalone_can_start_one():
    from xr2_touch_timeline.capture_utils import wda_session_id
    calls=[]
    def request(url,body):
        calls.append(url)
        return {'value':{'sessionId':'owner'}}
    assert wda_session_id('wda',request) == 'owner'
    assert wda_session_id('wda',request,'owner') == 'owner'
    assert calls == ['wda/session']
