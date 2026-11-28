import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts/ops'))
from xr2_timed_paths import touch_anchors
from xr2_timed_paths import analyze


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
        folder=Path(command[command.index('--out')+1])
        folder.mkdir()
        (folder/'player.json').write_text(json.dumps(dict(board_boot_challenge=boot)))
    monkeypatch.setattr(touch_anchors.subprocess,'run',run)
    checked=dict(usb_matches_schedule=True,raw_lifts_match=True,phone_endpoints_within_tolerance=True,
                 all_usb_positions_resolved=True,observations=[])
    monkeypatch.setattr(analyze,'analyze_trace',lambda _:checked)
    clocks=[]
    monkeypatch.setattr(touch_anchors,'usb_exchanges',lambda files,expected_boot:clocks.append((files,expected_boot)))
    assert touch_anchors.capture(args,('target','port'),'after',expected_boot=boot)==boot
    assert clocks[0][1]==boot and len(clocks[0][0])==2
    assert (tmp_path/'anchors-after/anchor-check.json').exists()
    with pytest.raises(FileExistsError):
        touch_anchors.capture(args,('target','port'),'after',expected_boot=boot)
    checked['raw_lifts_match']=False
    with pytest.raises(ValueError,match='verification'):
        touch_anchors.capture(args,('target','port'),'before',expected_boot=boot)
    assert not (tmp_path/'anchors-before/anchor-check.json').exists()


@pytest.mark.parametrize('interrupted',[False,True])
@pytest.mark.parametrize('witnesses',[False,True])
def test_only_successful_stock_motion_is_bracketed_and_all_anchor_touches_are_outside_movie(
        tmp_path,monkeypatch,interrupted,witnesses):
    from contextlib import contextmanager
    import threading
    import collect_timed_pico_capture as cap
    from xr2_timed_paths import clock_envelope
    from xr2_timed_paths.frame_witness import capture as images, distributed
    out=tmp_path/'capture'
    out.mkdir()
    park=tmp_path/'park.png'
    park.write_bytes(b'park')
    plan=tmp_path/'plan.json'
    plan.write_text(json.dumps(dict(duration_ms=52000,split='train',trajectory_version='test',
                                    scheduled_training_intervals_ms=[[6700,22650],[29050,45000]])))
    args=SimpleNamespace(out=out,recover=False,plan=plan,pause_file=tmp_path/'PAUSE',phone_ip='phone',
                         park_reference=park,park='Workshop',deck_reference=None,deck=None,touch_anchors=True,
                         marker_helper='signed',ffprobe='ffprobe',attachment_directory=None,
                         frame_witnesses=witnesses)
    recording=[False]
    steps=[]
    def http(url,*a,**kwargs):
        path=url.removeprefix('http://phone:8100')
        values={'/wda/locked':False,'/session':{'sessionId':'test'},'/wda/activeAppInfo':{'bundleId':cap.GAME},
                '/screenshot':'c2hvdA==','/wda/video':{} if recording[0] else None}
        return {'value':values[path]}
    monkeypatch.setattr(cap,'http',http)
    monkeypatch.setattr(cap,'verify_plan',lambda _:None)
    monkeypatch.setattr(cap,'validate_scene',lambda *a:{'park':{}})
    monkeypatch.setattr(cap,'verify_dispatched_scene',lambda *a:{'park':{}})
    monkeypatch.setattr(cap,'verify_gameplay',lambda *a:None)
    monkeypatch.setattr(cap,'service_for',lambda *a:lambda _:dict(remaining_uuids=[]))
    monkeypatch.setattr(cap,'board_probe',lambda *a:None)
    monkeypatch.setattr(clock_envelope,'usb_exchanges',lambda *a,expected_boot:None)
    observed=[]
    monkeypatch.setattr(images,'check_route',lambda phone:observed.append('route'))
    class Shots:
        def __init__(self,folder,uid,run):
            assert uid=='recording-uuid' and run=='bookends'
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
    def anchor(args,rsd,stage,expected_boot=None):
        assert not recording[0] and expected_boot==(391 if stage=='after' else None)
        steps.append(stage)
        return 391
    monkeypatch.setattr(touch_anchors,'capture',anchor)
    def start(*a):
        steps.append('record')
        recording[0]=True
        return {'uuid':'recording-uuid'}
    monkeypatch.setattr(cap,'start_recording',start)
    @contextmanager
    def stop(*a):
        try:
            yield threading.Event()
        finally:
            recording[0]=False
            steps.append('stop')
    monkeypatch.setattr(cap,'recorder_deadline',stop)
    def player(*a,expected_boot,witness_worker=None,after_disarm=None):
        assert recording[0] and expected_boot==391
        assert witness_worker==('worker' if witnesses else None)
        steps.append('stock')
        if interrupted:
            raise RuntimeError('stock guard stopped')
        if witnesses:
            after_disarm()
            assert not recording[0]
            observed.append('serializing-ledger')
    monkeypatch.setattr(cap,'run_player',player)
    class Markers:
        helper='signed'
        run='bookends'
        launched=True
        def __init__(self,*a):pass
        def prepare(self):assert not recording[0]
        def opening(self,collect_screenshots=None):
            assert recording[0]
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
    if interrupted:
        with pytest.raises(RuntimeError,match='stock guard'):
            cap.run_capture(args,('target','port'),lambda *a,**k:None)
        assert steps==['before','record','stock','stop','export']
        assert not (out/'touch-anchors.json').exists()
        assert observed==(['route','opening','game','end-game'] if witnesses else [])
    else:
        result=cap.run_capture(args,('target','port'),lambda *a,**k:None)
        assert result['status']=='captured' and result['touch_anchors']
        assert result['frame_witnesses'] is witnesses
        assert steps==['before','record','stock','stop','after','export']
        assert observed==(['route','opening','game','end-game','closing','serializing-ledger']
                          if witnesses else [])
        assert cap.load(out/'touch-anchors.json')['recording_uuid']=='recording-uuid'
