import base64
import json
from pathlib import Path
import sys
import uuid

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
from xr2_timed_paths.replaykit import analyze as probe, receive


def fixture(tmp_path, *, jitter=False):
    rng=np.random.default_rng(88)
    grids=rng.integers(0,256,size=(72,640),dtype=np.uint8)
    uid=str(uuid.uuid4())
    packets=[dict(kind='start',schema='xr2-replaykit-pts-v1',stream=uid,sequence=0)]
    logs=[dict(kind='started'),dict(kind='active',uptime_s=99.99)]
    for i,pixels in enumerate(grids):
        phone=100+i/60
        if i==21:
            logs.append(dict(kind='inactive',uptime_s=phone-.001))
        if i==51:
            logs.append(dict(kind='active',uptime_s=phone-.001))
        marker=bytes(18)
        if i<21 or i>=51:
            marker=bytes([255]+[255 if i&(1<<j) else 0 for j in range(16)]+[0])
            logs.append(dict(kind='presented',frame_id=i,presented_uptime_s=phone))
        ticks=round(i*1e6/60)+(7000 if jitter and i in (10,60) else 0)
        packets.append(dict(kind='video',sequence=i+1,stream=uid,pts=7_000_000+ticks,scale=1_000_000,
                    epoch=0,flags=1,callback_uptime_s=phone+.024,
                    cells=base64.b64encode(marker+pixels.tobytes()).decode()))
    logs.append(dict(kind='inactive',uptime_s=102))
    packets.append(dict(kind='end',stream=uid,sequence=73))
    path,log=tmp_path/'samples.jsonl',tmp_path/'phone.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in packets))
    log.write_text(''.join(json.dumps(dict(r,run='real-helper'))+'\n' for r in logs))
    return path,log,grids,packets


def test_source_time_calibrated_on_two_marker_blocks_and_callback_only_arrival(tmp_path):
    path,log,grids,_=fixture(tmp_path)
    report=probe.analyze(path,log)
    assert report['status']=='helper clock only' and not report['training_admission']
    assert report['source_clock']['heldout_max_ms']<.001
    assert report['source_clock']['phone_origin_s']<100.02
    samples,_=probe.read_samples(path)
    source,windows=probe.fit_source(samples,log)
    native=dict(phone_origin_s=100,native_origin_s=0,phone_seconds_per_video_second=1,
                heldout_max_absolute_ms=.35)
    result=probe.match_game(samples,source,windows,np.arange(72)/60,grids.astype(np.int16),native)
    assert len(result)>=20 and max(r['empirical_sum_ms'] for r in result)<.36
    # Repeated native pixels have no identifiable frame, even with precise source clocks.
    static=np.repeat(grids[25:26],72,axis=0).astype(np.int16)
    assert not probe.match_game(samples,source,windows,np.arange(72)/60,static,native)


def test_heldout_shift_refuses_source_fit_before_native_movie_is_used(tmp_path):
    path,log,_,_=fixture(tmp_path,jitter=True)
    report=probe.analyze(path,log,tmp_path/'never-read')
    assert report['status'].startswith('source clock failed') and report['source_clock']['heldout_max_ms']>6


def test_missing_and_reordered_udp_packets_preserved_without_bridging_boundaries(tmp_path):
    path,log,grids,packets=fixture(tmp_path)
    packets[10], packets[11]=packets[11],packets[10]
    packets.pop(30)
    path.write_text(''.join(json.dumps(r)+'\n' for r in packets))
    samples,detail=probe.read_samples(path)
    assert detail['missing_packets']==1
    source,windows=probe.fit_source(samples,log)
    model=dict(phone_origin_s=100,native_origin_s=0,phone_seconds_per_video_second=1,heldout_max_absolute_ms=0.)
    matches=probe.match_game(samples,source,windows,np.arange(72)/60,grids.astype(np.int16),model)
    assert not any(r['packet'] in (30,31) for r in matches)
    path.write_text(''.join(json.dumps(r)+'\n' for r in packets[:-1]))
    with pytest.raises(ValueError,match='incomplete'):
        probe.read_samples(path)


def test_changed_source_epoch_cannot_be_calibrated(tmp_path):
    path,_,_,packets=fixture(tmp_path)
    packets[30]['epoch']=2
    path.write_text(''.join(json.dumps(r)+'\n' for r in packets))
    with pytest.raises(ValueError,match='source clock stepped'):
        probe.read_samples(path)


def test_receiver_limits_to_one_authenticated_stream_and_registered_peer(tmp_path,monkeypatch):
    key='k'*32
    sender='registered'
    uid=str(uuid.uuid4())
    start=dict(key=key,sequence=0,stream=uid,schema='xr2-replaykit-pts-v1',kind='start')
    end=dict(key=key,sequence=1,stream=uid,kind='end')
    packets=[(dict(start,key='wrong'),sender),(start,'unregistered'),(start,sender),(start,sender),
             (dict(end,stream=str(uuid.uuid4())),sender),(end,sender)]
    timeouts=[]
    class Socket:
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def settimeout(self,seconds): timeouts.append(seconds)
        def bind(self,*a): pass
        def recvfrom(self,*a):
            row,peer=packets.pop(0)
            return json.dumps(row).encode(),(peer,9000)
    monkeypatch.setattr(receive.socket,'socket',lambda *a:Socket())
    out=tmp_path/'received'
    result=receive.receive(dict(receiver='rig',port=9000,key=key),sender,out,
                           wait_seconds=receive.operator_wait_seconds('1800'))
    assert all(1700 < value <= 1800 for value in timeouts[:3])
    assert all(0 < value <= 65 for value in timeouts[3:])
    with pytest.raises(receive.argparse.ArgumentTypeError):
        receive.operator_wait_seconds('1801')
    assert result==dict(complete=True,packets=2)
    saved=(out/'samples.jsonl').read_text()
    assert key not in saved and 'unregistered' not in saved
    assert [json.loads(s)['kind'] for s in saved.splitlines()]==['start','end']


@pytest.mark.parametrize('native',[False,True])
@pytest.mark.parametrize('picker,consent,returned,switch_error',[
    (False,True,False,False),(True,True,False,False),(True,False,False,False),
    (True,True,True,False),(True,True,False,True)])
def test_operator_probe_controls_native_lifecycle_only_when_requested(tmp_path,monkeypatch,native,picker,consent,returned,switch_error):
    from contextlib import contextmanager
    from types import SimpleNamespace
    import probe_xr2_replaykit as live
    steps=[]
    def coast(*args):
        assert foreground == live.GAME and steps[-1]=='opening'
        steps.append('coast')
    monkeypatch.setattr(live,'record_coast',coast)
    args=SimpleNamespace(out=tmp_path,phone_ip='registered',marker_helper='helper',native=native,
                         config='private.plist',pause_file=tmp_path/'PAUSE',one_workshop_push=None,
                         attachment_directory='tmp/Attachments',ffprobe='ffprobe',in_app_picker=picker)
    foreground=live.GAME
    session_requests=[]
    def http(url,*a,**kw):
        nonlocal foreground
        path=url.split('/')[-1]
        if path=='session':
            session_requests.append(url)
            assert len(session_requests)==1
        if path in ('terminate','launch'):
            assert a[0]['bundleId']=='helper'
            if path=='launch':
                flag,nonce,metal=a[0]['arguments']
                assert (flag,metal)==('--picker-nonce','--timeline-metal') and len(bytes.fromhex(nonce))==24
                foreground='helper'
            steps.append(path)
            return {'value':None}
        return dict(value={'locked':False,'activeAppInfo':{'bundleId':foreground},
                           'session':{'sessionId':'session'},'video':None}[path])
    monkeypatch.setattr(live,'http',http)
    monkeypatch.setattr(live,'service_for',lambda *a:lambda *b:dict(remaining_uuids=[]))
    class Receiver:
        def poll(self):return None if 'receiver-end' not in steps else 0
        def wait(self,timeout):steps.append('receiver-end');return 0
        def terminate(self):steps.append('receiver-stop')
    monkeypatch.setattr(live.subprocess,'Popen',lambda *a:Receiver())
    def wait_for_broadcast(*args):
        nonlocal foreground
        if picker:
            manifest=json.loads((tmp_path/'picker-session.json').read_text())
            assert manifest==dict(schema='xr2-broadcast-picker-session-v1',session_id='session',helper='helper')
        if not consent:
            raise TimeoutError('no consent')
        if returned:
            foreground=live.GAME
        if switch_error:
            foreground='com.apple.springboard'
        steps.append('operator-start')
    monkeypatch.setattr(live,'wait_for_broadcast',wait_for_broadcast)
    monkeypatch.setattr(live.time,'sleep',lambda *a:None)
    class Markers:
        base='http://registered/session/session'
        helper='helper'
        run='run'
        launched=True
        def __init__(self,*a):pass
        def foreground(self):return foreground
        def activate(self,app):
            nonlocal foreground
            assert app==live.GAME
            if switch_error:
                foreground=app
                raise RuntimeError('lost controller')
            foreground=app
            steps.append('game')
        def prepare_broadcast(self):steps.append('prepare')
        def opening(self):
            nonlocal foreground
            foreground=live.GAME
            steps.append('opening')
        def closing(self):steps.append('closing')
        def export(self,recording):
            assert bool(recording)==native
            steps.append('export-markers')
            return {}
    monkeypatch.setattr(live,'Bookends',Markers)
    monkeypatch.setattr(live,'wait_for_live_markers',lambda *a:{'fresh':True})
    def start(*a):steps.append('native-start');return {'uuid':'native'}
    @contextmanager
    def deadline(*a):
        yield SimpleNamespace(is_set=lambda:False)
        steps.append('native-stop')
    monkeypatch.setattr(live,'start_recording',start)
    monkeypatch.setattr(live,'recorder_deadline',deadline)
    monkeypatch.setattr(live,'finish_recording',lambda *a:steps.append('native-verified'))
    monkeypatch.setattr(live,'push_once',lambda *a:pytest.fail('unexpected motion'))
    if switch_error:
        with pytest.raises(RuntimeError,match='lost controller'):
            live.capture(args,(),lambda *a,**kw:None)
        assert steps==['terminate','launch','operator-start','receiver-end']
        assert not (tmp_path/'picker-session.json').exists()
        return
    if not consent:
        with pytest.raises(TimeoutError,match='no consent'):
            live.capture(args,(),lambda *a,**kw:None)
        assert steps==['terminate','launch','receiver-stop','receiver-end','game']
        assert not (tmp_path/'recording.json').exists()
        assert not (tmp_path/'picker-session.json').exists()
        return
    live.capture(args,(),lambda *a,**kw:None)
    expected=['terminate','launch','operator-start','prepare'] if picker else ['operator-start','prepare']
    if native:expected.append('native-start')
    expected+=['opening','coast','closing']
    if native:expected.append('native-stop')
    expected.append('export-markers')
    if native:expected.append('native-verified')
    assert steps==expected+['receiver-end']
    assert (tmp_path/'recording.json').exists()==native
    assert not (tmp_path/'picker-session.json').exists()


@pytest.mark.parametrize('remaining,source_drops_at',[(4.,None),(25.,None),(25.,1),(25.,2)])
def test_fresh_control_joins_existing_broadcast_and_uses_phone_time(tmp_path,monkeypatch,remaining,source_drops_at):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock
    import probe_xr2_replaykit as live

    args=SimpleNamespace(out=tmp_path,phone_ip='registered',marker_helper='helper',native=True,
                         pause_file=tmp_path/'PAUSE',one_workshop_push=None,
                         attachment_directory='tmp/Attachments',ffprobe='ffprobe',in_app_picker=True)
    marks=Mock(helper='helper',run='run')
    marks.foreground.return_value='com.apple.springboard'
    marks.export.return_value={}
    active=['com.apple.springboard']
    def activate(app):
        active[0]=app
        marks.foreground.return_value=app
    marks.activate.side_effect=activate
    def http(url,*a,**kw):
        return dict(value={'locked':False,'activeAppInfo':{'bundleId':active[0]},
                           'session':{'sessionId':'new-control'},'video':None}[url.split('/')[-1]])
    bookends=Mock(return_value=marks)
    monkeypatch.setattr(live,'record_coast',Mock())
    monkeypatch.setattr(live,'http',http)
    monkeypatch.setattr(live,'Bookends',bookends)
    checks=[]
    def live_markers(*args):
        checks.append(args)
        if len(checks)==source_drops_at:
            raise TimeoutError('source stopped')
        return {'fresh':True}
    monkeypatch.setattr(live,'wait_for_live_markers',live_markers)
    monkeypatch.setattr(live,'service_for',lambda *a:lambda *b:dict(remaining_uuids=[]))
    monkeypatch.setattr(live,'inline_broadcast',lambda *a:pytest.fail('second receiver or picker'))
    monkeypatch.setattr(live.time,'sleep',lambda *a:None)
    start_recording=Mock(return_value={'uuid':'native'})
    monkeypatch.setattr(live,'start_recording',start_recording)
    finish=Mock()
    monkeypatch.setattr(live,'finish_recording',finish)
    deadline=Mock(return_value=nullcontext(SimpleNamespace(is_set=lambda:False)))
    monkeypatch.setattr(live,'recorder_deadline',deadline)
    mono=live.time.monotonic()
    phone_bound=Mock(return_value=mono+remaining)
    monkeypatch.setattr(live,'source_deadline',phone_bound)
    receiver=Mock()
    receiver.poll.return_value=None
    receiver.wait.return_value=0
    first={'kind':'start','uptime':7003.}
    active_broadcast=(receiver,first,mono+64)
    if source_drops_at:
        with pytest.raises(TimeoutError,match='source stopped'):
            live.capture(args,('lease2','port'),lambda *a,**kw:None,active_broadcast=active_broadcast)
        assert start_recording.call_count==finish.call_count==source_drops_at-1
        marks.opening.assert_not_called()
        assert not (tmp_path/'live-source-markers-native.json').exists()
    elif remaining<8:
        with pytest.raises(RuntimeError,match='insufficient time'):
            live.capture(args,('lease2','port'),lambda *a,**kw:None,active_broadcast=active_broadcast)
        start_recording.assert_not_called()
    else:
        live.capture(args,('lease2','port'),lambda *a,**kw:None,active_broadcast=active_broadcast)
        start_recording.assert_called_once()
        assert deadline.call_args.args[2]==mono+remaining
        assert len(checks)==2 and (tmp_path/'live-source-markers-native.json').is_file()
        receiver.wait.assert_not_called()  # The owner drains the original source after control is released.
    assert bookends.call_args.args[1].endswith('/session/new-control')
    marks.activate.assert_called_once_with(live.GAME)
    phone_bound.assert_called_once_with(first,tmp_path/'phone-clock.jsonl','run')
    receiver.terminate.assert_not_called()
