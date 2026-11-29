import base64
import hashlib
import json
from pathlib import Path
import sys
import uuid

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'ops'))
import probe_xr2_frame_witness as probe
from xr2_timed_paths.frame_witness import capture


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lT1H4gAAAABJRU5ErkJggg==')
HELPER = 'com.trueskate.research.touchtimeline'


def payload(uid,bundle,lo,hi):
    return dict(schema=capture.BURST,clock=capture.CLOCK,capture=capture.CAPTURE,run='test',
                recording_uuid=uid,bundleId=bundle,shots=[dict(start_uptime_s=lo,end_uptime_s=hi,
                png_base64=base64.b64encode(PNG).decode())])


def test_native_schema_order_and_independent_budget(tmp_path,monkeypatch):
    uid = str(uuid.uuid4())
    witnesses = capture.Witnesses(tmp_path,uid,'test')
    bursts = [payload(uid,HELPER,2,2.001), payload(uid,capture.GAME,3,3.004),
              payload(uid,HELPER,4,4.040)]
    bursts[1]['shots'].extend(payload(uid,capture.GAME,3.005,3.009)['shots'])
    monkeypatch.setattr(capture,'http',lambda *args,**kwargs: {'value':bursts.pop(0)})
    for stage,bundle in [('opening',HELPER),('game',capture.GAME),('closing',HELPER)]:
        witnesses.collect('phone',stage,bundle)
    manifest = json.loads(witnesses.path.read_text())
    assert manifest['run'] == 'test' and manifest['recording_uuid']==uid
    assert [r['app'] for r in manifest['shots']] == ['helper','game','game','helper']
    assert len({r['path'] for r in manifest['shots']}) == 4
    assert all((tmp_path/r['path']).read_bytes()==PNG and r['sha256']==hashlib.sha256(PNG).hexdigest()
               for r in manifest['shots'])
    assert witnesses.timing(5000)['game']['min_pair_span_ms']==pytest.approx(9)
    assert witnesses.timing(5000)['game']['pairs_within_twice_budget']==1
    assert witnesses.timing(4000)['game']['pairs_within_twice_budget']==0


@pytest.mark.parametrize('field,value',[('run','other'),('recording_uuid',str(uuid.uuid4())),
                                        ('bundleId',HELPER),('clock','host_monotonic'),('capture','display-link')])
def test_rejects_wrong_evidence(tmp_path,monkeypatch,field,value):
    uid = str(uuid.uuid4())
    witnesses = capture.Witnesses(tmp_path,uid,'test')
    burst = payload(uid,capture.GAME,1,2)
    burst[field] = value
    monkeypatch.setattr(capture,'http',lambda *a,**kw: {'value':burst})
    with pytest.raises(ValueError):
        witnesses.collect('phone','game',capture.GAME)
    assert not witnesses.path.exists()
    assert not list(witnesses.images.iterdir())


def test_collect_rejects_crossing_intervals_before_writing_images(tmp_path,monkeypatch):
    uid = str(uuid.uuid4())
    witnesses = capture.Witnesses(tmp_path,uid,'test')
    burst = payload(uid,capture.GAME,2,3)
    burst['shots'].extend(payload(uid,capture.GAME,2.9,4)['shots'])
    monkeypatch.setattr(capture,'http',lambda *a,**kw: {'value':burst})
    with pytest.raises(ValueError,match='nonmonotonic'):
        witnesses.collect('phone','game',capture.GAME)
    assert not list(witnesses.images.iterdir())


def test_probe_checks_supported_route_before_any_recording(tmp_path,monkeypatch):
    from types import SimpleNamespace
    args=SimpleNamespace(phone_ip='local',out=tmp_path,method='xctest')
    monkeypatch.setattr(probe,'service_for',lambda *a:lambda *a:pytest.fail('attachment access'))
    def unavailable(*args):
        raise RuntimeError('route missing')
    monkeypatch.setattr(probe,'check_route',unavailable)
    monkeypatch.setattr(probe,'http',lambda *a:pytest.fail('device mutation'))
    with pytest.raises(RuntimeError,match='route missing'):
        probe.probe(args,(),None)


def test_instruments_keeps_raw_mach_and_never_creates_xctest_manifest(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from xr2_timed_paths.frame_witness import instruments
    from xr2_timed_paths.frame_witness.dvt_burst import mach
    uid=str(uuid.uuid4())
    args=SimpleNamespace(out=tmp_path,tunnel_python='dvt-python',device_id_file='device-file')
    observer=instruments.InstrumentsWitnesses(args,('address','123'),uid,'run')
    def http(url,**kw):
        return {'value':{'uuid':uid} if url.endswith('/video') else {'bundleId':capture.GAME}}
    monkeypatch.setattr(instruments,'http',http)
    def dvt(cmd,**kw):
        assert cmd[0]=='dvt-python' and '--rsd' in cmd
        directory=Path(cmd[cmd.index('--out')+1])
        directory.mkdir()
        (directory/'00.image').write_bytes(PNG)
        rows=[dict(before=mach([24000000,125,3]),after=mach([24240000,125,3]),
                   path='00.image',sha256=hashlib.sha256(PNG).hexdigest())]
        return SimpleNamespace(check_returncode=lambda:None,stdout=json.dumps(rows),stderr='')
    monkeypatch.setattr(instruments.subprocess,'run',dvt)
    observer.collect('phone','game',capture.GAME)
    saved=json.loads((tmp_path/'instruments-frame-witnesses.json').read_text())
    assert saved['clock']=='device-mach-absolute'
    assert saved['shots'][0]['end_uptime_s']==pytest.approx(1.01)
    assert saved['shots'][0]['before']['ticks']==24000000
    assert observer.timing(5000)['game']['min_call_ms']==pytest.approx(10)
    assert not (tmp_path/'frame-witnesses.json').exists()


def test_changed_foreground_after_instrument_burst_remains_unqualified(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from xr2_timed_paths.frame_witness import instruments
    uid=str(uuid.uuid4())
    args=SimpleNamespace(out=tmp_path,tunnel_python='dvt-python',device_id_file='device-file')
    observer=instruments.InstrumentsWitnesses(args,('address','123'),uid,'run')
    values=iter([{'uuid':uid},{'bundleId':capture.GAME},{'uuid':uid},{'bundleId':HELPER}])
    monkeypatch.setattr(instruments,'http',lambda *a,**kw:{'value':next(values)})
    monkeypatch.setattr(instruments.subprocess,'run',lambda *a,**kw:SimpleNamespace(
        check_returncode=lambda:None,stdout='[]',stderr=''))
    with pytest.raises(RuntimeError,match='foreground'):
        observer.collect('phone','game',capture.GAME)
    assert not (tmp_path/'instruments-frame-witnesses.json').exists()


def test_offline_reanalysis_needs_only_run_and_decoder(tmp_path,monkeypatch):
    (tmp_path/'screenshot-call-widths.json').write_text('{"game":{"count":4}}')
    monkeypatch.setattr(probe,'compare',lambda path:{'unique_game_images':0})
    monkeypatch.setattr(probe,'connection',lambda *a:pytest.fail('offline analysis touched rig'))
    monkeypatch.setattr(sys,'argv',['probe','--analyze-only','--out',str(tmp_path)])
    probe.main()
    report=json.loads((tmp_path/'witness-probe.json').read_text())
    assert report['status']=='diagnostic only'
    assert report['device_call_timing_ms']['game']['count']==4


@pytest.mark.parametrize('failure',[None,'foreground','foreign UUID','pause','ambiguous','unverified scene'])
def test_guarded_moving_probe_attempts_at_most_one_push(tmp_path,monkeypatch,failure):
    import threading
    import time
    from types import SimpleNamespace
    uid=str(uuid.uuid4())
    args=SimpleNamespace(out=tmp_path,one_workshop_push=tmp_path/'park.png',pause_file=tmp_path/'PAUSE')
    calls=[]
    def scene(guard,phone,deadline,event):
        assert guard.park_reference==args.one_workshop_push and guard.park=='Workshop'
        if failure=='unverified scene':
            raise ValueError('unverified scene')
        return {'park':'matched'}
    def http(url,payload=None,timeout=None):
        if url.endswith('/video'):
            return {'value':{'uuid':str(uuid.uuid4()) if failure=='foreign UUID' else uid}}
        if url.endswith('/activeAppInfo'):
            return {'value':{'bundleId':HELPER if failure=='foreground' else capture.GAME}}
        assert url.endswith('/wda/perform_trick_gestures')
        assert (tmp_path/'push-intent.json').exists()
        assert payload=={'gestures':[{'waypoints':[{'x':336,'y':241},{'x':306,'y':467,'duration_ms':130}]}]}
        calls.append(payload)
        if failure=='ambiguous':
            raise TimeoutError('ambiguous')
        return {'value':None}
    monkeypatch.setattr(probe,'http',http)
    monkeypatch.setattr(probe,'verify_dispatched_scene',scene)
    if failure=='pause':
        args.pause_file.touch()
    def fire():
        return probe.push_once(args,'phone',dict(uuid=uid),time.monotonic()+45,threading.Event(),lambda *a:None)
    if failure:
        with pytest.raises((TimeoutError,RuntimeError,ValueError)):
            fire()
    else:
        fire()
    if failure in (None,'ambiguous'):
        with pytest.raises(FileExistsError):
            fire()
        assert len(calls)==1
        assert probe.motion_evidence(tmp_path)['acknowledged']==(failure is None)
    else:
        assert calls==[] and probe.motion_evidence(tmp_path)=={'contacts':0}
