from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/ops'))
import collect_timed_pico_capture as cap
import probe_xr2_frame_witness as probe
import run_timed_pico_campaign as campaign
from xr2_timed_paths.frame_witness import stock_capture as stock
from test_pico_training_schedule import parents
from trueskate_ai.collection import pico_training_schedule as scheduler


def test_compact_capture_uses_exact_existing_copy_and_keeps_all_ten_sequences(tmp_path):
    from compact_timed_pico_plan import compact_file
    path=tmp_path/'source.json'
    original=scheduler.make_schedule(7,'train',parents(),human_percent=50)
    cap.save(path,original)
    compact=tmp_path/'compact.json'
    compact_file(path,compact)
    actual=cap.capture_plan(path,cadence=True)
    assert actual==cap.load(compact)==cap.capture_plan(compact,cadence=True)
    assert actual['timing_parent_sha256']==cap.file_hash(path)
    assert actual['sequences']==cap.load(path)['sequences'] and len(actual['sequences'])==10
    assert cap.capture_plan(path)==cap.load(path)
    assert [r['frame_count'] for r in actual['preflight']['nominal_60hz_windows']]==[600,300,120]


@pytest.mark.parametrize('failure',['foreign','dead','pause','expired','late'])
def test_failed_owned_observer_or_native_budget_prevents_prelude(tmp_path,monkeypatch,failure):
    uid=str(uuid4())
    control=tmp_path/'capture-control'
    control.mkdir()
    now=time.monotonic()
    cap.save(control/'observer-ready.json',dict(recording_uuid=str(uuid4()) if failure=='foreign' else uid,
                                                trace_started_host_s=now-.1))
    pause=tmp_path/'PAUSE'
    expired=threading.Event()
    if failure=='pause': pause.touch()
    if failure=='expired': expired.set()
    args=SimpleNamespace(out=tmp_path,pause_file=pause,park_reference=tmp_path/'park.png')
    proc=SimpleNamespace(poll=lambda:1 if failure=='dead' else None)
    marks=SimpleNamespace(foreground=lambda:cap.GAME)
    monkeypatch.setattr(probe,'push_once',lambda *a:pytest.fail('unexpected WDA push'))
    with pytest.raises(RuntimeError,match='observer|prelude'):
        stock.prepare_reentry(args,'phone',marks,dict(uuid=uid),proc,now+(2 if failure=='late' else 10),
                              now+58,expired,lambda *a,**k:None)
    assert not (tmp_path/'cadence-prelude').exists()


def test_prelude_uses_only_its_own_gesture_evidence_and_never_retries(tmp_path,monkeypatch):
    uid=str(uuid4())
    control=tmp_path/'capture-control'
    control.mkdir()
    now=time.monotonic()
    cap.save(control/'observer-ready.json',dict(recording_uuid=uid,trace_started_host_s=now-.1))
    args=SimpleNamespace(out=tmp_path,pause_file=tmp_path/'PAUSE',park_reference=tmp_path/'park.png',
                         park='Skateboard GB 2024',allow_idle_navigation=True)
    observed=[]
    def push(options,phone,recording,deadline,expired,event,*,before_send):
        assert options.out==tmp_path/'cadence-prelude' and options.one_workshop_push==args.park_reference
        assert options.park==args.park and options.allow_idle_navigation is True
        assert recording['uuid']==uid and deadline<=now+58 and not expired.is_set()
        before_send()
        (options.out/'push-intent.json').touch()
        event('dispatch-scene',screenshot='before-dispatch.png',verified=True)
        observed.append('push')
    monkeypatch.setattr(probe,'push_once',push)
    marks=SimpleNamespace(foreground=lambda:cap.GAME,prepare=lambda:observed.append('prepare'))
    inputs=(args,'phone',marks,dict(uuid=uid),SimpleNamespace(poll=lambda:None),now+13,now+58,
            threading.Event(),lambda kind,**kwargs:observed.append(kind))
    stock.prepare_reentry(*inputs)
    assert observed==['pre-switch-push-begin','prelude-dispatch-scene','push','pre-switch-push-acknowledged',
                      'prepare','opening-helper-ready']
    with pytest.raises(FileExistsError): stock.prepare_reentry(*inputs)
    assert observed.count('push')==1 and not (tmp_path/'push-intent.json').exists()


def test_observer_closes_its_own_rsd_and_child_on_failure(tmp_path,monkeypatch):
    args=SimpleNamespace(out=tmp_path,tunnel_python='device-python',device_id_file='device-file',pause_file=tmp_path/'PAUSE')
    endpoint=tmp_path/'capture-control'/'observer-rsd.json'
    events=[]
    class Child:
        def __init__(self,cmd,**kwargs):
            config=cap.load(endpoint)
            assert config['address']=='address' and config['port']==42 and len(config['challenge'])==32
            assert cmd[0]=='device-python' and cmd[-3:]==['--game-first','--capture-seconds','59']
            cap.save(endpoint.parent/'observer-armed.json',dict(challenge=config['challenge'],armed_host_s=time.monotonic()))
        def poll(self): return None
        def terminate(self): events.append('terminate')
        def wait(self,timeout):
            assert not endpoint.exists()
            return -15
    monkeypatch.setattr(stock.subprocess,'Popen',Child)
    with pytest.raises(ValueError,match='native start failed') as error:
        with stock.observer(args,('address','42'),lambda kind,**kw:events.append(kind)):
            raise ValueError('native start failed')
    assert any('display observer' in n for n in error.value.__notes__)
    assert events==['display-observer-armed','terminate','display-observer-closed','cleanup-failed'] and not endpoint.exists()


def test_late_trace_renews_the_workshop_image_before_the_single_push(tmp_path,monkeypatch):
    uid=str(uuid4())
    now=[100.]
    events=[]
    monkeypatch.setattr(probe,'time',SimpleNamespace(monotonic=lambda:now[0]))
    def verify(*args):
        assert args[0].allow_idle_navigation is True
        events.append('scene')
        return dict(park=dict(park='Workshop'))
    monkeypatch.setattr(probe,'verify_dispatched_scene',verify)
    def before_send():
        if events==['scene']: now[0]+=.7
        events.append('source-ready')
    def request(url,*args,**kwargs):
        if url.endswith('/wda/video'): return dict(value=dict(uuid=uid))
        if url.endswith('/wda/activeAppInfo'): return dict(value=dict(bundleId=cap.GAME))
        assert url.endswith('/wda/perform_trick_gestures')
        events.append('push')
        return dict(value=None)
    monkeypatch.setattr(probe,'http',request)
    args=SimpleNamespace(out=tmp_path,one_workshop_push=tmp_path/'park.png',pause_file=tmp_path/'PAUSE',
                         park='Skateboard GB 2024',allow_idle_navigation=True)
    probe.push_once(args,'phone',dict(uuid=uid),125.,threading.Event(),lambda *a:None,before_send=before_send)
    assert events==['scene','source-ready','scene','source-ready','push']


def test_pretermination_is_verified_outside_native_and_consumed_once(tmp_path,monkeypatch):
    from xr2_timed_paths import workshop_bookends as bookends
    obj=bookends.Bookends('phone','wda','com.trueskate.research.touchtimeline',tmp_path,None)
    monkeypatch.setattr(obj,'foreground',lambda:cap.GAME)
    events=[]
    def request(url,*args,**kwargs):
        events.append(url.split('/')[-1])
        return dict(value=1)
    monkeypatch.setattr(bookends,'http',request)
    monkeypatch.setattr(obj,'_launch_marker',lambda **kwargs:events.append('launch'))
    obj.preterminate()
    obj.prepare()
    assert events==['terminate','state','launch'] and not obj.preterminated
    obj.prepare()
    assert events[-2:]==['terminate','launch']


def test_campaign_forwards_cadence_and_never_marks_failed_first_example_complete(tmp_path,monkeypatch):
    path=tmp_path/'source.json'
    plan=scheduler.make_schedule(7,'train',parents(),human_percent=50)
    for seq in plan['sequences']:
        if seq['origin']=='human-derived':
            seq['seed_family']=seq['source_id']
    cap.save(path,plan)
    manifest=tmp_path/'manifest.json'
    cap.save(manifest,dict(schema='pico-timed-capture-campaign-v1',recordings=[
        dict(id='one',plan=path.name,park='Workshop',park_reference='park.png')]))
    args=SimpleNamespace(out=tmp_path/'campaign',manifest=manifest,minutes=4,max_captures=1,admission_only=False,
        display_cadence_qualification=tmp_path/'independent',touch_anchors=True,frame_witnesses=False,
        marker_helper='helper',rsd=None,runner=None,cleanup_python=None,attachment_directory=None,
        phone_ip='phone',port='serial',tunnel_python='device-python')
    def refuse(cmd,check):
        assert check and cmd[cmd.index('--display-cadence-qualification')+1]==str(args.display_cadence_qualification)
        assert '--touch-anchors' in cmd and '--frame-witnesses' not in cmd
        raise subprocess.CalledProcessError(1,cmd)
    monkeypatch.setattr(campaign.subprocess,'run',refuse)
    with pytest.raises(subprocess.CalledProcessError): campaign.run(args)
    assert cap.load(args.out/'campaign.json')['recordings']=={}
    args.replaykit_config=tmp_path/'broadcast'
    with pytest.raises(ValueError,match='display cadence'): campaign.run(args)
