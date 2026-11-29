import json
from types import SimpleNamespace
import numpy as np
import pytest
from trueskate_ai.model2.scene.replay import load_replay, action_record
from trueskate_ai.model2.scene.plan import Plan
from trueskate_ai.model2.scene.sequence import Sequence, Gesture
from trueskate_ai.sim.timed_waypoints import TimedWaypoints


def sequence():
    return Sequence((Gesture(0, TimedWaypoints(((.5,.5),(.5,.5),(.6,.6)),(0,50,100))),))


def test_replay_contract_preserves_complete_plan_and_legacy():
    for action in (sequence(), Plan(321,sequence()), Plan(500)):
        key='plan' if isinstance(action,Plan) else 'sequence'
        payload={key:action.to_dict(),'provenance':'raw'}
        assert load_replay(payload)==action
        assert action_record(action)[key]==action.to_dict()
    with pytest.raises(ValueError,match='exactly one'):
        load_replay(dict(plan=Plan(321,sequence()).to_dict(),sequence=sequence().to_dict(),provenance='raw'))
    with pytest.raises(ValueError,match='provenance'):
        load_replay(dict(plan=Plan(321,sequence()).to_dict()))
    bad=Plan(321,sequence()).to_dict();bad['delay_ms']=501
    with pytest.raises(ValueError):load_replay(dict(plan=bad,provenance='raw'))


def test_comparison_allowance_is_separate_and_never_resets_old_ledger(tmp_path):
    from trueskate_ai.model2.scene.session import time_allowance
    t=[0.]
    for _ in range(2):
        with time_allowance(tmp_path,cap_s=240,clock=lambda:t[0]):t[0]+=2
    ledger=json.loads((tmp_path/'session-time-budget.json').read_text())
    assert ledger['cap_s']==240 and sum(r['charged_s'] for r in ledger['reservations'])==180
    with pytest.raises(ValueError,match='budget'):
        with time_allowance(tmp_path,cap_s=240):pass
    with pytest.raises(ValueError,match='differs'):
        with time_allowance(tmp_path):pass


@pytest.mark.parametrize('paired',[False,True])
def test_timed_replay_live_dispatch_reset_evidence_and_health(tmp_path,monkeypatch,paired):
    from trueskate_ai.model2.scene import live as runner
    from trueskate_ai.model1.trick import live as rig
    from trueskate_ai.sim import device
    from trueskate_ai.collection import wda_action_timing as timing, xctest_capture as capture, gameplay_filter
    from contextlib import nullcontext
    import cv2
    clock=[10.];connected=[False];submitted=[];health_calls=[]
    monkeypatch.setattr(runner.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(runner.time,'sleep',lambda s:clock.__setitem__(0,clock[0]+s))
    monkeypatch.setattr(rig,'require_rig',lambda:None)
    monkeypatch.setattr(rig,'busy_lock',lambda *a,**k:nullcontext())
    monkeypatch.setattr(rig,'attachments_clear',lambda *a:None)
    monkeypatch.setattr(runner.subprocess,'check_output',lambda *a,**k:'state = running')
    monkeypatch.setattr(runner.shutil,'disk_usage',lambda *a:SimpleNamespace(free=100*1024**3))
    cfg=dict(env_key='TEST_REPLAY_DEVICE',wda_port=8100,mjpeg_port=9100,appium_port=4725)
    monkeypatch.setenv('TEST_REPLAY_DEVICE','synthetic-device')
    monkeypatch.setattr(runner,'xr1_config',lambda *a:cfg)
    def http(url):
        if '/appium/sessions' in url:return {'value':[{'id':'owned-appium'}] if connected[0] else []}
        if url.endswith('/status'):return {'sessionId':'owned-wda' if connected[0] else None}
        if url.endswith('/wda/activeAppInfo'):return {'value':{'bundleId':device.BUNDLE_ID}}
        if url.endswith('/wda/video'):return {'value':None}
        return {'value':dict(schema_version=1,build_revision=rig.WDA_REVISION,enabled=False)}
    monkeypatch.setattr(timing,'_http_json',http)
    monkeypatch.setattr(runner,'direct_get',lambda base,path,timeout:http(base+path))
    monkeypatch.setattr(timing,'WDAActionTimingCapture',lambda **k:object())
    monkeypatch.setattr(capture,'XCTestScreenRecorder',type('Recorder',(),{'__init__':lambda self,*a,**k:None}))
    ok,png=cv2.imencode('.png',np.zeros((896,414,3),np.uint8));assert ok
    class Driver:
        session_id='owned-appium'
        capabilities={'udid':'synthetic-device'}
        command_executor=SimpleNamespace(_client_config=SimpleNamespace(timeout=60))
        settings={}
        def query_app_state(self,*a):return 4
        def get_settings(self):return self.settings.copy()
        def update_settings(self,s):self.settings.update(s)
        def get_screenshot_as_png(self):return png.tobytes()
    driver=Driver()
    class Worker:
        device_w,device_h=414,896
        def __init__(self,*a,**k):self.driver=driver
        def connect(self):connected[0]=True
        def disconnect(self):connected[0]=False
    monkeypatch.setattr(device,'DeviceSession',Worker)
    for name in ('is_menu_frame','is_editor_frame','is_bolt_modal_frame'):
        monkeypatch.setattr(gameplay_filter,name,lambda *a,**k:False)
    monkeypatch.setattr(runner,'direct_submit',lambda b,p,t:submitted.append(p) or {'value':None})
    class Stream:
        error=None
        def __init__(self,*a):pass
        def start(self):pass
        def stop(self):pass
        def wait_snapshot(self,*a,**k):return np.zeros((6,3,448,207),np.uint8),np.full(6,clock[0]),None
        def health_error(self):health_calls.append(True);return None
        def begin_plan(self,t):pass
        def end_plan(self):pass
        def diagnostics(self):return {}
    monkeypatch.setattr(runner,'Stream',Stream)
    target=Plan(321,sequence())
    def fake_arm(index,directory,deadline,gestures,**k):
        row=dict(reason='comparison_arm',arm_index=index);k['resets'].append(row)
        k['reset'](directory,row)
        action,received,decision=k['choose'](directory)
        assert action==target and decision['plan']==target.to_dict()
        assert decision['replay_source']=={'kind':'synthetic target'}
        decision.update(status='executed',sequence_index=index)
        k['decisions'].append(decision);k['end_plan']()
    monkeypatch.setattr(runner,'play_pair_arm',fake_arm)
    def record(out,**k):
        out.mkdir()
        if paired:
            assert k['prepare'] is None
            for _ in range(2):k['play_window'](out,clock[0]+25,[])
        else:
            k['prepare']();action,received,decision=k['choose'](out)
            assert action==target and decision['plan']==target.to_dict()
            assert decision['replay_source']=={'kind':'synthetic target'}
        assert k['metadata']['stage']=='replay'
        assert k['stream_error']() is None
        k['finalize_observation'](out)
    monkeypatch.setattr(runner,'record_attempt',record)
    arm=dict(plan=target.to_dict(),source={'kind':'synthetic target'})
    payload=dict(provenance='raw',arms=[arm,arm]) if paired else dict(provenance='raw',**arm)
    f=tmp_path/'replay.json';f.write_text(json.dumps(payload))
    args=SimpleNamespace(root=tmp_path/'attempts',env_file=tmp_path/'absent.env',arm_note='synthetic',settings_note='synthetic',checkpoint=None,replay=f,appium_port=4725,busy_lock=tmp_path/'lock',device='cpu',rig_budget_seconds=240)
    out=runner.run(args)
    assert len(submitted)==(2 if paired else 1) and health_calls
    assert (out/('observation-0000.npz' if paired else 'observation.npz')).exists() and (out/'reset-000.png').exists()
    reset=json.loads((out/'reset.json').read_text())[0]
    assert reset['reason']==('comparison_arm' if paired else 'initial')
    if not paired:assert reset['returned_s']-reset['submitted_s']==3
    else:assert len(json.loads((out/'session.json').read_text())['decisions'])==2
    assert driver.command_executor._client_config.timeout==60 and not connected[0]


@pytest.mark.parametrize('stale',[False,True])
def test_one_shot_timed_plan_records_delay_and_rejects_stale_before_touch(tmp_path,stale):
    from test_attempt import Clock,Recorder,Timing
    from trueskate_ai.model2.scene.attempt import record_attempt
    c=Clock();calls=[];plan=Plan(321,sequence())
    def choose(out):
        return plan,c.t-(.251 if stale else .1),action_record(plan)
    def submit(payload,timeout):
        calls.append((c.t,payload));c.t+=.1;return {'value':None}
    kwargs=dict(recorder=Recorder(c),timing=Timing(),perform=lambda p:{'value':None},submit=submit,
                guard=lambda:None,choose=choose,stream_error=lambda:None,metadata={'stage':'replay'},clock=c.now,sleep=c.sleep)
    out=tmp_path/'arm'
    if stale:
        with pytest.raises(RuntimeError,match='stale'):record_attempt(out,**kwargs)
    else:record_attempt(out,**kwargs)
    result=json.loads((out/'execution.json').read_text());t=result['execution_preparation']['plan_timing']
    assert t['intentional_delay_s']==.321
    if stale:assert not calls
    else:
        assert calls[0][0]==pytest.approx(t['input_received_s']+.321)
        assert result['gestures'][0]['payload']['gestures'][0]['waypoints'][1]['duration_ms']==50
        assert Plan.from_dict(json.loads((out/'decision.json').read_text())['plan'])==plan


def test_pair_executes_both_unchanged_plans_once_with_independent_resets(tmp_path):
    from test_attempt import Clock
    from trueskate_ai.model2.scene.replay import ReplayPair,play_pair_arm
    targets=(Plan(321,sequence()),Plan(136,sequence()))
    pair=load_replay(dict(provenance='raw',arms=[dict(plan=p.to_dict()) for p in targets]))
    assert isinstance(pair,ReplayPair) and pair.arms==targets
    c=Clock();decisions=[];resets=[];events=[];submissions=[];ended=[];chosen=[]
    for i in range(2):
        def choose(directory):
            chosen.append(i);return targets[i],c.t-.1,action_record(targets[i])
        def reset(directory,row):c.t+=3
        def submit(payload,timeout):
            submissions.append((i,c.t,payload));c.t+=.1;return {'value':None}
        play_pair_arm(i,tmp_path,c.t+25,events,choose=choose,reset=reset,submit=submit,
            guard=lambda:None,stream_error=lambda:None,decisions=decisions,resets=resets,
            end_plan=lambda:ended.append(i),clock=c.now,sleep=c.sleep)
    assert chosen==[0,1] and ended==[0,1] and len(resets)==len(submissions)==2
    assert [x['status'] for x in decisions]==['executed','executed']
    assert [x['sequence_index'] for x in events]==[0,1]
    assert [x['timing']['intentional_delay_s'] for x in decisions]==[.321,.136]
    assert submissions[0][1]==pytest.approx(3+.221)
    assert submissions[1][1]==pytest.approx(submissions[0][1]+.1+3+.036)
    for event in events:
        assert event['payload']['gestures'][0]['waypoints'][1]['duration_ms']==50


def test_additional_twenty_minutes_uses_fresh_ledger_and_enforces_cap(tmp_path):
    from trueskate_ai.model2.scene.session import time_allowance
    t=[0.]
    for _ in range(13):
        with time_allowance(tmp_path,cap_s=1200,clock=lambda:t[0]):t[0]+=1
    ledger=json.loads((tmp_path/'session-time-budget.json').read_text())
    assert ledger['cap_s']==1200 and sum(r['charged_s'] for r in ledger['reservations'])==1170
    with pytest.raises(ValueError,match='budget'):
        with time_allowance(tmp_path,cap_s=1200):pass
    with pytest.raises(ValueError,match='differs'):
        with time_allowance(tmp_path,cap_s=240):pass


def test_live_candidate_override_preserves_default_sampler_and_checks_probabilities(monkeypatch):
    import torch
    from trueskate_ai.model2.scene.live import select_candidate
    calls=[]
    def draw(p,n):calls.append((p.clone(),n));return torch.tensor([2])
    monkeypatch.setattr(torch,'multinomial',draw)
    p=torch.tensor([.8,.01,.19])
    assert select_candidate(p)==2 and len(calls)==1
    assert select_candidate(p,1)==1 and len(calls)==1
    torch.testing.assert_close(calls[0][0],p)
    for bad in (torch.tensor([float('nan'),1.]),torch.tensor([-1.,2.]),torch.zeros(3)):
        with pytest.raises(ValueError,match='probabilities'):select_candidate(bad,1)
    for index in (-1,3,True):
        with pytest.raises(ValueError,match='diagnostic'):select_candidate(p,index)


def test_temperature_explores_whole_candidates_without_forcing_or_changing_default(monkeypatch):
    import torch
    from trueskate_ai.model2.scene.live import select_candidate,sampling_distribution
    p=torch.tensor([.56,.015,.036,.026,.157,.036,.157,.013]);p=p/p.sum()
    assert sampling_distribution(p) is p
    q=sampling_distribution(p,4.)
    assert q.sum()==pytest.approx(1.) and q[1]>p[1] and q.argmax()==p.argmax()
    calls=[]
    monkeypatch.setattr(torch,'multinomial',lambda x,n:calls.append(x.clone()) or torch.tensor([1]))
    assert select_candidate(p,temperature=4.)==1
    torch.testing.assert_close(calls[0],q)
    for bad in (0.,-1.,float('inf'),float('nan')):
        with pytest.raises(ValueError,match='temperature'):sampling_distribution(p,bad)
