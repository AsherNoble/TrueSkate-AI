from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import pytest
from trueskate_ai.policy.scene.attempt import record_attempt
from trueskate_ai.policy.scene.sequence import Sequence,Gesture
from trueskate_ai.sim.timed_waypoints import TimedWaypoints


class Clock:
    t=0.
    def now(self):return self.t
    def sleep(self,s):self.t+=s


@dataclass
class Video:
    started_at_epoch_s:float
    mov_path:Path


class Recorder:
    def __init__(self,c):self.c=c;self.calls=[]
    def start(self):self.calls.append(('start',self.c.t))
    def stop_and_save(self,p):self.calls.append(('stop',self.c.t));return Video(0.,p)


class Timing:
    active=False
    def start(self):self.active=True
    def stop(self):self.active=False;return {'records':[]}


@pytest.mark.parametrize('mode',['ok','stale','error','marker_error','invalid','interrupt','observation'])
def test_one_arm_one_prediction_recording_cap_and_no_retry(tmp_path,mode):
    c=Clock();rec=Recorder(c);calls=[];choose_calls=[]
    def choose(out):
        choose_calls.append(1)
        if mode=='interrupt':raise KeyboardInterrupt()
        if mode=='observation':raise RuntimeError('no valid recent observation history')
        p=((.1,.1),(.2,.2)) if mode=='invalid' else ((.5,.5),(.6,.6))
        sequence=Sequence((Gesture(0,TimedWaypoints(p,(0,100))),Gesture(200,TimedWaypoints(p,(0,100)))))
        return sequence,c.t-(1 if mode=='stale' else 0),{'sequence':sequence.to_dict()}
    def submit(p,t):
        calls.append(p);c.t+=.4
        if mode=='error':raise RuntimeError('WDA failed')
        return {'value':None}
    perform=lambda p: {'status': 13, 'value': 'WDA marker failed'} if mode == 'marker_error' else {'value':None}
    kwargs=dict(recorder=rec,timing=Timing(),perform=perform,submit=submit,
                guard=lambda:None,choose=choose,stream_error=lambda:None,metadata={},clock=c.now,sleep=c.sleep)
    if mode=='ok':record_attempt(tmp_path/'attempt',**kwargs)
    else:
        with pytest.raises(RuntimeError):record_attempt(tmp_path/'attempt',**kwargs)
    assert len(choose_calls)==(0 if mode=='marker_error' else 1)
    assert len(calls)==(2 if mode=='ok' else 1 if mode=='error' else 0)
    assert rec.calls[0][0]=='start' and rec.calls[-1][0]=='stop'
    assert rec.calls[-1][1]-rec.calls[0][1]<=60
    data=json.loads((tmp_path/'attempt'/'execution.json').read_text())
    assert data['error'] is None if mode=='ok' else data['error'] is not None
    if mode=='invalid':assert data['status']=='rejected_prediction'
    if mode=='observation':assert data['status']=='technical_failure'


def test_diagnostic_appium_routing_keeps_xr1_identity_and_wda_ports():
    from trueskate_ai.policy.scene.live import xr1_config
    original=xr1_config()
    routed=xr1_config(4725)
    assert original['appium_port']==4723 and routed['appium_port']==4725
    assert {k:v for k,v in routed.items() if k!='appium_port'}=={k:v for k,v in original.items() if k!='appium_port'}
    assert routed['name']=='iPhone_XR' and routed['wda_port']==8100
    assert (routed['logical_w'],routed['logical_h'])==(414,896)
    for invalid in [0,65536,True,'4725']:
        with pytest.raises(ValueError,match='Appium port'):xr1_config(invalid)


def test_marker_guards_start_early_enough_without_moving_marker_deadlines(tmp_path):
    c=Clock();rec=Recorder(c);guards=[];submitted=[]
    def guard():
        guards.append(c.t)
        if len(guards) in (2,4,5):c.t+=.35
    sequence=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.6,.6)),(0,100))),))
    def choose(out):return sequence,c.t,{'sequence':sequence.to_dict()}
    def marker(payload):submitted.append(c.t);return {'value':None}
    record_attempt(tmp_path/'attempt',recorder=rec,timing=Timing(),perform=marker,
                   submit=lambda p,t:{'value':None},guard=guard,choose=choose,stream_error=lambda:None,
                   metadata={},clock=c.now,sleep=c.sleep)
    assert submitted==pytest.approx([.5,28.,57.5])
    data=json.loads((tmp_path/'attempt/execution.json').read_text())
    assert data['error'] is None
    assert [p['guard_returned_s']-p['guard_started_s'] for p in data['control_preparation']]==pytest.approx([.35]*3)
    assert rec.calls[-1][1]-rec.calls[0][1]<=60


@pytest.mark.parametrize('mode',['ok','decode_error','execution_error'])
def test_observation_finalizes_after_recorder_and_timing_on_success_and_failure(tmp_path,mode):
    c=Clock();trace=[];out=tmp_path/'attempt'
    frames=np.arange(2*3*4*5,dtype=np.uint8).reshape(2,3,4,5)
    received=np.array([1.25,1.29],dtype=np.float64)
    sequence=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.6,.6)),(0,100))),))

    class LifecycleRecorder(Recorder):
        def start(self):
            trace.append('recorder.start')
            super().start()
        def stop_and_save(self,path):
            trace.append('recorder.stop')
            return super().stop_and_save(path)

    class LifecycleTiming:
        active=False
        def start(self):
            trace.append('timing.start')
            self.active=True
        def stop(self):
            trace.append('timing.stop')
            self.active=False
            return {'records':[]}

    def choose(directory):
        assert not (directory/'observation.npz').exists()
        if mode=='decode_error':raise ValueError('candidate decode failed')
        return sequence,c.t,{'sequence':sequence.to_dict()}

    def submit(payload,timeout):
        assert not (out/'observation.npz').exists()
        assert not (out/'decision.json').exists()
        if mode=='execution_error':raise RuntimeError('gesture request failed')
        return {'value':None}

    def finalize(directory):
        trace.append('observation.finalize')
        assert not (directory/'execution.json').exists()
        assert trace[-3:]==['recorder.stop','timing.stop','observation.finalize']
        np.savez(directory/'observation.npz',frames=frames,received_s=received)

    kwargs=dict(recorder=LifecycleRecorder(c),timing=LifecycleTiming(),perform=lambda p:{'value':None},
                submit=submit,guard=lambda:None,choose=choose,finalize_observation=finalize,
                stream_error=lambda:None,metadata={},clock=c.now,sleep=c.sleep)
    if mode=='ok':record_attempt(out,**kwargs)
    else:
        with pytest.raises(RuntimeError):record_attempt(out,**kwargs)

    with np.load(out/'observation.npz') as saved:
        np.testing.assert_array_equal(saved['frames'],frames)
        np.testing.assert_array_equal(saved['received_s'],received)
    assert trace.count('observation.finalize')==1
    if mode!='decode_error':
        assert json.loads((out/'decision.json').read_text())['sequence']==json.loads(json.dumps(sequence.to_dict()))
    data=json.loads((out/'execution.json').read_text())
    assert data['status']==('executed' if mode=='ok' else 'rejected_prediction' if mode=='decode_error' else 'technical_failure')


def test_observation_finalization_write_error_is_technical_failure(tmp_path):
    c=Clock();out=tmp_path/'attempt'
    sequence=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.6,.6)),(0,100))),))
    def fail_finalize(directory):
        assert not (directory/'execution.json').exists()
        raise OSError('disk full')

    with pytest.raises(RuntimeError,match='observation evidence write: OSError: disk full'):
        record_attempt(out,recorder=Recorder(c),timing=Timing(),perform=lambda p:{'value':None},
                       submit=lambda p,t:{'value':None},guard=lambda:None,
                       choose=lambda d:(sequence,c.t,{'sequence':sequence.to_dict()}),
                       finalize_observation=fail_finalize,stream_error=lambda:None,metadata={},
                       clock=c.now,sleep=c.sleep)
    data=json.loads((out/'execution.json').read_text())
    assert data['status']=='technical_failure'
    assert data['failures'][-1]['error']=='observation evidence write: OSError: disk full'


def test_first_submission_guard_timing_survives_stale_abort(tmp_path):
    c=Clock();out=tmp_path/'attempt';calls=[]
    sequence=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.6,.6)),(0,100))),))
    def guard():c.t+=.02
    with pytest.raises(RuntimeError,match='stale'):
        record_attempt(out,recorder=Recorder(c),timing=Timing(),perform=lambda p:{'value':None},
                       submit=lambda *a:calls.append(a),guard=guard,
                       choose=lambda d:(sequence,c.t-.24,{'sequence':sequence.to_dict()}),
                       stream_error=lambda:None,metadata={},clock=c.now,sleep=c.sleep)
    result=json.loads((out/'execution.json').read_text())
    preparation=result['execution_preparation']
    assert preparation['guard_returned_s']-preparation['guard_started_s']==pytest.approx(.02)
    assert result['status']=='technical_failure' and calls==[] and result['gestures']==[]
