import json
import pytest
from trueskate_ai.model2.scene.session import Controller
from trueskate_ai.model2.scene.sequence import Sequence,Gesture
from trueskate_ai.sim.timed_waypoints import TimedWaypoints
from trueskate_ai.model2.scene.attempt import record_attempt
from test_attempt import Clock,Recorder,Timing


def seq():return Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.6,.6)),(0,100))),))


def test_feedback_wait_resets_and_calibration_periods(tmp_path):
    c=Clock();markers=[];touches=[];choices=[];resets=[]
    def choose(directory):
        choices.append(c.t)
        # First three decisions ACT, then WAIT until automatic recovery.
        act=len(choices)<=3
        return seq() if act else None,c.t,dict(act=act)
    def submit(payload,timeout):touches.append(c.t);c.t+=.4;return {'value':None}
    def reset(directory,row):resets.append((c.t,row['reason']));c.t+=3
    controller=Controller(choose,submit,lambda:None,reset,lambda:None,clock=c.now,sleep=c.sleep)
    def marker(payload):markers.append(c.t);return {'value':None}
    rec=Recorder(c)
    record_attempt(tmp_path/'session',recorder=rec,timing=Timing(),perform=marker,submit=submit,
        guard=lambda:None,choose=None,stream_error=lambda:None,metadata={},clock=c.now,sleep=c.sleep,
        play_window=controller.play_window)
    assert markers==pytest.approx([.5,28,57.5])
    assert len(touches)==3
    assert choices[1]>=touches[0]+.4
    assert resets[0][1]=='three_sequences'
    assert any(reason=='ten_seconds_wait' for _,reason in resets)
    assert rec.calls[-1][1]<=60
    assert not any(27<=t<30 or t>=56.5 for t in touches)


@pytest.mark.parametrize('mode',['invalid','stale','error','stream'])
def test_bad_prediction_or_execution_stops_without_retry(tmp_path,mode):
    c=Clock();calls=[];choices=[]
    def choose(directory):
        choices.append(c.t)
        s=seq() if mode!='invalid' else Sequence((Gesture(0,TimedWaypoints(((.1,.1),(.2,.2)),(0,100))),))
        return s,c.t-(1 if mode=='stale' else 0),{}
    def submit(payload,timeout):
        calls.append(c.t)
        if mode=='error':raise RuntimeError('transport error')
        return {'value':None}
    controller=Controller(choose,submit,lambda:None,lambda *a:None,lambda:'broken' if mode=='stream' else None,clock=c.now,sleep=c.sleep)
    with pytest.raises((ValueError,RuntimeError)):
        controller.play_window(tmp_path,27,[])
    assert len(calls)==(1 if mode=='error' else 0)
    assert len(choices)==(0 if mode=='stream' else 1)


def test_late_selected_sequence_is_not_resampled_or_executed(tmp_path):
    c=Clock();c.t=10;calls=[]
    controller=Controller(lambda d:(seq(),c.t,{}),lambda *a:calls.append(a),lambda:None,lambda *a:None,lambda:None,clock=c.now,sleep=c.sleep)
    controller.play_window(tmp_path,27,[])
    assert calls==[] and len(controller.decisions)==1
    assert controller.decisions[0]['status']=='deferred_for_calibration'


def test_absolute_execution_deadline_includes_guard():
    from trueskate_ai.model2.scene.execution import execute
    c=Clock();calls=[]
    def guard():c.t=2
    with pytest.raises(TimeoutError):execute(seq(),submit=lambda *a:calls.append(a),frame_received_s=2,stream_error=lambda:None,guard=guard,clock=c.now,sleep=c.sleep,deadline_s=1)
    assert calls==[]


def test_session_time_reservations_include_failed_calls_and_overruns(tmp_path):
    from trueskate_ai.model2.scene.session import time_allowance
    from trueskate_ai.model2.scene.data import write_json
    c=Clock()
    write_json(tmp_path/'session-time-budget.json',dict(cap_s=1800.,reservations=[dict(charged_s=1620.)]))
    with pytest.raises(RuntimeError):
        with time_allowance(tmp_path,clock=c.now):
            c.t+=2
            raise RuntimeError('recorder failure')
    with time_allowance(tmp_path,clock=c.now):c.t+=95
    ledger=json.loads((tmp_path/'session-time-budget.json').read_text())
    assert ledger['reservations'][-2]['charged_s']==90
    assert ledger['reservations'][-1]['charged_s']==95
    with pytest.raises(ValueError,match='budget'): 
        with time_allowance(tmp_path,clock=c.now):pass


def test_timed_reservation_includes_holds_overlaps_and_serialized_returns():
    from trueskate_ai.model2.scene.plan import Plan,execution_reservation_s
    s=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.5,.5)),(0,200))),
                Gesture(50,TimedWaypoints(((.5,.5),(.6,.6)),(0,100)))))
    assert execution_reservation_s(Plan(100,s))==pytest.approx(1.4)
    assert execution_reservation_s(Plan(500))==.5
    long=Sequence((Gesture(0,TimedWaypoints(((.5,.5),(.6,.6)),(0,19800))),))
    assert execution_reservation_s(Plan(200,long))==20


def test_short_timed_plans_use_windows_without_shifting_calibration(tmp_path):
    from trueskate_ai.model2.scene.plan import Plan
    c=Clock();touches=[];markers=[]
    def choose(directory):return Plan(0,seq()),c.t,{}
    def submit(payload,timeout):touches.append((c.t,payload));c.t+=.4;return {'value':None}
    def reset(directory,row):c.t+=3
    controller=Controller(choose,submit,lambda:None,reset,lambda:None,clock=c.now,sleep=c.sleep)
    record_attempt(tmp_path/'timed',recorder=Recorder(c),timing=Timing(),perform=lambda p:markers.append(c.t) or {'value':None},
        submit=submit,guard=lambda:None,choose=None,stream_error=lambda:None,metadata={},clock=c.now,sleep=c.sleep,play_window=controller.play_window)
    assert len(touches)>=6 and markers==pytest.approx([.5,28,57.5])
    assert not any(27<=t<30 or t>=56.5 for t,p in touches)
    assert all(len(p['gestures'][0]['waypoints'])==2 for t,p in touches)
    assert c.t<=60


def test_slow_return_still_aborts_at_absolute_window_deadline(tmp_path):
    from trueskate_ai.model2.scene.plan import Plan
    c=Clock();c.t=20;calls=[]
    def submit(payload,timeout):calls.append(timeout);c.t+=8;return {'value':None}
    controller=Controller(lambda d:(Plan(0,seq()),c.t,{}),submit,lambda:None,lambda *a:None,lambda:None,clock=c.now,sleep=c.sleep)
    with pytest.raises(TimeoutError):controller.play_window(tmp_path,27,[])
    assert calls==[7] and len(controller.decisions)==1
    assert controller.decisions[0]['status']=='execution_error'
