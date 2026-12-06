import numpy as np
import pytest
from trueskate_ai.policy.scene.stream import Stream
from trueskate_ai.policy.scene.observation import prepare,sample_indices


def test_live_snapshot_uses_same_sampler_and_rgb_conversion():
    stream=Stream()
    frames=[np.full((16,8,3),(i,10,30),np.uint8) for i in range(12)]
    times=np.arange(12)/60+1
    stream.frames.extend(zip(times,frames))
    actual,stamps,_=stream.snapshot()
    indices=sample_indices(times,times[-1])
    assert np.array_equal(actual,prepare([frames[i] for i in indices]))
    assert np.array_equal(stamps,times[indices])
    assert actual[0,0,0,0]==pytest.approx(30/255)
    stream.error=OSError('disconnected')
    with pytest.raises(RuntimeError,match='disconnected'):stream.snapshot()


@pytest.mark.parametrize('learned', [True, False])
def test_runtime_warmup_precedes_fresh_input_acquisition_without_consuming_scene(learned):
    import torch
    from trueskate_ai.policy.scene.live import acquire_observation
    events=[];observation=object()
    class Source:
        def wait_snapshot(self, timeout, *, fresh):
            assert (timeout,fresh)==(1.,True)
            events.append('acquire')
            return observation
    def model(frames):
        assert torch.is_inference_mode_enabled()
        assert tuple(frames.shape)==(1,6,3,448,207)
        assert not torch.count_nonzero(frames)
        events.append('zero warmup')
    actual=acquire_observation(Source(),model if learned else None,'cpu')
    assert actual is observation
    assert events==(['zero warmup']*5 if learned else [])+['acquire']


class Clock:
    def __init__(self):self.t=0.;self.waits=[]
    def now(self):return self.t
    def sleep(self,s):self.waits.append(s);self.t+=s


def test_observation_acquisition_waits_for_valid_history_before_one_prediction(monkeypatch):
    stream=Stream();clock=Clock();calls=[];expected=object()
    def snapshot():
        calls.append(clock.t)
        if len(calls)<3:raise ValueError('gap in observation stream')
        return expected
    monkeypatch.setattr(stream,'snapshot',snapshot)
    assert stream.wait_snapshot(.1,clock=clock.now,sleep=clock.sleep) is expected
    assert len(calls)==3 and clock.waits==[.02,.02]


def test_observation_timeout_is_technical_and_transport_errors_are_not_retried(monkeypatch):
    stream=Stream();clock=Clock()
    def gap():raise ValueError('gap in observation stream')
    monkeypatch.setattr(stream,'snapshot',gap)
    with pytest.raises(RuntimeError,match='no valid recent observation'):
        stream.wait_snapshot(.05,clock=clock.now,sleep=clock.sleep)
    assert clock.t==pytest.approx(.05)
    clock=Clock()
    def broken():raise RuntimeError('stream failed: disconnected')
    monkeypatch.setattr(stream,'snapshot',broken)
    with pytest.raises(RuntimeError,match='disconnected'):
        stream.wait_snapshot(.05,clock=clock.now,sleep=clock.sleep)
    assert clock.waits==[]


def test_unexpected_observation_value_error_aborts_without_wait(monkeypatch):
    stream=Stream();clock=Clock()
    def bad():raise ValueError('invalid RGB frame')
    monkeypatch.setattr(stream,'snapshot',bad)
    with pytest.raises(RuntimeError,match='invalid observation'):
        stream.wait_snapshot(.05,clock=clock.now,sleep=clock.sleep)
    assert clock.waits==[]


def test_fresh_acquisition_waits_for_new_receive_and_keeps_shared_sampler():
    import threading,time
    stream=Stream();now=time.monotonic();frame=np.zeros((16,8,3),np.uint8)
    stream.frames.extend((now-.25+i/60,frame) for i in range(15))
    received=[]
    def producer():
        time.sleep(.01)
        with stream.changed:
            received.append(time.monotonic())
            stream.frames.append((received[-1],frame))
            stream.changed.notify_all()
    thread=threading.Thread(target=producer);thread.start()
    try:
        actual,stamps,raw=stream.wait_snapshot(1.,fresh=True)
    finally:thread.join(timeout=1.)
    assert stamps[-1]==received[0]
    assert np.array_equal(actual,prepare(raw))
    assert len(stamps)==6


def test_fresh_acquisition_timeout_and_transport_error_never_use_old_valid_input():
    import threading,time
    stream=Stream();now=time.monotonic();frame=np.zeros((16,8,3),np.uint8)
    stream.frames.extend((now-.25+i/60,frame) for i in range(15))
    with pytest.raises(RuntimeError,match='newly received'):
        stream.wait_snapshot(.01,fresh=True)
    def broken():
        time.sleep(.01)
        with stream.changed:
            stream.error=ConnectionError('disconnected')
            stream.changed.notify_all()
    thread=threading.Thread(target=broken);thread.start()
    try:
        with pytest.raises(RuntimeError,match='disconnected'):
            stream.wait_snapshot(1.,fresh=True)
    finally:thread.join(timeout=1.)


def test_preparation_matches_cached_contiguous_layout_without_changing_rgb_values():
    from trueskate_ai.policy.frame_prep import prep_frame_rgb
    source=np.arange(17*9*3,dtype=np.uint8).reshape(17,9,3)
    frames=[source.copy() for _ in range(6)]
    expected=np.stack([prep_frame_rgb(f,448,207).transpose(2,0,1) for f in frames])
    actual=prepare(frames)
    assert actual.flags.c_contiguous
    np.testing.assert_array_equal(actual,expected)


def test_plan_health_ignores_recovered_setup_gap_but_retains_inference_and_execution_gaps(monkeypatch):
    import trueskate_ai.policy.scene.stream as module
    monkeypatch.setattr(module.time,'monotonic',lambda:10.)
    stream=Stream();frame=np.zeros((16,8,3),np.uint8);stream.frames.extend([(9.5,frame),(9.8,frame),(9.99,frame)])
    stream.last_gap=(9.5,9.8);stream.freshness_error='live stream interrupted'
    stream.begin_plan(9.9)
    assert stream.health_error() is None
    # The same recovered gap is unsafe if it happened after the true model input.
    stream.begin_plan(9.7)
    assert stream.health_error()=='live stream interrupted'
    stream.frames.clear();stream.frames.append((9.99,frame))
    assert stream.health_error()=='live stream interrupted'  # survives buffer eviction
    stream.end_plan()
    assert stream.health_error() is None
    stream.begin_plan(9.9)
    stream.frames.clear();stream.frames.append((9.7,frame))
    assert stream.health_error()=='live stream stale'
    stream.error=ConnectionError('transport disconnected')
    stream.end_plan()
    assert isinstance(stream.health_error(),ConnectionError)
    diagnostic=stream.diagnostics()
    assert diagnostic['last_gap_s']==(9.5,9.8)
