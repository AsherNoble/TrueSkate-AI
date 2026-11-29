import pytest
from trueskate_ai.sim.timed_waypoints import TimedWaypoints
from trueskate_ai.model2.scene.sequence import Gesture, Sequence, direct_payload, compile_sequence
from trueskate_ai.model2.scene.execution import execute


def path(points=((.5, .5), (.5, .5), (.6, .6)), times=(0, 70, 170)):
    return TimedWaypoints(points, times)


def seq():
    return Sequence((Gesture(0, path()), Gesture(200, path()), Gesture(1000, path())))


def test_roundtrip_and_direct_payload_keeps_pauses():
    sequence = seq()
    assert Sequence.from_dict(sequence.to_dict()) == sequence
    payloads = compile_sequence(sequence)
    assert len(payloads) == 3
    assert all(len(p["gestures"]) == 1 for p in payloads)
    assert "actions" not in payloads[0]
    points = payloads[0]["gestures"][0]["waypoints"]
    assert points[0] == dict(x=207, y=448)
    assert points[1] == dict(x=207, y=448, duration_ms=70)
    assert points[2]["duration_ms"] == 100


@pytest.mark.parametrize("points", [((.5, .5), (.50001, .50001)), ((.05, .3), (.3, .3)),
                                    ((.5, .5), (.5, .95)), ((.5, .1), (.5, .5)), ((.02, .47), (.4, .2))])
def test_reject_outside_usable_region_and_collapsed(points):
    with pytest.raises(ValueError):
        direct_payload(path(points, (0, 100)))


@pytest.mark.parametrize("points", [((.13, .4), (.6, .5)), ((.1, .7), (.3, .7)), ((.089, .685), (.4, .6)),
                                    ((.713, .882), (.5, .6)), ((1., .5), (.8, .5)), ((.02, .5), (.02, .9))])
def test_accept_left_edge_and_bottom_strip(points):
    direct_payload(path(points, (0, 100)))


def test_general_capacity_and_duration_not_model1_training_limits():
    p = path(tuple((.4+i*.01, .6) for i in range(15)), tuple(i*100 for i in range(15)))
    assert len(direct_payload(p)["gestures"][0]["waypoints"]) == 15
    with pytest.raises(ValueError):
        compile_sequence(Sequence((Gesture(0, path(times=(0, 70, 20001))),)))


class Clock:
    def __init__(self): self.t = 10.
    def now(self): return self.t
    def sleep(self, seconds): self.t += seconds


def test_origin_after_guard_and_late_returns():
    clock, calls = Clock(), []
    def guard(): clock.t += .1
    def submit(payload, timeout):
        calls.append((clock.t, timeout))
        clock.t += .5
        return {"value": None}
    events = execute(seq(), submit=submit, frame_received_s=10, stream_error=lambda: None,
                     guard=guard, clock=clock.now, sleep=clock.sleep)
    assert [c[0] for c in calls] == pytest.approx([10.1, 10.6, 11.1])
    assert events[1]["requested_s"] == pytest.approx(10.3)
    assert events[1]["lateness_s"] == pytest.approx(.3)
    assert calls[1][1] == pytest.approx(19.5)


@pytest.mark.parametrize("failure", ["stale", "stream", "unsafe"])
def test_abort_before_any_touch(failure):
    clock, calls = Clock(), []
    sequence = seq() if failure != "unsafe" else Sequence((*seq().gestures, Gesture(1500, path(((.1,.1),(.2,.2)), (0,100)))))
    with pytest.raises((RuntimeError, ValueError)):
        execute(sequence, submit=lambda *a: calls.append(a), frame_received_s=9 if failure == "stale" else 10,
                stream_error=lambda: "broken" if failure == "stream" else None, guard=lambda: None,
                clock=clock.now, sleep=clock.sleep)
    assert not calls


@pytest.mark.parametrize("failure", ["error", "timeout", "late", "stream"])
def test_stop_after_failure_no_retry(failure):
    clock, calls, events = Clock(), [], []
    def submit(*args):
        calls.append(args)
        if failure == "timeout": raise TimeoutError()
        clock.t += 21 if failure == "late" else .4
        return {"value": {"error": "invalid"}} if failure == "error" else {"value": None}
    with pytest.raises((RuntimeError, TimeoutError)):
        execute(seq(), submit=submit, frame_received_s=10,
                stream_error=lambda: "stream" if calls and failure == "stream" else None,
                guard=lambda: None, clock=clock.now, sleep=clock.sleep, events=events)
    assert len(calls) == 1
    assert events[0]["submitted_s"] == 10


def test_overlap_is_retained_in_representation_and_serialized_by_wda():
    clock=Clock()
    sequence=Sequence((Gesture(0,path()),Gesture(50,path())))
    calls=[]
    def submit(payload,timeout):
        calls.append(clock.t);clock.t+=.4;return {'value':None}
    events=execute(sequence,submit=submit,frame_received_s=10,stream_error=lambda:None,
                   guard=lambda:None,clock=clock.now,sleep=clock.sleep)
    assert sequence.gestures[1].onset_ms==50
    assert events[1]['requested_s']==pytest.approx(10.05)
    assert events[1]['submitted_s']==pytest.approx(10.4)


def test_guard_failure_aborts_without_touch():
    calls=[]
    def guard():raise RuntimeError('foreground lost')
    with pytest.raises(RuntimeError,match='foreground'):
        execute(seq(),submit=lambda *a:calls.append(a),frame_received_s=10,
                stream_error=lambda:None,guard=guard,clock=lambda:10)
    assert calls==[]
