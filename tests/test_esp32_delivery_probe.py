"""Control/data contracts for the bounded delivery diagnostic, with no phone."""
import importlib.util
from pathlib import Path
import socket
import threading

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location(
    'delivery_probe', Path(__file__).parents[1]/'scripts/inspect/probe_esp32_delivery.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

GESTURE = dict(times_ms=[0, 54, 118], points=[[.48, .515], [.488, .679], [.563, .809]])


def test_lift_comparison_preserves_every_down_sample_and_only_changes_lift_spacing():
    immediate = probe.schedule(GESTURE, 'immediate')
    delayed = probe.schedule(GESTURE, 'up15')
    assert len(immediate) == 8
    assert delayed[:-1] == immediate
    assert delayed[-1] == probe.UP
    assert immediate[-1][0] == probe.sample(GESTURE, 105)
    assert immediate[-1][0] != probe.sample(GESTURE, 118)
    assert probe.schedule(GESTURE, 'up30') == immediate+[immediate[-1], probe.UP]


def test_trial_cap_and_counterbalanced_order_with_four_controls():
    order = probe.trial_order(12)
    assert len(order) == 28 and order.count('control') == 4
    assert order.count('immediate') == order.count('up15') == 12
    pairs = [c for c in order if c != 'control']
    assert pairs[:4] == ['immediate', 'up15', 'up15', 'immediate']
    for invalid in (0, 13):
        with pytest.raises(ValueError):
            probe.trial_order(invalid)


@pytest.mark.parametrize('gesture', [
    dict(times_ms=[0, 54, 54], points=GESTURE['points']),
    dict(times_ms=[10, 54, 118], points=GESTURE['points']),
    dict(times_ms=[0, 54, 1000], points=GESTURE['points']),
])
def test_refuses_malformed_or_long_gesture_before_board_use(gesture):
    with pytest.raises(ValueError):
        probe.schedule(gesture, 'immediate')


class Reader:
    def __init__(self, *, closed=False, error=None):
        self.closed = threading.Event()
        if closed:
            self.closed.set()
        self.error = error

    def latest(self):
        return (1., 1, np.zeros((8, 8, 3), np.uint8))


def test_capture_and_foreground_faults_stop_admission():
    for reader, visible in ((Reader(closed=True), lambda f: True),
                            (Reader(error=OSError('capture failed')), lambda f: True),
                            (Reader(), lambda f: False)):
        with pytest.raises(RuntimeError):
            probe.check_reader(reader, visible)


def test_guard_failure_closes_control_owner_even_during_blocked_playback():
    stopped = threading.Event()

    class Sock:
        def shutdown(self, how):
            assert how == socket.SHUT_RDWR
            stopped.set()

        def close(self):
            stopped.set()

    class Touch:
        broken = False
        sock = Sock()

        def play(self, *a, **kw):
            assert stopped.wait(1), 'monitor did not close owner'
            raise ConnectionError('closed by monitor')

    checks = []

    def guard():
        checks.append(1)
        if len(checks) > 1:
            raise RuntimeError('foreground changed')

    touch = Touch()
    with pytest.raises(RuntimeError, match='foreground changed'):
        probe.guarded_play(touch, probe.schedule(GESTURE, 'up15'), guard)
    assert touch.broken and stopped.is_set()


def test_guard_refusal_starts_no_playback():
    class Touch:
        def play(self, *a, **kw):
            pytest.fail('unsafe play started')

    def guard():
        raise RuntimeError('unsafe foreground')

    with pytest.raises(RuntimeError, match='unsafe foreground'):
        probe.guarded_play(Touch(), [], guard)


def test_playback_failure_is_not_retried():
    calls = []

    class Touch:
        def play(self, *a, **kw):
            calls.append(1)
            raise RuntimeError('ABORT notify-error')

    with pytest.raises(RuntimeError, match='ABORT notify-error'):
        probe.guarded_play(Touch(), probe.schedule(GESTURE, 'immediate'), lambda: None)
    assert len(calls) == 1


def test_telemetry_rejects_submission_errors_missing_rows_and_overflow():
    good = ['TLOG_BEGIN 1',
            'TLOG 0 scheduled_us=1 before_us=2 after_us=3 status=1 code=0 down_mask=1 lift_mask=0',
            'TLOG_END 1 overflow=0']
    probe.validate_telemetry(good)
    for rows in (good[1:], good[:1]+good[2:],
                 [good[0], good[1].replace('status=1', 'status=2'), good[2]],
                 good[:2]+['TLOG_END 1 overflow=1']):
        with pytest.raises(ValueError):
            probe.validate_telemetry(rows)
