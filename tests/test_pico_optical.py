import importlib.util
from pathlib import Path
import sys

from trueskate_ai.data.usable_region import path_is_usable

OPS = Path(__file__).resolve().parents[1] / 'scripts' / 'ops'
sys.path.insert(0, str(OPS))
spec = importlib.util.spec_from_file_location('record_pico_optical', OPS / 'record_pico_optical.py')
optical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(optical)


def test_optical_runs_are_bounded_and_avoid_controls():
    for phase, count in [('framing', 2), ('pilot', 30)]:
        plan, knots = optical.schedule(phase)
        assert len(plan['gestures']) == count
        assert plan['seconds'] < 45
        assert not knots[0].mask and not knots[-1].mask
        assert all(k.mask in (0, 1) for k in knots)
        for gesture in plan['gestures']:
            assert path_is_usable(list(zip(gesture['xs'], gesture['ys'])))
            assert not knots[gesture['down_tick']-1].mask
            assert not knots[gesture['up_tick']].mask
            assert all(knots[t].mask == 1 for t in range(gesture['down_tick'], gesture['up_tick']))
        assert sum(a != b for a, b in zip(
            [bool(k.mask and k.coords[0] >= 5000) for k in knots],
            [bool(k.mask and k.coords[0] >= 5000) for k in knots][1:])) < 128


def test_default_prepares_without_device_access(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('prepare-only must not access the rig')
    monkeypatch.setattr(optical, 'phone_session', forbidden)
    monkeypatch.setattr(optical.subprocess, 'run', forbidden)
    monkeypatch.setattr(sys, 'argv', ['record', '--out', str(tmp_path / 'plan')])
    optical.main()
    assert (tmp_path / 'plan' / 'plan.json').exists()


def test_failed_playback_still_retains_native_recording(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import json
    from types import SimpleNamespace
    import pytest

    out, gate = tmp_path / 'attempt', tmp_path / 'camera-ready'
    calls = []

    class Port:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def reset_input_buffer(self): pass

    @contextmanager
    def session(*args):
        gate.touch()
        yield {'address': 'test', 'rsd_port': 1}, 'phone', 'base'

    def http(url, *args):
        calls.append(url)
        value = {'bundleId': optical.GAME} if url.endswith('activeAppInfo') else {'uuid': 'test-uuid'}
        return {'value': value}

    def process(command, **kwargs):
        calls.append(command)
        if command[0] == 'launchctl':
            stdout = 'state = running'
        elif command[0].endswith('ffprobe'):
            stdout = json.dumps({'frames': [{'best_effort_timestamp_time': str(i/60)} for i in range(8)]})
        else:
            stdout = '{}'
        return optical.subprocess.CompletedProcess(command, 0, stdout, '')

    def failed_player(*args, **kwargs):
        raise ValueError('REPLACE was not admitted')

    monkeypatch.setitem(sys.modules, 'serial', SimpleNamespace(Serial=lambda *a, **kw: Port()))
    monkeypatch.setattr(optical, 'phone_session', session)
    monkeypatch.setattr(optical, 'http', http)
    monkeypatch.setattr(optical, 'disarmed_check', lambda *a, **kw: None)
    monkeypatch.setattr(optical, 'run', failed_player)
    monkeypatch.setattr(optical.time, 'sleep', lambda _: None)
    monkeypatch.setattr(optical.subprocess, 'run', process)
    monkeypatch.setattr(sys, 'argv', ['record', '--out', str(out), '--execute',
        '--port', 'test', '--tunnel-python', 'test-python', '--camera-ready', str(gate)])
    with pytest.raises(ValueError, match='REPLACE'):
        optical.main()
    assert 'phone/wda/video/stop' in calls
    assert any(isinstance(c, list) and c[1].endswith('pull_phone_file.py') for c in calls)
    assert (out / 'recording-stop.json').exists()
    events = [json.loads(line) for line in (out / 'events.jsonl').read_text().splitlines()]
    assert next(e for e in events if e['event'] == 'video-verified')['partial']
    assert not any(e['event'] == 'complete' for e in events)
