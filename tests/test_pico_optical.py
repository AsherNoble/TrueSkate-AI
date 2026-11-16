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
