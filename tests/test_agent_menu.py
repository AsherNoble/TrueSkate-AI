import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'agent_menu', Path(__file__).resolve().parents[1]/'scripts/control/agent_menu.py')
agent_menu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_menu)


def test_tap_is_a_stationary_press_in_logical_points():
    pixels, steps = agent_menu.gesture_steps([(0.5, 0.25)], 80)
    assert pixels == [(207, 224)]
    assert [s['type'] for s in steps] == ['pointerMove', 'pointerDown', 'pause', 'pointerUp']
    assert steps[2]['duration'] == 80


def test_path_spreads_duration_over_moves():
    pixels, steps = agent_menu.gesture_steps([(0.2, 0.8), (0.2, 0.6), (0.2, 0.4)], 400)
    assert pixels[-1] == (83, 358)
    moves = [s for s in steps[2:] if s['type'] == 'pointerMove']
    assert [m['duration'] for m in moves] == [200, 200]


@pytest.mark.parametrize('points,duration', [([(1.2, 0.5)], 80), ([], 80), ([(0.5, 0.5)], 10), ([(0.5, 0.5)], 5000)])
def test_rejects_off_screen_points_and_bad_durations(points, duration):
    with pytest.raises(ValueError):
        agent_menu.gesture_steps(points, duration)
