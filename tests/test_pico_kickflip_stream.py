import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'play_pico_kickflip', Path(__file__).parents[1] / 'scripts/ops/play_pico_kickflip.py')
play = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play)


def gestures(knots):
    downs = [k.mask & 1 for k in knots]
    return sum(1 for before, after in zip([0] + downs, downs) if after and not before)


def test_routine_keeps_six_separate_gestures_at_every_phase():
    for phase in (0., 4., 8., 12., 16.):
        knots = play.routine_knots(phase)
        assert gestures(knots) == 6
        assert all(k.mask in (0, 1) for k in knots)
        assert knots[-1].mask == 0


def test_knots_follow_the_reference_positions():
    knots = play.routine_knots()
    assert knots[0].coords[:2] == (8232, 2530)
    x, y = play.position(1317 + 78)
    assert (round(x * 10000), round(y * 10000)) == (8318, 5314)
    assert play.position(1317 + 79) is None


def test_neutral_diagnostic_never_emits_touch_or_reset():
    import pytest
    knots = play.plan_knots(neutral_seconds=10)
    assert len(knots) == 600
    assert all(k.mask == 0 and not any(k.coords) for k in knots)
    with pytest.raises(ValueError):
        play.plan_knots(neutral_seconds=10, reset=True)
    with pytest.raises(ValueError):
        play.plan_knots(neutral_seconds=11)
