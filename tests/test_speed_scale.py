import numpy as np
import pytest

from trueskate_ai.idm import speed_scale as scale
from trueskate_ai.idm.timed_training import replayable, score_episode


def touch(xs, *, start=0, step=5_000, hold=5_000, track=0, y=.5, **extra):
    samples = [[start+i*step, float(x), y] for i, x in enumerate(xs)]
    return dict(track=track, down_us=start, up_us=samples[-1][0]+hold, samples=samples, lift_xy=samples[-1][1:], **extra)


def test_scale_meets_both_measured_points_and_has_no_corner():
    assert scale.allowed_error(scale.SLOW[0]) == pytest.approx(.02)
    assert scale.allowed_error(scale.FAST[0]) == pytest.approx(.0363)
    speeds = np.linspace(0, 30, 301)
    assert np.allclose(np.diff(scale.allowed_error(speeds), 2), 0)
    assert (np.diff(scale.allowed_error(speeds)) > 0).all()


def test_slow_parts_of_a_fast_touch_stay_strict():
    speeds = scale.sample_speeds([0, 5_000, 10_000, 15_000], [[.1, .5], [.1, .5], [.13, .5], [.13, .5]])
    np.testing.assert_allclose(speeds, [0, 6, 6, 0])


def test_replay_limits_grow_with_speed():
    slow, fast = touch([.3]*40), touch(np.linspace(.1, .9, 40))  # still, then about 4 screens/s
    def off(c, by):
        return dict(c, samples=[[t, x, y+by] for t, x, y in c["samples"]], lift_xy=[c["lift_xy"][0], c["lift_xy"][1]+by])
    assert replayable(slow, off(slow, .035)) and not replayable(slow, off(slow, .06))
    assert replayable(fast, off(fast, .06)) and not replayable(fast, off(fast, .12))


def test_one_frame_late_is_still_the_same_fast_gesture():
    c = touch(np.linspace(.2, .6, 21))  # 4 screens/s
    late = touch(np.linspace(.2, .6, 21), start=10_000)
    assert replayable(c, late)
    assert not replayable(c, touch(np.linspace(.2, .6, 21), start=18_000))
    assert not replayable(c, dict(c, up_us=c["up_us"]+34_000))


def test_finger_counts_only_where_the_operator_labelled_it():
    known, free = (touch([.3]*10, finger=f, reason="manual") for f in ("index", "undefined"))
    other = touch([.3]*10, track=1)
    assert not replayable(known, other) and replayable(free, other)


def test_spin_needs_timing_only_and_results_reach_the_caller():
    spin = touch([.9], track=2, hold=20_000)
    found = {}
    score_episode(dict(contacts=[spin], tracks_known=[True]*3, roles_known=[True]*2), [dict(spin)], 0, 50_000,
                  contact_results=found)
    assert [r[2] for r in found.values()] == [True]
