"""The timing bound can only reject an impossible match, never admit a movie."""

import sys
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from xr2_timed_paths.frame_witness.cadence_pixels import (
    absolute_phase_match,
    phase_impossible,
)


def clock(holds, count=60, hz=60):
    steps = np.ones(count)
    for j, duration in holds.items():
        steps[j] = duration
    times = np.r_[0, np.cumsum(steps) / hz]
    return times, {j: (times[j - 1], times[j + 1]) for j in holds}


def match(pts, physical, bounds, *, still=(), eligible=None):
    motion = np.ones((len(pts) - 1, 4))
    motion[list(still)] = 0
    return absolute_phase_match(
        pts,
        physical,
        bounds,
        motion,
        lambda lo, hi: (1, len(pts) - 2),
        0.0045,
        0.0005,
        eligible_holds=eligible,
        allow_equal_pair=True,
        allow_single_hold=True,
    )


def subsets(indices):
    return [s for size in range(len(indices) + 1) for s in combinations(indices, size)]


def test_only_two_equal_pairs_in_a_component_cannot_support_any_subset():
    physical, bounds = clock({8: 2, 17: 2, 37: 2})
    pts, gaps = clock({8: 2, 17: 2, 54: 2})
    assert phase_impossible(pts.tolist(), physical, bounds, 0.0045)
    # A moving anchor checks three neighbouring edges. Zeroing its centre
    # covers every possible motion subset for these well-separated gaps.
    for still, eligible in product(subsets(gaps), subsets(bounds)):
        with pytest.raises(ValueError, match=r"observed 0 .*assessed=0"):
            match(pts, physical, bounds, still=still, eligible=set(eligible))


@pytest.mark.parametrize("holds", [{}, {9: 2}, {9: 2, 22: 2}, {9: 2, 22: 3}])
def test_short_patterns_always_get_the_full_check(holds):
    pts, bounds = clock(holds)
    assert phase_impossible(pts, pts, bounds, 0.0045) is False
    if holds:
        assert len(match(pts, pts, bounds)["anchors"]) == len(holds)


def test_differing_durations_can_match_with_only_two_anchors():
    physical, bounds = clock({8: 2, 17: 3, 37: 2})
    pts = physical[:30]
    assert not phase_impossible(pts, physical, bounds, 0.0045)
    assert [a["refreshes"] for a in match(pts, physical, bounds)["anchors"]] == [2, 3]


@pytest.mark.parametrize("filter_by", ["motion", "foreground"])
def test_removing_one_regularly_spaced_anchor_can_produce_a_valid_phase(filter_by):
    pts, bounds = clock({2: 2, 7: 2, 12: 2, 17: 2}, count=22)
    assert not phase_impossible(pts, pts, bounds, 0.0045)
    with pytest.raises(ValueError, match="assessed=0"):
        match(pts, pts, bounds)
    filters = {"still": [7]} if filter_by == "motion" else {"eligible": {2, 12, 17}}
    result = match(pts, pts, bounds, **filters)
    assert [a["game_index"] for a in result["anchors"]] == [2, 12, 17]


def test_exact_interval_contact_is_connected():
    physical, bounds = clock({8: 2, 26: 3, 51: 2}, hz=64)
    pts = physical[:42].copy()
    # Binary fractions make the two offset intervals meet at one exact endpoint.
    budget = 1 / 256
    pts[18:] += 2 * budget
    assert not phase_impossible(pts, physical, bounds, budget)
    assert phase_impossible(pts, physical, bounds, budget / 2)


def test_excessive_work_falls_back_even_if_no_durations_match():
    positions = range(2, 502, 5)
    physical, bounds = clock(dict.fromkeys(positions, 2), count=520)
    pts, _ = clock(dict.fromkeys(positions, 3), count=520)
    assert not phase_impossible(pts, physical, bounds, 0.0045)


def test_invalid_inputs_defer_to_ordinary_validation():
    physical, bounds = clock({8: 2, 17: 2, 37: 2})
    pts, _ = clock({})
    assert phase_impossible(pts, physical, bounds, 0.0045)
    for bad in (
        None,
        [],
        pts[:, None],
        pts[::-1],
        np.r_[pts, np.nan],
        np.arange(17000),
    ):
        assert phase_impossible(bad, physical, bounds, 0.0045) is False
    for bad in (None, 0.0, 0.0051, np.nan):
        assert phase_impossible(pts, physical, bounds, bad) is False
    for bad in (None, {**bounds, 1: (0.0, 2.0)}, {**bounds, 8: (0.0, np.inf)}):
        assert phase_impossible(pts, physical, bad, 0.0045) is False
    assert phase_impossible(pts, physical * 2, bounds, 0.0045) is False
