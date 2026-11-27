from pathlib import Path
import sys

import numpy as np
import pytest

OPS = Path(__file__).resolve().parents[1] / "scripts/ops"
sys.path.insert(0, str(OPS))
from xr2_timed_paths.analyze import completed, contacts, expected, longest_ordered_match, phone_contacts
from xr2_timed_paths.schedule import PAIRS, RUNS, build


def test_schedule_covers_identical_commands_in_either_mode():
    for phase_pair, phases in PAIRS.items():
        runs = [mode for pair, mode in RUNS if pair == phase_pair]
        assert sorted(runs) == ["legacy", "timed"]
        plan = build(phase_pair)
        assert len(plan["gestures"]) == 10
        for phase in phases:
            group = [g for g in plan["gestures"] if g["phase_ms"] == phase]
            assert [g["condition"] for g in group] == [
                "reference-flick", "audited-bend", "hold", "overlap-left", "overlap-right"]
            assert group[-1]["down_tick"] < group[-2]["up_tick"]
        assert plan["seconds"] == 7
        assert plan["scheduled_knots"][0][0] == plan["scheduled_knots"][-1][0] == 0
        assert len(expected(plan, {"first_tick": 30, "origin_board_us": 12345})) == 10
        timed = expected(plan, {"path_mode": "timed", "gesture_origin_board_us": 12345})
        assert len(timed) == 10
        for g, c in zip(plan["gestures"], timed):
            if g["condition"] == "reference-flick":
                assert len(c["path"]) == 39
                assert c["lift"][0] - c["path"][0][0] == 78000
                assert c["path"][0][2:] == (5605, 4946)
                assert c["path"][-1][2:] == (8318, 5314)


def test_completions_fail_closed_on_missing_reused_or_failed_reports():
    row = dict(kind="Submission", session=1, board_us=500, report_id=1, state=[])
    done = dict(kind="Completion", session=1, board_us=520, report_id=1, success=True)
    for bad in ([row], [done], [row, row, done], [row, done, row, done], [row, {**done, "success": False}]):
        with pytest.raises(ValueError):
            completed(bad)


def test_overlap_lift_with_zero_wire_coordinates_finishes_each_finger():
    neutral = (False, 0, 0)
    a = (True, 3333, 2121)
    b = (True, 7777, 5252)
    both = [(0, 1, [a, neutral, neutral]), (2, 3, [a, b, neutral]),
            (4, 5, [neutral, b, neutral]), (6, 7, [neutral, neutral, neutral])]
    groups = contacts(both)
    assert [(g["finger"], len(g["path"]), g["lift"][0]) for g in groups] == [(0, 1, 4), (1, 1, 6)]


def test_reordered_or_coalesced_phone_positions_cannot_reuse_a_sample():
    xy = np.array([[.1, .5], [.2, .5], [.3, .5]])
    assert longest_ordered_match(xy, xy) == 3
    assert longest_ordered_match(xy, xy[[0, 2]]) == 2
    assert longest_ordered_match(xy, xy[[0, 2, 1]]) == 2
    assert longest_ordered_match(np.array([[.1, .5], [.1001, .5]]), xy[:1]) == 1


def test_phone_cancellation_stays_visible():
    first = dict(kind="touch", contact_id=1, sample_uptime_s=3, callback_id=1, phase="began")
    with pytest.raises(ValueError, match="cancelled"):
        phone_contacts([first, {**first, "sample_uptime_s": 4, "phase": "cancelled"}])
