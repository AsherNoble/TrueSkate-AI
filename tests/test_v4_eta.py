"""Live quota estimates only use releases consistent with the running clock."""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from v4_eta import WINDOW, forecast, pace
from v4_runtime import Blocked, encode


def test_fixed_rate_is_not_a_catch_up_deadline():
    assert pace(147, 3600) == dict(
        goal_per_hour=147, verified=147, budget_seconds=3600.0,
        over_budget_seconds=0.0, at_goal=True,
    )
    assert pace(147, 3600.00001)["at_goal"] is False
    assert pace(147, 3599)["over_budget_seconds"] == -1
    assert pace(73, 1800)["budget_seconds"] == 1787.755
    assert pace(0, 600)["over_budget_seconds"] == 600
    assert pace(0, 600)["at_goal"] is False
    for clips, seconds in [(True, 1), (1, 0), (-1, 1), (1, float("nan"))]:
        with pytest.raises(Blocked):
            pace(clips, seconds)


def at(seconds):
    return (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)).isoformat()


ROWS = [
    {"seconds": 120, "clips": 20, "trainable": 18},
    {"seconds": 600, "clips": 30, "trainable": 29},
]


def test_original_launch_receipt_is_unchanged():
    # Recovery replays this receipt byte for byte, including its scenario bands.
    expected = {
        "as_of": at(0),
        "verified": 50,
        "trainable": 47,
        "windows": 2,
        "observed_hours": 0.2,
        "clips_per_hour": 250.0,
        "campaign_remaining_ceiling": 40,
        "remaining_to_target": 180,
        "open_seconds": 0,
        "deadline": at(540),
        "blocked": None,
        "campaign": {
            "seconds": 576.0,
            "finish_at": at(576),
            "rate_scenarios_hours": [0.067, 0.16, 0.222],
        },
        "target": {
            "seconds": 2592.0,
            "finish_at": at(2592),
            "rate_scenarios_hours": [0.3, 0.72, 1.0],
        },
        "over_initial_estimate": False,
        "at_risk": True,
    }
    receipt = forecast(ROWS, [10, 30], total=230, now=at(0), deadline=at(540))
    assert encode(receipt) == encode(expected)


@pytest.mark.parametrize("age", [60, 143, 144, 145])
def test_point_and_scenarios_use_the_same_surviving_release(age):
    # Ten clips would have taken 60 or 200 seconds. Crossing the original
    # average at 144 must not cause a discontinuity in an unfinished cycle.
    data = forecast(ROWS, [10], total=230, opened=at(0), now=at(age), deadline=at(180))
    assert data["supporting_releases"] == 1 and not data["over_observed_range"]
    assert data["campaign"]["finish_at"] == at(200)
    assert data["campaign"]["seconds"] == 200 - age
    hours = round((200 - age) / 3600, 3)
    assert data["campaign"]["rate_scenarios_hours"] == [hours] * 3
    assert data["at_risk"] is True
    assert data["over_initial_estimate"] == (age >= 144)


def test_later_cycles_and_target_keep_the_unconditional_release_rate():
    data = forecast(ROWS, [10, 30], total=230, opened=at(0), now=at(140))
    # 60 seconds remain on the first cycle. Future clips cost 720 / 50 each.
    assert data["campaign"]["seconds"] == 60 + 30 * 14.4
    assert data["target"]["seconds"] == 60 + 170 * 14.4
    assert data["campaign"]["rate_scenarios_hours"] == [0.067, 0.137, 0.183]


@pytest.mark.parametrize("age", [200, 1200])
def test_no_supported_rate_keeps_cost_and_progress_without_a_finish_or_risk(age):
    data = forecast(
        ROWS, [10, 30], total=230, opened=at(0), now=at(age), deadline=at(5000)
    )
    assert data["supporting_releases"] == 0 and data["over_observed_range"]
    assert data["campaign"] is data["target"] is data["at_risk"] is None
    assert data["verified"] == 50 and data["trainable"] == 47
    assert data["open_seconds"] == age
    assert data["remaining_to_target"] == 180
    assert data["campaign_remaining_ceiling"] == 40


def test_old_releases_count_as_progress_but_cannot_restore_an_exhausted_window():
    rows = [ROWS[1]] + [ROWS[0]] * WINDOW
    data = forecast(rows, [10], total=230, opened=at(0), now=at(70))
    assert data["supporting_releases"] == 0
    assert data["verified"] == 30 + 20 * WINDOW
