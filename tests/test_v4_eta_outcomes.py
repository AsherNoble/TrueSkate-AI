"""Recent failures stay visible beside a forecast built only from releases."""

import sys
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from v4_eta import WINDOW, recent_outcomes
from v4_runtime import Blocked

START = datetime(2026, 12, 1, tzinfo=UTC)


def at(hour):
    return (START + timedelta(hours=hour)).isoformat()


def release(first, last, clips=100):
    return {
        "started": at(first),
        "released": at(last),
        "clips": clips,
        "seconds": (last - first) * 3600,
    }


def failure(first, last):
    return {"started": at(first), "blocked": at(last), "clips": 0}


def test_eight_releases_then_two_failures():
    clips = [338] * 7 + [339]
    observed = [release(10 * i, 10 * i + 6, n) for i, n in enumerate(clips)]
    failures = [failure(80, 82), failure(82, 82.5)]
    value = recent_outcomes(observed, failures)
    assert WINDOW == 8
    assert value == {
        "window": 8,
        "total": {
            "attempts": 10,
            "released": 8,
            "failed": 2,
            "clips": 2705,
            "seconds": 181800,
            "failed_seconds": 9000,
            "clips_per_hour": 53.56,
        },
        "recent": {
            "attempts": 8,
            "released": 6,
            "failed": 2,
            "clips": 2029,
            "seconds": 138600,
            "failed_seconds": 9000,
            "clips_per_hour": 52.7,
        },
        "zero_yield_streak": 2,
    }


def test_order_comes_from_the_clock_and_inputs_are_unchanged():
    observed = [release(i, i + 1, 10 + i) for i in range(0, 18, 2)]
    failures = [failure(i, i + 0.5) for i in (3, 19, 21)]
    expected = recent_outcomes(observed, failures)
    rows, stops = observed[::-1], failures[::-1]
    before = deepcopy((rows, stops))
    assert recent_outcomes(rows, stops) == expected
    assert (rows, stops) == before
    assert expected["recent"]["released"] == 6 and expected["recent"]["failed"] == 2
    # 23:00 at -05:00 is later than 01:00 UTC on the next calendar day.
    local = dict(
        failure(0, 1),
        started="2026-12-01T23:00:00-05:00",
        blocked="2026-12-01T23:30:00-05:00",
    )
    early = dict(
        release(0, 1),
        started="2026-12-02T01:00:00+00:00",
        released="2026-12-02T02:00:00+00:00",
    )
    assert recent_outcomes([early], [local])["zero_yield_streak"] == 1


@pytest.mark.parametrize("empty", [None, []])
def test_missing_history_has_no_rate(empty):
    value = recent_outcomes(empty, empty)
    for part in (value["total"], value["recent"]):
        assert part.pop("clips_per_hour") is None
        assert set(part.values()) == {0}
    assert value["zero_yield_streak"] == 0
    only = recent_outcomes([release(0, 2)], empty)
    assert only["recent"]["clips_per_hour"] == 50 and only["recent"]["failed"] == 0


def test_only_failures_is_an_observed_zero():
    value = recent_outcomes([], [failure(i, i + 1) for i in range(WINDOW + 2)])
    assert value["recent"]["attempts"] == value["recent"]["failed"] == WINDOW
    assert value["recent"]["clips_per_hour"] == 0
    # The streak is not capped by the window.
    assert value["zero_yield_streak"] == value["total"]["failed"] == WINDOW + 2


def test_failed_time_counts_but_idle_time_between_attempts_does_not():
    value = recent_outcomes([release(0, 1)], [failure(5, 8)])["recent"]
    assert value["seconds"] == 4 * 3600 and value["failed_seconds"] == 3 * 3600
    assert value["clips_per_hour"] == 25


def test_release_resets_the_streak():
    failures = [failure(1, 2), failure(2, 3)]
    assert recent_outcomes([release(0, 1)], failures)["zero_yield_streak"] == 2
    observed = [release(0, 1), release(3, 4)]
    assert recent_outcomes(observed, failures)["zero_yield_streak"] == 0
    failures.append(failure(4, 5))
    assert recent_outcomes(observed, failures)["zero_yield_streak"] == 1


def test_unresolved_attempt_contributes_nothing():
    observed, failures = [release(0, 1)], [failure(1, 2)]
    expected = recent_outcomes(observed, failures)
    pending = {"started": at(2), "clips": 0}
    for row in (pending, dict(pending, blocked=None)):
        assert recent_outcomes(observed, failures + [row]) == expected
    assert recent_outcomes(observed + [dict(pending, released=None)], failures) == (
        expected
    )


@pytest.mark.parametrize(
    "observed,failures",
    [
        ([release(0, 2)], [failure(1, 3)]),
        ([release(0, 2), release(1, 3)], []),
        ([release(0, 4)], [failure(1, 2)]),
        ([], [failure(0, 1), failure(0, 1)]),
        ([release(2, 1)], []),
        ([], [failure(1, 1)]),
        ([dict(release(0, 1), started="2026-12-01T00:00:00")], []),
        ([release(0, 1, 0)], []),
        ([], [dict(failure(0, 1), clips=5)]),
    ],
)
def test_bad_intervals_and_yields_are_rejected(observed, failures):
    with pytest.raises(Blocked):
        recent_outcomes(observed, failures)
