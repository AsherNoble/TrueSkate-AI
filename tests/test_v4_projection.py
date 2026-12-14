"""Walk-forward service estimates never count an in-progress clip as verified."""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
from test_v4_handback import batch
from v4_projection import accuracy, calendar, live, pauses, projection, replay

# Imported fixtures must remain visible to pytest.
__all__ = ["batch"]


def at(seconds):
    return (datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)).isoformat()


def sample():
    return [
        {"seconds": 100, "clips": 20, "storage_seconds": 30},
        {"seconds": 600, "clips": 30, "storage_seconds": 90},
    ]


def test_partial_closures_preserve_long_outages_and_capped_yield():
    result = projection(sample(), [10, 50], now=at(0), deadline=at(700))
    assert result["seconds"] == [150, 475, 800]
    assert result["clips"] == [30, 35, 40]
    assert result["exceeding_deadline"] == 1
    assert result["scenarios"] == 4
    assert projection(sample(), [], now=at(0)) is None
    assert projection(sample(), [50], now=at(0), blocked=True) is None
    assert accuracy(result, {"clips": 35, "seconds": 480})["within"]
    check = projection(sample(), [50], now=at(701), opened=at(0))
    assert check["over_observed_range"] and check["finish_at"] is None
    assert accuracy(check, {"clips": 1, "seconds": 800}) is None


def test_elapsed_only_advances_while_running():
    est = projection(sample(), [50], opened=at(0), now=at(500), stopped=450)
    assert est["seconds"] == [50, 300, 550] and est["finish_at"][0] == at(550)
    assert projection(sample(), [50], opened=at(0), now=at(500))["seconds"] == [100] * 3
    with pytest.raises(rt.Blocked):
        projection(sample(), [50], opened=at(0), now=at(500), stopped=502)


def test_single_incident_only_subtracted_once(tmp_path):
    path = tmp_path / "events.jsonl"
    for time, event in [
        (10, "blocked"),
        (15, "blocked"),
        (50, "resuming"),
        (60, "blocked"),
    ]:
        rt.append(path, {"utc": at(time), "event": event, "tranche": "x"})
    assert pauses(path, "x", at(5), at(20)) == 10
    assert pauses(path, "x", at(5), at(80)) == 60
    assert pauses(path, "y", at(5), at(80)) == 0


def test_reprice_from_actual_collector_closure_before_drive(batch, tmp_path):
    cycle = SimpleNamespace(slug="x", directory=tmp_path / "x")
    cycle.directory.mkdir()
    rt.write(
        cycle.directory / "collector-result.json",
        dict(batch[0], collector_released_at=at(200)),
    )
    offset, estimate = live(sample(), [146], cycle, at(0), at(215), at(800), None)
    assert offset == at(0)
    assert estimate["seconds"] == [15, 45, 75] and estimate["clips"] == [73] * 3
    assert estimate["basis"] == "since collector release"


def test_clock_includes_gaps_and_only_counts_released_work():
    rows = [
        {"seconds": 3600, "started": at(0), "clips": 120},
        {"seconds": 3600, "started": at(7200), "clips": 30},
    ]
    assert calendar(rows, at(10800)) == {
        "hours": 3,
        "released_per_hour": 50,
        "hours_outside_closed_cycles": 1,
    }


def test_replay_is_causal_and_uses_original_caps(batch, tmp_path):
    records = []
    for index, tag in enumerate("abc"):
        start = at(index * 1000)
        slug = "round4" + tag + "-20260101"
        records.append(
            {
                "tranche": slug,
                "collector": batch[0],
                "started": start,
                "storage": dict(
                    batch[1],
                    tranche=slug,
                    released_at=at(index * 1000 + 100 * (index + 1)),
                ),
            }
        )
        if index:
            rt.write(
                tmp_path / ("round4" + tag + "-started.json"),
                {"token": start, "target": 146},
            )
    out = replay(records, tmp_path, 1000)
    assert [r["prior"] for r in out["comparisons"]] == [1, 2]
    assert out["comparisons"][0]["closure"]["seconds"] == [100] * 3
    assert out["comparisons"][0]["full_expected_seconds"] == 200
    assert out["comparisons"][1]["closure"]["seconds"] == [100, 150, 200]
    rt.replace(tmp_path / "round4c-started.json", {"token": at(0), "target": 146})
    with pytest.raises(rt.Blocked):
        replay(records, tmp_path, 1000)


def test_many_planned_cycles_remain_bounded_and_repeatable():
    rows = sample() * 4
    result = projection(rows, [40] * 12, now=at(0))
    assert result["scenarios"] == 4096
    assert result == projection(rows, [40] * 12, now=at(0))
