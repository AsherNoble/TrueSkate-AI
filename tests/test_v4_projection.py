"""Walk-forward service estimates never count an in-progress clip as verified."""

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
import v4_runtime as rt
from test_v4_handback import batch
from test_v4_exclusions import failed
from v4_timing import closed_history
from v4_projection import (
    accuracy,
    calendar,
    launch_estimate,
    live,
    pauses,
    projection,
    replay,
)

# Imported fixtures must remain visible to pytest.
__all__ = ["batch", "failed"]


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


def test_stop_overlapping_collector_release_only_counts_its_storage_portion(tmp_path):
    path = tmp_path / "events.jsonl"
    for time, event in [
        (5, "blocked"),
        (10, "resuming"),
        (50, "blocked"),
        (160, "blocked"),
        (190, "resuming"),
    ]:
        rt.append(path, {"utc": at(time), "event": event, "tranche": "x"})
    assert pauses(path, "x", at(100), at(125)) == 25
    assert pauses(path, "x", at(100), at(350)) == 90
    assert pauses(path, "x", at(0), at(350)) == 145
    assert pauses(path, "x", at(190), at(350)) == 0


def test_fixed_storage_keeps_each_archive_paired_with_its_own_collect_time(tmp_path):
    rows = [dict(r, trainable=r["clips"]) for r in sample()]
    spec = {"run": "x", "cycles": [{"limit": 10}]}
    original = launch_estimate(spec, rows, at(0), at(230))
    expected = {
        "basis": "since cycle start",
        "observations": 2,
        "scenarios": 2,
        "over_observed_range": False,
        "service_seconds": 0,
        "stopped_seconds": 0,
        "seconds": [50.0, 125.0, 200.0],
        "clips": [10, 10.0, 10],
        "finish_at": [at(50), at(125), at(200)],
        "exceeding_deadline": 0,
    }
    assert rt.encode(original["archive"]) == rt.encode(expected)
    updated = launch_estimate(dict(spec, fixed_storage=True), rows, at(0), at(230))
    assert updated["ceiling"] == original["ceiling"]
    # 70 / 2 + 30 and 510 / 3 + 90. Only the collector interval scales.
    assert updated["archive"]["seconds"] == [65, 162.5, 260]
    assert updated["archive"]["exceeding_deadline"] == 1
    cycle = SimpleNamespace(slug="x", directory=tmp_path / "x")
    for enabled, launch in [(True, updated), (False, original)]:
        _, estimate = live(
            rows, [10], cycle, None, at(0), at(230), None, fixed_storage=enabled
        )
        assert estimate == launch["archive"]


def test_missing_storage_uses_whole_duration_scaling_for_that_row_only():
    a, b = sample()
    rows = [dict(a, storage_seconds=None), b]
    result = projection(rows, [10], now=at(0), fixed_storage=True)
    assert result["seconds"] == [50, 155, 260]
    assert projection(rows, [50], now=at(0), fixed_storage=True) == projection(
        rows, [50], now=at(0)
    )
    with pytest.raises(rt.Blocked, match="archive duration"):
        projection([dict(a, storage_seconds=101)], [10], now=at(0), fixed_storage=True)


@pytest.mark.parametrize("fixed_storage", [False, True])
def test_storage_always_uses_full_measured_cost_after_a_short_handback(fixed_storage):
    kwargs = dict(closed_clips=10, fixed_storage=fixed_storage)
    result = projection(sample(), [50], now=at(0), **kwargs)
    assert result["seconds"] == [30, 60, 90]
    assert result["clips"] == [10] * 3
    later = projection(sample(), [50], now=at(40), opened=at(0), **kwargs)
    assert later["scenarios"] == 1 and later["seconds"] == [50] * 3
    # A later cycle is still priced using its own cap and the packet setting.
    combined = projection(sample(), [50, 10], now=at(0), **kwargs)
    expected = [95, 222.5, 350] if fixed_storage else [80, 185, 290]
    assert combined["seconds"] == expected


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
    for time, event in [(150, "blocked"), (210, "resuming")]:
        rt.append(
            tmp_path / "events.jsonl", {"utc": at(time), "event": event, "tranche": "x"}
        )
    offset, estimate = live(sample(), [146], cycle, at(0), at(215), at(800), None)
    assert offset == at(60)
    assert estimate["stopped_seconds"] == 10 and estimate["service_seconds"] == 5
    assert estimate["seconds"] == [25, 55, 85]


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


def test_replay_uses_the_pricing_recorded_for_each_cycle(tmp_path, monkeypatch):
    monkeypatch.setattr("v4_projection.observation", lambda r: r)
    rows = []
    for i, tag in enumerate("abc"):
        start = at(i * 300)
        rows.append(
            dict(
                tranche=tag,
                started=start,
                released=at(i * 300 + 200),
                seconds=200,
                storage_seconds=80,
                clips=73 if i else 146,
                trainable=73,
            )
        )
        if i:
            receipt = dict(token=start, target=73)
            if i == 2:
                receipt["fixed_storage"] = True
            rt.write(tmp_path / (tag + "-started.json"), receipt)
    b, c = replay(rows, tmp_path, 1000)["comparisons"]
    assert b["closure"]["seconds"] == [100] * 3
    assert c["closure"]["seconds"] == [140, 170, 200]


def test_many_planned_cycles_remain_bounded_and_repeatable():
    rows = sample() * 4
    result = projection(rows, [40] * 12, now=at(0))
    assert result["scenarios"] == 4096
    assert result == projection(rows, [40] * 12, now=at(0))


def archive(pool, batch, tag, start):
    from copy import deepcopy

    result, gate = deepcopy(batch[:2])
    slug = tag + "-20260101"
    root = pool / "rig" / ("M1-RECURSIVE-" + slug.upper())
    h = result["handoff"]
    h["recording_ids"] = [tag]
    h["reserved_ids"] = [tag]
    h["admitted"][0]["id"] = tag
    h.update(manifest=str(root / "manifest.json"), capture=str(root / "captures"))
    gate.update(tranche=slug, released_at=at(start + 300))
    if tag == "round4a":
        result.update(token=at(start), settlement_token=at(start + 120))
        rt.write(pool / "initial-result.json", result)
    else:
        result.update(collector_released_at=at(start + 120))
        rt.write(pool / (tag + "-started.json"), dict(token=at(start), target=73))
        rt.write(pool / (tag + "-result.json"), result)
    rt.write(pool / (tag + "-storage-handback.json"), gate)


def test_history_report_prices_confirmed_failures_without_another_launch(tmp_path, batch, failed):
    archive(tmp_path, batch, "round4a", 0)
    archive(tmp_path, batch, "round4b", 400)
    before = {p.name:p.read_bytes() for p in tmp_path.glob("*.json")}
    report = closed_history(tmp_path, tmp_path / "rig")
    assert report["as_of"] == failed["blocked"]
    assert report["last_archive"] == "round4b-20260101"
    assert report["verified"] == 146 and report["recordings"] == 2
    assert report["withheld_reservations"] == 3
    assert report["outcomes"]["zero_yield_streak"] == 1
    assert report["service"]["failed_seconds"] == 3600
    assert report["service"]["released_per_hour"] == round(146 * 3600 / 4200, 2)
    assert report["backtest"]["cycles"] == 1
    assert {p.name:p.read_bytes() for p in tmp_path.glob("*.json")} == before
    with pytest.raises(rt.Blocked, match="wrong history root"):
        closed_history(tmp_path, tmp_path / "other")


def test_history_report_rejects_gaps_and_reversed_releases(tmp_path, batch):
    archive(tmp_path, batch, "round4b", 0)
    with pytest.raises(rt.Blocked, match="nonconsecutive"):
        closed_history(tmp_path, tmp_path / "rig")
    archive(tmp_path, batch, "round4a", 400)
    with pytest.raises(rt.Blocked, match="out of order"):
        closed_history(tmp_path, tmp_path / "rig")


def test_history_report_with_a_single_release_has_no_backtest(tmp_path, batch):
    archive(tmp_path, batch, "round4a", 0)
    report = closed_history(tmp_path, tmp_path / "rig")
    assert report["backtest"] is None and report["as_of"] == at(300)
    assert report["service"]["variability"]["attempts"] == 1
    assert report["service"]["failed_seconds"] == 0
    assert report["verified"] == 73
