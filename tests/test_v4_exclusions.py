"""A reviewed new run cannot accidentally resume a failed one."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from v4_eta import effective
from v4_exclusions import (
    PAIR,
    check_selection,
    exclusions,
    from_pool,
    on_rig,
    validation,
)
from v4_runtime import Blocked, replace, write


@pytest.fixture
def failed(tmp_path):
    root = tmp_path / ("V4-RUN-" + "a" * 32)
    archive = root / "failed-cycle"
    (archive / "collector/captures").mkdir(parents=True)
    write(archive / "collector/captures/PAUSE", b"")
    ids = [f"recursive-v2-3m155-10000{i}" for i in range(3)]
    manifest = write(
        archive / "collector/manifest.json",
        {"recordings": [{"id": rid} for rid in ids]},
    )
    row = {
        "run": "a" * 32,
        "schema": "v4-failed-1",
        "key": "b" * 64,
        "tranche": "round4i-20261214",
        "reserved_ids": ids,
        "clips": 0,
        "recorders": 1,
        "gameplay": 0,
        "reason": "deck-rejected",
        "manifest_sha256": manifest,
        "started": "2026-12-14T03:00:00Z",
        "released_at": "2026-12-14T03:59:59Z",
        "blocked": "2026-12-14T04:00:00Z",
        "deadline": "2026-12-14T15:00:00Z",
    }
    write(root / "STOP", {"proof": "readback"})
    intent = write(
        archive / "intent.json", {"backup": {"proof": "readback"}, "receipt": row}
    )
    row.update(intent=intent, delivered=1)
    write(
        archive / "watch-closed.json",
        {"run": row["run"], "delivered": 1, "closed": True, "next": None},
    )
    write(root / "failed.json", row)
    write(tmp_path / ("withheld-" + row["run"] + ".json"), row)
    return row


def test_failure_survives_new_packet_and_missing_copies(tmp_path, failed):
    rows = from_pool(tmp_path)
    assert rows == [failed]
    on_rig(tmp_path, rows)
    held = exclusions(rows, set())
    assert held == set(failed["reserved_ids"])
    with pytest.raises(Blocked):
        exclusions(rows, held)
    with pytest.raises(Blocked):
        exclusions(rows * 2, set())
    with pytest.raises(Blocked):
        on_rig(tmp_path, [])
    with pytest.raises(Blocked):
        check_selection({"recordings": [{"id": next(iter(held))}]}, None, held)
    replace(
        tmp_path / ("V4-RUN-" + failed["run"]) / "failed.json", dict(failed, clips=73)
    )
    with pytest.raises(Blocked):
        on_rig(tmp_path, rows)


def test_reviewed_pair_checks_original_deadline_and_ceiling(failed):
    spec = {
        "run": "c" * 32,
        "failures": [failed],
        "validation_after": failed["run"],
        "cycles": [{"limit": 73, "tranche": "round4" + c + "-20261214"} for c in "ij"],
        "hours": 7,
        "prepared": "2026-12-14T05:00:00Z",
        "launch_before": "2026-12-14T06:00:00Z",
        "finish_by": "2026-12-14T13:00:00Z",
    }
    assert validation(spec) == PAIR
    for updates in (
        {"hours": 8},
        {"validation_after": "d" * 32},
        {"run": failed["run"]},
        {"finish_by": "2026-12-14T16:00:00Z"},
        {"failures": []},
        {"cycles": spec["cycles"][:1]},
        {"cycles": [dict(c, limit=74) for c in spec["cycles"]]},
    ):
        with pytest.raises(Blocked):
            validation(dict(spec, **updates))
    for cell in PAIR:
        fields = {"park": cell[0], "skateboard": cell[1]}
        m = {
            "quotas": [dict(fields, clips=73)],
            "recordings": [dict(fields, id=str(n)) for n in range(3)],
        }
        check_selection(m, cell, set())
        m["recordings"].append(dict(fields, id="4"))
        with pytest.raises(Blocked):
            check_selection(m, cell, set())


def test_effective_rate_counts_failed_work_and_does_not_double_charge(failed):
    rows = [
        {
            "started": "2026-12-14T01:00:00Z",
            "released": "2026-12-14T02:00:00Z",
            "clips": 100,
        }
    ]
    time = "2026-12-14T06:00:00Z"
    value = effective(rows, [failed], "2026-12-14T05:00:00Z", time, total=400)
    assert value["service_hours"] == 3 and value["failed_seconds"] == 3600
    assert value["remaining_hours_at_rate"] == 9 and value["released_per_hour"] == 33.33
    assert (
        effective(rows, [failed], None, time, total=400, blocked=True)[
            "remaining_hours_at_rate"
        ]
        is None
    )
    with pytest.raises(Blocked):
        effective(rows, [failed, failed], None, time, total=400)


@pytest.fixture
def remaining_spec(failed):
    plans = {f"recursive-v2-3m155-10002{i}": str(i) * 64 for i in range(3)}
    stop = dict(
        failed,
        run="c" * 32,
        remaining_plans=plans,
        reason="timing-withheld",
        gameplay=3,
        recorders=3,
        mode="reclaim",
        validation_after=failed["run"],
        reserved_ids=[f"recursive-v2-3m155-10001{i}" for i in range(3)],
        started="2026-12-14T04:15:00Z",
        blocked="2026-12-14T05:00:00Z",
        released_at="2026-12-14T04:59:59Z",
        deadline="2026-12-14T11:15:00Z",
    )
    cell = PAIR[1]
    fields = {"park": cell[0], "skateboard": cell[1]}
    preview = {
        "quotas": [dict(fields, clips=73)],
        "recordings": [dict(fields, id=rid) for rid in plans],
    }
    spec = {
        "run": "d" * 32,
        "failures": [stop, failed],
        "validation_after": stop["run"],
        "cycles": [{"limit": 73, "tranche": failed["tranche"]}],
        "hours": 5,
        "prepared": "2026-12-14T05:20:00Z",
        "launch_before": "2026-12-14T06:15:00Z",
        "finish_by": stop["deadline"],
        "reclamation": "reclaim",
        "preview": preview,
        "indexes": {k + ".json": v for k, v in plans.items()},
    }
    return spec


def test_only_the_pinned_unspent_cell_can_follow_a_fully_withheld_block(
    failed, remaining_spec
):
    spec = remaining_spec
    stop = spec["failures"][0]
    preview = spec["preview"]
    plans = stop["remaining_plans"]
    cell = PAIR[1]
    fields = {"park": cell[0], "skateboard": cell[1]}
    assert len(exclusions(spec["failures"], set())) == 6
    assert validation(spec) == (cell,)
    for changed in (
        {"indexes": {}},
        {"hours": 6},
        {"finish_by": "2026-12-14T11:15:01Z"},
        {"validation_after": failed["run"], "cycles": spec["cycles"] * 2},
        {"failures": [stop]},
        {"failures": [failed, dict(stop, recorders=2)]},
        {"preview": dict(preview, recordings=preview["recordings"][:2])},
        {"preview": dict(preview, quotas=[dict(fields, clips=74)])},
        {
            "preview": dict(
                preview, recordings=[dict(fields, id=k, park=PAIR[0][0]) for k in plans]
            )
        },
        {"reclamation": "retain"},
        {"cycles": spec["cycles"] * 2},
        {
            "failures": [
                failed,
                dict(stop, remaining_plans={stop["reserved_ids"][0]: "0" * 64}),
            ]
        },
    ):
        with pytest.raises(Blocked):
            validation(dict(spec, **changed))


def test_terminal_validation_reserves_every_plan_without_authorizing_another(
    remaining_spec,
):
    from types import SimpleNamespace

    from v4_exclusions import validation_cells
    from v4_failed import remaining_validation

    spec = remaining_spec
    first, opening = spec["failures"]
    pins = first["remaining_plans"]
    ids = sorted(pins)
    cycle = SimpleNamespace(index=0, spec=spec, item=spec["cycles"][0])
    result = remaining_validation(cycle, {"plans": pins}, ids, {})
    assert result == {
        "validation_after": first["run"],
        "spent_plans": pins,
        "mode": "reclaim",
    }
    with pytest.raises(Blocked, match="entire remaining allocation"):
        remaining_validation(cycle, {"plans": dict(pins, extra="1" * 64)}, ids, {})
    last = {k: v for k, v in first.items() if k != "remaining_plans"}
    last.update(
        result,
        run=spec["run"],
        reserved_ids=ids,
        started="2026-12-14T05:25:00Z",
        blocked="2026-12-14T06:30:00Z",
        released_at="2026-12-14T06:29:58Z",
        deadline="2026-12-14T10:25:00Z",
    )
    all_rows = [last, opening, first]
    held = exclusions(all_rows, set())
    assert len(held) == 9 and held.issuperset(ids)
    for row in all_rows:
        with pytest.raises(Blocked):
            validation_cells(all_rows, row["run"])
    for change in (
        {"spent_plans": dict(pins, extra="0" * 64)},
        {"spent_plans": {**pins, ids[-1]: "e" * 64}},
        {"reserved_ids": ids[1:] + ["recursive-v2-3m155-200000"]},
        {"remaining_plans": pins},
        {"mode": "retain"},
        {"deadline": "2026-12-14T11:16:00Z"},
        {"validation_after": opening["run"]},
        {"validation_after": "e" * 32},
    ):
        with pytest.raises(Blocked):
            exclusions([opening, first, dict(last, **change)], set())
    with pytest.raises(Blocked):
        exclusions([last, opening], set())
    with pytest.raises(Blocked):
        exclusions(all_rows, {ids[0]})


def test_effective_range_preserves_all_failure_samples_and_open_time(failed):
    from v4_eta import service_range
    from v4_runtime import encode

    sample = ((3600, 100), (3600, 0))
    before = service_range(sample, 0, 300)
    later = service_range(sample, 3600, 300)
    assert before["remaining_hours"] == [3, 6, None]
    assert later["remaining_hours"] == [4.5, 9, None]
    assert before["no_release"] == later["no_release"] > 100
    assert before["samples"] == 1000 and before["attempts"] == 2
    assert b"null" in encode(later)
    assert service_range(sample, 0, 0)["remaining_hours"] == [0, 0, 0]
    rows = [
        {
            "started": "2026-12-14T01:00:00Z",
            "released": "2026-12-14T02:00:00Z",
            "clips": 100,
        }
    ]
    args = (rows, [failed], "2026-12-14T05:00:00Z", "2026-12-14T06:00:00Z")
    assert effective(*args, total=400)["variability"] == later
    assert effective(*args, total=400, blocked=True)["variability"] is None
