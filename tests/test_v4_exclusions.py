"""A reviewed new run cannot accidentally resume a failed one."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from v4_eta import effective, forecast, service_observations, service_range
from v4_exclusions import (
    PAIR,
    check_selection,
    exclusions,
    from_pool,
    on_rig,
    validation,
    validation_cells,
)
from v4_runtime import Blocked, encode, replace, write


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


def test_rolling_pair_is_fresh_bounded_and_cannot_resume_an_old_validation(failed):
    cell = dict(park=PAIR[0][0], skateboard=PAIR[0][1])
    spec = dict(
        run="c" * 32, rolling_pair=True, failures=[failed], reclamation="reclaim",
        cycles=[dict(limit=73, tranche="round4" + c + "-20261214") for c in "ij"],
        hours=4, prepared="2026-12-14T05:00:00Z", launch_before="2026-12-14T06:00:00Z",
        preview=dict(
            quotas=[dict(cell, clips=73)],
            recordings=[dict(cell, id=f"recursive-v2-3m155-10001{i}") for i in range(3)],
        ),
    )
    assert validation(spec) == PAIR
    for change in (
        dict(rolling_pair=1), dict(hours=5), dict(hours=0), dict(previous_setup={}),
        dict(validation_after=failed["run"]), dict(finish_by=failed["deadline"]),
        dict(run=failed["run"]), dict(failures=[]), dict(reclamation="retain"),
        dict(prepared=failed["started"]), dict(cycles=spec["cycles"][:1]),
        dict(cycles=[dict(limit=73), dict(limit=74)]),
    ):
        with pytest.raises(Blocked):
            validation(dict(spec, **change))
    spec["preview"]["recordings"][0]["id"] = failed["reserved_ids"][0]
    with pytest.raises(Blocked, match="failed recording"):
        validation(spec)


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
def h_release():
    return {
        "tranche": "round4h-20261213",
        "started": "2026-12-13T05:09:07.998822+00:00",
        "released": "2026-12-14T02:51:29.684183+00:00",
        "seconds": 78141.685361,
        "storage_seconds": 4749.253862,
        "clips": 146,
        "trainable": 146,
        "clips_per_hour": 6.73,
    }


def test_h_pause_changes_current_service_only(h_release):
    rows = [h_release]
    original = encode(rows)
    now = h_release["released"]
    raw = forecast(rows, [146], total=292, now=now)
    charged = service_observations(rows)
    assert charged == [dict(h_release, seconds=8207.075453, clips_per_hour=64.04)]
    assert service_observations(charged) == charged
    assert forecast(charged, [146], total=292, now=now)["target"]["seconds"] == 8207.1
    report = effective(rows, [], None, now, total=292)
    assert report["excluded_pause_seconds"] == 69934.609908
    assert report["unadjusted_service_hours"] == 21.706
    assert report["service_hours"] == 2.28
    assert report["remaining_hours_at_goal"] == 0.99
    assert report["pace"]["over_budget_seconds"] == round(
        8207.075453 - 146 * 3600 / 147, 3
    )
    assert report["remaining_hours_at_rate"] == 2.28
    assert report["variability"]["remaining_hours"] == [2.28] * 3
    assert encode(rows) == original
    assert raw == forecast(rows, [146], total=292, now=now)
    assert raw["target"]["seconds"] == 78141.7


@pytest.mark.parametrize("adjust,seconds", [(False, 78141.69), (True, 8207.08)])
def test_h_pricing_agrees_at_launch_live_and_replay(
    h_release, adjust, seconds, monkeypatch, tmp_path
):
    import v4_projection
    import v4_runner

    now = h_release["released"]
    spec = dict(run="run", cycles=[dict(limit=146)], fixed_storage=True)
    start = dict(token=now, target=146, fixed_storage=True)
    if adjust:
        spec["exclude_h_pause"] = start["exclude_h_pause"] = True
    runner = object.__new__(v4_runner.Runner)
    runner.observed, runner.spec, runner.index = [h_release], spec, 0
    runner.opened = runner.incident = runner.deadline = None
    runner.cycle = SimpleNamespace(directory=tmp_path / "cycle", slug="round4i")
    monkeypatch.setattr(v4_runner, "utc", lambda: now)
    launch = v4_projection.launch_estimate(spec, [h_release], now, None)
    current = runner.eta()
    assert current["campaign"] == launch["ceiling"]
    assert current["closure"] == launch["archive"]
    assert current["closure"]["seconds"] == [seconds] * 3
    assert current["campaign"]["seconds"] == round(seconds, 1)

    monkeypatch.setattr(v4_projection, "observation", lambda r: r)
    write(tmp_path / "round4i-started.json", start)
    later = dict(
        h_release, started=now, released="2026-12-15T03:00:00Z", tranche="round4i"
    )
    replay = v4_projection.replay([h_release, later], tmp_path, 1000)
    assert replay["comparisons"][0]["closure"]["seconds"] == [seconds] * 3
    assert h_release["seconds"] == 78141.685361


def test_h_pause_keeps_failed_and_open_work_and_checks_overlap(h_release, failed):
    start, now = "2026-12-14T05:00:00Z", "2026-12-14T06:00:00Z"
    args = ([h_release], [failed], start, now)
    report = effective(*args, total=292)
    assert report["service_hours"] == 4.28 and report["failed_seconds"] == 3600
    sample = ((8207.075453, 146), (3600, 0))
    assert report["variability"] == service_range(sample, 3600, 146)
    held = effective(*args, total=292, blocked=True)
    assert held["service_hours"] == 4.28
    assert held["remaining_hours_at_rate"] is held["variability"] is None
    overlap = dict(
        failed, started="2026-12-13T16:00:00Z", blocked="2026-12-13T17:00:00Z"
    )
    with pytest.raises(Blocked, match="overlapping"):
        effective([h_release], [overlap], None, now, total=292)


@pytest.mark.parametrize(
    "change",
    [
        {"tranche": "round4g-20261213"},
        {"started": "2026-12-13T05:09:07.998823Z"},
        {"released": "2026-12-14T02:51:29.684182Z"},
    ],
)
def test_other_releases_keep_the_full_charge(h_release, change):
    rows = [dict(h_release, **change)]
    assert service_observations(rows) == rows
    report = effective(rows, [], None, h_release["released"], total=292)
    assert report["excluded_pause_seconds"] == 0
    assert report["service_hours"] == report["unadjusted_service_hours"] == 21.706
    assert report["variability"]["remaining_hours"] == [21.71] * 3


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


def deck_child(parent, plans, **changes):
    """A rejected validation deck, started inside its parent's approval."""
    row = {
        k: v
        for k, v in parent.items()
        if k not in ("remaining_plans", "spent_plans", "validation_after", "mode")
    }
    row.update(
        run="e" * 32,
        reason="deck-rejected",
        gameplay=0,
        recorders=1,
        reserved_ids=sorted(plans),
        validation_after=parent["run"],
        spent_plans=plans,
        mode="reclaim",
        started="2026-12-14T05:25:00Z",
        released_at="2026-12-14T06:29:58Z",
        blocked="2026-12-14T06:30:00Z",
        deadline="2026-12-14T10:25:00Z",
    )
    return dict(row, **changes)


PARIS = {f"recursive-v2-3m155-10003{i}": str(i) * 64 for i in range(3)}


def test_opening_deck_rejection_closes_the_parent_and_the_unused_cell(
    failed, remaining_spec
):
    child = deck_child(failed, PARIS)
    for rows in ([failed, child], [child, failed]):
        assert len(exclusions(rows, set())) == 6
        for row in rows:
            with pytest.raises(Blocked, match="already consumed"):
                validation_cells(rows, row["run"])
    # The unused Newark schedules stay ordinary stock. They are not spendable
    # through either reference.
    timing = remaining_spec["failures"][0]
    later = {
        "started": "2026-12-14T06:40:00Z",
        "released_at": "2026-12-14T07:29:59Z",
        "blocked": "2026-12-14T07:30:00Z",
        "deadline": "2026-12-14T10:00:00Z",
    }
    for ref in (child["run"], failed["run"]):
        final = dict(timing, **later, validation_after=ref)
        with pytest.raises(Blocked, match="unbound or repeated"):
            exclusions([failed, child, final], set())
        spec = dict(
            remaining_spec, failures=[failed, child], validation_after=ref, run="9" * 32
        )
        with pytest.raises(Blocked):
            validation(spec)


@pytest.mark.parametrize(
    "change",
    [
        {"validation_after": None},
        {"validation_after": "a" * 31},
        {"validation_after": ["a" * 32]},
        {"validation_after": "f" * 32},
        {"validation_after": "e" * 32},
        {"spent_plans": None},
        {"spent_plans": {}},
        {"spent_plans": sorted(PARIS)},
        {"spent_plans": dict(list(PARIS.items())[:2])},
        {"spent_plans": dict(PARIS, extra="1" * 64)},
        {"spent_plans": dict.fromkeys(PARIS, "short")},
        {"spent_plans": dict.fromkeys(PARIS, 7)},
        {"remaining_plans": PARIS},
        {"mode": "other"},
        {"gameplay": 1},
        {"recorders": 3},
        {"tranche": "round4j-20261214"},
        {"started": "2026-12-14T03:59:59Z"},
        {"deadline": "2026-12-14T15:00:01Z"},
        {"deadline": "2026-12-14T13:25:01Z"},
        *({"drop": key} for key in ("validation_after", "spent_plans", "mode")),
    ],
)
def test_malformed_deck_provenance_blocks_the_whole_ledger(failed, change):
    child = deck_child(failed, PARIS, **change)
    child.pop(child.pop("drop", None), None)
    with pytest.raises(Blocked):
        exclusions([failed, child], set())


def test_only_one_child_can_consume_a_parent(failed):
    child = deck_child(failed, PARIS)
    plans = {f"recursive-v2-3m155-10004{i}": str(i) * 64 for i in range(3)}
    again = deck_child(failed, plans, run="f" * 32)
    with pytest.raises(Blocked, match="unbound or repeated"):
        exclusions([failed, child, again], set())
    # A closed child cannot start a chain of its own.
    nested = deck_child(
        child,
        plans,
        run="f" * 32,
        started="2026-12-14T06:40:00Z",
        blocked="2026-12-14T07:30:00Z",
        released_at="2026-12-14T07:29:59Z",
        deadline="2026-12-14T10:00:00Z",
    )
    with pytest.raises(Blocked, match="unbound or repeated"):
        exclusions([failed, child, nested], set())


def test_missing_provenance_cannot_reopen_the_parent_or_pose_as_an_opening(failed):
    child = deck_child(failed, PARIS)
    for key in ("validation_after", "spent_plans", "mode"):
        del child[key]
    for rows in ([failed, child], [child, failed]):
        # The IDs remain excluded, but neither row can authorize another run.
        assert len(exclusions(rows, set())) == 6
        for row in rows:
            with pytest.raises(Blocked, match="unrecorded validation"):
                validation_cells(rows, row["run"])
    # This run outlives the original cutoff, so it cannot be that validation.
    separate = dict(child, deadline="2026-12-14T15:00:01Z")
    for row in (failed, separate):
        assert validation_cells([failed, separate], row["run"]) == PAIR


def test_final_deck_rejection_must_consume_the_exact_remainder(failed, remaining_spec):
    first = remaining_spec["failures"][0]
    pins = first["remaining_plans"]
    ids = sorted(pins)
    last = deck_child(first, pins)
    rows = [last, failed, first]
    assert len(exclusions(rows, set())) == 9
    for row in rows:
        with pytest.raises(Blocked, match="already consumed"):
            validation_cells(rows, row["run"])
    other = {**dict(list(pins.items())[:2]), "recursive-v2-3m155-200000": "a" * 64}
    for change in (
        {"spent_plans": {**pins, ids[-1]: "e" * 64}},
        {"spent_plans": other, "reserved_ids": sorted(other)},
        {"spent_plans": PARIS, "reserved_ids": sorted(PARIS)},
        {"mode": "retain"},
        {"validation_after": failed["run"]},
        {"deadline": "2026-12-14T11:15:01Z"},
    ):
        with pytest.raises(Blocked):
            exclusions([failed, first, dict(last, **change)], set())
    # Dropping provenance cannot disguise consumption of a pinned remainder.
    bare = {
        k: v
        for k, v in last.items()
        if k not in ("validation_after", "spent_plans", "mode")
    }
    with pytest.raises(Blocked):
        exclusions([failed, first, bare], set())


@pytest.fixture
def stopped_deck(tmp_path, failed, remaining_spec, monkeypatch):
    """Build a third-schedule deck stop for an ordinary or a validation packet."""
    import supervise_recursive_bulk as bulk
    import v4_failed
    from v4_device import withheld
    from v4_predispatch import STOPPED

    monkeypatch.setattr(bulk, "restore_verified", lambda *a: "restored")
    monkeypatch.setattr(withheld, "disarmed", lambda *a: None)
    monkeypatch.setattr(withheld, "reference", lambda c: "calibrations")
    monkeypatch.setattr(v4_failed, "released", lambda *a: "2026-12-14T06:29:58Z")
    monkeypatch.setattr(v4_failed, "rejected", lambda p: {"frames": 2})
    monkeypatch.setattr(v4_failed, "timing", lambda *a: {"attempts": [{}] * 3})

    def make(kind):
        first = remaining_spec["failures"][0]
        spec = {k: v for k, v in remaining_spec.items() if k != "validation_after"}
        spec.update(run="e" * 32, commit="1" * 40)
        pins = first["remaining_plans"] if kind == "remainder" else PARIS
        if kind == "remainder":
            spec["validation_after"] = first["run"]
        else:
            spec["failures"] = [failed] if kind == "opening" else []
            cell = dict(zip(("park", "skateboard"), PAIR[0], strict=True))
            spec["preview"] = {
                "quotas": [dict(cell, clips=73)],
                "recordings": [dict(cell, id=rid) for rid in PARIS],
            }
        if kind == "opening":
            spec.update(validation_after=failed["run"], cycles=spec["cycles"] * 2)
        ids = sorted(pins)
        folder = tmp_path / kind
        phase, root = folder / "phase", folder / "collector"
        cap, desk = root / "captures", root / "controller"
        txn = root / "batch-01/restore-transaction"
        for path in (
            *(cap / rid / "retry-recovery" for rid in ids),
            *(phase, desk, root / "plans"),
            *(txn / "tunnel-batch-001", txn / "persistent-label-worker"),
        ):
            path.mkdir(parents=True)
        pins = {
            rid: write(root / "plans" / (rid + ".json"), {"id": rid}) for rid in ids
        }
        for rid in ids:
            write(cap / rid / "plan.json", {"id": rid})
        spec["indexes"] = {rid + ".json": pin for rid, pin in pins.items()}
        if kind == "remainder":
            spec["failures"] = [dict(first, remaining_plans=pins), failed]
        spec["previous_setup"] = {"withheld_ids": ids[:2]}
        key = "8" * 64
        manifest = write(root / "manifest.json", spec["preview"])
        book = {
            "manifest_sha256": manifest,
            "release_commit": spec["commit"],
            "owner": "codex",
            "token": "t",
            "plans": pins,
            "reserved_ids": sorted(exclusions(spec["failures"], set())),
            "withheld": "calibrations",
            "target": 73,
        }
        status = {
            "stage": "verify-stop",
            "status": "blocked",
            "restoration": "restored",
            "wrapper_returncode": 1,
            "progress": None,
        }
        proofs = {
            rid: write(
                cap / rid / "retry-recovery/proof.json",
                {"status": "clean-failed-capture", "recording_uuid": None},
            )
            for rid in ids[:2]
        }
        started = {
            "key": key,
            "run": spec["run"],
            "started": "2026-12-14T05:25:00Z",
            "deadline": "2026-12-14T10:25:00Z",
        }
        slug = spec["cycles"][0]["tranche"]
        files = {
            folder / "started.json": started,
            folder / "state.json": {
                "run": spec["run"],
                "completed": 0,
                "status": "blocked",
                "tranche": slug,
                "incident": "scene",
                "utc": "2026-12-14T06:30:00Z",
            },
            phase / "dispatch.json": {
                "booking": write(desk / "booking.json", book),
                "token": "t",
                "utc": "2026-12-14T05:30:00Z",
            },
            phase / "start.json": {"key": key},
            phase / "gui-exit.json": {"returncode": 0},
            root / "v4-owner.json": "identity",
            desk / "rig-lease.json": {"v4_token": "t"},
            desk / "status.json": status,
            desk / "result.json": {
                "status": status,
                "collector_release_commit": spec["commit"],
                "token": "t",
                "safe_to_release": True,
                "handoff": None,
                "error": "stopped",
            },
            cap / "PAUSE": b"",
            txn / "persistent-label-worker/worker-status.json": {"status": "stopped"},
            txn / "tunnel-batch-001/result.json": {
                "status": "blocked",
                "reason": STOPPED + ids[-1],
                "returncode": 1,
                "attempts": 0,
            },
            cap / "campaign.json": {
                "manifest_sha256": manifest,
                "retry_clean_faults": 3,
                "pending_exports": [],
                "recordings": dict.fromkeys(
                    ids[:2], "failed capture; recovered clean; permanently withheld"
                ),
                "capture_failures": {
                    rid: {"status": "permanently withheld", "proof_sha256": pin}
                    for rid, pin in proofs.items()
                },
            },
        }
        for path, value in files.items():
            write(path, value)
        cycle = SimpleNamespace(
            index=0,
            spec=spec,
            slug=slug,
            item=spec["cycles"][0],
            directory=phase,
            identity="identity",
            owner="codex",
            rig=None,
        )
        return cycle, book, lambda: v4_failed.inspect_stop(cycle, root, folder, key)

    return make


def test_ordinary_deck_receipt_keeps_its_original_fields(stopped_deck, failed):
    from v4_failed import check_receipt

    cycle, _, inspect = stopped_deck("ordinary")
    receipt, _ = inspect()
    assert set(receipt) == set(failed) - {"intent", "delivered"}
    check_receipt(receipt, cycle.spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert validation_cells([final], final["run"]) == PAIR


@pytest.mark.parametrize("kind", ["opening", "remainder"])
def test_preserved_validation_deck_stop_consumes_its_approval(stopped_deck, kind):
    from v4_failed import check_receipt

    cycle, book, inspect = stopped_deck(kind)
    spec = cycle.spec
    assert len(validation(spec)) == (2 if kind == "opening" else 1)
    receipt, _ = inspect()
    assert receipt["reason"] == "deck-rejected"
    assert receipt["validation_after"] == spec["validation_after"]
    assert receipt["spent_plans"] == book["plans"] and receipt["mode"] == "reclaim"
    assert "remaining_plans" not in receipt
    check_receipt(receipt, spec, "8" * 64)
    rows = [*spec["failures"], dict(receipt, intent="7" * 64, delivered=1)]
    exclusions(rows, set())
    for row in rows:
        with pytest.raises(Blocked, match="already consumed"):
            validation_cells(rows, row["run"])
    # A reply that lost or changed its parent never reaches the laptop ledger.
    for change in (
        {"validation_after": None},
        {"validation_after": "0" * 32},
        {"spent_plans": dict.fromkeys(book["plans"], "0" * 64)},
    ):
        with pytest.raises(Blocked, match="wrong failure receipt"):
            check_receipt(dict(receipt, **change), spec, "8" * 64)


@pytest.mark.parametrize("kind", ["opening", "remainder"])
def test_rejected_validation_cannot_claim_other_plans(stopped_deck, kind):
    from v4_failed import rejected_validation

    cycle, book, _ = stopped_deck(kind)
    ids = sorted(book["plans"])
    assert rejected_validation(cycle, book, ids)["spent_plans"] == book["plans"]
    for wrong, reserved in (
        (dict(book, plans={**book["plans"], ids[0]: "0" * 64}), ids),
        (dict(book, plans=dict(list(book["plans"].items())[:2])), ids),
        (dict(book, reserved_ids=ids[:1]), ids),
        (book, ids[:2]),
        (book, ids[::-1]),
    ):
        with pytest.raises(Blocked):
            rejected_validation(cycle, wrong, reserved)
    cycle.index = 1
    with pytest.raises(Blocked, match="reviewed validation block"):
        rejected_validation(cycle, book, ids)


def test_effective_range_preserves_all_failure_samples_and_open_time(failed):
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


def test_first_take_deck_rejection_spends_the_whole_ordinary_block(stopped_deck, tmp_path, monkeypatch):
    import shutil
    import v4_failed
    from v4_failed import check_receipt
    from v4_predispatch import STOPPED

    cycle, book, inspect = stopped_deck("ordinary")
    spec = cycle.spec
    spec.pop("previous_setup")
    root = tmp_path / "ordinary/collector"
    cap, desk, txn = root / "captures", root / "controller", root / "batch-01/restore-transaction"
    ids = [r["id"] for r in spec["preview"]["recordings"]]
    for rid in ids[1:]:
        shutil.rmtree(cap / rid)
    shutil.rmtree(cap / ids[0] / "retry-recovery")
    book = dict(book, withheld=None)
    phase = cycle.directory
    replace(phase / "dispatch.json", dict(booking=replace(desk / "booking.json", book), token="t",
                                         utc="2026-12-14T05:30:00Z"))
    ledger = dict(v4_failed.read(cap / "campaign.json"), recordings={}, capture_failures={})
    replace(cap / "campaign.json", ledger)
    replace(txn / "tunnel-batch-001/result.json", dict(status="blocked", reason=STOPPED + ids[0],
                                                      returncode=1, attempts=0))
    monkeypatch.setattr(v4_failed, "timing", lambda *a, **k: {"attempts": [{}]})
    receipt, _ = inspect()
    assert receipt["reason"] == "deck-rejected" and receipt["recorders"] == 1
    assert receipt["reserved_ids"] == ids and receipt["unrecorded_ids"] == ids[1:]
    assert receipt["spent_plans"] == book["plans"] and receipt["mode"] == spec["reclamation"]
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    for change in (dict(unrecorded_ids=ids), dict(recorders=2), dict(gameplay=1),
                   dict(spent_plans={}), dict(validation_after="d" * 32)):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())
    # A second recorded take is not a first-take rejection.
    (cap / ids[1]).mkdir()
    with pytest.raises(Blocked):
        inspect()


def kept_cycle(stopped_deck, tmp_path, monkeypatch, *, preflight=False):
    """A first cycle that kept one take, left one awaiting admission, then stopped on the third."""
    import json
    import shutil
    import v4_failed
    from v4_predispatch import REFUSAL, STOPPED

    cycle, book, inspect = stopped_deck("ordinary")
    spec = cycle.spec
    spec.pop("previous_setup")
    root = tmp_path / "ordinary/collector"
    cap, desk, txn = root / "captures", root / "controller", root / "batch-01/restore-transaction"
    ids = [r["id"] for r in spec["preview"]["recordings"]]
    kept, waiting, refused = ids
    for rid in ids:
        shutil.rmtree(cap / rid / "retry-recovery")
    book = dict(book, withheld=None)
    replace(cycle.directory / "dispatch.json", dict(booking=replace(desk / "booking.json", book), token="t",
                                                   utc="2026-12-14T05:30:00Z"))
    for rid in (kept, waiting):
        write(cap / rid / "cleanup.json", {"remaining_uuids": []})
    write(cap / kept / "admission.json", {"id": kept, "episodes": [{}] * 73})
    (cap / kept / "admitted-bundle").mkdir()
    write(cap / waiting / "clock-evidence.json", {"status": "passed", "max_time_us": 5000})
    write(cap / waiting / "labels.json", {})
    recordings = {kept: "admitted", waiting: "awaiting ordered independent admission"}
    if preflight:
        # The third take stopped selecting its park: screenshots and logs, no recorder.
        shutil.rmtree(cap / refused)
        (cap / refused / "scene-selection").mkdir(parents=True)
        (cap / refused / "scene-selection/00001-park-card.png").write_bytes(b"png")
        (cap / refused / "connection-1").mkdir()
        (cap / refused / "clock-menu-preflight.bin").write_bytes(b"clock")
        write(cap / refused / "clock-menu-preflight.json", {})
        (cap / refused / "events.jsonl").write_text(
            json.dumps({"event": "stopped", "host_s": 1.0, "error": "True Skate lost foreground"}) + "\n")
        recordings[refused] = REFUSAL
    ledger = dict(v4_failed.read(cap / "campaign.json"), capture_failures={},
                  recordings=recordings, pending_exports=[{"id": waiting}])
    replace(cap / "campaign.json", ledger)
    stopped = dict(status="stopped", reason="physical attempt cap", attempts=1, returncode=0)
    for n in (1, 2):
        (txn / f"tunnel-batch-00{n + 1}").mkdir(exist_ok=True)
    replace(txn / "tunnel-batch-001/result.json", stopped)
    write(txn / "tunnel-batch-002/result.json", stopped)
    write(txn / "tunnel-batch-003/result.json", dict(status="blocked", reason=STOPPED + refused,
                                                     returncode=1, attempts=0))
    monkeypatch.setattr(v4_failed, "timing", lambda *a, **k: {"attempts": [{}]})
    return spec, book, inspect, cap, ids


def test_deck_rejection_after_kept_takes_lists_them_and_spends_the_block(stopped_deck, tmp_path, monkeypatch):
    import v4_failed
    from v4_failed import check_receipt

    spec, book, inspect, cap, ids = kept_cycle(stopped_deck, tmp_path, monkeypatch)
    kept, waiting, refused = ids
    receipt, _ = inspect()
    assert receipt["reason"] == "deck-rejected" and receipt["clips"] == 0
    assert receipt["recorders"] == 3 and receipt["gameplay"] == 2
    assert receipt["kept"] == {kept: {"clips": 73, "admission_sha256": v4_failed.sha(cap / kept / "admission.json")}}
    assert receipt["pending_ids"] == [waiting] and receipt["rejected_id"] == refused
    assert receipt["unrecorded_ids"] == [] and receipt["spent_plans"] == book["plans"]
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    for change in (dict(kept={}), dict(pending_ids=[]), dict(recorders=1), dict(gameplay=3),
                   dict(rejected_id=kept), dict(spent_plans={})):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())
    # A refused take must be the last physical attempt, and a kept take needs its admission.
    (cap / kept / "admission.json").unlink()
    with pytest.raises(Blocked):
        inspect()


def test_park_selection_stop_after_kept_takes_lists_them_and_spends_the_block(stopped_deck, tmp_path, monkeypatch):
    import v4_failed
    from v4_failed import check_receipt

    spec, book, inspect, cap, ids = kept_cycle(stopped_deck, tmp_path, monkeypatch, preflight=True)
    kept, waiting, stopped = ids
    receipt, proof = inspect()
    assert receipt["reason"] == "preflight-stopped" and receipt["clips"] == 0
    # The stopped take never started a recorder.
    assert receipt["recorders"] == 2 and receipt["gameplay"] == 2
    assert list(receipt["kept"]) == [kept] and receipt["pending_ids"] == [waiting]
    assert receipt["stopped_id"] == stopped and "rejected_id" not in receipt
    assert proof["rejection"]["error"] == "True Skate lost foreground"
    assert receipt["pending_clock"] == {waiting: "passed"}
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    for change in (dict(recorders=3), dict(gameplay=1), dict(stopped_id=kept), dict(reason="deck-rejected"),
                   dict(rejected_id=stopped)):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())
    # A waiting take withheld by display timing has no labels and is still kept.
    replace(cap / waiting / "clock-evidence.json", {"status": "withheld", "max_time_us": 5000})
    (cap / waiting / "labels.json").unlink()
    assert inspect()[0]["pending_clock"] == {waiting: "withheld"}
    write(cap / waiting / "labels.json", {})
    with pytest.raises(Blocked):
        inspect()
    (cap / waiting / "labels.json").unlink()
    # Any recorder trace or a second event refuses the route.
    write(cap / stopped / "start-intent.json", {})
    with pytest.raises(Blocked):
        inspect()
    (cap / stopped / "start-intent.json").unlink()
    with (cap / stopped / "events.jsonl").open("a") as f:
        f.write('{"event": "recording-started"}\n')
    with pytest.raises(Blocked):
        inspect()


def test_foreground_timeout_after_kept_takes_closes_a_later_ordinary_cycle(stopped_deck, tmp_path, monkeypatch):
    """Cycle M of run 15a9f326: two admitted takes, one awaiting admission, then a
    foreground read went unanswered mid-playback and the next batch refused to record."""
    import shutil
    import v4_failed
    import v4_guard_stop
    from v4_failed import check_receipt
    from v4_predispatch import STOPPED

    spec, book, inspect, cap, ids = kept_cycle(stopped_deck, tmp_path, monkeypatch)
    kept, waiting, timed_out = ids
    root = tmp_path / "ordinary/collector"
    txn = root / "batch-01/restore-transaction"
    folder, phase = tmp_path / "ordinary", tmp_path / "ordinary/phase"
    shutil.rmtree(cap / timed_out)
    (cap / timed_out).mkdir()
    write(cap / timed_out / "plan.json", {"id": timed_out})
    write(cap / timed_out / "stop.json", {"uuid": "U", "confirmed": True})
    write(cap / timed_out / "recording.json", {"uuid": "U"})
    write(cap / timed_out / "cleanup.json", {"remaining_uuids": [], "after": 0})
    (cap / timed_out / "events.jsonl").write_text("{}\n")
    monkeypatch.setattr(v4_guard_stop, "timeout", lambda take: take.name == timed_out)
    monkeypatch.setattr(v4_failed, "timeout_trace", lambda take: {"uuid": "U", "frames": "5240"})
    (txn / "tunnel-batch-003/capture-ahead").mkdir()
    write(txn / "tunnel-batch-003/capture-ahead/supervisor.json",
          {"status": "blocked", "reason": STOPPED + timed_out})
    # The second cycle of a two-cycle packet, booked from the packet's plans.
    spec["cycles"] = [spec["cycles"][0], dict(spec["cycles"][0], tranche="round4m-20261216")]
    preview = spec["preview"]
    spec["preview"] = dict(preview, recordings=[dict(r, id="recursive-3m155-1") for r in preview["recordings"]])
    state = dict(v4_failed.read(folder / "state.json"), completed=1, tranche="round4m-20261216")
    replace(folder / "state.json", state)
    replace(phase / "start.json", {"key": "8" * 64, "utc": "2026-12-14T05:40:00Z"})
    seen = {}
    monkeypatch.setattr(v4_failed, "timing", lambda *a, **k: seen.update(opened=a[2], **k) or {"attempts": [{}]})
    cycle = inspect.__closure__  # the fixture's cycle is reached through its lambda
    c = next(x.cell_contents for x in cycle if isinstance(x.cell_contents, SimpleNamespace))
    c.index, c.slug = 1, "round4m-20261216"
    receipt, proof = inspect()
    assert receipt["reason"] == "guard-timeout" and receipt["clips"] == 0
    assert receipt["guard_id"] == timed_out and "rejected_id" not in receipt
    # The timed-out take recorded and played; its movie is withheld.
    assert receipt["recorders"] == 3 and receipt["gameplay"] == 3
    assert list(receipt["kept"]) == [kept] and receipt["pending_ids"] == [waiting]
    assert receipt["started"] == seen["opened"] == "2026-12-14T05:40:00Z" and seen["cycle"] is c
    assert proof["rejection"] == {"frames": 5240, "uuid": "U", "error": "guard-read-timeout"}
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    for change in (dict(gameplay=2), dict(recorders=2), dict(guard_id=kept),
                   dict(reason="deck-rejected"), dict(rejected_id=timed_out)):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())
    # A movie left on the phone, or a take that was admitted, refuses the route.
    replace(cap / timed_out / "cleanup.json", {"remaining_uuids": ["U"], "after": 1})
    with pytest.raises(Blocked):
        inspect()
    replace(cap / timed_out / "cleanup.json", {"remaining_uuids": [], "after": 0})
    write(cap / timed_out / "admission.json", {})
    with pytest.raises(Blocked):
        inspect()
    (cap / timed_out / "admission.json").unlink()
    # A ledger that forgets a recorded take refuses the route.
    ledger = v4_failed.read(cap / "campaign.json")
    replace(cap / "campaign.json", dict(ledger, recordings={waiting: ledger["recordings"][waiting]}))
    with pytest.raises(Blocked):
        inspect()
    # Run c12b4927 cycle P: its only earlier take still awaited admission. It
    # keeps its verified movie; nothing is admitted and every plan stays spent.
    shutil.rmtree(cap / kept)
    shutil.rmtree(txn / "tunnel-batch-003")
    replace(txn / "tunnel-batch-002/result.json", dict(status="blocked", reason=STOPPED + timed_out,
                                                     returncode=1, attempts=0))
    (txn / "tunnel-batch-002/capture-ahead").mkdir()
    write(txn / "tunnel-batch-002/capture-ahead/supervisor.json",
          {"status": "blocked", "reason": STOPPED + timed_out})
    receipt, proof = inspect()
    assert receipt["reason"] == "guard-timeout" and receipt["kept"] == {}
    assert receipt["pending_ids"] == [waiting] and receipt["unrecorded_ids"] == [kept]
    assert receipt["recorders"] == receipt["gameplay"] == 2
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    with pytest.raises(Blocked):
        exclusions([dict(final, pending_ids=[], unrecorded_ids=[kept, waiting])], set())
    # Its link dropped with the read, so the operator exported and deleted the movie.
    import json
    monkeypatch.setattr(v4_guard_stop, "timeout", lambda take: False)
    (cap / timed_out / "cleanup.json").unlink()
    (cap / timed_out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in (
        {"event": "player-started", "host_s": 1.0},
        {"event": "motion-guard-stopped", "host_s": 2.0, "reason": "guard-read-timeout"},
        {"event": "cleanup-failed", "host_s": 3.0, "stage": "native export and validation"},
        {"event": "stopped", "host_s": 4.0, "error": "lost helper foreground"})))
    (cap / timed_out / v4_failed.RECOVERED).mkdir()
    write(cap / timed_out / v4_failed.RECOVERED / "cleanup.json",
          {"asked": 1, "after": 0, "remaining_uuids": []})
    receipt, proof = inspect()
    assert receipt["guard_id"] == timed_out and proof["rejection"]["export"] == "operator"
    replace(cap / timed_out / v4_failed.RECOVERED / "cleanup.json",
          {"asked": 1, "after": 1, "remaining_uuids": ["U"]})
    with pytest.raises(Blocked):
        inspect()


def test_park_selection_stop_closes_a_later_ordinary_cycle(stopped_deck, tmp_path, monkeypatch):
    """Run df06591c: cycle Y (the fourth) finished one take, then the next take's
    scene check stopped before any recorder. A later cycle books from the packet's
    plans, so its receipt spends exactly the plans it booked."""
    from types import SimpleNamespace
    import v4_failed
    from v4_failed import PREFLIGHT, check_receipt

    spec, book, inspect, cap, ids = kept_cycle(stopped_deck, tmp_path, monkeypatch, preflight=True)
    kept, waiting, stopped = ids
    folder, phase = tmp_path / "ordinary", tmp_path / "ordinary/phase"
    state = v4_failed.read(folder / "state.json")
    c = next(x.cell_contents for x in inspect.__closure__ if isinstance(x.cell_contents, SimpleNamespace))
    spec["cycles"] = [spec["cycles"][0], dict(spec["cycles"][0], tranche="round4m-20261216")]
    spec["preview"] = dict(spec["preview"], recordings=[
        dict(r, id="recursive-3m155-1") for r in spec["preview"]["recordings"]])
    state.update(completed=1, tranche="round4m-20261216")
    c.index, c.slug = 1, "round4m-20261216"
    replace(phase / "start.json", {"key": "8" * 64, "utc": "2026-12-14T05:40:00Z"})
    replace(folder / "state.json", state)
    receipt, _ = inspect()
    assert receipt["reason"] == PREFLIGHT and receipt["stopped_id"] == stopped
    assert receipt["started"] == "2026-12-14T05:40:00Z" and receipt["spent_plans"] == book["plans"]
    check_receipt(receipt, spec, "8" * 64)
    # Any other plan set, or a reason no later route covers, is refused.
    for change in (dict(spent_plans={}), dict(reason="deck-rejected"),
                   dict(reserved_ids=receipt["reserved_ids"][:-1])):
        with pytest.raises(Blocked, match="wrong failure receipt"):
            check_receipt(dict(receipt, **change), spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)


def test_park_selection_stop_after_a_timing_withheld_take(stopped_deck, tmp_path, monkeypatch):
    """Run 6dbe85b5: one take withheld by display timing, later takes kept, then a
    take stopped selecting its park. The withheld take is listed and its plan spent."""
    import v4_failed
    from v4_failed import TIMING, check_receipt

    spec, book, inspect, cap, ids = kept_cycle(stopped_deck, tmp_path, monkeypatch, preflight=True)
    kept, timed, stopped = ids
    ledger = v4_failed.read(cap / "campaign.json")
    replace(cap / "campaign.json", dict(ledger, pending_exports=[],
                                        recordings=dict(ledger["recordings"], **{timed: TIMING})))
    replace(cap / timed / "clock-evidence.json", {"status": "withheld", "max_time_us": 5000})
    (cap / timed / "labels.json").unlink()
    receipt, _ = inspect()
    assert receipt["reason"] == "preflight-stopped" and receipt["clips"] == 0
    assert receipt["timing_withheld_ids"] == [timed] and receipt["pending_ids"] == []
    assert list(receipt["kept"]) == [kept] and receipt["stopped_id"] == stopped
    assert receipt["recorders"] == receipt["gameplay"] == 2
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    for change in (dict(timing_withheld_ids=[]), dict(recorders=1), dict(gameplay=1)):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())
    # A withheld take with labels, or one still on the phone, refuses the route.
    write(cap / timed / "labels.json", {})
    with pytest.raises(Blocked):
        inspect()
    (cap / timed / "labels.json").unlink()
    replace(cap / timed / "cleanup.json", {"remaining_uuids": ["U"]})
    with pytest.raises(Blocked):
        inspect()


@pytest.mark.parametrize("later", [False, True])
def test_monitor_stop_between_finished_takes_spends_the_block(stopped_deck, tmp_path, monkeypatch, later):
    """Run c0c2e6ca: the runner stopped on a heartbeat fault after two finished
    takes; the collector restored the phone, then lost its supervisor."""
    import shutil
    from types import SimpleNamespace
    import v4_failed
    from v4_failed import LOST, MONITOR, check_receipt

    spec, book, inspect, cap, ids = kept_cycle(stopped_deck, tmp_path, monkeypatch)
    kept, waiting, unrecorded = ids
    # The runner blocked at 06:30; the lease was released on review afterwards.
    monkeypatch.setattr(v4_failed, "released", lambda *a: "2026-12-14T06:40:00Z")
    root, folder, phase = tmp_path / "ordinary/collector", tmp_path / "ordinary", tmp_path / "ordinary/phase"
    desk, txn = root / "controller", root / "batch-01/restore-transaction"
    shutil.rmtree(cap / unrecorded)
    shutil.rmtree(txn / "tunnel-batch-003")
    status = {"status": "blocked", "stage": "collect", "wrapper_returncode": 1, "restoration": "restored"}
    replace(desk / "status.json", status)
    replace(desk / "result.json", dict(v4_failed.read(desk / "result.json"), status=status,
                                       safe_to_release=False, error=LOST))
    state = dict(v4_failed.read(folder / "state.json"), incident="monitor")
    c = next(x.cell_contents for x in inspect.__closure__ if isinstance(x.cell_contents, SimpleNamespace))
    if later:
        spec["cycles"] = [spec["cycles"][0], dict(spec["cycles"][0], tranche="round4m-20261216")]
        spec["preview"] = dict(spec["preview"], recordings=[
            dict(r, id="recursive-3m155-1") for r in spec["preview"]["recordings"]])
        state.update(completed=1, tranche="round4m-20261216")
        c.index, c.slug = 1, "round4m-20261216"
        replace(phase / "start.json", {"key": "8" * 64, "utc": "2026-12-14T05:40:00Z"})
    replace(folder / "state.json", state)
    stop = lambda: v4_failed.monitor_stop(c, root, folder, "8" * 64)  # noqa: E731
    receipt, proof = stop()
    assert receipt["reason"] == MONITOR and receipt["clips"] == 0
    assert receipt["recorders"] == receipt["gameplay"] == 2
    assert list(receipt["kept"]) == [kept] and receipt["pending_ids"] == [waiting]
    assert receipt["unrecorded_ids"] == [unrecorded] and receipt["spent_plans"] == book["plans"]
    assert receipt["started"] == ("2026-12-14T05:40:00Z" if later else "2026-12-14T05:25:00Z")
    assert proof["rejection"] == {"error": "monitor"}
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    for change in (dict(recorders=1), dict(gameplay=3), dict(unrecorded_ids=[]),
                   dict(stopped_id=kept), dict(reason="deck-rejected"), dict(spent_plans={}),
                   dict(released_at="2026-12-14T06:29:58Z")):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())
    # Any other runner incident, an unfinished batch or an unverified restore refuses it.
    for path, value in (
        (folder / "state.json", dict(state, incident="capture")),
        (desk / "result.json", dict(v4_failed.read(desk / "result.json"), error="Blocked('other')")),
        (txn / "tunnel-batch-002/result.json", dict(status="blocked", reason="x", attempts=0, returncode=1)),
        (txn / "persistent-label-worker/worker-status.json", {"status": "running"}),
    ):
        before = v4_failed.read(path)
        replace(path, value)
        with pytest.raises(Blocked):
            stop()
        replace(path, before)
    stop()


@pytest.mark.parametrize("later", [False, True])
def test_link_stop_between_finished_takes_spends_the_block(stopped_deck, tmp_path, monkeypatch, later):
    """Run 4b4d6d20: after finished takes, the next batch's tunnel was lost and
    its link check gave up before any recorder."""
    import json
    import shutil
    from types import SimpleNamespace
    import v4_failed
    from v4_failed import LINK, LINK_ERROR, LINK_LOG, check_receipt

    spec, book, inspect, cap, ids = kept_cycle(stopped_deck, tmp_path, monkeypatch)
    kept, waiting, unrecorded = ids
    root, folder, phase = tmp_path / "ordinary/collector", tmp_path / "ordinary", tmp_path / "ordinary/phase"
    txn = root / "batch-01/restore-transaction"
    last = txn / "tunnel-batch-003"
    shutil.rmtree(cap / unrecorded)
    (last / "result.json").unlink()
    for name in ("connection/tunnel.log", "connection/wda.log", "connection-2/tunnel.log"):
        (last / name).parent.mkdir(exist_ok=True)
        (last / name).write_text("")
    lost = {"error": "OSError: [Errno 65] No route to host", "utc": "x"}
    write(last / "link-check.json", {"status": "slow", "min_down_mbps": 3.0, "gave_up_after_s": 564.2,
                                      "measurements": [lost, dict(lost, opening=2)]})
    (root / "batch-01/wrapper.log").write_text("Traceback\n" + LINK_LOG + "copy failed: x after 564 s\n")
    state = v4_failed.read(folder / "state.json")
    c = next(x.cell_contents for x in inspect.__closure__ if isinstance(x.cell_contents, SimpleNamespace))
    if later:
        spec["cycles"] = [spec["cycles"][0], dict(spec["cycles"][0], tranche="round4m-20261216")]
        spec["preview"] = dict(spec["preview"], recordings=[
            dict(r, id="recursive-3m155-1") for r in spec["preview"]["recordings"]])
        state.update(completed=1, tranche="round4m-20261216")
        c.index, c.slug = 1, "round4m-20261216"
        replace(phase / "start.json", {"key": "8" * 64, "utc": "2026-12-14T05:40:00Z"})
    replace(folder / "state.json", state)
    worker = txn / "persistent-label-worker/worker-status.json"
    replace(worker, dict(v4_failed.read(worker), processed={kept: "admitted"}))
    receipt, proof = inspect()
    assert receipt["reason"] == LINK and receipt["clips"] == 0
    assert receipt["recorders"] == receipt["gameplay"] == 2
    assert list(receipt["kept"]) == [kept] and receipt["pending_ids"] == [waiting]
    assert receipt["unrecorded_ids"] == [unrecorded] and receipt["spent_plans"] == book["plans"]
    assert not {"rejected_id", "stopped_id", "guard_id"} & set(receipt)
    assert receipt["started"] == ("2026-12-14T05:40:00Z" if later else "2026-12-14T05:25:00Z")
    assert proof["rejection"]["error"] == LINK_ERROR
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    # A plan skipped for a filled park sits among the recorded ones, in booking order.
    skipped = dict(final, reserved_ids=[kept, unrecorded, waiting])
    assert exclusions([skipped], set()) == set(ids)
    with pytest.raises(Blocked):
        exclusions([dict(skipped, reserved_ids=[unrecorded, kept, waiting], unrecorded_ids=[unrecorded, kept],
                         kept={})], set())
    for change in (dict(recorders=1), dict(gameplay=3), dict(unrecorded_ids=[]), dict(kept={}),
                   dict(stopped_id=kept), dict(reason="monitor-stopped"), dict(spent_plans={})):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())
    # A passing copy, a capture command, another error or a recorded third take refuses it.
    for path, value in (
        (last / "link-check.json", {"status": "slow", "min_down_mbps": 3.0, "gave_up_after_s": 1,
                                    "measurements": [{"down_mbps": 5.0}]}),
        (last / "command.json", []),
        (root / "batch-01/wrapper.log", "RuntimeError: deferred physical callback stopped\n"),
        (txn / "tunnel-batch-002/result.json", dict(status="blocked", reason="x", attempts=0, returncode=1)),
    ):
        before = path.read_text() if path.exists() else None
        path.write_text(value if isinstance(value, str) else json.dumps(value))
        with pytest.raises(Blocked):
            inspect()
        path.unlink() if before is None else path.write_text(before)
    (cap / unrecorded).mkdir()
    with pytest.raises((Blocked, FileNotFoundError)):
        inspect()
    (cap / unrecorded).rmdir()
    inspect()
    # The worker admitted the waiting take after the ledger's last update.
    write(cap / waiting / "admission.json", {"id": waiting, "episodes": [{}] * 73})
    with pytest.raises(Blocked):
        inspect()  # a receipt the worker never reported
    replace(worker, dict(v4_failed.read(worker), processed={kept: "admitted", waiting: "admitted"}))
    with pytest.raises(Blocked):
        inspect()  # no admitted bundle
    (cap / waiting / "admitted-bundle").mkdir()
    settled, _ = inspect()
    assert list(settled["kept"]) == [kept, waiting] and settled["pending_ids"] == []
    assert settled["pending_clock"] == {}
    assert exclusions([dict(settled, intent="7" * 64, delivered=1)], set()) == set(ids)
    # Every finished take still reads waiting in the ledger, which records admissions at
    # the next batch; the worker had admitted both, so the cycle still closes.
    ledger_path = cap / "campaign.json"
    ledger = v4_failed.read(ledger_path)
    row = next(r for r in ledger["pending_exports"] if r["id"] == waiting)
    replace(ledger_path, dict(ledger, recordings=dict(ledger["recordings"], **{kept: v4_failed.WAITING}),
                              pending_exports=[dict(row, id=kept), *ledger["pending_exports"]]))
    settled, _ = inspect()
    assert list(settled["kept"]) == [kept, waiting] and settled["pending_ids"] == []
    assert exclusions([dict(settled, intent="7" * 64, delivered=1)], set()) == set(ids)
    # Neither admitted: both stay pending and are withheld, never admitted.
    for x in (kept, waiting):
        (cap / x / "admission.json").unlink()
        shutil.rmtree(cap / x / "admitted-bundle")
    for name in ("clock-evidence.json", "labels.json"):
        if (cap / waiting / name).exists() and not (cap / kept / name).exists():
            shutil.copy(cap / waiting / name, cap / kept / name)
    replace(worker, dict(v4_failed.read(worker), processed={}))
    unsettled, _ = inspect()
    assert unsettled["kept"] == {} and unsettled["pending_ids"] == [kept, waiting]
    assert unsettled["recorders"] == unsettled["gameplay"] == 2
    assert exclusions([dict(unsettled, intent="7" * 64, delivered=1)], set()) == set(ids)


def calibration_cycle(stopped_deck, monkeypatch):
    """Run 4b887fa1, cycle AJ (the fourth): its first take selected the scene and
    finished the opening calibration, then the helper did not return to the
    foreground (a Wi-Fi drop) before any recorder started."""
    import json
    import shutil
    import v4_failed
    from v4_device import withheld
    from v4_predispatch import STOPPED

    cycle, book, inspect = stopped_deck("ordinary")
    spec = cycle.spec
    spec.pop("previous_setup")
    folder = cycle.directory.parent
    root = folder / "collector"
    cap, desk, txn = root / "captures", root / "controller", root / "batch-01/restore-transaction"
    ids = [r["id"] for r in spec["preview"]["recordings"]]
    spec["cycles"] = [spec["cycles"][0], dict(spec["cycles"][0], tranche="round4aj-20261218")]
    spec["preview"] = dict(spec["preview"], recordings=[
        dict(r, id="recursive-3m155-1") for r in spec["preview"]["recordings"]])
    cycle.index, cycle.slug = 1, "round4aj-20261218"
    first = ids[0]
    for rid in ids:
        shutil.rmtree(cap / rid)
    (cap / first / "retry-recovery").mkdir(parents=True)
    write(cap / first / "plan.json", {"id": first})
    (cap / first / "events.jsonl").write_text(
        json.dumps({"event": "stopped", "host_s": 1.0, "error": withheld.ERROR}) + "\n")
    (cap / "offline-label-worker.lock").touch()
    book = dict(book, withheld=None, selector_root=str(root.parent / "qualification"))
    replace(cycle.directory / "dispatch.json", dict(
        booking=replace(desk / "booking.json", book), token="t", utc="2026-12-14T05:45:00Z"))
    replace(cycle.directory / "start.json", {"key": "8" * 64, "utc": "2026-12-14T05:40:00Z"})
    state = v4_failed.read(folder / "state.json")
    state.update(completed=1, tranche=cycle.slug,
                 incident_detail="scene return after calibration")
    replace(folder / "state.json", state)
    local = v4_failed.read(desk / "result.json")
    replace(desk / "result.json", dict(local, error=v4_failed.CALIBRATION_ERROR))
    replace(cap / "campaign.json", dict(v4_failed.read(cap / "campaign.json"),
                                        recordings={}, capture_failures={}))
    replace(txn / "tunnel-batch-001/result.json", dict(
        status="blocked", reason=STOPPED + first, returncode=1, attempts=0))
    checked = []
    monkeypatch.setattr(withheld, "evidence", lambda folder, row, selector: (
        checked.append((folder.name, row["id"])) or ({"recording_uuid": None}, {"x": "y"})))
    monkeypatch.setattr(v4_failed, "timing", lambda *a, **k: {"attempts": [{}]})
    return cycle, book, root, folder, ids, checked


def test_calibration_stop_closes_a_later_cycle_before_any_recorder(stopped_deck, monkeypatch):
    import v4_failed
    from v4_failed import SETUP, calibration_stop, calibration_stopped, check_receipt

    cycle, book, root, folder, ids, checked = calibration_cycle(stopped_deck, monkeypatch)
    cap = root / "captures"
    assert calibration_stopped(root)
    receipt, detail = calibration_stop(cycle, root, folder, "8" * 64)
    assert checked == [(ids[0], ids[0])]
    assert receipt["reason"] == SETUP and receipt["setup"] == "calibration"
    assert receipt["stopped_id"] == ids[0] and receipt["unrecorded_ids"] == ids
    assert receipt["recorders"] == receipt["gameplay"] == receipt["clips"] == 0
    assert receipt["started"] == "2026-12-14T05:40:00Z" and receipt["spent_plans"] == book["plans"]
    assert detail["rejection"]["recording_uuid"] is None
    check_receipt(receipt, cycle.spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    with pytest.raises(Blocked, match="wrong failure receipt"):
        check_receipt(dict(receipt, setup="other", reason="deck-rejected"), cycle.spec, "8" * 64)
    # A recorder lock, a second take, a ledger entry or another error is not this stop.
    for name, undo in (
        ("attachment-transition.lock", lambda p: p.unlink()),
    ):
        (cap / name).touch()
        with pytest.raises(Blocked, match="not a calibration stop"):
            calibration_stop(cycle, root, folder, "8" * 64)
        undo(cap / name)
    ledger = v4_failed.read(cap / "campaign.json")
    replace(cap / "campaign.json", dict(ledger, recordings={ids[0]: "admitted"}))
    assert not calibration_stopped(root)
    with pytest.raises(Blocked, match="not a calibration stop"):
        calibration_stop(cycle, root, folder, "8" * 64)
    replace(cap / "campaign.json", ledger)
    (cap / ids[1]).mkdir()
    assert not calibration_stopped(root)
    (cap / ids[1]).rmdir()
    events = (cap / ids[0] / "events.jsonl").read_text()
    (cap / ids[0] / "events.jsonl").write_text(events.replace("helper did not", "helper did"))
    assert not calibration_stopped(root)
    (cap / ids[0] / "events.jsonl").write_text(events)
    assert calibration_stopped(root)


def test_export_stop_closes_a_later_cycle_after_its_first_take(stopped_deck, tmp_path, monkeypatch):
    """Cycle AM of run 8f194e51: the first take played and exported its verified
    movie, then WDA answered HTTP 400 to the marker export's return to the game."""
    import json
    import shutil
    import supervise_recursive_bulk
    import v4_failed
    from v4_failed import check_receipt
    from v4_predispatch import STOPPED

    spec, book, inspect, cap, ids = kept_cycle(stopped_deck, tmp_path, monkeypatch)
    first = ids[0]
    root = tmp_path / "ordinary/collector"
    txn = root / "batch-01/restore-transaction"
    folder, phase = tmp_path / "ordinary", tmp_path / "ordinary/phase"
    for rid in ids:
        shutil.rmtree(cap / rid)
    shutil.rmtree(txn / "tunnel-batch-002")
    shutil.rmtree(txn / "tunnel-batch-003")
    replace(txn / "tunnel-batch-001/result.json",
            dict(status="blocked", reason=STOPPED + first, returncode=1, attempts=0))
    ledger = v4_failed.read(cap / "campaign.json")
    replace(cap / "campaign.json", dict(ledger, recordings={}, pending_exports=[]))
    take = cap / first
    take.mkdir()
    write(take / "plan.json", {"id": first})
    rows = [{"event": e, "host_s": float(n)} for n, e in enumerate((
        "start-intent", "start-confirmed", "dispatch-scene", "player-started",
        "player-finished", "display-observer-closed"))]
    rows += [{"event": "verified-export", "host_s": 9.0, "uuid": "U", "frames": 3},
             {"event": "stopped", "host_s": 10.0, "error": "HTTP Error 400: "}]
    (take / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(take / "stop.json", {"uuid": "u", "confirmed": True})
    write(take / "cleanup.json", {"remaining_uuids": [], "after": 0})
    write(take / "native-clock.json", {"pts": [0, 1, 2]})
    write(take / "native_pts.json", [0, 1, 2])
    (take / "native.mp4").write_bytes(b"movie")
    (txn / "tunnel-batch-001/capture-ahead").mkdir(parents=True)
    log = txn / "tunnel-batch-001/capture-ahead/campaign-0001.log"
    log.write_text('Traceback (most recent call last):\n  File "x/workshop_bookends.py", line 156, in export\n'
                   "    self.activate(GAME)\nurllib.error.HTTPError: HTTP Error 400: \n")
    monkeypatch.setattr(supervise_recursive_bulk, "exact_cleanup",
                        lambda folder: {"kind": "exact-owned-export-clean", "recording_uuid": "u"})
    # The second cycle of a two-cycle packet, booked from the packet's plans.
    spec["cycles"] = [spec["cycles"][0], dict(spec["cycles"][0], tranche="round4m-20261216")]
    preview = spec["preview"]
    spec["preview"] = dict(preview, recordings=[dict(r, id="recursive-3m155-1") for r in preview["recordings"]])
    replace(folder / "state.json",
            dict(v4_failed.read(folder / "state.json"), completed=1, tranche="round4m-20261216"))
    replace(phase / "start.json", {"key": "8" * 64, "utc": "2026-12-14T05:40:00Z"})
    c = next(x.cell_contents for x in inspect.__closure__ if isinstance(x.cell_contents, SimpleNamespace))
    c.index, c.slug = 1, "round4m-20261216"
    receipt, proof = inspect()
    assert receipt["reason"] == "export-stopped" and receipt["clips"] == 0
    assert receipt["export_id"] == first and receipt["unrecorded_ids"] == ids[1:]
    assert receipt["kept"] == {} and receipt["pending_ids"] == []
    assert receipt["recorders"] == receipt["gameplay"] == 1
    assert receipt["started"] == "2026-12-14T05:40:00Z" and receipt["spent_plans"] == book["plans"]
    assert proof["rejection"]["frames"] == 3 and proof["rejection"]["uuid"] == "U"
    assert proof["rejection"]["error"] == "HTTP Error 400: "
    check_receipt(receipt, spec, "8" * 64)
    final = dict(receipt, intent="7" * 64, delivered=1)
    assert exclusions([final], set()) == set(ids)
    for change in (dict(gameplay=0), dict(recorders=0), dict(export_id=ids[1]),
                   dict(reason="guard-timeout"), dict(rejected_id=first)):
        with pytest.raises(Blocked):
            exclusions([dict(final, **change)], set())
    # A movie left on the phone, a frame count that differs, an admitted take,
    # a stop elsewhere in the collector or a guard stop refuse the route.
    for path, bad in (("cleanup.json", {"remaining_uuids": [], "after": 1}),
                      ("native_pts.json", [0, 1])):
        good = v4_failed.read(take / path)
        replace(take / path, bad)
        with pytest.raises(Blocked):
            inspect()
        replace(take / path, good)
    write(take / "admission.json", {})
    with pytest.raises(Blocked):
        inspect()
    (take / "admission.json").unlink()
    text = log.read_text()
    log.write_text(text.replace("in export", "in closing"))
    with pytest.raises(Blocked):
        inspect()
    log.write_text(text)
    (take / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [
        *rows[:4], {"event": "motion-guard-stopped", "host_s": 4.5, "reason": "x"}, *rows[4:]]))
    with pytest.raises(Blocked):
        inspect()
