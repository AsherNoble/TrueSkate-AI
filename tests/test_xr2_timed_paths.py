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


def test_paired_timed_score_attributes_a_missing_phone_sample_and_wrong_wire_lift(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import xr2_timed_paths.analyze as score
    from trueskate_ai.control.pico_timed_path import compile_path
    clock = SimpleNamespace(metrics={"heldout_centerline_max_violation_ms": 0},
                            covers=lambda t: True, bounds=lambda t: np.array([t, t]))
    monkeypatch.setattr(score, "fit", lambda rows: clock)
    monkeypatch.setattr(score, "usb_exchanges", lambda paths: [])
    monkeypatch.setattr(score, "phone_exchanges", lambda path: [])
    def save(name, value):
        (tmp_path / name).write_text(json.dumps(value))
    plan = build("first")
    player = {"path_mode": "timed", "gesture_origin_board_us": 10300, "status": "passed"}
    path = compile_path(plan["gestures"], player["gesture_origin_board_us"])
    save("plan.json", plan)
    save("player.json", player)
    rows, lifts = [], []
    previous = [(False, 0, 0)] * 3
    for i, slot in enumerate(range(path.first_slot_us, path.lift_slot_us + 1, 2000)):
        k = path.state_at(slot)
        state = [(bool(k.mask & (1 << f)), *k.coords[2*f:2*f+2]) for f in range(3)]
        for f, (old, new) in enumerate(zip(previous, state)):
            if old[0] and not new[0]:
                lifts.append(dict(finger=f, x=old[1], y=old[2], board_us=slot))
        rows.append(dict(kind="Submission", session=1, report_id=i+1, board_us=slot, state=state))
        rows.append(dict(kind="Completion", session=1, report_id=i+1, board_us=slot+100, success=True))
        previous = state
    ledger = {"execution_receipts": rows, "raw_lifts": lifts, "failed": False}
    save("receipts.json", ledger)
    phone = [dict(kind="geometry", width=414, height=896)]
    for key, c in enumerate(contacts(completed(rows))):
        for n, (_, at, x, y) in enumerate(c["path"]):
            if key == 0 and n == 16:
                continue
            phone.append(dict(kind="touch", touch_type=0, contact_id=key, x=x/10000, y=y/10000,
                              sample_uptime_s=at/1e6, callback_id=n, point_role="coalesced",
                              phase="moved" if n else "began"))
        phone.append({**phone[-1], "phase": "ended", "sample_uptime_s": c["lift"][1]/1e6})
    (tmp_path / "phone.jsonl").write_text("".join(json.dumps(r)+"\n" for r in phone))
    result = score.analyze_trace(tmp_path)
    assert result["usb_matches_schedule"] and result["phone_matched_all_edges"]
    assert result["raw_lifts_match"] and not result["all_usb_positions_resolved"]
    flick = result["observations"][0]
    assert (flick["ordered_positions_matched"], flick["usb_changes"]) == (38, 39)
    ledger["raw_lifts"][0]["x"] += 1
    save("receipts.json", ledger)
    assert not score.analyze_trace(tmp_path)["usb_matches_schedule"]


def test_resuming_requires_complete_matching_evidence_and_never_repeats_a_partial_run(tmp_path):
    import json
    from xr2_timed_paths.run_comparison import resume_trace
    scorer = lambda _: {"usb_matches_schedule": True}
    folder = tmp_path / "02-first-timed"
    assert not resume_trace(folder, "first", "timed", scorer)
    folder.mkdir()
    with pytest.raises(ValueError, match="Recover"):
        resume_trace(folder, "first", "timed", scorer)
    for name in ("receipts.json", "phone.jsonl", "clock-postflight.json"):
        (folder / name).write_text("{}")
    (folder / "plan.json").write_text(json.dumps(build("first")))
    (folder / "player.json").write_text(json.dumps({"status": "passed", "path_mode": "timed"}))
    assert resume_trace(folder, "first", "timed", scorer)
    with pytest.raises(ValueError, match="does not match"):
        resume_trace(folder, "second", "timed", scorer)
    with pytest.raises(RuntimeError, match="USB differs"):
        resume_trace(folder, "first", "timed", lambda _: {"usb_matches_schedule": False})


def test_source_error_includes_position_immediately_before_report_changes():
    from xr2_timed_paths.analyze import source_error
    g = dict(onset_ms=100, times_ms=[0, 10], xs=[.2, .8], ys=[.5, .5])
    c = dict(path=[(0, 110000, 2000, 5000), (0, 115000, 5000, 5000)], lift=(0, 120000, 0, 0))
    d = source_error(g, c, 10000)
    assert d["max_same_time_completed_usb_error_xy"] == pytest.approx(.3)
    assert d["completed_down_minus_source_ms"] == d["completed_lift_minus_source_ms"] == 0


def test_three_contact_qualification_has_distinct_staggered_third_contact_and_control():
    from xr2_timed_paths.schedule import qualification
    from trueskate_ai.control.live_touch import SPIN_POINT
    from trueskate_ai.control.pico_timed_path import compile_path
    plan = qualification()
    origin = 100_000 + plan['board_phase_us']
    path = compile_path(plan['gestures'], origin)
    path.preflight(plan['board_phase_us'], plan['seconds'] * 60 + 7)
    assert path.state_at(((origin + 4_800_000) // 2000) * 2000).mask == 7
    assert path.state_at(((origin + 6_400_000) // 2000) * 2000).mask == 4
    assert all(pair == SPIN_POINT for g in plan['gestures'] if g['finger'] == 2
               for pair in zip(g['xs'], g['ys']))


@pytest.mark.parametrize("count", [2, 3])
def test_moving_qualification_brackets_ordered_contacts_and_moves_during_overlap(count):
    from itertools import permutations
    from xr2_timed_paths import overlap_motion
    from xr2_timed_paths.analyze import expected
    from xr2_timed_paths.export_game_labels import connected, path_speed

    phase = overlap_motion.PAIRS if count == 2 else overlap_motion.TRIPLES
    plan = overlap_motion.build(phase)
    raw = expected(plan, dict(path_mode="timed", gesture_origin_board_us=100942))
    groups = connected([(c["finger"], c["path"][0][0], c["lift"][0]) for c in raw])
    assert len(groups[0]) == len(groups[-1]) == 1
    assert len(raw[groups[0][0]]["path"]) == len(raw[groups[-1][0]]["path"]) == 1
    active_groups = [[raw[i] for i in g] for g in groups if len(g) == count]
    assert [tuple(c["finger"] for c in group) for group in active_groups] == list(permutations(range(3), count))
    for group in active_groups:
        common_start = max(c["path"][0][0] for c in group)
        common_end = min(c["lift"][0] for c in group)
        assert all(c["lift"][0] > later["lift"][0] for c, later in zip(group, group[1:]))
        for c in group:
            if c["finger"] == 2:
                assert len(c["path"]) == 1
            else:
                inside = [row for row in c["path"] if common_start < row[0] < common_end]
                assert path_speed(inside) >= 69.


def test_three_contact_join_varies_only_prior_motion_and_third_arrival():
    from xr2_timed_paths import overlap_motion
    from xr2_timed_paths.analyze import expected
    from xr2_timed_paths.export_game_labels import connected

    rows = expected(overlap_motion.build(overlap_motion.JOIN),
                    dict(path_mode="timed", gesture_origin_board_us=100942))
    groups = connected([(c["finger"], c["path"][0][0], c["lift"][0]) for c in rows])
    assert [len(g) for g in groups] == [1, 3, 3, 3, 3, 1]
    conditions = []
    for indices in groups[1:-1]:
        a, b, spin = (rows[i] for i in indices)
        arrival = spin["path"][0][0]
        assert b["path"][-1][0] < arrival and a["path"][-1][0] < arrival
        assert a["lift"][0] > b["lift"][0] > spin["lift"][0]
        assert spin["lift"][0] - arrival == 400000
        assert (len(a["path"]) > 1) == (len(b["path"]) > 1)
        conditions.append(((arrival - a["path"][0][0]) // 1000, len(a["path"]) > 1))
    assert conditions == [(320, False), (320, True), (1260, False), (1260, True)]


def test_zoom_control_has_one_double_tap_and_measures_a_translated_scale():
    from xr2_timed_paths import overlap_motion
    from xr2_timed_paths.analyze import expected
    from xr2_timed_paths.score_zoom_points import summarize
    plan = overlap_motion.build(overlap_motion.ZOOM)
    rows = expected(plan, dict(path_mode="timed", gesture_origin_board_us=100942))
    assert len(rows) == 14
    for pulse in (rows[4:7], rows[7:10]):
        assert [r["finger"] for r in pulse] == [0, 1, 2]
        assert len({r["path"][0][0] for r in pulse}) == 1
        assert all(r["lift"][0] - r["path"][0][0] == 66000 for r in pulse)
    assert rows[7]["path"][0][0] - rows[4]["lift"][0] == 66000
    pts = []
    for a, b in zip(rows[:4], rows[-4:]):
        assert a["path"][0][2:] == b["path"][0][2:]
        src = np.asarray(a["path"][0][2:]) / 10000
        dest = .8 * src + [.2, 0.]
        pts.append(dict(usb_xy=src, phone_xy=dest, max_identity_error=float(np.linalg.norm(dest-src))))
    report = summarize(pts)
    np.testing.assert_allclose(report["affine_output_rows"], [[.8, 0., .2], [0., .8, 0.]], atol=1e-9)
    assert not report["identity_within_receiver_tolerance"]
