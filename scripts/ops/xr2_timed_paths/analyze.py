"""Compare independently recorded XR2 coalesced touches, Pico USB and the requested path."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

OPS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OPS))
from xr2_timed_paths.clock_envelope import fit, phone_exchanges, read_lines, usb_exchanges
from xr2_timed_paths.schedule import RUNS
from trueskate_ai.model2.execution_trace import receiver_slot_us

# Screen rounding up to half one logical point on each axis (XR2 is 414 x 896).
PHONE_XY_TOLERANCE = math.hypot(.5 / 414, .5 / 896)


def read(path):
    return json.loads(path.read_text())


def contacts(rows):
    """Rows are (submission/slot us, completion us, [(down,x,y)...])."""
    active = [None] * 3
    result = []
    for submit, complete, state in rows:
        for finger, (down, x, y) in enumerate(state):
            c = active[finger]
            if down:
                if c is None:
                    c = dict(finger=finger, path=[])
                    active[finger] = c
                    result.append(c)
                if not c["path"] or c["path"][-1][2:] != (x, y):
                    c["path"].append((submit, complete, x, y))
            elif c is not None:
                c["lift"] = (submit, complete, x, y)
                active[finger] = None
    if any(active):
        raise ValueError("execution trace ended with a finger down")
    return result


def completed(rows):
    pending = {}
    result = []
    seen = set()
    for r in rows:
        if r["kind"] not in ("Submission", "Completion"):
            continue
        k = r["session"], r["report_id"]
        if r["kind"] == "Submission":
            if k in seen or pending:
                raise ValueError("ambiguous or duplicate USB report")
            pending[k] = r
            seen.add(k)
        else:
            if k not in pending or not r["success"]:
                raise ValueError("unsuccessful or unmatched USB completion")
            s = pending.pop(k)
            if r["board_us"] < s["board_us"] or (result and result[-1][1] > s["board_us"]):
                raise ValueError("USB receipt timeline reversed")
            result.append((s["board_us"], r["board_us"], s["state"]))
    if pending or not result:
        raise ValueError("incomplete USB trace")
    return result


def expected(plan, player):
    if player.get("path_mode", "legacy") == "timed":
        from trueskate_ai.control.pico_timed_path import compile_path, physical_step
        step = physical_step(player)
        if physical_step(plan) != step:
            raise ValueError("plan and playback physical cadence differ")
        path = compile_path(plan["gestures"], player["gesture_origin_board_us"], report_step_us=step)
        knots = ((slot, path.state_at(slot)) for slot in
                 range(path.first_slot_us, path.lift_slot_us + step + 1, step))
        rows = ((slot, k.mask, k.coords) for slot, k in knots)
    else:
        rows = ((receiver_slot_us(player["origin_board_us"], player["first_tick"] + i), r[0], r[1:])
                for i, r in enumerate(plan["scheduled_knots"]))
    # The executor uses last down XY for the HID lift. Other neutral coordinates have no location.
    states = []
    previous = [(False, 0, 0)] * 3
    for slot, mask, coords in rows:
        state = []
        for i in range(3):
            down = bool(mask & (1 << i))
            x, y = coords[2 * i:2 * i + 2] if down else previous[i][1:]
            state.append((down, x, y))
        states.append((slot, slot, state))
        previous = state
    return contacts(states)


def longest_ordered_match(usb, phone):
    """Upper bound on individually resolvable positions using one phone sample per USB change."""
    previous = np.zeros(len(phone) + 1, dtype=int)
    for point in usb:
        matches = np.linalg.norm(phone - point, axis=1) <= PHONE_XY_TOLERANCE
        possibles = np.where(matches, previous[:-1] + 1, 0)
        previous = np.r_[0, np.maximum.accumulate(np.maximum(previous[1:], possibles))]
    return int(previous[-1])


def phone_contacts(rows, invalid=None):
    by_id = defaultdict(list)
    for r in rows:
        if r.get("kind") == "touch":
            by_id[r["contact_id"]].append(r)
    contacts_by_id = {}
    for key, events in by_id.items():
        ordered = sorted(events, key=lambda e: (e["sample_uptime_s"], e["callback_id"]))
        if (sum(e["phase"] == "began" for e in ordered) != 1 or ordered[0]["phase"] != "began"
                or ordered[-1]["phase"] != "ended" or any(e["phase"] == "cancelled" for e in ordered)):
            if invalid is None:
                raise ValueError("incomplete or cancelled UIKit contact")
            invalid[key] = dict(first=ordered[0]["phase"], last=ordered[-1]["phase"],
                                samples=len(events), cancelled=any(e["phase"] == "cancelled" for e in ordered))
            continue
        contacts_by_id[key] = ordered
    return contacts_by_id


def delta_ms(phone_clock, board_clock, sample_s, board_us):
    board_s = board_us / 1e6
    if not phone_clock.covers(sample_s) or not board_clock.covers(board_s):
        raise ValueError("touch outside independent clock support")
    p, b = phone_clock.bounds(sample_s), board_clock.bounds(board_s)
    return [1000 * (p[0] - b[1]), 1000 * (p[1] - b[0])]


def source_error(g, contact, origin_us):
    """Exact spatial supremum while both authored and completed USB contacts are down."""
    source_time = origin_us + 1000 * (g["onset_ms"] + np.asarray(g["times_ms"], dtype=float))
    source_xy = np.column_stack((g["xs"], g["ys"]))
    actual_time = np.array([r[1] for r in contact["path"]])
    actual_xy = np.array([r[2:] for r in contact["path"]]) / 10000
    up = contact["lift"][1]
    left, right = max(source_time[0], actual_time[0]), min(source_time[-1], up)
    worst = None
    if left < right:
        intervals = np.unique(np.r_[left, right, actual_time[(actual_time > left) & (actual_time < right)],
                                    source_time[(source_time > left) & (source_time < right)]])
        held = actual_xy[np.searchsorted(actual_time, intervals[:-1], side="right") - 1]
        target = np.column_stack([np.interp(intervals, source_time, axis) for axis in source_xy.T])
        worst = max(float(np.linalg.norm(held - end, axis=1).max()) for end in (target[:-1], target[1:]))
    vertex_distance = np.linalg.norm(actual_xy[:, None, :] - source_xy[None, :, :], axis=2).min(axis=0)
    return dict(source_start_usb_error_xy=float(np.linalg.norm(actual_xy[0] - source_xy[0])),
                source_end_usb_error_xy=float(np.linalg.norm(actual_xy[-1] - source_xy[-1])),
                worst_authored_vertex_to_usb_xy=float(vertex_distance.max()),
                max_same_time_completed_usb_error_xy=worst,
                completed_down_minus_source_ms=(actual_time[0] - source_time[0]) / 1000,
                completed_lift_minus_source_ms=(up - source_time[-1]) / 1000)


def analyze_trace(folder):
    plan, player, ledger = (read(folder / f) for f in ("plan.json", "player.json", "receipts.json"))
    if player["status"] != "passed" or ledger["failed"]:
        raise ValueError("failed playback")
    raw = completed(ledger["execution_receipts"])
    actual, desired = contacts(raw), expected(plan, player)
    usb_shapes = len(actual) == len(desired) == len(plan["gestures"])
    raw_lifts_match = None
    if player.get("path_mode") == "timed":
        expected_lifts = sorted((c["lift"][0], c["finger"], *c["path"][-1][2:]) for c in desired)
        observed = ledger.get("raw_lifts", [])
        raw_lifts_match = len(observed) == len(expected_lifts) and all(
            (row["finger"], row["x"], row["y"]) == (finger, x, y) and 0 <= row["board_us"] - slot <= 500
            for row, (slot, finger, x, y) in zip(observed, expected_lifts))
        usb_shapes = usb_shapes and raw_lifts_match
    usb_timing = True
    deviance_us = 0
    phone_rows = read_lines(folder / "phone.jsonl")
    sizes = {(r["width"], r["height"]) for r in phone_rows if r.get("kind") == "geometry"}
    if sizes != {(414, 896)} or any(r.get("touch_type") != 0 for r in phone_rows if r.get("kind") == "touch"):
        raise ValueError("unexpected UIKit geometry or touch type")
    invalid_phone = {}
    phone = phone_contacts(phone_rows, invalid_phone)
    board_clock = fit(usb_exchanges([folder / "clock-preflight.json", folder / "clock-postflight.json"]))
    phone_clock = fit(phone_exchanges(folder / "phone-clock.jsonl"))
    for c in (board_clock, phone_clock):
        if c.metrics["heldout_centerline_max_violation_ms"] > .01:
            raise ValueError("independent clock check exceeds timestamp resolution")
    accepted_ids = set()
    observations = []
    finger_count = defaultdict(int)
    sources = defaultdict(list)
    wanted = defaultdict(list)
    for g in plan["gestures"]:
        sources[g["finger"]].append(g)
    for d in desired:
        wanted[d["finger"]].append(d)
    for a in actual:
        finger = a["finger"]
        n = finger_count[finger]
        finger_count[finger] += 1
        if n >= len(sources[finger]) or n >= len(wanted[finger]):
            usb_shapes = False
            continue
        g, d = sources[finger][n], wanted[finger][n]
        records, scheduled = a["path"] + [a["lift"]], d["path"] + [d["lift"]]
        # The telemetry wire omits XY for inactive fingers; compare all down
        # locations and the separate lift time. UIKit retains lift location.
        shape_ok = [r[2:] for r in a["path"]] == [r[2:] for r in d["path"]]
        usb_shapes &= shape_ok
        local_max = None
        if shape_ok:
            local_max = max(abs(r[0] - s[0]) for r, s in zip(records, scheduled))
            deviance_us = max(deviance_us, local_max)
            usb_timing &= all(0 <= r[0] - s[0] <= 500 for r, s in zip(records, scheduled))
        xy = np.array([r[2:] for r in a["path"]], float) / 10000
        found = []
        for key, seen in phone.items():
            if key in accepted_ids:
                continue
            first = seen[0]
            # A held-out-clock, generous 100 ms window handles an absolute clock offset.
            lag = delta_ms(phone_clock, board_clock, first["sample_uptime_s"], records[0][1])
            if lag[1] >= -100 and lag[0] <= 100 and math.dist((first["x"], first["y"]), xy[0]) <= .025:
                found.append(key)
        row = dict(id=g["gesture_id"], condition=g.get("condition"), phase_ms=g.get("phase_ms"),
                   planned_changes=len(d["path"]), usb_changes=len(a["path"]), matching_usb=shape_ok,
                   max_submit_slot_error_us=local_max, usb_duration_ms=(a["lift"][1] - a["path"][0][1]) / 1000,
                   source_duration_ms=g["times_ms"][-1], phone_matched=len(found) == 1)
        if player.get("path_mode") == "timed":
            epoch = player["gesture_origin_board_us"]
        else:
            epoch = player["origin_board_us"] + (player["first_tick"] + plan["first_gesture_tick"]) * 1e6 / plan["tick_hz"]
        row.update(source_error(g, a, epoch))
        observations.append(row)
        if len(found) != 1:
            continue
        key, = found
        accepted_ids.add(key)
        seen = phone[key]
        active = np.array([(r["x"], r["y"]) for r in seen if r["phase"] != "ended"])
        unique = active[np.r_[True, np.any(np.diff(active, axis=0), axis=1)]]
        ordered = longest_ordered_match(xy, unique)
        nearest = np.linalg.norm(unique[:, None, :] - xy[None, :, :], axis=2).min(axis=1)
        row.update(phone_id=key, phone_changes=len(unique), ordered_positions_matched=ordered,
                   all_usb_positions_resolved=ordered == len(xy) and bool(np.all(nearest <= PHONE_XY_TOLERANCE)),
                   max_phone_to_nearest_usb_xy=float(nearest.max()),
                   phone_duration_ms=1000 * (seen[-1]["sample_uptime_s"] - seen[0]["sample_uptime_s"]),
                   coalesced_samples=sum(r["point_role"] == "coalesced" for r in seen),
                   phone_down_error_xy=math.dist(unique[0], xy[0]),
                   phone_lift_error_xy=math.dist((seen[-1]["x"], seen[-1]["y"]), xy[-1]),
                   sample_minus_usb_down_ms=delta_ms(phone_clock, board_clock, seen[0]["sample_uptime_s"], records[0][1]),
                   sample_minus_usb_lift_ms=delta_ms(phone_clock, board_clock, seen[-1]["sample_uptime_s"], records[-1][1]))
    all_phone = not invalid_phone and len(accepted_ids) == len(phone) == len(desired)
    phone_edges = all_phone and all(r.get("phone_down_error_xy", float("inf")) <= PHONE_XY_TOLERANCE
                                       and r.get("phone_lift_error_xy", float("inf")) <= PHONE_XY_TOLERANCE
                                       for r in observations)
    return dict(phone_endpoints_within_tolerance=phone_edges, usb_matches_schedule=bool(usb_shapes and usb_timing), raw_lifts_match=raw_lifts_match,
                max_submit_slot_error_us=deviance_us,
                plan_contacts=len(desired), usb_contacts=len(actual), phone_contacts=len(phone) + len(invalid_phone),
                unpaired_phone_ids=sorted(phone.keys() - accepted_ids), incomplete_phone_contacts=invalid_phone,
                phone_matched_all_edges=all_phone, all_usb_positions_resolved=all_phone and all(
                    r.get("all_usb_positions_resolved", False) for r in observations),
                usb_reports=len(raw), clock=dict(board=board_clock.metrics, phone=phone_clock.metrics),
                observations=observations)


def analyze_suite(folder):
    result = {}
    for i, (pair, mode) in enumerate(RUNS):
        name = f"{i+1:02d}-{pair}-{mode}"
        trace = folder / name
        if read(trace / "player.json").get("path_mode") != mode or read(trace / "plan.json").get("phase_pair") != pair:
            raise ValueError("paired evidence has a mismatched mode or phase")
        result[name] = analyze_trace(trace)
    summary = {key: all(r[key] for r in result.values()) for key in
               ("usb_matches_schedule", "phone_matched_all_edges", "phone_endpoints_within_tolerance", "all_usb_positions_resolved")}
    summary["per_mode"] = {}
    for mode in ("legacy", "timed"):
        rows = [g for name, run in result.items() if name.endswith(mode) for g in run["observations"]]
        summary["per_mode"][mode] = dict(contacts=len(rows), matched=sum(g["phone_matched"] for g in rows),
            usb_positions=sum(g["usb_changes"] for g in rows), phone_positions_matched=sum(g.get("ordered_positions_matched", 0) for g in rows))
    out = dict(summary=summary, runs=result)
    (folder / "comparison.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--single", action="store_true")
    a = p.parse_args()
    result = analyze_trace(a.folder) if a.single else analyze_suite(a.folder)
    print(json.dumps(result.get("summary", result), indent=2))
