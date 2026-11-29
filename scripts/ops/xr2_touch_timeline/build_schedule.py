"""Build the bounded XR2 standalone-receiver schedule from ordinary scene-policy gestures."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from trueskate_ai.collection.pico_gestures import knots
from trueskate_ai.data.control_hitboxes import segment_is_safe
from play_pico_kickflip import ROUTINE


# Each half has four taps, all four sweep conditions, two copies of the reference flick.
# Human-readable times are nominal. Knots are authoritative for the wire program.
ROWS = [
    (1100, "T", .31, .34), (2120, "S", "R", 150), (3233, "T", .62, .71),
    (4350, "S", "L", 600), (5917, "F"), (7067, "T", .73, .39),
    (8216, "S", "R", 600), (9890, "T", .42, .74), (11100, "S", "L", 150),
    (12417, "F"), (13780, "S", "L", 150), (14820, "T", .56, .31),
    (16117, "F"), (17250, "S", "R", 600), (18920, "T", .35, .67),
    (20033, "S", "L", 600), (21787, "T", .76, .62), (22917, "F"),
    (24250, "S", "R", 150), (25350, "T", .45, .46),
]
TAP_MS = (83, 117, 100, 150, 117, 83, 150, 100)


def build():
    gestures = []
    taps = iter(TAP_MS)
    for index, (onset, code, *args) in enumerate(ROWS, start=1):
        if code == "T":
            x, y = args
            family, condition = "tap", "tap"
            times, xs, ys = [0, next(taps)], [x, x], [y, y]
        elif code == "S":
            direction, duration = args
            family, condition = "straight", f"sweep-{direction}-{duration}ms"
            times = [0, duration / 2, duration]
            xs = [.27, .50, .73] if direction == "R" else [.73, .50, .27]
            ys = [.49] * 3
        else:
            family, condition = "straight", "reference-flick"
            _, times, xs, ys = ROUTINE[4]
        points = list(zip(xs, ys))
        assert all(segment_is_safe(start, end) for start, end in zip(points, points[1:]))
        gestures.append(dict(gesture_id=index, split="fit" if index <= 10 else "holdout",
                             finger=0, family=family, condition=condition, onset_ms=onset,
                             times_ms=list(times), xs=list(xs), ys=list(ys)))
    seconds = 27.
    states, first = knots(gestures, seconds, reset=False)
    encoded = [[k.mask, *k.coords] for k in states]
    assert Counter(r[1] for r in ROWS) == {"T": 8, "S": 8, "F": 4}
    assert not states[0].mask and not states[-1].mask and len(states) == 1620
    assert all(k.mask in (0, 1) for k in states)
    for i, g in enumerate(gestures):
        down, up = g["down_tick"], g["up_tick"]
        assert states[down-1].mask == states[up].mask == 0
        assert all(k.mask == 1 for k in states[down:up])
        if i:
            assert down > gestures[i-1]["up_tick"]
    ref_states = [encoded[g["down_tick"]:g["up_tick"]] for g in gestures if g["condition"]=="reference-flick"]
    assert all(s == ref_states[0] for s in ref_states)
    return dict(version=1, phase="xr2-input-timeline", target="standalone-touch-receiver",
                logical_size=[414,896], seconds=seconds, first_gesture_tick=first,
                reset=False, tick_hz=60, gestures=gestures, scheduled_knots=encoded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    plan = build()
    out.mkdir(exist_ok=True, parents=True)
    (out / "plan.json").write_text(json.dumps(plan, separators=(",", ":")) + "\n")
    with (out / "schedule.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("id split condition down_tick up_tick onset_ms nominal_ms start_x start_y end_x end_y".split())
        for g in plan["gestures"]:
            writer.writerow([g["gesture_id"], g["split"], g["condition"], g["down_tick"], g["up_tick"],
                             g["onset_ms"], g["times_ms"][-1], g["xs"][0], g["ys"][0],
                             g["xs"][-1], g["ys"][-1]])
    print(f"{len(plan['gestures'])} gestures, {len(plan['scheduled_knots'])} knots, {plan['seconds']} s")


if __name__ == "__main__":
    main()
