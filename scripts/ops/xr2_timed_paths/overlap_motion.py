"""Bounded XR2 receiver checks for timed moving board fingers with overlap and spin."""
from itertools import permutations

from trueskate_ai.collection.pico_training_schedule import check_geometry
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.control.pico_timed_path import compile_path

PAIRS = "xr2-moving-pairs-qualification"
TRIPLES = "xr2-moving-triples-qualification"


def build(phase=PAIRS):
    if phase not in (PAIRS, TRIPLES):
        raise ValueError("unknown moving contact qualification")
    orders = list(permutations(range(3), 2 if phase == PAIRS else 3))
    if phase == PAIRS:
        orders = [(0,), (1,), (2,), *orders]
    gestures = []

    def append(finger, start, times, xs, ys, name):
        gestures.append(dict(gesture_id=len(gestures) + 1, finger=finger,
                             onset_ms=start, times_ms=times, xs=xs, ys=ys,
                             phase_ms=0, condition=name, family=name))

    def anchor(start, name):
        append(0, start, [0, 120], [.48, .48], [.59, .59], name)

    anchor(500, "opening-clock-anchor")
    for trial, order in enumerate(orders):
        start = 1250 + 1350 * trial
        for pos, finger in enumerate(order):
            offset = 160 * pos
            # Reverse-order lifts leave the first finger down as its peer releases.
            duration = 870 - 90 * pos - offset
            name = f'order-{"".join(map(str, order))}-track-{finger}'
            if finger == 2:
                append(finger, start + offset, [0, duration], [SPIN_POINT[0]] * 2,
                       [SPIN_POINT[1]] * 2, name)
                continue
            # Both board fingers move inside the shared interval, returning to a
            # hold before the first lift. Include ordinary and fast (>60/s) motion.
            # Different x positions separate the contacts when their y values cross.
            move = 360 - offset
            x = (.35, .68)[finger]
            ys = [.30, .30, .86, .68, .68] if finger == 0 else [.86, .86, .30, .48, .48]
            append(finger, start + offset, [0, move, move + 8, move + 90, duration],
                   [x] * len(ys), ys, name)
    end = 1250 + 1350 * len(orders)
    anchor(end, "closing-clock-anchor")
    seconds = (end + 120 + 999) // 1000 + 1
    check_geometry(gestures)
    compile_path(gestures, 100942).preflight(100942, seconds * 60 + 7)
    return dict(version=2, phase=phase, target="standalone-touch-receiver",
                seconds=seconds, board_phase_us=942, reset=False, gestures=gestures)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(PAIRS, TRIPLES))
    print(json.dumps(build(parser.parse_args().phase)))
