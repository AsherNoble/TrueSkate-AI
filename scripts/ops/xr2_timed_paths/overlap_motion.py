"""Bounded XR2 receiver checks for timed moving board fingers with overlap and spin."""
from itertools import permutations

from trueskate_ai.collection.pico_training_schedule import check_geometry
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.control.pico_timed_path import compile_path

PAIRS = "xr2-moving-pairs-qualification"
TRIPLES = "xr2-moving-triples-qualification"
JOIN = "xr2-three-contact-join-qualification"
ZOOM = "xr2-zoom-double-tap-qualification"


def build(phase=PAIRS):
    if phase == ZOOM:
        return build_zoom()
    if phase == JOIN:
        return build_join()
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


def build_join():
    """Cross the third contact's arrival time with prior motion on both board fingers."""
    gestures = []

    def stroke(f, start, times, xs, ys, name):
        gestures.append(dict(gesture_id=len(gestures) + 1, finger=f, onset_ms=start,
                             times_ms=times, xs=xs, ys=ys, phase_ms=0, condition=name, family=name))

    stroke(0, 500, [0, 120], [.48] * 2, [.58] * 2, "opening-clock-anchor")
    for i, (delay, moving) in enumerate(((320, False), (320, True), (1260, False), (1260, True))):
        start = 1200 + 2700 * i
        condition = f"third-at-{delay}ms-{'moving' if moving else 'stationary'}"
        for f, onset in enumerate((0, 160)):
            duration = delay + 650 - 100 * f - onset
            xa = (.34, .66)[f]
            initial_y, final_y = ((.48, .66), (.68, .50))[f]
            if moving:
                # Each board finger has travelled by 90 ms after its own press.
                # For the short condition the third arrives 70 ms after both motions end.
                ts = [0, 90, duration]
                ys = [initial_y, final_y, final_y]
            else:
                ts, ys = [0, duration], [initial_y, initial_y]
            stroke(f, start + onset, ts, [xa] * len(ts), ys, condition)
        stroke(2, start + delay, [0, 400], [SPIN_POINT[0]] * 2, [SPIN_POINT[1]] * 2, condition)
    stroke(0, 12200, [0, 120], [.48] * 2, [.58] * 2, "closing-clock-anchor")
    seconds = 13
    check_geometry(gestures)
    compile_path(gestures, 100942).preflight(100942, seconds * 60 + 7)
    return dict(version=2, phase=JOIN, target="standalone-touch-receiver",
                seconds=seconds, board_phase_us=942, reset=False, gestures=gestures)


def build_zoom():
    """Four solo position checks either side of a single three-finger Zoom double-tap."""
    gestures = []

    def tap(finger, start, duration, point, condition):
        gesture = dict(gesture_id=len(gestures) + 1, finger=finger, onset_ms=start,
                       times_ms=[0, duration], xs=[point[0]] * 2, ys=[point[1]] * 2,
                       phase_ms=0, condition=condition, family="tap")
        # This helper-only settings test deliberately synchronizes three downs;
        # independent coordinate checks retain the exact stock protected regions.
        check_geometry([gesture])
        gestures.append(gesture)

    points = ((.26, .35), (.71, .37), (.31, .73), (.68, .62))
    for offset, point in enumerate(points):
        tap(offset % 2, 750 + 430 * offset, 90, point, "before")
    for start in (3000, 3132):
        for finger, point in enumerate(((.32, .43), (.22, .49), SPIN_POINT)):
            tap(finger, start, 66, point, "zoom-double-tap")
    for offset, point in enumerate(points):
        tap(offset % 2, 4500 + 430 * offset, 90, point, "after")
    seconds = 7
    compile_path(gestures, 100942).preflight(100942, seconds * 60 + 7)
    return dict(version=2, phase=ZOOM, target="standalone-touch-receiver",
                seconds=seconds, board_phase_us=942, reset=False, gestures=gestures)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(PAIRS, TRIPLES, JOIN, ZOOM))
    print(json.dumps(build(parser.parse_args().phase)))
