"""Paired XR2 receiver schedule. Timing is relative to the player's gesture origin."""
from play_pico_kickflip import ROUTINE
from trueskate_ai.collection.pico_gestures import knots
from trueskate_ai.data.control_hitboxes import segment_is_safe

PAIRS = {"first": (0, 4), "second": (8, 12)}
RUNS = (("first", "legacy"), ("first", "timed"), ("second", "timed"), ("second", "legacy"))

# Clip 01, gesture index 6 in the November 16 operator audit.
BEND = ([0, 153.570, 331.102, 374.012],
        [.4676, .4237, .1520, .7591], [.7366, .3972, .6907, .6192])


def qualification():
    """Short deterministic receiver test. Finger 2 is the physical spin-button slot."""
    from trueskate_ai.control.live_touch import SPIN_POINT
    from trueskate_ai.control.pico_timed_path import compile_path

    spin_x, spin_y = SPIN_POINT
    _, times, xs, ys = ROUTINE[4]
    strokes = [
        (750, 1, "short-tap", [0, 28], [.32, .32], [.55, .55]),
        (1463, 0, "reference-flick", times, xs, ys),
        (2127, 1, "hold", [0, 142], [.64, .64], [.67, .67]),
        (3109, 1, "middle-first", [0, 380], [.75, .69], [.64, .59]),
        (3250, 0, "overlap-index", [0, 230], [.29, .43], [.46, .49]),
        (4311, 0, "triple-index", [0, 780], [.34, .46], [.48, .54]),
        (4471, 1, "triple-middle", [0, 450], [.66, .72], [.68, .60]),
        (4663, 2, "triple-spin", [0, 325], [spin_x]*2, [spin_y]*2),
        (6271, 2, "spin-only", [0, 273], [spin_x]*2, [spin_y]*2),
    ]
    gestures = [dict(gesture_id=i, finger=finger, onset_ms=start, phase_ms=0, condition=kind,
                     family=kind, times_ms=list(t), xs=list(x), ys=list(y))
                for i, (start, finger, kind, t, x, y) in enumerate(strokes, 1)]
    compile_path(gestures, 100942).preflight(942, 8 * 60 + 7)
    return dict(version=2, phase="xr2-three-contact-qualification", target="standalone-touch-receiver",
                seconds=8, board_phase_us=942, reset=False, gestures=gestures)


def build(pair):
    gestures = []
    for i, phase in enumerate(PAIRS[pair]):
        # 3 s is a whole number of both the 60 Hz ticks and the 2 ms slots.
        base = 1000 + 3000 * i + phase
        def add(offset, finger, condition, times, xs, ys):
            points = list(zip(xs, ys))
            if not all(segment_is_safe(a, b) for a, b in zip(points, points[1:])):
                raise ValueError("authored comparison gesture crosses a protected control")
            gestures.append(dict(gesture_id=len(gestures) + 1, finger=finger, phase_ms=phase,
                                 condition=condition, family=condition, onset_ms=base + offset,
                                 times_ms=list(times), xs=list(xs), ys=list(ys)))

        _, times, xs, ys = ROUTINE[4]
        add(317, 0, "reference-flick", times, xs, ys)
        add(800, 0, "audited-bend", *BEND)
        add(1450, 0, "hold", [0, 150], [.34, .34], [.57, .57])
        add(2000, 0, "overlap-left", [0, 180], [.28, .43], [.37, .38])
        add(2046, 1, "overlap-right", [0, 175], [.73, .67], [.71, .64])
    seconds = 7
    sampled, first = knots(gestures, seconds, reset=False)
    return dict(version=1, phase="xr2-timed-path-comparison", phase_pair=pair,
                target="standalone-touch-receiver", seconds=seconds, tick_hz=60,
                logical_size=[414, 896], reset=False, first_gesture_tick=first,
                gestures=gestures, scheduled_knots=[[k.mask, *k.coords] for k in sampled])
