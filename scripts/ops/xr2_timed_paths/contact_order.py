"""A bounded receiver-only comparison of contact count and onset order on XR2."""
from itertools import permutations

from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.control.pico_timed_path import compile_path

PHASE = "xr2-contact-order-qualification"
POINTS = ((.34, .48), (.66, .68), SPIN_POINT)


def build():
    """Hold physical positions fixed, switch onset order, release in reverse order."""
    gestures = []
    orders = (*permutations(range(3), 2), *permutations(range(3)))
    for trial, order in enumerate(orders):
        start_ms = 750 + 2000 * trial
        name = "".join(str(finger) for finger in order)
        for position, finger in enumerate(order):
            onset_ms = start_ms + 160 * position
            end_ms = start_ms + 900 - 90 * position
            x, y = POINTS[finger]
            gestures.append(dict(gesture_id=len(gestures) + 1, finger=finger, trial=trial + 1,
                                 onset_ms=onset_ms, phase_ms=0, condition=name, family="hold",
                                 times_ms=[0, end_ms - onset_ms], xs=[x, x], ys=[y, y]))
    seconds = 25
    board_phase_us = 942
    compile_path(gestures, 100000 + board_phase_us).preflight(board_phase_us, seconds * 60 + 7)
    return dict(version=2, phase=PHASE, target="standalone-touch-receiver",
                seconds=seconds, board_phase_us=board_phase_us, reset=False, gestures=gestures)
