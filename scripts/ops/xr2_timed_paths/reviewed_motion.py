"""Receiver-only movement probes for the first reviewed solo-board Workshop plan."""
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.control.pico_timed_path import compile_path

PHASE = "xr2-reviewed-motion-qualification"

# These are the two highest on-grid speeds, by track, in reviewed train seed 44.
# Match the original onset modulo the 2 ms USB slot as well as every waypoint.
REVIEWED = (
    (0, 4751, "reviewed-train-044-seq-07-00", [0., 52.915, 99.48],
     [.5757409852114564, .3456944928388087, .1744447789874656],
     [.6401466867791215, .6734991617045775, .6823221206385367]),
    (1, 5750, "reviewed-train-044-seq-01-00", [0., 47.626, 119.551],
     [.8179007019925105, .7767643813953223, .6870225195832617],
     [.281120228825753, .360787305682383, .6802715635559398]),
)


def build():
    strokes = []
    # A slow vertical motion covers more than one logical point per 2 ms.
    # The 30 ms stroke tests headroom above both reviewed paths' on-grid peaks.
    for finger, x in enumerate((.35, .68)):
        for i, duration in enumerate((300, 30)):
            strokes.append((finger, 750 + 2000 * finger + 1000 * i, f"solo-{finger}-{duration}ms",
                            [0, duration], [x, x], [.42, .72]))
    strokes.extend(REVIEWED)
    strokes.extend((
        (0, 6750, "board-pair-index", [0, 130], [.35, .35], [.42, .70]),
        (1, 6790, "board-pair-middle", [0, 130], [.68, .68], [.72, .44]),
        (2, 7750, "solo-spin", [0, 250], [SPIN_POINT[0]]*2, [SPIN_POINT[1]]*2),
    ))
    gestures = [dict(gesture_id=i, finger=f, onset_ms=start, phase_ms=0, condition=name,
                     family=name, times_ms=ts, xs=xs, ys=ys)
                for i, (f, start, name, ts, xs, ys) in enumerate(strokes, 1)]
    seconds, board_phase_us = 9, 942
    compile_path(gestures, 100000 + board_phase_us).preflight(board_phase_us, seconds * 60 + 7)
    return dict(version=2, phase=PHASE, target="standalone-touch-receiver",
                seconds=seconds, board_phase_us=board_phase_us, reset=False, gestures=gestures)
