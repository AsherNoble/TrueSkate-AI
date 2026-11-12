"""Random gestures for Pico-played Model 1 data: 60 Hz touch states and their labels.

A gesture is one finger down along 1-3 straight segments for 50-600 ms. About one in
five has a second finger down at the same time. Every position stays inside BOX, which
sits inside the operator-approved usable region.
"""
from __future__ import annotations

import math

from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.model2.execution_trace import NEUTRAL
from trueskate_ai.model2.pico_adapter import policy_knots

BOX = (.14, .14, .96, .88)                      # x0, y0, x1, y1, normalised to the screen
DURATION_MS = (50., 600.)
MIN_SEGMENT_MS = 40.
GAP_MS = (150., 900.)
SECOND_FINGER = .2
TICK_MS = 1000 / 60
NEUTRAL_KNOT = motion.Knot(0, (0,) * 6)
RESET_KNOT = motion.Knot(1, (5000, 692, 0, 0, 0, 0))   # the reset icon's centre
RESET_TICKS, SETTLE_TICKS = 6, 180                      # one 100 ms tap, then 3 s


def sample_gesture(rng, finger=0):
    """{'finger', 'times_ms' (from 0), 'xs', 'ys'}; rng is a random.Random."""
    duration = math.exp(rng.uniform(*map(math.log, DURATION_MS)))
    segments = rng.randint(1, max(1, min(3, int(duration // MIN_SEGMENT_MS))))
    cuts = sorted(rng.uniform(0, duration - segments * MIN_SEGMENT_MS) for _ in range(segments - 1))
    times = [0.] + [cut + (i + 1) * MIN_SEGMENT_MS for i, cut in enumerate(cuts)] + [duration]
    xs, ys = [rng.uniform(BOX[0], BOX[2])], [rng.uniform(BOX[1], BOX[3])]
    for _ in range(segments):
        while True:
            angle, length = rng.uniform(0, 2 * math.pi), rng.uniform(.03, .45)
            # Lengths are fractions of the screen height; x is scaled by the 896/414 aspect.
            x, y = xs[-1] + length * math.cos(angle) * 896 / 414, ys[-1] + length * math.sin(angle)
            if BOX[0] <= x <= BOX[2] and BOX[1] <= y <= BOX[3]:
                break
        xs.append(x)
        ys.append(y)
    return {'finger': finger, 'times_ms': [round(t, 3) for t in times],
            'xs': [round(x, 4) for x in xs], 'ys': [round(y, 4) for y in ys]}


def position(gesture, ms):
    """Where the finger is ms after the gesture's onset; None when it is up."""
    times, xs, ys = gesture['times_ms'], gesture['xs'], gesture['ys']
    rel = ms - gesture['onset_ms']
    if not 0 <= rel <= times[-1]:
        return None
    for i in range(len(times) - 1):
        if rel <= times[i + 1]:
            f = (rel - times[i]) / (times[i + 1] - times[i])
            return xs[i] + (xs[i + 1] - xs[i]) * f, ys[i] + (ys[i + 1] - ys[i]) * f
    return None


def schedule(rng, seconds):
    """Gestures with onsets (ms after the settle ends) filling `seconds`."""
    gestures, t = [], rng.uniform(100, 400)
    while True:
        first = {**sample_gesture(rng, 0), 'onset_ms': round(t, 3)}
        batch = [first]
        if rng.random() < SECOND_FINGER:
            batch.append({**sample_gesture(rng, 1), 'onset_ms': round(t + rng.uniform(0, 150), 3)})
        end = max(g['onset_ms'] + g['times_ms'][-1] for g in batch)
        if end > seconds * 1000 - 300:
            return gestures
        gestures += batch
        t = end + rng.uniform(*GAP_MS)


def knots(gestures, seconds, *, reset=True):
    """(knots, first gesture tick): the reset tap and settle, then one knot per 60 Hz tick.

    Each gesture gains 'down_tick' and 'up_tick' (indexes into the returned knots; the
    finger is down on down_tick..up_tick-1), the label the Pico actually plays.
    """
    lead = (RESET_KNOT,) * RESET_TICKS + (NEUTRAL_KNOT,) * SETTLE_TICKS if reset else ()
    result, previous = [], NEUTRAL
    for tick in range(round(seconds * 60)):
        row = [0., 0., 0., 0., 0., 0., 0.]
        for gesture in gestures:
            point = position(gesture, tick * TICK_MS)
            if point is not None:
                finger = gesture['finger']
                if row[3 * finger]:
                    raise ValueError('two gestures overlap on one finger')
                row[3 * finger:3 * finger + 3] = (1., *point)
                gesture.setdefault('down_tick', len(lead) + tick)
                gesture['up_tick'] = len(lead) + tick + 1
        knot = policy_knots([row], previous)[0]
        result.append(knot)
        previous = tuple((bool(knot.mask >> i & 1), knot.coords[2 * i], knot.coords[2 * i + 1])
                         for i in range(3))
    if result and result[-1].mask:
        raise ValueError('schedule ends with a finger down')
    return lead + tuple(result), len(lead)
