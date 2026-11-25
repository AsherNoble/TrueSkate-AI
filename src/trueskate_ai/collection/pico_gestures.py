"""Random gestures for Pico-played Model 1 data: 60 Hz touch states and their labels.

Each gesture comes from one of several families, each its own random model, so the mix
covers both the shapes already collected and much more varied ones:

- straight: 1-3 straight segments, 50-600 ms (the first collections' only family);
- waypoints: 3-10 segments whose durations vary independently (short, then fast, ...);
- curve: a smooth curve through 3-5 control points, sampled every 20 ms;
- tap: a still touch of 20-150 ms;
- hold: a still touch, or a still touch then a move, of 300-1500 ms;
- pause: straight segments with a still stop between them.

About one gesture in ten has a second finger down at the same time (Model 1 leaves those
out for now). Every position stays inside BOX, inside the operator-approved usable region.
"""
from __future__ import annotations

import math

from trueskate_ai.data.control_hitboxes import segment_is_safe
from trueskate_ai.control import pico_protocol as motion
from trueskate_ai.model2.execution_trace import NEUTRAL
from trueskate_ai.model2.pico_adapter import policy_knots

BOX = (.14, .14, .96, .88)                      # x0, y0, x1, y1, normalised to the screen
DURATION_MS = (20., 1500.)                      # over every family
MIN_SEGMENT_MS = 20.
GAP_MS = (150., 900.)
SECOND_FINGER = .1
FAMILIES = {'straight': .2, 'waypoints': .25, 'curve': .2, 'tap': .1, 'hold': .1, 'pause': .15}
TICK_MS = 1000 / 60
NEUTRAL_KNOT = motion.Knot(0, (0,) * 6)
RESET_KNOT = motion.Knot(1, (5000, 692, 0, 0, 0, 0))   # the reset icon's centre
RESET_TICKS, SETTLE_TICKS = 6, 180                      # one 100 ms tap, then 3 s
ASPECT = 896 / 414                                      # lengths are fractions of the screen height


def _log_uniform(rng, low, high):
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def _inside(x, y):
    return BOX[0] <= x <= BOX[2] and BOX[1] <= y <= BOX[3]


def _start(rng):
    return rng.uniform(BOX[0], BOX[2]), rng.uniform(BOX[1], BOX[3])


def _step(rng, x, y, low=.02, high=.45):
    while True:
        angle, length = rng.uniform(0, 2 * math.pi), _log_uniform(rng, low, high)
        nx, ny = x + length * math.cos(angle) * ASPECT, y + length * math.sin(angle)
        if _inside(nx, ny):
            return nx, ny


def _durations(rng, count, total):
    """Split `total` into `count` segments of at least MIN_SEGMENT_MS, each weighted at
    random over two orders of magnitude so slow and fast segments mix."""
    weights = [_log_uniform(rng, 1, 100) for _ in range(count)]
    spare = total - count * MIN_SEGMENT_MS
    return [MIN_SEGMENT_MS + spare * w / sum(weights) for w in weights]


def _polyline(rng, segments, total):
    xs, ys = map(list, zip(_start(rng)))
    for _ in range(segments):
        x, y = _step(rng, xs[-1], ys[-1])
        xs.append(x)
        ys.append(y)
    return xs, ys, _durations(rng, segments, total)


def _curve(rng, total):
    """A Catmull-Rom curve through 3-5 control points, sampled every 20 ms."""
    while True:
        points = [_start(rng)]
        for _ in range(rng.randint(2, 4)):
            points.append(_step(rng, *points[-1], .05, .35))
        count = max(2, int(total // MIN_SEGMENT_MS))
        padded = [points[0]] + points + [points[-1]]
        xs, ys = [], []
        for k in range(count + 1):
            u = k / count * (len(points) - 1)
            i = min(int(u), len(points) - 2)
            t = u - i
            p0, p1, p2, p3 = padded[i:i + 4]
            xs.append(.5 * (2 * p1[0] + (p2[0] - p0[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t * t
                            + (3 * p1[0] - p0[0] - 3 * p2[0] + p3[0]) * t ** 3))
            ys.append(.5 * (2 * p1[1] + (p2[1] - p0[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t * t
                            + (3 * p1[1] - p0[1] - 3 * p2[1] + p3[1]) * t ** 3))
        if all(_inside(x, y) for x, y in zip(xs, ys)):
            return xs, ys, [total / count] * count


def _dense_waypoints(rng, xs, ys, durations):
    """Split existing long legs into short bends without changing contact duration."""
    points = [(xs[0], ys[0])]
    parts = []
    for x, y, nx, ny, duration in zip(xs, ys, xs[1:], ys[1:], durations):
        count = min(int(duration // MIN_SEGMENT_MS), 17 - len(parts))
        count = max(1, count)
        dx, dy = nx - x, ny - y
        direction = rng.choice((-1, 1))
        for i in range(1, count):
            offset = direction * .12 / count
            points.append((x + i*dx/count - dy*offset, y + i*dy/count + dx*offset))
            direction *= -1
        points.append((nx, ny))
        parts.extend([duration / count] * count)
    if len(parts) <= len(durations) or len(parts) > 16 or not all(_inside(*p) for p in points):
        return xs, ys, durations
    new_xs, new_ys = map(list, zip(*points))
    return new_xs, new_ys, parts


def sample_gesture(rng, finger=0, family=None, *, dense=False):
    """{'finger', 'family', 'times_ms' (from 0), 'xs', 'ys'}; rng is a random.Random."""
    family = family or rng.choices(list(FAMILIES), weights=list(FAMILIES.values()))[0]
    dense_waypoint = False
    if family == 'straight':
        total = _log_uniform(rng, 50, 600)
        xs, ys, durations = _polyline(rng, rng.randint(1, min(3, int(total // MIN_SEGMENT_MS))), total)
    elif family == 'waypoints':
        total = _log_uniform(rng, 150, 1200)
        xs, ys, durations = _polyline(rng, rng.randint(3, min(10, int(total // MIN_SEGMENT_MS))), total)
        if dense:
            original_count = len(durations)
            xs, ys, durations = _dense_waypoints(rng, xs, ys, durations)
            dense_waypoint = len(durations) > original_count
    elif family == 'curve':
        xs, ys, durations = _curve(rng, _log_uniform(rng, 100, 1000))
    elif family == 'tap':
        x, y = _start(rng)
        xs, ys, durations = [x, x], [y, y], [_log_uniform(rng, 20, 150)]
    elif family == 'hold':
        x, y = _start(rng)
        xs, ys, durations = [x, x], [y, y], [_log_uniform(rng, 300, 1200)]
        if rng.random() < .5:
            nx, ny = _step(rng, x, y)
            xs.append(nx)
            ys.append(ny)
            durations.append(_log_uniform(rng, 40, 300))
    elif family == 'pause':
        xs, ys, durations = _polyline(rng, 2, _log_uniform(rng, 100, 500))
        xs.insert(2, xs[1])
        ys.insert(2, ys[1])
        durations.insert(1, _log_uniform(rng, 40, 400))
    else:
        raise ValueError(f'unknown gesture family {family!r}')
    times = [0.]
    for d in durations:
        times.append(times[-1] + d)
    return {'finger': finger, 'family': family, 'times_ms': [round(t, 3) for t in times],
            'xs': [round(x, 4) for x in xs], 'ys': [round(y, 4) for y in ys],
            **({'dense_waypoint': True} if dense_waypoint else {})}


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


def safe_gesture(rng, finger, onset, *, dense=False):
    family = rng.choices(list(FAMILIES), weights=list(FAMILIES.values()))[0]
    use_dense = dense
    while True:
        gesture = {**sample_gesture(rng, finger, family, dense=use_dense), 'onset_ms': round(onset, 3)}
        points = list(zip(gesture['xs'], gesture['ys']))
        if not all(segment_is_safe(a, b) for a, b in zip(points, points[1:])):
            continue
        start = math.ceil(gesture['onset_ms'] / TICK_MS)
        stop = math.floor((gesture['onset_ms'] + gesture['times_ms'][-1]) / TICK_MS)
        knots_xy = []
        for tick in range(start, stop + 1):
            point = position(gesture, tick * TICK_MS)
            if point is not None:
                knots_xy.append(tuple(round(v * 10000) / 10000 for v in point))
        if not knots_xy or not all(segment_is_safe(a, b) for a, b in zip(knots_xy[:1] + knots_xy, knots_xy)):
            continue
        # A frame pair straddling a turn misses its vertex by at most one
        # quarter of the change in per-tick displacement (at half-frame phase).
        # Leave 1% for path simplification. Include the final stationary interval.
        turns = zip(knots_xy, knots_xy[1:], knots_xy[2:] + knots_xy[-1:])
        if any(math.hypot(c[0]-2*b[0]+a[0], c[1]-2*b[1]+a[1]) > .04 for a, b, c in turns):
            if gesture.get('dense_waypoint'):
                use_dense = False
            continue
        return gesture


def schedule(rng, seconds, *, dense=False, single_finger=False):
    """Gestures with onsets (ms after the settle ends) filling `seconds`."""
    gestures, t = [], rng.uniform(100, 400)
    while True:
        first = safe_gesture(rng, 0, t, dense=dense)
        batch = [first]
        if not single_finger and rng.random() < SECOND_FINGER:
            batch.append(safe_gesture(rng, 1, t + rng.uniform(0, 150)))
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
