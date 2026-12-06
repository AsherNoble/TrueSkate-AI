"""Checked reconstruction of scheduled knots; compressed receipts are not path knots."""
from copy import deepcopy
import numpy as np
from . import pico_gestures as pg
from trueskate_ai.policy.execution_trace import receiver_slot_us

VERSION = 'scheduled-60hz-receiver-2ms-v1'
SAMPLER = 'checked-continuous-contact-v1'
METHOD = 'constant-speed-moving-trail-v4'


def reconstruct(meta):
    if (not all(k in meta for k in ('player','knot_count','first_gesture_tick','gestures','transitions'))
            or not all(k in meta['player'] for k in ('origin_board_us','first_tick','status','submitted','completed'))):
        raise ValueError('missing reconstruction evidence')
    player = meta['player']
    if meta.get('trajectory_version', VERSION) != VERSION or player.get('trajectory_version', VERSION) != VERSION:
        raise ValueError('unsupported trajectory version for 60 Hz reconstruction')
    origin, first = player['origin_board_us'], player['first_tick']
    count, lead = meta['knot_count'], meta['first_gesture_tick']
    if (lead not in (0, pg.RESET_TICKS + pg.SETTLE_TICKS) or count <= lead
            or player['status'] != 'passed' or player['submitted'] <= 0
            or player.get('submitted') != player.get('completed')):
        raise ValueError('incomplete schedule or receipt execution')
    gestures = deepcopy(meta['gestures'])
    for g in gestures:
        t, x, y = (np.asarray(g[k], float) for k in ('times_ms', 'xs', 'ys'))
        if (g['finger'] not in (0, 1) or len(t) < 2 or len(t) != len(x) or len(t) != len(y)
                or t[0] != 0 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all()
                or not np.isfinite([*x, *y, g['onset_ms']]).all()
                or np.any((x < 0) | (x > 1) | (y < 0) | (y > 1))):
            raise ValueError('invalid gesture parameters')
        g.pop('down_tick', None); g.pop('up_tick', None)
    knots, _ = pg.knots(gestures, (count-lead)/60, reset=bool(lead))
    for old, new in zip(meta['gestures'], gestures):
        if any(old[k] != new.get(k) for k in ('down_tick', 'up_tick')):
            raise ValueError('gesture ticks disagree with schedule')
    packed = np.array([[int(k.mask >> f & 1), k.coords[2*f], k.coords[2*f+1]]
                       for k in knots for f in (0, 1)], float).reshape(-1, 2, 3)
    for g in gestures:
        down, up, finger = g['down_tick'], g['up_tick'], g['finger']
        if (down and packed[down-1,finger,0] or up >= len(packed)
                or packed[up,finger,0]):
            raise ValueError('planned gestures have no distinct executed lift')
    times = np.array([receiver_slot_us(origin, first+i) for i in range(count)], dtype=np.int64)
    if 'trajectory_version' in meta:
        if meta.get('scheduled_knots') != [[k.mask, *k.coords] for k in knots]:
            raise ValueError('scheduled trajectory metadata disagrees')
    rows = np.asarray(meta['transitions'], float)
    if (rows.ndim != 2 or rows.shape[1] != 7 or not len(rows) or not np.isfinite(rows).all()
            or np.any(np.diff(rows[:, 0]) <= 0)):
        raise ValueError('invalid or duplicate receipt timestamps')
    actual = rows[:, 1:].reshape(-1, 2, 3)
    if (not np.isin(actual[:, :, 0], [0, 1]).all() or np.any(actual[:, :, 1:] < 0)
            or np.any(actual[:, :, 1:] > 10000)):
        raise ValueError('invalid receipt state')
    # The sink is drained in batches: its first receipt repeats the previous state.
    changes = np.r_[True, np.any(np.diff(actual, axis=0) != 0, axis=(1, 2))]
    actual, stamp = actual[changes], rows[changes, 0]
    expected_changes = np.r_[True, np.any(np.diff(packed, axis=0) != 0, axis=(1, 2))]
    expected, expected_t = packed[expected_changes], times[expected_changes]
    # Execution begins neutral before the scheduled reset/gestures, ends neutral.
    if len(actual) and not actual[0].any(): actual, stamp = actual[1:], stamp[1:]
    if len(expected) and not expected[0].any(): expected, expected_t = expected[1:], expected_t[1:]
    if actual.shape != expected.shape or not np.array_equal(actual, expected):
        raise ValueError('receipt state changes disagree with schedule (missing or truncated evidence)')
    errors = np.abs(stamp-expected_t)
    if len(errors) and errors.max() > 500:
        raise ValueError('receipt execution exceeds 500 us cap')
    states = packed.copy(); states[:, :, 1:] /= 10000
    seconds = (times-origin)/1e6
    # Actual contact intervals retain observed down/up times, including sub-frame taps.
    contacts = []
    for finger in (0, 1):
        active = None
        for state, ts in zip(actual, stamp):
            down = state[finger, 0]
            if down and active is None: active = ts
            if not down and active is not None:
                contacts.append([finger, (active-origin)/1e6, (ts-origin)/1e6]); active = None
        if active is not None: raise ValueError('incomplete contact')
    return seconds, states, np.asarray(contacts, float).reshape(-1, 3), dict(
        version=VERSION, knots=count, state_changes=len(expected),
        max_execution_error_us=float(errors.max()) if len(errors) else 0.)
