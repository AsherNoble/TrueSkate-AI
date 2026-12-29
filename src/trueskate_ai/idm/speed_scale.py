"""How far a labelled position may be off, given how fast the finger is moving.

One straight line, with no written minimum or maximum. Two measurements fix it
(27 December 2026, IDM-FAST-LABELS-20261226/scale.py):

- the operator's slowest quarter of moving touches centres on 1.03 screens/s,
  where 2% of the screen is easy to meet;
- the fastest quarter centres on 4.88 screens/s, where 90% of recorded touches
  are labelled within 3.63%.

A sound recording's own error grows by about 5 ms of movement, slightly faster
than this line, so impossible jumps (roughly 18 screens/s and up) still fail.
"""
from __future__ import annotations

import numpy as np

VERSION = "speed-scale-v1"
SLOW = (1.03, .02)    # screens/s, allowed position error as a share of the screen
FAST = (4.88, .0363)
SLOPE = (FAST[1]-SLOW[1])/(FAST[0]-SLOW[0])
AT_REST = SLOW[1]-SLOPE*SLOW[0]

# "Good enough to replay": would playing this label be recognisably the same gesture?
REPLAY_START_US, REPLAY_LIFT_US = 17_000, 33_000
REPLAY_FACTOR = 2.5   # 5% where a label must be within 2%


def allowed_error(speed):
    """Allowed position error at a finger speed in screens per second."""
    return AT_REST+SLOPE*np.asarray(speed, float)


def step_speeds(times_us, xy):
    """Screens per second between each position and the next."""
    distance = np.linalg.norm(np.diff(np.asarray(xy, float), axis=0), axis=1)
    return distance*1e6/np.maximum(1, np.diff(np.asarray(times_us, np.int64)))


def sample_speeds(times_us, xy):
    """Speed at each position: the faster of the moves into and out of it."""
    steps = step_speeds(times_us, xy)
    return np.maximum(np.r_[0., steps], np.r_[steps, 0.])


def speeds_near(contact, times_us, reach_us=REPLAY_START_US):
    """Fastest movement of a touch within ``reach_us`` of each time.

    A label may start up to ``reach_us`` early or late, so it is judged by the
    speed of the movement it could be aligned with.
    """
    rows = [*contact["samples"], [contact["up_us"], *contact["lift_xy"]]]
    t = np.asarray([r[0] for r in rows], np.int64)
    speeds = step_speeds(t, [r[1:] for r in rows])
    times = np.asarray(times_us, np.int64)[:, None]
    near = (t[:-1] <= times+reach_us) & (t[1:] >= times-reach_us)
    return np.where(near, speeds, 0.).max(axis=1, initial=0.)
