import random

import numpy as np

from trueskate_ai.collection import pico_gestures as pg
from trueskate_ai.collection import pico_labels as pl


def synthetic(seconds=20, seed=4, delay=.12, drift=300e-6):
    """A played schedule with its receipts, and a video whose glow appears `delay` after each report."""
    gestures = pg.schedule(random.Random(seed), seconds)
    knots, first = pg.knots(gestures, seconds)
    origin = 5_000_000
    rows, last = [], None
    for i, knot in enumerate(knots):
        state = [v for f in range(2) for v in (knot.mask >> f & 1, knot.coords[2 * f] if knot.mask >> f & 1 else 0,
                                                 knot.coords[2 * f + 1] if knot.mask >> f & 1 else 0)]
        if state != last:
            rows.append([origin + round(i * 1e6 / 60) + 300, *state])
            last = state
    # down_tick counts from knot 0, so the player's first_tick is 0 here
    meta = dict(player=dict(origin_board_us=origin, first_tick=0), gestures=gestures, transitions=rows)
    pts = np.arange(0, len(knots) / 60 + 1, 1 / 60)
    return meta, pts, delay, drift


def test_frame_states_follow_reports_through_the_clock_map():
    meta, pts, delay, drift = synthetic()
    seconds, states = pl.board_seconds(meta)
    frames = pl.frame_states(meta, pts, delay, drift)
    shown = seconds * (1 + drift) + delay
    for i in range(1, len(seconds) - 1):
        frame = int(np.searchsorted(pts + pl.HALF_FRAME_S, shown[i]))
        if frame < len(pts):
            assert np.allclose(frames[frame], states[i] * (states[i][:, :1] > 0), atol=1e-6)
    assert frames[0].sum() == 0


def test_gesture_events_and_offset_fit_recover_the_delay():
    meta, pts, delay, drift = synthetic()
    events = pl.gesture_events(meta, delay, drift)
    rows = pl.touch_downs(meta)
    assert len(events) == len(rows) == len(meta['gestures'])
    for event, gesture in zip(events, meta['gestures']):
        duration = (gesture['up_tick'] - gesture['down_tick']) * (1 + drift) / 60
        assert np.isclose(event['up_s'] - event['down_s'], duration, atol=2e-6, rtol=0)
    samples = [dict(r, video_s=r['board_s'] * (1 + drift) + delay + random.Random(i).uniform(-.005, .005),
                    first_count=100) for i, r in enumerate(rows)]
    fit = pl.fit_offset(samples, drift)
    assert fit['ok'] and abs(fit['offset_s'] - delay) < .004
    assert abs(pl.pooled_drift([samples]) - drift) < 300e-6
