import random

from trueskate_ai.collection import pico_gestures as pg
from trueskate_ai.data.usable_region import path_is_usable


def test_schedule_is_reproducible_and_stays_in_the_box():
    a = pg.schedule(random.Random(3), 50)
    assert a == pg.schedule(random.Random(3), 50)
    assert len(a) > 20 and {g['finger'] for g in a} == {0, 1}
    for g in a:
        duration = g['times_ms'][-1]
        assert pg.DURATION_MS[0] <= duration <= pg.DURATION_MS[1]
        assert all(b - c >= pg.MIN_SEGMENT_MS - 1e-6 for b, c in zip(g['times_ms'][1:], g['times_ms']))
        assert all(pg.BOX[0] <= x <= pg.BOX[2] for x in g['xs'])
        assert all(pg.BOX[1] <= y <= pg.BOX[3] for y in g['ys'])
        assert path_is_usable(list(zip(g['xs'], g['ys'])))
        assert g['onset_ms'] + duration <= 50_000 - 300


def test_knots_start_with_one_reset_tap_and_label_every_played_gesture():
    gestures = pg.schedule(random.Random(5), 20)
    knots, first = pg.knots(gestures, 20)
    assert first == pg.RESET_TICKS + pg.SETTLE_TICKS and len(knots) == first + 1200
    assert all(k == pg.RESET_KNOT for k in knots[:pg.RESET_TICKS])
    assert all(k.mask == 0 for k in knots[pg.RESET_TICKS:first]) and knots[-1].mask == 0
    for g in gestures:
        bit = 1 << g['finger']
        assert all(knots[t].mask & bit for t in range(g['down_tick'], g['up_tick']))
        assert not knots[g['down_tick'] - 1].mask & bit and not knots[g['up_tick']].mask & bit
        x, y = pg.position(g, (g['down_tick'] - first) * pg.TICK_MS)
        coords = knots[g['down_tick']].coords[2 * g['finger']:2 * g['finger'] + 2]
        assert coords == (round(x * 10000), round(y * 10000))
    assert not any(k.mask & 4 for k in knots)   # the spin finger is never used


def test_every_family_appears_and_keeps_its_shape():
    gestures = [pg.sample_gesture(random.Random(seed)) for seed in range(600)]
    by = {}
    for g in gestures:
        by.setdefault(g['family'], []).append(g)
        assert all(pg.BOX[0] <= x <= pg.BOX[2] for x in g['xs']) and all(pg.BOX[1] <= y <= pg.BOX[3] for y in g['ys'])
        assert pg.DURATION_MS[0] <= g['times_ms'][-1] <= pg.DURATION_MS[1]
        assert all(b - a >= pg.MIN_SEGMENT_MS - 1e-6 for a, b in zip(g['times_ms'], g['times_ms'][1:]))
    assert set(by) == set(pg.FAMILIES)
    assert all(len(set(zip(g['xs'], g['ys']))) == 1 for g in by['tap'])
    assert all(len(g['xs']) >= 4 for g in by['waypoints']) and all(len(g['xs']) >= 6 for g in by['curve'])
    assert all(g['xs'][1] == g['xs'][2] for g in by['pause'])
