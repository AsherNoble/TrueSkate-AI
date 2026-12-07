import random

import numpy as np
import pytest

from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.data import control_hitboxes as hb
from trueskate_ai.idm import timed_contacts
from test_pico_training_schedule import parents


def test_region_is_inset_hitbox_and_contains_legacy_centre():
    assert hb.SPIN_TAP_REGION_HID == (387, 3764, 1445, 4471)
    assert hb.spin_tap_is_valid(tuple(round(v*10000) for v in SPIN_POINT))
    firmware = open('hardware/pico_stream/xr_profile.h').read()
    x0, y0, x1, y1 = hb.SPIN_TAP_REGION_HID
    assert f'spin.x<{x0} || spin.x>{x1} || spin.y<{y0} || spin.y>{y1}' in firmware
    # Every jittered press stays clear of the board region and on the HID grid.
    rng = random.Random(3)
    for _ in range(500):
        x, y = hb.spin_tap_point(rng)
        assert hb.spin_tap_is_valid((round(x*10000), round(y*10000)))
        assert abs(x*10000 - round(x*10000)) < 1e-6 and y < .465


def spin(xy, onset=130):
    return dict(finger=2, onset_ms=onset, times_ms=[0, 600], xs=[xy[0]]*2, ys=[xy[1]]*2)


def test_timed_path_accepts_any_inset_point_but_not_moving_or_outside():
    timed.prepare_gestures([spin((.0387, .3764)), spin((.1445, .4471), onset=900)])
    with pytest.raises(ValueError, match='spin'):
        timed.prepare_gestures([spin((.0386, .40))])
    with pytest.raises(ValueError, match='spin'):
        timed.prepare_gestures([dict(spin((.09, .40)), xs=[.09, .10])])


def test_schedule_jitter_is_seeded_off_by_default_and_keeps_board_geometry():
    fixed = sched.make_schedule(34, 'train', parents())
    jittered = sched.make_schedule(34, 'train', parents(), spin_jitter=True)
    assert jittered == sched.make_schedule(34, 'train', parents(), spin_jitter=True)
    assert 'spin_tap' not in fixed and jittered['spin_tap']['region_hid'] == list(hb.SPIN_TAP_REGION_HID)
    pairs = list(zip(fixed['gestures'], jittered['gestures'], strict=True))
    points = set()
    for a, b in pairs:
        if a['finger'] == 2:
            assert set(zip(a['xs'], a['ys'])) == {SPIN_POINT}
            assert len(set(zip(b['xs'], b['ys']))) == 1
            points.add((b['xs'][0], b['ys'][0]))
            assert {k: v for k, v in a.items() if k not in ('xs', 'ys')} == \
                {k: v for k, v in b.items() if k not in ('xs', 'ys')}
        else:
            assert a == b
    assert len(points) >= 2


def labels(xy):
    return dict(schema=timed_contacts.SCHEMA, timebase='native-video-us', tracks_known=[True]*3,
                roles_known=[False, False], source=dict(kind='test'), valid_intervals_us=[[0, 10]],
                contacts=[dict(track=2, down_us=100, up_us=900, samples=[[100, *xy], [500, *xy]], lift_xy=list(xy))])


def test_labels_accept_recorded_jittered_spin_but_not_outside():
    timed_contacts.validate_labels(labels((.1445, .3764)))
    with pytest.raises(ValueError, match='spin'):
        timed_contacts.validate_labels(labels((.03, .40)))
    bad = labels((.1, .4)); bad['contacts'][0]['samples'][1][1] = .11
    with pytest.raises(ValueError, match='spin'):
        timed_contacts.validate_labels(bad)
