#!/usr/bin/env python3
"""Calibrated coordinate-only XR2 menu navigation.

Screenshots are receipts only: no pixels are read by the selector. The caller
owns the rig exclusively and must seed the initial menu state by inspection.
"""
import argparse
import base64
import hashlib
import json
import random
from pathlib import Path
import time

from record_pico_kickflips import GAME, http
from xr2_touch_timeline.capture_utils import wda_session_id
from trueskate_ai.collection.skateboards import PARKS, SLOTS, validate_slot

WIDTH, HEIGHT = 414, 896
LEASE = Path('/Users/training-server/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording')
INTEGRATION_CASES = ((('park','skateboard'), PARKS[1], 2), (('skateboard','park'), PARKS[2], 4),
                     (('park','skateboard'), PARKS[3], 6), (('skateboard','park'), PARKS[0], 0))


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def point(p):
    if len(p) != 2 or any(type(v) is not int for v in p) or not (0 <= p[0] < WIDTH and 0 <= p[1] < HEIGHT):
        raise ValueError('invalid XR coordinate')


def action(a):
    if a[0] == 'tap' and len(a) == 3:
        point(a[1:])
    elif a[0] == 'drag' and len(a) == 6:
        point(a[1:3]); point(a[3:5])
        if not 0.1 <= a[5] <= 3:
            raise ValueError('invalid calibrated drag duration')
    elif a[0] == 'wait' and len(a) == 2 and 0 <= a[1] <= 30:
        pass
    else:
        raise ValueError('invalid calibrated action')


def read_profile(path):
    p = json.loads(Path(path).read_text())
    if p.get('schema') != 'xr2-fixed-selector-v1' or p.get('viewport') != [WIDTH, HEIGHT]:
        raise ValueError('expected fixed XR2 portrait calibration')
    if p.get('park_filter') != 'All':
        raise ValueError('expected fixed All park filter')
    if set(p['parks']) - set(PARKS):
        raise ValueError('unknown park route')
    if [validate_slot(b['skateboard']) for b in p['skateboards']] != list(SLOTS):
        raise ValueError('expected all six enabled integer slots')
    for key in ('board_open', 'board_home', 'park_open', 'park_home', 'board_close'):
        for a in p[key]:
            action(a)
    for route in [*p['skateboards'], *p['parks'].values()]:
        for a in route['moves']:
            action(a)
        point(route['select'])
    for key in ('tap_wait', 'drag_wait', 'board_settle', 'park_settle'):
        if not 0 <= p[key] <= 30:
            raise ValueError('invalid wait')
    return p


def profile_digest(path):
    read_profile(path)
    d = hashlib.sha256(Path(path).read_bytes())
    d.update(Path(__file__).read_bytes())
    return d.hexdigest()


def required_cases():
    pairs = [(kind, a, b) for kind, items in (('skateboard', SLOTS), ('park', PARKS))
             for a in items for b in items]
    twice = set(random.Random(20261129).sample(pairs, len(pairs)//2))
    return {(kind, a, b, repeat) for kind, a, b in pairs
            for repeat in range(2 if (kind, a, b) in twice else 1)}


def qualified_profile(path, report):
    p = read_profile(path)
    d = json.loads(Path(report).read_text())
    rows = d['transitions']
    if (set(p['parks']) != set(PARKS) or d.get('profile_sha256') != profile_digest(path)
            or {tuple(r['case']) for r in rows if r.get('passed') is True} != required_cases()
            or len(rows) != len(required_cases())
            or {(tuple(r['order']), r['park'], r['skateboard']) for r in d['integration']
                if r.get('passed') is True} != set(INTEGRATION_CASES)
            or len(d['integration']) != len(INTEGRATION_CASES)):
        raise ValueError('fixed selector lacks complete manually verified qualification')


def seed_state(profile, state, park, skateboard):
    p = read_profile(profile)
    if park not in p['parks']:
        raise ValueError('initial park has no calibrated route')
    save(state, dict(schema='xr2-fixed-state-v1', profile_sha256=profile_digest(profile),
                     ready=True, park=park, skateboard=validate_slot(skateboard)))


class Selector:
    def __init__(self, phone, profile, out, guard, *, state, session=None, request=http, sleep=time.sleep):
        self.phone, self.request, self.guard, self.sleep = phone, request, guard, sleep
        self.path, self.state_path = Path(profile), Path(state)
        self.profile = read_profile(self.path)
        self.identity = profile_digest(self.path)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.counter = 0
        self.guard()
        self.session = wda_session_id(phone, request, session)
        self.base = phone + '/session/' + self.session
        rect = request(self.base + '/window/rect', timeout=5)['value']
        if (rect['width'], rect['height']) != (WIDTH, HEIGHT):
            raise ValueError('fixed selector requires XR portrait viewport')
        self.current()

    def current(self):
        state = json.loads(self.state_path.read_text())
        if (state.get('schema') != 'xr2-fixed-state-v1' or state.get('profile_sha256') != self.identity
                or state.get('ready') is not True or state.get('park') not in self.profile['parks']):
            raise ValueError('selection state unknown; manually inspect gameplay and seed state again')
        validate_slot(state['skateboard'])
        return state

    def check_idle(self):
        self.guard()
        if self.request(self.phone+'/wda/locked', timeout=3)['value']:
            raise RuntimeError('XR2 is locked')
        if self.request(self.phone+'/wda/video', timeout=3)['value'] is not None:
            raise RuntimeError('recorder is active')
        if self.request(self.phone+'/wda/activeAppInfo', timeout=3)['value']['bundleId'] != GAME:
            raise RuntimeError('True Skate lost foreground')

    def execute(self, actions):
        for a in actions:
            self.check_idle()
            if a[0] == 'tap':
                self.request(self.base+'/wda/tap', dict(x=a[1],y=a[2]), timeout=8)
                self.sleep(self.profile['tap_wait'])
            elif a[0] == 'press':
                self.request(self.base+'/wda/touchAndHold',dict(x=a[1],y=a[2],duration=a[3]),timeout=8)
                self.sleep(self.profile['tap_wait'])
            elif a[0] == 'drag':
                self.request(self.base+'/wda/dragfromtoforduration',
                             dict(fromX=a[1],fromY=a[2],toX=a[3],toY=a[4],duration=a[5]), timeout=8)
                self.sleep(self.profile['drag_wait'])
            else:
                self.sleep(a[1])

    def shot(self, label):
        self.check_idle()
        self.counter += 1
        path = self.out/f'{self.counter:05d}-{label}.png'
        path.write_bytes(base64.b64decode(self.request(self.phone+'/screenshot', timeout=6)['value'], validate=True))
        return dict(path=str(path.relative_to(self.out.parent)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def select(self, kind, item):
        if kind == 'skateboard':
            return self.select_skateboard(item)
        if kind == 'park':
            return self.select_park(item)
        raise ValueError('unknown selection kind')

    def select_skateboard(self, slot):
        slot = validate_slot(slot)
        route = next(b for b in self.profile['skateboards'] if b['skateboard'] == slot)
        state = self.current()
        save(self.state_path, dict(state, ready=False))
        self.execute(self.profile['board_open'] + self.profile['board_home'] + route['moves'])
        # The already-equipped card's button is EDIT, not SELECT.
        if state['skateboard'] != slot:
            self.execute([['tap', *route['select']]])
        self.sleep(self.profile['board_settle'])
        selected = self.shot(f'board-{slot:02d}-selected')
        self.execute(self.profile['board_close'])
        game = self.shot('board-gameplay')
        save(self.state_path, dict(state, skateboard=slot))
        return dict(kind='skateboard', target=slot, selected=selected, gameplay=game,
                    evidence='fixed coordinate route; unanalysed screenshots')

    def select_park(self, park):
        if park not in self.profile['parks']:
            raise ValueError('park has no fixed calibrated route')
        route = self.profile['parks'][park]
        state = self.current()
        save(self.state_path, dict(state, ready=False))
        self.execute(self.profile['park_open'] + self.profile['park_home'] + route['moves'])
        selected = self.shot('park-card')
        self.execute([['tap', *route['select']]])
        self.sleep(self.profile['park_settle'])
        game = self.shot('park-gameplay')
        save(self.state_path, dict(state, park=park))
        return dict(kind='park', target=park, selected=selected, gameplay=game,
                    evidence='fixed coordinate route; unanalysed screenshots')

    def verify_game(self, kind, target):
        # This is a state assertion and raw receipt, not visual identity verification.
        if self.current()[kind] != target:
            raise ValueError('requested identity differs from tracked selection')
        return self.shot('retained-'+kind)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', type=Path, required=True)
    p.add_argument('--state', type=Path, required=True)
    p.add_argument('--seed-park', choices=PARKS, required=True)
    p.add_argument('--seed-skateboard', type=int, choices=SLOTS, required=True)
    args = p.parse_args()
    seed_state(args.profile, args.state, args.seed_park, args.seed_skateboard)
