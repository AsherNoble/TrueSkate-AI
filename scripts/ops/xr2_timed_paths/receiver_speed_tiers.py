"""Isolated signed-helper 5 ms moving-receiver speed qualification.

No device operations occur here. The existing foreground-only helper runner
may execute one exact reconstructed tier schedule at a time. A failed tier
does not weaken or replace any previously qualified receiver. These checks
qualify measured helper motion, not the separate game-frame/position gate.
"""
from itertools import permutations
from pathlib import Path
import argparse
import json
import math

import numpy as np

from trueskate_ai.collection.pico_training_schedule import preflight
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.control.live_touch import SPIN_POINT

STEP = 5000
TIERS = (3.5, 4., 6., 8.)
PHASES = {f'xr2-receiver-speed-{round(t*1000)}-v1': t for t in TIERS}
LAYOUTS = {(0,), (1,), (2,), (0,1), (0,2), (1,2)}
ANCHORS = ('opening-clock-anchor', 'closing-clock-anchor')
# A small headroom above the actual requested speed allows for completion
# timestamp jitter. At 3.5/s, the nominal 0.018 step is deliberately
# below the game's 0.02 position budget. Faster tiers may still fail game's
# unchanged spatiotemporal gate even if the receiver itself is qualified.
DISPLACEMENT = {3.5: .18, 4.: .215, 6.: .315, 8.: .42}


def build(phase):
    """Original 2 ms source, reconstructed exactly before explicit 5 ms retime."""
    if phase not in PHASES:
        raise ValueError('unknown receiver speed tier')
    tier = PHASES[phase]
    gestures = []
    def add(finger,start,times,xs,ys,name):
        gestures.append(dict(gesture_id=len(gestures)+1,finger=finger,onset_ms=start,
                             times_ms=times,xs=xs,ys=ys,phase_ms=0,condition=name,family=name))
    def anchor(start,name):
        add(0,start,[0,120],[.48,.48],[.59,.59],name)

    anchor(500,ANCHORS[0])
    orders = [(0,), (1,), (2,), *permutations(range(3),2)]
    for trial,order in enumerate(orders):
        start = 1250+1150*trial
        for pos,finger in enumerate(order):
            offset = 160*pos
            duration = 820-90*pos-offset
            name = f'order-{"".join(map(str,order))}-track-{finger}'
            if finger==2:
                add(finger,start+offset,[0,duration],[SPIN_POINT[0]]*2,[SPIN_POINT[1]]*2,name)
            else:
                # 0.942 ms board phase + 1.558 ms vertex offset = the
                # midpoint of a 5 ms slot. Both sweeps have ten equal
                # physical increments (not one abrupt endpoint jump).
                move = 360-offset+1.558
                x = (.35,.68)[finger]
                low = .60-DISPLACEMENT[tier]/2
                high = .60+DISPLACEMENT[tier]/2
                a,b = (low,high) if finger==0 else (high,low)
                add(finger,start+offset,[0,move,move+50,move+150,move+200,duration],
                    [x]*6,[a,a,b,b,a,a],name)
    end = 1250+1150*len(orders)
    anchor(end,ANCHORS[1])
    seconds = math.ceil((end+120)/1000)+1
    preflight(gestures,seconds*1000)
    preflight(gestures,seconds*1000,report_step_us=STEP)
    return dict(version=2,phase=phase,target='standalone-touch-receiver',seconds=seconds,
                board_phase_us=942,reset=False,gestures=gestures)


def physical_plan(phase):
    return timed.retime_plan(build(phase),STEP)


def phase_for(tier):
    return next(phase for phase,t in PHASES.items() if t==tier)


def step_size(contact):
    xy=np.asarray([s[2:] for s in contact['path']],float)/10000
    return float(np.linalg.norm(np.diff(xy,axis=0),axis=1).max(initial=0))


def check_metrics(plan,checked,actual,clock,profiles):
    """Strictly gate every measured trajectory; only complete tiers qualify."""
    from .export_game_labels import path_speed, connected
    tier=PHASES[plan['phase']]
    required=('usb_matches_schedule','raw_lifts_match','phone_matched_all_edges',
              'phone_endpoints_within_tolerance','all_usb_positions_resolved')
    if not all(checked.get(k) is True for k in required):
        raise ValueError('receiver speed tier failed exact USB or phone trajectory checks')
    if (not 0<=clock['worst_absolute_ms']<=5 or not 0<=clock['worst_edge_ms']<=5
            or not np.isfinite(clock['anchor_residuals_ms']).all()
            or max(map(abs,clock['anchor_residuals_ms']))>5):
        raise ValueError('independent receiver sample or edge timing exceeds 5 ms')
    held = {r['gesture']:r for r in clock['gestures']}
    if len(held)!=len(clock['gestures']) or set(profiles)!=LAYOUTS:
        raise ValueError('receiver speed tier missing unique holdout trajectories or layouts')
    gestures=plan['gestures']
    if len(actual)!=len(gestures) or {a['gesture']['gesture_id'] for a in actual}!={g['gesture_id'] for g in gestures}:
        raise ValueError('receiver speed tier lacks every actual planned contact')
    # Group by delivered physical contacts, not merely the intended overlap.
    groups=connected([(a['finger'],a['path'][0][1],a['lift'][1]) for a in actual])
    observations=[];anchor_ids=[];seen_layouts=set()
    for group in groups:
        layout=tuple(sorted({actual[i]['finger'] for i in group}))
        profile=profiles[layout]
        seen_layouts.add(layout)
        if (profile['ok'] is not True or not 0<=profile['position_error']<=.02
                or set(profile['direct_motion'])!={str(f) for f in layout}):
            raise ValueError('receiver speed tier failed direct position/layout check')
        for i in group:
            a=actual[i]; g=a['gesture']; gid=g['gesture_id']; f=a['finger']
            if g['condition'] in ANCHORS:
                if layout!=(0,) or gid in held:raise ValueError('clock anchor must be isolated and excluded from holdouts')
                anchor_ids.append(gid);continue
            h=held.get(gid)
            direct=profile['direct_motion'][str(f)]
            speed=path_speed(a['path'])
            if (h is None or h['samples']!=len(a['path'])+1
                    or not 0<=h['worst_absolute_ms']<=5
                    or not 0<=direct['worst_residual_us']<=5000):
                raise ValueError('receiver speed tier missing full independent sample holdout')
            if f<2 and min(speed,direct['max_speed'],profile['max_speed'][str(f)])<tier:
                raise ValueError('delivered moving contact did not attain its requested speed tier')
            if f==2 and speed!=0:
                raise ValueError('spin probe was not stationary')
            observations.append(dict(gesture=gid,track=f,layout=list(layout),speed=speed,
                                     max_changed_step=step_size(a),sample_worst_ms=h['worst_absolute_ms']))
    if (anchor_ids!=clock['anchors'] or len(anchor_ids)!=2 or seen_layouts!=LAYOUTS
            or {r['gesture'] for r in observations}!=set(held)):
        raise ValueError('receiver speed tier did not reproduce both anchors and every distinct withheld contact')
    return dict(status='receiver-speed-qualified-not-gameplay-admitted',report_step_us=STEP,
                tier=tier,clock_worst_ms=clock['worst_absolute_ms'],contacts=observations,
                layouts={','.join(map(str,k)):v for k,v in profiles.items()},
                game_position_warning='Separate gameplay projection checks remain mandatory; faster physical steps can exceed 0.02.')


def check(folder):
    from .acquisition_clock import load
    from .analyze import analyze_trace
    from .direct_touch_clock import match_contacts,score
    from .export_game_labels import source_contacts,receiver_capabilities
    folder=Path(folder)
    plan=load(folder/'plan.json')
    if plan!=physical_plan(plan.get('phase')):
        raise ValueError('not the exact reconstructed isolated 5 ms speed tier')
    verified=analyze_trace(folder)
    actual=source_contacts(load(folder/'receipts.json'),plan)
    contacts,excluded=match_contacts(folder,require_complete=True)
    if excluded or len(contacts)!=len(actual):
        raise ValueError('receiver speed tier did not resolve every physical contact')
    clock=score(contacts)
    profiles=receiver_capabilities(folder,direct=True,expected_report_step_us=STEP)
    return check_metrics(plan,verified,actual,clock,profiles)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='action',required=True)
    b=s.add_parser('build');b.add_argument('tier',type=float,choices=TIERS)
    c=s.add_parser('check');c.add_argument('folder',type=Path)
    a=p.parse_args(argv)
    result=physical_plan(phase_for(a.tier)) if a.action=='build' else check(a.folder)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
