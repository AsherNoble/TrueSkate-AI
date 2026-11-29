"""Export Pico→UIKit hand references and compare two isolated hand→UIKit contacts.

Both runs use the signed helper, portrait XR2, the same normalized screen axes and
one phone clock per run. Relative alignment uses only the first registered press.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .analyze import analyze_trace, phone_contacts
from .clock_envelope import read_lines
from .export_game_labels import digest, load, source_contacts
from .reviewed_motion import PHASE

ROLES = ('index', 'middle')


def phone_traces(rows):
    if {(r['width'], r['height']) for r in rows if r.get('kind') == 'geometry'} != {(414, 896)}:
        raise ValueError('requires portrait XR2 receiver geometry')
    touches = [r for r in rows if r.get('kind') == 'touch']
    if not touches or len({r['run'] for r in touches}) != 1:
        raise ValueError('requires one identified receiver session with touches')
    for r in touches:
        if (r['touch_type'] != 0 or not np.isfinite(r['sample_uptime_s']) or
                not all(0 <= r[k] <= 1 for k in ('x', 'y'))):
            raise ValueError('invalid receiver coordinates, time or touch type')
    return phone_contacts(touches)


def samples(trace):
    down = trace[0]['sample_uptime_s']
    return [dict(t_us=(r['sample_uptime_s']-down)*1e6,
                 **{k:r[k] for k in ('sample_uptime_s', 'phase', 'x', 'y', 'point_role',
                                       'callback_uptime_s', 'callback_id')}) for r in trace]


def export(folder, seed_file):
    plan, seed = load(folder/'plan.json'), load(seed_file)
    if plan.get('phase') != PHASE or seed.get('split') != 'train' or seed.get('seed') != 44:
        raise ValueError('expected reviewed movement receiver and reviewed train seed 44')
    checked = analyze_trace(folder)
    if not (checked['usb_matches_schedule'] and checked['raw_lifts_match']):
        raise ValueError('receiver does not reproduce the USB schedule')
    usb = {c['gesture']['gesture_id']:c for c in source_contacts(load(folder/'receipts.json'), plan)}
    by_phone_id = phone_traces(read_lines(folder/'phone.jsonl'))
    seed_gestures = {g['gesture_id']:g for g in seed['gestures']}
    sequences = {s['sequence_id']:s for s in seed['sequences']}
    captures = []
    for observation in checked['observations']:
        label = observation['condition']
        prefix = 'reviewed-train-044-'
        if not label.startswith(prefix):
            continue
        if not (observation['phone_matched'] and observation['all_usb_positions_resolved']):
            raise ValueError('reviewed contact lacks a complete matching phone path')
        contact = usb[observation['id']]
        probe = contact['gesture']
        source = seed_gestures[label.removeprefix(prefix)]
        if (any(source[k] != probe[k] for k in ('finger', 'xs', 'ys', 'times_ms')) or
                (source['onset_ms']-probe['onset_ms']) % 2 or source['role'] != ROLES[source['finger']]):
            raise ValueError('receiver replay differs from reviewed seed')
        sequence = sequences[source['sequence_id']]
        trace = by_phone_id[observation['phone_id']]
        captures.append(dict(track=source['finger'], role=source['role'], role_source=source['role_source'],
            source={k:sequence[k] for k in ('source_id','source_recording','source_collection','source_filename',
                  'source_split','source_device','source_park','source_outcome','label_origin','teacher','teacher_flags',
                  'variation','perturbation','video_sha256')},
            seed_gesture_id=source['gesture_id'], source_gesture_index=source['source_gesture_index'],
            seed_onset_ms=source['onset_ms'], helper_onset_ms=probe['onset_ms'],
            authored_waypoints={k:source[k] for k in ('times_ms','xs','ys')},
            usb=dict(path=[dict(submit_us=s,complete_us=t,x_raw=x,y_raw=y) for s,t,x,y in contact['path']],
                     lift_complete_us=contact['lift'][1],lift_xy=contact['lift_xy'],xy_divisor=10000),
            measured=dict(contact_id=observation['phone_id'],press_uptime_s=trace[0]['sample_uptime_s'],
                          lift_uptime_s=trace[-1]['sample_uptime_s'],samples=samples(trace)),
            receiver_errors={k:observation[k] for k in ('max_phone_to_nearest_usb_xy',
                'sample_minus_usb_down_ms','sample_minus_usb_lift_ms','max_same_time_completed_usb_error_xy')}))
    if [c['role'] for c in captures] != list(ROLES):
        raise ValueError('required measured index-then-middle pair missing')
    first, second = [c['measured'] for c in captures]
    gap_s = second['press_uptime_s']-first['lift_uptime_s']
    recipe = dict(gestures=[], delays=[gap_s], spin={'enabled':False})
    for c in captures:
        measured = c['measured']
        trace = measured['samples']
        duration_s = measured['lift_uptime_s']-measured['press_uptime_s']
        measured['press_from_first_us'] = (measured['press_uptime_s']-first['press_uptime_s'])*1e6
        measured['lift_from_first_us'] = (measured['lift_uptime_s']-first['press_uptime_s'])*1e6
        recipe['gestures'].append(dict(points=[[r['x'], r['y']] for r in trace],
                                       duration=duration_s, easing_power=1.0))
        uniform = np.linspace(0, duration_s*1e6, len(trace))
        c['recipe_max_waypoint_time_error_us'] = float(max(abs(uniform-[r['t_us'] for r in trace])))
    return dict(schema='xr2-hand-touch-reference-v1', source_capture=folder.name, screen_points=[414,896],
        axes='portrait, normalized x increases right and y increases down',
        clock='XR2 UIKit sample uptime. t_us is relative to each finger’s registered press.',
        measurement='Pico-generated UIKit touch. Mechanical contact and hand motion were not measured.',
        schedule='Index then middle in the isolated receiver sequence; each came from a separate human-derived replay.',
        input_sha256={name:digest(folder/name) for name in ('phone.jsonl','plan.json','receipts.json')},
        seed_sha256=digest(seed_file), contacts=captures, gesture_recipe=recipe)


def arrays(trace):
    t = np.array([r['t_us'] for r in trace])
    xy = np.array([[r['x'], r['y']] for r in trace])
    if len(t)<2 or not np.isfinite(t).all() or t[0]!=0 or t[-1]<=0 or np.any(np.diff(t)<0):
        raise ValueError('invalid relative touch times')
    if not np.all((xy>=0) & (xy<=1)):
        raise ValueError('invalid normalized touch coordinates')
    if np.any((np.diff(t)==0) & np.any(np.diff(xy,axis=0)!=0,axis=1)):
        raise ValueError('distinct positions at identical sample time')
    keep = np.r_[True, np.diff(t)>0]
    return t[keep], xy[keep]


def compare(reference, rows, role_ids):
    if (reference.get('schema')!='xr2-hand-touch-reference-v1' or set(role_ids)!=set(ROLES)
            or [c['role'] for c in reference['contacts']]!=list(ROLES)):
        raise ValueError('requires a hand reference and both anatomical roles')
    seen = phone_traces(rows)
    if len(seen)!=2 or set(seen)!=set(role_ids.values()):
        raise ValueError('isolated hand recording requires two identified contacts and no extras')
    first = min(t[0]['sample_uptime_s'] for t in seen.values())
    results = []
    for c in reference['contacts']:
        role, target = c['role'], c['measured']
        trace = seen[role_ids[role]]
        t, xy = arrays(target['samples'])
        h, points = arrays(samples(trace))
        overlap = min(t[-1], h[-1])
        ticks = np.union1d(t[t<=overlap], h[h<=overlap])
        axes = [np.interp(ticks,t,xy[:,i])-np.interp(ticks,h,points[:,i]) for i in range(2)]
        error = np.hypot(*axes)
        results.append(dict(role=role, target_samples=len(t), observed_samples=len(h),
            registered_down_error_us=(trace[0]['sample_uptime_s']-first)*1e6-target['press_from_first_us'],
            registered_lift_error_us=(trace[-1]['sample_uptime_s']-first)*1e6-target['lift_from_first_us'],
            duration_error_us=h[-1]-t[-1], press_error_xy=float(np.linalg.norm(xy[0]-points[0])),
            lift_error_xy=float(np.linalg.norm(xy[-1]-points[-1])),
            max_press_aligned_interpolated_error_xy=float(error.max()),
            common_duration_us=float(overlap), reference_max_gap_us=float(np.diff(t).max()),
            hand_max_gap_us=float(np.diff(h).max())))
    return dict(schema='xr2-hand-touch-comparison-v1', alignment='first registered press per recording',
                roles_from_operator=role_ids, contacts=results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    make=sub.add_parser('export')
    make.add_argument('receiver',type=Path)
    make.add_argument('seed',type=Path)
    compare_run=sub.add_parser('compare')
    compare_run.add_argument('reference',type=Path)
    compare_run.add_argument('phone_jsonl',type=Path)
    for role in ROLES: compare_run.add_argument('--'+role+'-id',type=int,required=True)
    for cmd in (make,compare_run): cmd.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    if args.operation=='export':
        result=export(args.receiver,args.seed)
    else:
        result=compare(load(args.reference),read_lines(args.phone_jsonl),dict(index=args.index_id,middle=args.middle_id))
    with args.output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
