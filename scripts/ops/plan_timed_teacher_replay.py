"""Place a complete human-video timed teacher excerpt in a finite Pico capture plan."""
import argparse
from bisect import bisect_right
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import re

from collect_timed_pico_capture import file_hash, load, verify_plan
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed
from trueskate_ai.control.live_touch import SPIN_POINT
from trueskate_ai.data.control_hitboxes import spin_tap_point
from trueskate_ai.excluded_footage import why_excluded
from trueskate_ai.idm.timed_contacts import validate_labels


MAX_XY_ERROR = .002  # Euclidean distance in normalized screen coordinates.
# V3 paths are decoded as a staircase of small holds. Copying it needs more vertices
# than the 5 ms report grid holds, so smooth replays follow it with a few lines.
SMOOTH_XY = .01  # add a vertex where a line strays further than this
# 2 ms reports between vertices: two video frames. V3 moves once per frame, so a
# shorter gap copies its stops and jumps, and the labeller refuses the jumps as too fast.
SMOOTH_GAP = 17
SMOOTH_MAX_ERROR = .05  # refuse lines that leave the source path by more than this
# V3 moves once per video frame, so a fast gesture is a series of jumps, and a line
# differs from them at any one instant. Bounding that tightly rejected 56% of the
# longest gestures. This only refuses a leap no finger makes.
SMOOTH_MAX_LEAP = .15
ORIGIN_US = 1_000_000 + sched.BOARD_PHASE_US


def load_sources(recordings, export, source_ids=None):
    """Resolve each original movie and source-family graph once for batch proposal."""
    manifest, raw = load(recordings), load(export)
    rows = manifest['recordings']
    records = {row['id']: row for row in rows}
    if len(rows) != len(records):
        raise ValueError('missing or duplicate recording identity')
    excluded = {item['id'] for item in manifest.get('excluded', [])}
    if raw.get('schema') != 'pico-timed-expert-export-v1' or not re.fullmatch('[0-9a-f]{64}', raw['checkpoint']):
        raise ValueError('expected a timed teacher export with a checkpoint digest')
    ruled_out = {row['id'] for row in rows
                 if row.get('origin') == 'human' and why_excluded((recordings.parent / row['video']).resolve())}
    excluded |= ruled_out
    selected = [s for s in raw['gesture_files'] if s not in ruled_out] if source_ids is None else list(source_ids)
    if len(set(selected)) != len(selected):
        raise ValueError('duplicate requested source')
    for source_id in selected:
        if source_id not in records:
            raise ValueError('missing or duplicate recording identity')
        if records[source_id].get('origin') != 'human' or source_id in excluded:
            raise ValueError('source must be an included human recording')
        if source_id not in raw['gesture_files']:
            raise ValueError('missing teacher export for source')

    # Identify copies by actual file content and fragments by their declared source.
    # Explicit assignments already used for model training may never be reassigned.
    hashes, groups, neighbors, by_id = {}, {}, {}, {}
    for item in rows:
        if item.get('origin') != 'human':
            continue
        video = (recordings.parent / item['video']).resolve()
        if video not in hashes:
            hashes[video] = file_hash(video)
        digest = hashes[video]
        by_id[item['id']] = digest
        keys = [('video', digest), ('recording', item.get('source_recording') or item['id'])]
        if item.get('seed_family'):
            keys.append(('family', item['seed_family']))
        for key in keys:
            if groups.setdefault(key, item['split']) != item['split']:
                raise ValueError('source family or duplicate video crosses manifest splits')
            neighbors.setdefault(key,set()).update(keys)

    sources = {}
    manifest_digest = file_hash(recordings)
    for source_id in selected:
        row = records[source_id]
        video_digest = by_id[source_id]
        label_file = export.parent / raw['gesture_files'][source_id]
        labels = validate_labels(load(label_file))
        teacher = labels['source']
        if teacher.get('kind') != 'model1-prediction' or teacher.get('checkpoint') != raw['checkpoint']:
            raise ValueError('contact file is not a prediction from this export checkpoint')
        if teacher.get('video_sha256') != video_digest or row.get('video_sha256', video_digest) != video_digest:
            raise ValueError('teacher prediction and original human video differ')
        family = {('video',video_digest)}
        pending = list(family)
        while pending:
            relatives = neighbors[pending.pop()] - family
            family.update(relatives)
            pending.extend(relatives)
        existing = {v for k,v in family if k=='family'}
        if len(existing)>1:
            raise ValueError('linked human sources declare inconsistent seed families')
        identity = next(iter(existing)) if existing else min(v for k,v in family if k=='video')
        sources[source_id] = labels, dict(source_id=source_id,
            source_recording=row.get('source_recording') or source_id,
            source_collection=row.get('source_collection') or recordings.parent.name, source_split=row['split'],
            split=row['split'], seed_family=identity,
            source_park=row.get('park'), source_device=row.get('device'), source_deck=row.get('deck','unknown'),
            video_sha256=video_digest, gesture_sha256=file_hash(label_file), source_manifest_sha256=manifest_digest,
            label_origin='model1-prediction', teacher=dict(teacher))
    return sources


def load_source(recordings, export, source_id):
    return load_sources(recordings, export, [source_id])[source_id]


def excerpt(labels, lo, hi):
    if not all(labels['tracks_known']) or not any(a <= lo < hi <= b+1 for a,b in labels['valid_intervals_us']):
        raise ValueError('excerpt must have continuous supported time on all three source tracks')
    selected = [(i,c) for i,c in enumerate(labels['contacts']) if c['down_us'] < hi and c['up_us'] > lo]
    if not selected or any(c['down_us'] < lo or c['up_us'] > hi for _,c in selected):
        raise ValueError('select complete contacts including overlaps in the native-video interval')
    return selected


def review_template(source, lo, hi, selected):
    return dict(schema='pico-timed-excerpt-review-v1', source_id=source['source_id'],
        video_sha256=source['video_sha256'], gesture_sha256=source['gesture_sha256'],
        checkpoint=source['teacher']['checkpoint'], interval_us=[lo,hi],
        contacts=[dict(index=i, track=c['track'], down_us=c['down_us'], up_us=c['up_us'],
                       role='spin' if c['track']==2 else 'unknown', geometry_status='unreviewed')
                  for i,c in selected])


def review_contacts(template, review):
    if review is None:
        return template['contacts']
    if any(review.get(k) != v for k,v in template.items() if k != 'contacts'):
        raise ValueError('review belongs to a different teacher, human recording or time interval')
    if len(review['contacts']) != len(template['contacts']):
        raise ValueError('review must include every selected contact')
    for row, expected in zip(review['contacts'], template['contacts'], strict=True):
        if any(row.get(k) != expected[k] for k in ('index','track','down_us','up_us')):
            raise ValueError('reviewed contact index, track or time changed')
        roles = ('spin',) if row['track'] == 2 else ('index','middle','unknown')
        if row.get('role') not in roles or row.get('geometry_status') not in ('as_proposed','unreviewed'):
            raise ValueError('unsupported role or geometry review; select an approved excerpt')
    return review['contacts']


def board_fingers(selected, roles):
    """Keep an overlapping pair on distinct channels when only one identity is known."""
    fingers = {i:c['track'] for i,c in selected}
    overlapping = []
    end = None
    for (i,c),row in sorted(zip(selected,roles,strict=True),key=lambda pair:pair[0][1]['down_us']):
        if c['track']==2:
            continue
        if end is None or c['down_us']>=end:
            overlapping.append([])
            end = c['up_us']
        overlapping[-1].append((i,c['track'],row['role']))
        end = max(end,c['up_us'])
    for group in overlapping:
        swaps = {track != ('index','middle').index(role) for _,track,role in group if role!='unknown'}
        if len(swaps)>1:
            raise ValueError('review assigns overlapping source contacts to conflicting board fingers')
        if swaps=={True}:
            for i,track,_ in group:
                fingers[i] = 1-track
    return fingers


def path_error(points, vertices):
    """Furthest any source point lies from the line through the vertices, ignoring time."""
    def distance(p, a, b):
        dx, dy = b[0]-a[0], b[1]-a[1]
        f = max(0, min(1, ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/((dx*dx+dy*dy) or 1)))
        return math.hypot(a[0]+f*dx-p[0], a[1]+f*dy-p[1])
    return max(min(distance(p, a, b) for a, b in zip(vertices, vertices[1:])) for p in points)


def smooth_pins(points_at, slots, first, last, start, end):
    """Vertices of the fewest-split line fit to the held path, at least SMOOTH_GAP apart."""
    pins = {0: (first, start), len(slots)-1: (last, end)}
    pending = [(0, len(slots)-1)]
    while pending:
        a, b = pending.pop()
        (t0, xy0), (t1, xy1) = pins[a], pins[b]
        def stray(j):
            f = (slots[j]+timed.STEP_US//2-t0)/(t1-t0)
            return math.hypot(*(p+f*(q-p)-r for p, q, r in zip(xy0, xy1, points_at[j])))
        distance, i = max(((stray(j), j) for j in range(a+SMOOTH_GAP, b-SMOOTH_GAP+1)), default=(0, None))
        if distance > SMOOTH_XY:
            pins[i] = (slots[i]+timed.STEP_US//2, points_at[i])
            pending.extend(((a, i), (i, b)))
    return pins


def compact_contact(raw, board_times, max_error, *, smooth=False):
    """Fit the board interpolation to held source positions at every active report.

    ``smooth`` fits lines to a board contact of 10 ms or more and records the error;
    endpoints and times stay exact. Shorter contacts keep the exact copy.
    """
    first, last = board_times[0], board_times[-1]
    down, lift = timed._nearest_slot(first), timed._nearest_slot(last)
    slots = list(range(down, lift, timed.STEP_US))
    if not slots:
        raise ValueError('contact has no active report on the 2 ms board grid')
    points = list(zip(raw['xs'],raw['ys'],strict=True))
    quantized = [tuple(timed._hid(v) for v in xy) for xy in points]
    # Compare against unquantized targets, including the possible early rounded down.
    sample_times = board_times[:-1]
    target = [points[max(0,bisect_right(sample_times,s)-1)] for s in slots]
    def error(hid, xy):
        return math.hypot(hid[0]/10000-xy[0], hid[1]/10000-xy[1])
    smooth = smooth and raw['finger'] < 2 and last-first >= 10_000
    if smooth:
        max_error = SMOOTH_MAX_LEAP
        target[-1] = points[-1]
    elif (error(quantized[0],target[0]) > max_error or error(quantized[-1],target[-1]) > max_error
            or (len(slots)==1 and quantized[0] != quantized[-1])):
        raise ValueError('board-pinned down/lift differs from held source beyond the replay bound')
    # An interior vertex at the report midpoint pins that slot in the firmware model.
    pins = {0: (first, points[0]), len(slots)-1: (last, points[-1])}
    if smooth:
        pins = smooth_pins(target, slots, first, last, points[0], points[-1])
    pending = [] if smooth else [(0,len(slots)-1)]
    while pending:
        a,b = pending.pop()
        if b <= a+1:
            continue
        t0,xy0 = pins[a]
        t1,xy1 = pins[b]
        segment = timed.Segment(0,t0,t1,slots[a],slots[b],
            tuple(map(timed._hid,xy0)),tuple(map(timed._hid,xy1)))
        distance,i = max((error(segment.xy_at(slots[j]),target[j]),j) for j in range(a+1,b))
        if distance > max_error:
            pins[i] = (slots[i]+timed.STEP_US//2,target[i])
            pending.extend(((a,i),(i,b)))
    vertices = [pins[k] for k in sorted(pins)] if len(slots)>1 else [(first,points[0]),(last,points[-1])]
    result = dict(raw, times_ms=[(t-first)/1000 for t,_ in vertices],
        xs=[xy[0] for _,xy in vertices], ys=[xy[1] for _,xy in vertices])
    compiled = timed.compile_path([result], ORIGIN_US)
    finger = raw['finger']
    measured = []
    for s,xy in zip(slots,target,strict=True):
        state = compiled.state_at(s)
        if state.mask != 1<<finger:
            raise ValueError('compiled replay changed active source track')
        measured.append(error(state.coords[2*finger:2*finger+2],xy))
    if max(measured)>max_error or compiled.first_slot_us!=down or compiled.lift_slot_us!=lift:
        raise ValueError('compiled replay exceeds its declared clock or position bound')
    result['replay_fidelity'] = dict(source_samples=len(points)-1, vertices=len(vertices),
        reports=len(slots), max_xy_error=max(measured), xy_error_bound=max_error,
        down_rounding_us=down-first, lift_rounding_us=lift-last)
    if smooth:
        strayed = path_error(points, [xy for _,xy in vertices])
        if strayed > SMOOTH_MAX_ERROR:
            raise ValueError('smoothed replay leaves the source path')
        result['replay_fidelity'].update(method='smoothed', max_path_error=strayed)
    return result


def replace_sequence(plan, sequence_id, labels, source, lo, hi, variation, review=None, max_error=MAX_XY_ERROR,
                     smooth=False):
    verify_plan(plan)
    if source['split'] != plan['split']:
        raise ValueError('human-video replay and template split differ')
    if not 0 < max_error <= MAX_XY_ERROR or not math.isfinite(max_error):
        raise ValueError(f'position tolerance must be positive and at most {MAX_XY_ERROR}')
    if variation not in sched.VARIANT_MIX:
        raise ValueError('unknown human variation')
    plan = deepcopy(plan)
    seqs = plan['sequences']
    seq = next((s for s in seqs if s['sequence_id']==sequence_id),{})
    if seq.get('origin')!='human-derived' or seq.get('source_class')!='varied_play':
        raise ValueError('choose a varied human-derived slot in the existing plan')
    old = [g for g in plan['gestures'] if g['sequence_id']==sequence_id]
    others = [g for g in plan['gestures'] if g['sequence_id']!=sequence_id]
    start = min(g['onset_ms'] for g in old)
    end = next(right for left,right in sched.training_intervals(plan['duration_ms'],plan.get('timing_profile')) if left <= start < right)
    end = min([end]+[g['onset_ms'] for g in others if g['onset_ms']>start])
    selected = excerpt(labels,lo,hi)
    roles = review_contacts(review_template(source,lo,hi,selected),review)
    fingers = board_fingers(selected,roles)
    rng = random.Random(f"{plan['seed']}/{sequence_id}/{source['gesture_sha256']}/{lo}/{hi}/{variation}")
    transform = sched.human_perturbation(rng, variation)
    if start+(hi-lo)*transform['time_scale']/1000 > end:
        raise ValueError('complete transformed interval exceeds its bounded sequence slot')
    def board(t):
        return ORIGIN_US+round(start*1000)+round((t-lo)*transform['time_scale'])
    gestures = []
    for (i,c),row in zip(selected,roles,strict=True):
        track, role = c['track'],row['role']
        times = [board(s[0]) for s in c['samples']]+[board(c['up_us'])]
        points = [s[1:] for s in c['samples']]+[c['lift_xy']]
        if track==2:
            # Jittered-spin templates press each replayed spin at its own seeded point.
            spin = (spin_tap_point(random.Random(f"{plan['spin_tap']['rng_key']}/replay/{sequence_id}/{i}"))
                    if plan.get('spin_tap') else SPIN_POINT)
            xs,ys = [spin[0]]*len(points),[spin[1]]*len(points)
        else:
            xs,ys = sched.transform_points(points,transform)
        raw = dict(finger=fingers[i], source_track=track, family='timed-teacher', role=role,
            role_source='fixed_spin' if track==2 else 'unassigned' if role=='unknown' else 'manual',
            source_geometry_status=row['geometry_status'], source_gesture_index=i,
            source_down_us=c['down_us'], source_up_us=c['up_us'], sequence_id=sequence_id,
            gesture_id=f'{sequence_id}-{len(gestures):02d}', purpose='training',
            onset_ms=(times[0]-ORIGIN_US)/1000, times_ms=[(t-times[0])/1000 for t in times],xs=xs,ys=ys)
        sched.check_geometry([raw])
        gestures.append(compact_contact(raw,times,max_error,smooth=smooth))
    seqs[seqs.index(seq)] = dict(source, origin='human-derived', source_class='varied_play',
        source_outcome='unrated', source_episode_id=f"{source['source_id']}@{lo}-{hi}us",
        source_gesture_indices=[i for i,_ in selected], source_interval_us=[lo,hi],
        sequence_id=sequence_id, gesture_ids=[g['gesture_id'] for g in gestures],
        variation=variation, perturbation=transform)
    plan['gestures'] = sorted(others+gestures,key=lambda g:(g['onset_ms'],g['finger']))
    # Never repaired: an excerpt that leaves a finger lifted under 25 ms is rejected.
    sched.check_same_finger_gaps(plan['gestures'])
    plan['realized_human_sources'] = [dict(source=s['source_id'],source_class=s['source_class'],
        outcome=s['source_outcome'],source_group=s.get('source_episode_id'),original_indices=s['source_gesture_indices'])
        for s in seqs if s['origin']=='human-derived']
    plan['preflight']['nominal_60hz_windows'] = verify_plan(plan)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('recordings','export','plan'):
        p.add_argument('--'+name,required=True,type=Path)
    for name in ('source','sequence'):
        p.add_argument('--'+name,required=True)
    for name in ('from-us','to-us'):
        p.add_argument('--'+name,required=True,type=int)
    p.add_argument('--variation',choices=sched.VARIANT_MIX,default='exact')
    p.add_argument('--max-xy-error',type=float,default=MAX_XY_ERROR)
    p.add_argument('--review',type=Path,help='manually filled contact review for this exact excerpt')
    output = p.add_mutually_exclusive_group(required=True)
    output.add_argument('--out',type=Path,help='new finite capture schedule')
    output.add_argument('--write-review',type=Path,help='write a finger and geometry review template')
    args = p.parse_args()
    labels,source = load_source(args.recordings,args.export,args.source)
    if args.write_review:
        data = review_template(source,args.from_us,args.to_us,excerpt(labels,args.from_us,args.to_us))
    else:
        data = replace_sequence(load(args.plan),args.sequence,labels,source,args.from_us,args.to_us,
            args.variation,load(args.review) if args.review else None,args.max_xy_error)
    with (args.out or args.write_review).open('x') as handle:
        json.dump(data,handle,indent=2,allow_nan=False)
        handle.write('\n')


if __name__=='__main__':
    main()
