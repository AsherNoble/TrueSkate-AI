"""Prepare a 42-second copy of an existing 50:50 Pico plan by moving complete sequences."""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

from collect_timed_pico_capture import verify_plan
from trueskate_ai.collection import pico_training_schedule as sched


def compact_plan(original, *, profile=sched.COMPACT_PROFILE):
    verify_plan(original)
    if original['duration_ms'] != sched.DURATION_MS or original['requested_mix']['human-derived'] != .5:
        raise ValueError('the compact fallback takes an original 52-second 50:50 plan')
    if profile not in sched.COMPACT_PROFILES:
        raise ValueError('unknown compact timing profile')
    plan = deepcopy(original)
    groups = defaultdict(list)
    for gesture in plan['gestures']:
        if gesture['purpose'] == 'training':
            groups[gesture['sequence_id']].append(gesture)
    banks=[]
    for old in sched.TRAINING_INTERVALS:
        bank = []
        for group in groups.values():
            first = min(g['onset_ms'] for g in group)
            last = max(sched.end_ms(g) for g in group)
            if old[0] <= first <= last <= old[1]:
                bank.append((first, last, group))
        if len(bank) != 5:
            raise ValueError('expected five complete sequences per original training block')
        banks.append(sorted(bank,key=lambda row:row[0]))
    if sum(len(group) for bank in banks for _,_,group in bank) != sum(map(len,groups.values())):
        raise ValueError('training sequence crosses a calibration block')
    intervals=sched.COMPACT_PROFILES[profile]
    complete=[row for bank in banks for row in bank]
    # Preserve chronological order and entire source sequences. The symmetric
    # profile retains its historic 5/5 partition byte for byte. The smoke
    # profile places more sequences in the wider first band, trying a finite
    # deterministic set of partitions rather than clipping or shortening paths.
    partitions=(10,) if profile==sched.CONTINUOUS_PROFILE else ((5,) if profile==sched.COMPACT_PROFILE else (6,7,5,8,4,9,3,2,1))
    errors=[]
    for count in partitions:
        training=[]
        try:
            placed_banks=(complete,) if profile==sched.CONTINUOUS_PROFILE else (complete[:count],complete[count:])
            for bank,compact in zip(placed_banks,intervals,strict=True):
                slack=compact[1]-compact[0]-sum(last-first for first,last,_ in bank)
                gap=slack/(len(bank)+1)
                if .8*gap<2:
                    raise ValueError('complete sequences leave insufficient neutral time for the 2 ms grid')
                # Keep the original USB-grid translation and end margin.
                cursor=compact[0]+gap
                for first,last,group in bank:
                    shift=2*round((cursor-first)/2)
                    training.extend(sched.shifted(group,shift))
                    cursor+=last-first+(gap if profile==sched.CONTINUOUS_PROFILE else .8*gap)
            candidate=dict(plan,timing_profile=profile,duration_ms=sched.COMPACT_DURATION_MS,
                scheduled_training_intervals_ms=intervals,
                gestures=sorted(sched.calibration(sched.COMPACT_DURATION_MS,profile)+training,
                                key=lambda g:(g['onset_ms'],g['finger'])))
            candidate['preflight']=dict(plan['preflight'])
            if profile==sched.CONTINUOUS_PROFILE:
                candidate['preflight'].update(calibration_fit_gestures=0,calibration_check_gestures=0)
            candidate['preflight']['nominal_60hz_windows']=verify_plan(candidate)
            return candidate
        except ValueError as exc:
            errors.append(f'{count}/{10-count}: {exc}')
    raise ValueError('no complete compact partition passed existing preflight: '+'; '.join(errors))


def compact_file(source, out, *, profile=sched.COMPACT_PROFILE):
    original = source.read_bytes()
    plan = compact_plan(json.loads(original),profile=profile)
    plan['timing_parent_sha256'] = hashlib.sha256(original).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=out.parent) as staged:
        json.dump(plan, staged, indent=2, allow_nan=False)
        staged.write('\n')
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, out)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path, help='existing 52-second timed capture plan')
    parser.add_argument('--out', required=True, type=Path, help='new private capture plan')
    parser.add_argument('--profile',choices=tuple(sched.COMPACT_PROFILES),default=sched.COMPACT_PROFILE)
    args = parser.parse_args()
    result = compact_file(args.plan, args.out,profile=args.profile)
    print(json.dumps(dict(duration_ms=result['duration_ms'], split=result['split'], seed=result['seed'],
                          nominal_windows=result['preflight']['nominal_60hz_windows'])))
