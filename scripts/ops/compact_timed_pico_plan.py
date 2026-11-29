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


def compact_plan(original):
    verify_plan(original)
    if original['duration_ms'] != sched.DURATION_MS or original['requested_mix']['human-derived'] != .5:
        raise ValueError('the compact fallback takes an original 52-second 50:50 plan')
    plan = deepcopy(original)
    groups = defaultdict(list)
    for gesture in plan['gestures']:
        if gesture['purpose'] == 'training':
            groups[gesture['sequence_id']].append(gesture)

    training = []
    for old, compact in zip(sched.TRAINING_INTERVALS, sched.COMPACT_INTERVALS, strict=True):
        bank = []
        for group in groups.values():
            first = min(g['onset_ms'] for g in group)
            last = max(sched.end_ms(g) for g in group)
            if old[0] <= first <= last <= old[1]:
                bank.append((first, last, group))
        if len(bank) != 5:
            raise ValueError('expected five complete sequences per original training block')
        bank.sort(key=lambda row: row[0])
        slack = compact[1] - compact[0] - sum(last-first for first, last, _ in bank)
        gap = slack / (len(bank)+1)
        if .8 * gap < 2:
            raise ValueError('complete sequences leave insufficient neutral time for the 2 ms grid')
        # Put 20% of each interior gap at the end, giving the 600-frame window
        # room for its neutral edge. Translate whole sequences on the USB grid.
        cursor = compact[0] + gap
        for first, last, group in bank:
            shift = 2 * round((cursor-first)/2)
            training.extend(sched.shifted(group, shift))
            cursor += last - first + .8 * gap
    if len(training) != sum(map(len, groups.values())):
        raise ValueError('training sequence crosses a calibration block')
    plan.update(timing_profile=sched.COMPACT_PROFILE, duration_ms=sched.COMPACT_DURATION_MS,
                scheduled_training_intervals_ms=sched.COMPACT_INTERVALS,
                gestures=sorted(sched.calibration(sched.COMPACT_DURATION_MS) + training,
                                key=lambda g: (g['onset_ms'], g['finger'])))
    plan['preflight']['nominal_60hz_windows'] = verify_plan(plan)
    return plan


def compact_file(source, out):
    original = source.read_bytes()
    plan = compact_plan(json.loads(original))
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
    args = parser.parse_args()
    result = compact_file(args.plan, args.out)
    print(json.dumps(dict(duration_ms=result['duration_ms'], split=result['split'], seed=result['seed'],
                          nominal_windows=result['preflight']['nominal_60hz_windows'])))
