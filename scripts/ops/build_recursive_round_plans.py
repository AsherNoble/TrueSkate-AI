#!/usr/bin/env python3
"""Build a fresh pool of continuous 42 s, 5 ms, spin-jittered recursive plans.

Same source library, reviewed roles and 50:50 origin mix as the round-1 pool.
Each seed goes 52 s 2 ms original -> continuous 42 s compact -> 5 ms retime;
all three files and their hashes are kept. Output layout matches round 1's
recursive-continuous-10000 (originals/, 2ms/, top-level 5 ms plans, index.json),
so build_recursive_round_manifest.py and the existing tools can read it.
Offline only; nothing here is a capture or an admission.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from compact_timed_pico_plan import compact_plan
from collect_timed_pico_capture import verify_plan
from trueskate_ai.collection.pico_seed_library import load_parents, SPLITS
from trueskate_ai.collection import pico_training_schedule as sched
from trueskate_ai.control import pico_timed_path as timed

STEP = 5000


def _write(path, plan):
    data = (json.dumps(plan, allow_nan=False) + '\n').encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as sink:
        sink.write(data)
    return sha256(data).hexdigest()


def one(seed, split, parents, role_proof, *, spin_jitter=True):
    original = sched.make_schedule(seed, split, parents, human_percent=50, reviewed_only=True,
                                   contact_profile='two-active',
                                   allow_reviewed_routine_fallback=(split == 'test'),
                                   spin_jitter=spin_jitter)
    original['operator_role_review'] = role_proof
    raw = (json.dumps(original, allow_nan=False) + '\n').encode()
    compact = compact_plan(original, profile=sched.CONTINUOUS_PROFILE)
    compact['timing_parent_sha256'] = sha256(raw).hexdigest()
    physical = timed.retime_plan(compact, STEP)
    windows = verify_plan(physical)
    if {w['frame_count'] for w in windows} != {120, 300, 600}:
        raise ValueError('continuous 5 ms plan lacks a nominal clip length')
    if timed.physical_step(physical, require_version=True) != STEP:
        raise ValueError('retime did not produce a 5 ms plan')
    return original, compact, physical


def build(evidence_root, roles, out, *, start_seed, counts, spin_jitter=True):
    snapshot = roles.read_bytes()
    sidecar = json.loads(snapshot)
    role_proof = dict(schema=sidecar['schema'], revision=sidecar.get('revision'),
                      sha256=sha256(snapshot).hexdigest())
    parents = {split: load_parents(evidence_root, split, sidecar) for split in SPLITS}
    out.mkdir(parents=True, exist_ok=False)
    index = {'pilot': {s: [] for s in SPLITS}, 'bulk': {s: [] for s in SPLITS}}
    stats = dict(role_review=role_proof, start_seed=start_seed, spin_jitter=spin_jitter,
                 profile=sched.CONTINUOUS_PROFILE, report_step_us=STEP, planned={}, rejections={})
    seed = start_seed
    for split, count in zip(SPLITS, counts, strict=True):
        rows = index['bulk'][split]
        failures = Counter()
        while len(rows) < count:
            if sum(failures.values()) > max(200, 20 * count):
                raise RuntimeError(f'insufficient {split} schedules: {dict(failures)}')
            current, seed = seed, seed + 1
            try:
                original, compact, physical = one(current, split, parents[split], role_proof,
                                                  spin_jitter=spin_jitter)
            except ValueError as exc:
                failures[str(exc).split(' after preflight:')[0][:160]] += 1
                continue
            rid = f'recursive-{current:05d}'
            row = dict(id=rid, seed=current, split=split, profile=sched.CONTINUOUS_PROFILE,
                       report_step_us=STEP)
            row['original_sha256'] = _write(out / 'originals' / f'{rid}.json', original)
            row['source_2ms_sha256'] = _write(out / '2ms' / f'{rid}.json', compact)
            row['sha256'] = _write(out / f'{rid}.json', physical)
            row.update(plan=f'{rid}.json', original_plan=f'originals/{rid}.json', source_2ms_plan=f'2ms/{rid}.json')
            rows.append(row)
        stats['planned'][split] = len(rows)
        stats['rejections'][split] = dict(failures)
        print(split, len(rows), 'rejections', sum(failures.values()), flush=True)
    stats['next_seed'] = seed
    (out / 'index.json').write_text(json.dumps(index, indent=2) + '\n')
    (out / 'summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    return index


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence-root', type=Path, required=True)
    p.add_argument('--roles', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start-seed', type=int, required=True)
    p.add_argument('--counts', type=int, nargs=3, required=True, metavar=('TRAIN', 'VAL', 'TEST'))
    p.add_argument('--fixed-spin', action='store_true')
    a = p.parse_args()
    build(a.evidence_root, a.roles, a.out, start_seed=a.start_seed, counts=a.counts,
          spin_jitter=not a.fixed_spin)
