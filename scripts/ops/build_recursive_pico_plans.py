#!/usr/bin/env python3
"""Build a deterministic, private seed pool for a finite recursive capture campaign.

Source paths/roles are loaded once per split. Each emitted plan is reviewed-only,
uses at most two active contacts, and admits all three nominal clip lengths on
both the 52-second and compact 42-second authored timelines. Actual capture
and timing admission is still required.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from compact_timed_pico_plan import compact_plan
from trueskate_ai.collection.pico_seed_library import load_parents, SPLITS
from trueskate_ai.collection.pico_training_schedule import make_schedule, reviewed_parents


def build(root, reviews, out, *, start_seed=5000, pilot=(24, 6, 6), bulk=(240, 60, 60), spin_jitter=True):
    snapshot = reviews.read_bytes()
    sidecar = json.loads(snapshot)
    role_proof = dict(schema=sidecar['schema'], revision=sidecar.get('revision'),
                      sha256=sha256(snapshot).hexdigest())
    parents = {split: load_parents(root, split, sidecar) for split in SPLITS}
    eligible = {split: reviewed_parents(rows) for split, rows in parents.items()}
    groups = {}
    for split, rows in eligible.items():
        for row in rows:
            if groups.setdefault(row['seed_family'], split) != split:
                raise ValueError('reviewed human source family spans multiple splits')
    out.mkdir(parents=True, exist_ok=False)
    index = {stage: {split: [] for split in SPLITS} for stage in ('pilot', 'bulk')}
    stats = {'role_review': role_proof, 'source_families': {},
             'planned': {}, 'rejections': {}, 'realized_classes': {}}
    for split, rows in eligible.items():
        stats['source_families'][split] = dict(families=len({p['seed_family'] for p in rows}),
            classes=dict(Counter('varied' if p['source_class']=='varied_play'
                                 else p['source_outcome'] for p in rows)))
    seed = start_seed
    # Pilot first, so its index is published as soon as the smallest tranche exists.
    for stage, counts in (('pilot', pilot), ('bulk', bulk)):
        for split, count in zip(SPLITS, counts, strict=True):
            failures = Counter()
            realized = Counter()
            rows = index[stage][split]
            # Only accepted nominal geometry is written; rejected schedules leave
            # unused seeds, never replacements for a physically attempted recording.
            while len(rows) < count:
                if sum(failures.values()) > max(200, 20*count):
                    raise RuntimeError(f'insufficient {stage}/{split} schedules: {dict(failures)}')
                current, seed = seed, seed+1
                try:
                    plan = make_schedule(current, split, parents[split], human_percent=50,
                        reviewed_only=True, contact_profile='two-active',
                        allow_reviewed_routine_fallback=(split=='test'), spin_jitter=spin_jitter)
                    plan['operator_role_review'] = role_proof
                    compact = compact_plan(plan)
                except ValueError as exc:
                    # Large per-source rejection maps are not necessary to
                    # understand outer candidate attrition.
                    failures[str(exc).split(' after preflight:')[0]] += 1
                    continue
                ident = f'recursive-{current:05d}'
                path = out/f'{ident}.json'
                path.write_text(json.dumps(plan, allow_nan=False)+'\n')
                rows.append(dict(id=ident, plan=str(path.resolve()), seed=current, split=split))
                realized.update('varied' if s['source_class']=='varied_play' else s['source_outcome']
                    for s in plan['sequences'] if s['origin']=='human-derived')
                # compact_plan's independent verification checks clip coverage,
                # reviewed roles and contact safety on the actual fallback shape.
                assert {r['frame_count'] for r in compact['preflight']['nominal_60hz_windows']} == {120,300,600}
            key = f'{stage}/{split}'
            stats['planned'][key] = len(rows)
            stats['rejections'][key] = dict(failures)
            stats['realized_classes'][key] = dict(realized)
            print(key, len(rows), 'candidate rejections', sum(failures.values()), flush=True)
        (out/'index.json').write_text(json.dumps(index, indent=2)+'\n')
        (out/'summary.json').write_text(json.dumps(stats, indent=2)+'\n')
    return index


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence-root', type=Path, required=True)
    p.add_argument('--roles', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--start-seed', type=int, default=5000)
    p.add_argument('--pilot-counts', type=int, nargs=3, default=(24,6,6), metavar=('TRAIN','VAL','TEST'))
    p.add_argument('--bulk-counts', type=int, nargs=3, default=(240,60,60), metavar=('TRAIN','VAL','TEST'))
    p.add_argument('--fixed-spin', action='store_true',
                   help='press spin at the legacy centre point instead of a seeded point in the hitbox')
    args=p.parse_args()
    if any(n < 0 for n in args.pilot_counts+args.bulk_counts):
        p.error('counts must be nonnegative')
    build(args.evidence_root,args.roles,args.out,start_seed=args.start_seed,
          pilot=args.pilot_counts,bulk=args.bulk_counts,spin_jitter=not args.fixed_spin)
