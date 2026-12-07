#!/usr/bin/env python3
"""Prepare one private 52 s timed Workshop schedule; no hardware or network I/O."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from trueskate_ai.collection.pico_seed_library import load_parents, SPLITS
from trueskate_ai.collection.pico_training_schedule import CONTACT_PROFILES, make_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root', required=True, type=Path)
    parser.add_argument('--roles', type=Path, help='verified human_gesture_roles_v1 export')
    parser.add_argument('--human-percent', type=int, choices=(20,50), default=50,
                        help='human-derived sequences per hundred (default 50; use 20 for the original pilot)')
    parser.add_argument('--reviewed-only', action='store_true',
                        help='use only complete paths assigned an index or middle finger by the operator')
    parser.add_argument('--contact-profile', choices=CONTACT_PROFILES, default='all',
                        help='two-active allows any pair including spin; board-pair omits spin; solo-board allows one board finger')
    parser.add_argument('--fixed-spin', action='store_true',
                        help='press spin at the legacy centre point instead of a seeded point in the hitbox')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new private schedule JSON')
    args = parser.parse_args()
    if args.reviewed_only and args.roles is None:
        parser.error('--reviewed-only requires --roles')
    snapshot = args.roles.read_bytes() if args.roles else None
    review = json.loads(snapshot) if snapshot is not None else None
    parents = load_parents(args.evidence_root, args.split, review)
    plan = make_schedule(args.seed, args.split, parents, human_percent=args.human_percent,
                         reviewed_only=args.reviewed_only, contact_profile=args.contact_profile,
                         spin_jitter=not args.fixed_spin)
    if review is not None:
        plan['operator_role_review'] = dict(schema=review['schema'], revision=review.get('revision'),
                                            sha256=sha256(snapshot).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(plan, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(schedule=str(args.out), split=args.split, parents=len(parents),
        contacts=len(plan['gestures']), sequence_counts=Counter(s['origin'] for s in plan['sequences']),
        preflight=plan['preflight'])))


if __name__ == '__main__':
    main()
