#!/usr/bin/env python3
"""Prepare one private 52 s timed Workshop schedule; no hardware or network I/O."""
import argparse
from collections import Counter
import json
from pathlib import Path

from trueskate_ai.collection.pico_seed_library import load_parents, SPLITS
from trueskate_ai.collection.pico_training_schedule import make_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence-root', required=True, type=Path)
    parser.add_argument('--roles', type=Path, help='verified human_gesture_roles_v1 export')
    parser.add_argument('--human-percent', type=int, choices=(20,50), default=50,
                        help='human-derived sequences per hundred (default 50; use 20 for the original pilot)')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new private schedule JSON')
    args = parser.parse_args()
    parents = load_parents(args.evidence_root, args.split, args.roles)
    plan = make_schedule(args.seed, args.split, parents, human_percent=args.human_percent)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(plan, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(schedule=str(args.out), split=args.split, parents=len(parents),
        contacts=len(plan['gestures']), sequence_counts=Counter(s['origin'] for s in plan['sequences']),
        preflight=plan['preflight'])))


if __name__ == '__main__':
    main()
