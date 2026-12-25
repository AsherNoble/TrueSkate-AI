#!/usr/bin/env python3
"""Build a finite round manifest: equal rows and clip quota per park/skateboard cell.

Index is the output of build_recursive_round_plans.py. Splits are spread over
cells with the round-1 rotation (train, train, validation, train, train, test,
shifted by one per cell), so each cell's first rows mix splits. Rows of one cell
stay contiguous in park/skateboard order, as run_timed_pico_campaign requires.
Park inputs map each exact park name to its park_reference and
display_cadence_qualification. Offline only.
"""
import argparse
from collections import deque
from pathlib import Path

from collect_timed_pico_capture import file_hash, load, save, verify_plan
from trueskate_ai.collection.skateboards import PARKS, SLOTS

PATTERN = ('train', 'train', 'validation', 'train', 'train', 'test')


def build(index_path, park_inputs, *, clips, rows_per_cell, plans_dir=None, name=None):
    index_path = Path(index_path).resolve()
    pool = {s: deque(items) for s, items in load(index_path)['bulk'].items()}
    cells = [(park, slot) for park in PARKS for slot in SLOTS]
    if sum(map(len, pool.values())) < rows_per_cell * len(cells):
        raise ValueError('not enough plans for the requested rows per cell')
    assigned = {cell: [] for cell in cells}
    for round_no in range(rows_per_cell):
        for i, cell in enumerate(cells):
            preferred = PATTERN[(i + round_no) % len(PATTERN)]
            split = preferred if pool[preferred] else next((s for s in PATTERN if pool[s]), None)
            if split is None:
                raise ValueError('plan pool exhausted')
            assigned[cell].append(pool[split].popleft())
    rows = []
    for park, slot in cells:
        inputs = park_inputs[park]
        if set(inputs) != {'park_reference', 'display_cadence_qualification'}:
            raise ValueError('each park needs its own reference and display diagnostic')
        for source in assigned[(park, slot)]:
            path = (index_path.parent / source['plan']).resolve()
            if file_hash(path) != source['sha256']:
                raise ValueError('plan bytes differ from index: ' + source['id'])
            plan = load(path)
            verify_plan(plan)
            if plan['split'] != source['split'] or plan['seed'] != source['seed']:
                raise ValueError('plan identity differs from index')
            target = Path(plans_dir) / path.name if plans_dir else path
            rows.append(dict(id=source['id'], plan=str(target), park=park, skateboard=slot, **inputs))
    result = dict(schema='pico-timed-capture-campaign-v1',
                  quotas=[dict(park=p, skateboard=s, clips=clips) for p, s in cells], recordings=rows)
    if name:
        result['round'] = dict(name=name, procedural_index_sha256=file_hash(index_path),
                               rows_per_cell=rows_per_cell, clips_per_cell=clips)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--park-inputs', type=Path, required=True)
    p.add_argument('--clips-per-cell', type=int, required=True)
    p.add_argument('--rows-per-cell', type=int, required=True)
    p.add_argument('--plans-dir', type=Path, help='rig folder that will hold the plan files')
    p.add_argument('--name')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error('refusing to replace an existing manifest')
    result = build(a.index, load(a.park_inputs), clips=a.clips_per_cell, rows_per_cell=a.rows_per_cell,
                   plans_dir=a.plans_dir, name=a.name)
    save(a.out, result)
    print(f"{len(result['recordings'])} rows for {sum(q['clips'] for q in result['quotas'])} clips: {a.out}")


if __name__ == '__main__':
    main()
