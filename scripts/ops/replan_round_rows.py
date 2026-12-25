#!/usr/bin/env python3
"""Re-plan a bound recursive round's untouched rows (e.g. two- to three-minute plans).

Input: {"profile", "note", "cells": [{"park", "skateboard", "recordings": [{"id", "plan"}]}]}
with plan paths relative to that JSON (or absolute). For each listed cell, every
row that is still untouched (no ledger disposition and no capture folder) is
retired from the manifest and the request's rows take their place, after the
cell's touched rows, in the request's order. Touched rows (admitted, withheld,
quota filled, awaiting admission, partial), their order and every ledger
disposition stay unchanged; quotas are unchanged. Each new plan must be a fresh
ID, a (split, seed) not used by a kept row or a round smoke, pass verify_plan
and use the round's 5 ms physical step. Retired rows were never attempted, so
their seeds may be reused. The ledger's manifest hash moves to the new manifest
and the change is recorded in manifest_migrations with an audit folder
(manifest/ledger before and after, the request). Stop the campaign first
(captures/PAUSE and no running take). Offline only.
"""
import argparse
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path

from collect_timed_pico_capture import file_hash, load, save, verify_plan
from trueskate_ai.collection.skateboards import quotas
from trueskate_ai.control import pico_timed_path as timed

SCHEMA = 'recursive-round-manifest-replan-v1'


def _serial(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def touched(root, state, rid):
    return rid in state['recordings'] or (root / rid).exists()


def replan(manifest, root, request_path, out):
    from recursive_round import validate_binding, STEP
    from run_timed_pico_campaign import read_campaign
    manifest, root, request_path, out = (Path(p).resolve() for p in (manifest, root, request_path, out))
    if out == manifest or out.exists():
        raise ValueError('re-plan needs a new manifest path')
    ledger = root / 'campaign.json'
    before_ledger = ledger.read_bytes()
    state = json.loads(before_ledger)
    validate_binding(manifest, root, state)
    old_bytes = manifest.read_bytes()
    old = json.loads(old_bytes)
    goal = quotas(old['quotas'])
    old_rows = old['recordings']
    request = load(request_path)
    cells = [(c['park'], c['skateboard']) for c in request['cells']]
    if len(set(cells)) != len(cells) or not set(cells) <= set(goal):
        raise ValueError('re-plan cells must be distinct round cells')
    resolved = {r['id']: r for r in read_campaign(manifest)}
    kept_seeds, retired = set(), []
    for r in old_rows:
        plan = load(Path(resolved[r['id']]['plan']))
        if (r['park'], r['skateboard']) in cells and not touched(root, state, r['id']):
            retired.append(dict(id=r['id'], plan=r['plan'], plan_sha256=file_hash(Path(resolved[r['id']]['plan'])),
                                park=r['park'], skateboard=r['skateboard'], split=plan['split'], seed=plan['seed'],
                                timing_profile=plan.get('timing_profile')))
        else:
            kept_seeds.add((plan['split'], plan['seed']))
    smoke = {s['seed'] for s in state['round_epoch']['qualification']['smokes']}
    ids = {r['id'] for r in old_rows} | set(state['recordings'])
    rows = list(old_rows)
    added = []
    for cell_req, cell in zip(request['cells'], cells):
        positions = [i for i, r in enumerate(rows) if (r['park'], r['skateboard']) == cell]
        block = [rows[i] for i in positions]
        keep = [r for r in block if touched(root, state, r['id'])]
        if len(keep) == len(block):
            raise ValueError(f'cell {cell} has no untouched row to re-plan')
        reference = {k: v for k, v in block[0].items() if k not in ('id', 'plan')}
        fresh = []
        for item in cell_req['recordings']:
            rid = item['id']
            path = Path(item['plan'])
            path = path if path.is_absolute() else (request_path.parent / path).resolve()
            plan = load(path)
            verify_plan(plan)
            if rid in ids or (root / rid).exists():
                raise ValueError('re-plan ID is not fresh: ' + rid)
            if (plan['split'], plan['seed']) in kept_seeds or plan['seed'] in smoke:
                raise ValueError('re-plan seed already used by a kept row or smoke: ' + rid)
            if timed.physical_step(plan, require_version=True) != STEP:
                raise ValueError('re-plan plan is not on the round 5 ms route: ' + rid)
            if request.get('profile') and plan.get('timing_profile') != request['profile']:
                raise ValueError('re-plan plan has another timing profile: ' + rid)
            ids.add(rid)
            kept_seeds.add((plan['split'], plan['seed']))
            fresh.append(dict(id=rid, plan=str(path), **reference))
            added.append(dict(id=rid, plan_sha256=file_hash(path), park=cell[0], skateboard=cell[1],
                              split=plan['split'], seed=plan['seed'], timing_profile=plan.get('timing_profile')))
        if not fresh:
            raise ValueError(f'cell {cell} needs at least one re-planned row')
        rows[positions[0]:positions[-1] + 1] = keep + fresh
    result = dict(old, recordings=rows)
    result['round'] = dict(old.get('round', {}))
    result['round'].setdefault('replans', []).append(dict(profile=request.get('profile'), note=request.get('note'),
                                                         retired=len(retired), added=len(added)))
    new_bytes = _serial(result)
    retired_ids = {r['id'] for r in retired}
    if [r for r in rows if r['id'] in {x['id'] for x in old_rows}] != [r for r in old_rows if r['id'] not in retired_ids]:
        raise RuntimeError('re-plan reordered or changed kept rows')
    if quotas(result['quotas']) != goal:
        raise RuntimeError('re-plan changed quotas')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as sink:
        sink.write(new_bytes)
    read_campaign(out)
    new_sha = file_hash(out)
    audit = root / 'manifest-migrations' / f'round-replan-{file_hash(manifest)[:12]}-{new_sha[:12]}'
    audit.mkdir(parents=True)
    updated = deepcopy(state)
    updated['manifest_sha256'] = new_sha
    migration = dict(schema=SCHEMA, old_manifest_sha256=file_hash(manifest), new_manifest_sha256=new_sha,
                     audit_dir=str(audit.relative_to(root)), profile=request.get('profile'), note=request.get('note'),
                     retired=retired, added=added)
    updated.setdefault('manifest_migrations', []).append(migration)
    for name, data in (('manifest-before.json', old_bytes), ('manifest-after.json', new_bytes),
                       ('campaign-before.json', before_ledger), ('campaign-after.json', _serial(updated)),
                       ('request.json', request_path.read_bytes())):
        (audit / name).write_bytes(data)
    validate_binding(out, root, updated)
    if ledger.read_bytes() != before_ledger:
        raise RuntimeError('ledger changed during re-plan')
    save(ledger, updated)
    return migration


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('manifest', 'run-root', 'request', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if (a.run_root / 'PAUSE').exists() is False:
        p.error('pause the campaign (captures/PAUSE) before re-planning')
    os.umask(0o077)
    with (a.run_root / 'campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = replan(a.manifest, a.run_root, a.request, a.out)
    print(json.dumps(dict(new_manifest_sha256=result['new_manifest_sha256'], retired=len(result['retired']),
                          added=len(result['added'])), indent=2))


if __name__ == '__main__':
    main()
