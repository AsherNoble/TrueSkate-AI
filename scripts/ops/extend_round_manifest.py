#!/usr/bin/env python3
"""Append rows (and optional extra clip quota) to a bound recursive round campaign.

For the later human-derived replay plans, or more procedural spares. Input:
{"cells": [{"park", "skateboard", "add_clips", "recordings": [{"id", "plan"}]}]}
with plan paths relative to that JSON (or absolute). New rows go at the end of
their cell's block; existing rows, their order and every ledger disposition stay
unchanged; with --interleave they alternate with the cell's untouched rows
instead, so both kinds are collected (attempted rows never move). Each new plan must be a fresh ID and seed, pass verify_plan and use
the round's 5 ms physical step. The ledger's manifest hash moves to the new
manifest and the change is recorded in manifest_migrations with an audit folder
(manifest/ledger before and after). Stop the campaign before running this.
Offline only.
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

SCHEMA = 'recursive-round-manifest-extension-v1'


def _serial(value):
    return (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()


def extend(manifest, root, additions, out, *, interleave=False):
    from recursive_round import validate_binding, STEP
    from run_timed_pico_campaign import read_campaign
    manifest, root, additions, out = (Path(p).resolve() for p in (manifest, root, additions, out))
    if out == manifest or out.exists():
        raise ValueError('extension needs a new manifest path')
    ledger = root / 'campaign.json'
    before_ledger = ledger.read_bytes()
    state = json.loads(before_ledger)
    validate_binding(manifest, root, state)
    if state.get('pending_exports') and not interleave:
        raise ValueError('settle pending exports before extending the manifest')
    # Interleaving never moves a row that has a folder or disposition, and quotas
    # only grow, so outstanding export reservations stay valid.
    old_bytes = manifest.read_bytes()
    old = json.loads(old_bytes)
    goal = quotas(old['quotas'])
    old_rows = old['recordings']
    ids = {r['id'] for r in old_rows}
    seeds = set()
    for r in read_campaign(manifest):
        plan = load(Path(r['plan']))
        seeds.add((plan['split'], plan['seed']))
    smoke = {s['seed'] for s in state['round_epoch']['qualification']['smokes']}
    request = load(additions)
    rows = list(old_rows)
    new_quota = [dict(q) for q in old['quotas']]
    added = []
    for cell_req in request['cells']:
        cell = (cell_req['park'], cell_req['skateboard'])
        if cell not in goal:
            raise ValueError('extension cell is not in the round quotas')
        extra = int(cell_req.get('add_clips', 0))
        if extra < 0:
            raise ValueError('quota can only grow')
        positions = [i for i, r in enumerate(rows) if (r['park'], r['skateboard']) == cell]
        reference = {k: v for k, v in rows[positions[0]].items() if k not in ('id', 'plan')}
        fresh = []
        for item in cell_req['recordings']:
            rid = item['id']
            path = Path(item['plan'])
            path = path if path.is_absolute() else (additions.parent / path).resolve()
            plan = load(path)
            verify_plan(plan)
            if rid in ids or (root / rid).exists() or rid in state['recordings']:
                raise ValueError('extension ID is not fresh: ' + rid)
            if (plan['split'], plan['seed']) in seeds or plan['seed'] in smoke:
                raise ValueError('extension plan seed already used: ' + rid)
            if timed.physical_step(plan, require_version=True) != STEP:
                raise ValueError('extension plan is not on the round 5 ms route: ' + rid)
            ids.add(rid)
            seeds.add((plan['split'], plan['seed']))
            fresh.append(dict(id=rid, plan=str(path), **reference))
            added.append(dict(id=rid, plan_sha256=file_hash(path), park=cell[0], skateboard=cell[1]))
        if interleave:
            # Alternate new rows with this cell's untouched rows, after every
            # row that already has a folder or a ledger disposition.
            block = [rows[i] for i in positions]
            touched = [k for k, r in enumerate(block) if r['id'] in state['recordings'] or (root / r['id']).exists()]
            keep = touched[-1] + 1 if touched else 0
            head, tail = block[:keep], block[keep:]
            mixed = []
            for k in range(max(len(tail), len(fresh))):
                if k < len(fresh):
                    mixed.append(fresh[k])
                if k < len(tail):
                    mixed.append(tail[k])
            rows[positions[0]:positions[-1] + 1] = head + mixed
        else:
            rows[positions[-1] + 1:positions[-1] + 1] = fresh
        for q in new_quota:
            if (q['park'], q['skateboard']) == cell:
                q['clips'] += extra
    result = dict(old, quotas=new_quota, recordings=rows)
    new_bytes = _serial(result)
    if [r for r in rows if r['id'] in {x['id'] for x in old_rows}] != old_rows or len(rows) != len(old_rows) + len(added):
        raise RuntimeError('extension changed existing rows')
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as sink:
        sink.write(new_bytes)
    read_campaign(out)
    new_sha = file_hash(out)
    audit = root / 'manifest-migrations' / f'round-extension-{file_hash(manifest)[:12]}-{new_sha[:12]}'
    audit.mkdir(parents=True)
    updated = deepcopy(state)
    updated['manifest_sha256'] = new_sha
    migration = dict(schema=SCHEMA, old_manifest_sha256=file_hash(manifest), new_manifest_sha256=new_sha,
                     audit_dir=str(audit.relative_to(root)), added=added, interleaved=interleave,
                     quota_added={f"{c['park']}|{c['skateboard']}": int(c.get('add_clips', 0)) for c in request['cells']})
    updated.setdefault('manifest_migrations', []).append(migration)
    for name, data in (('manifest-before.json', old_bytes), ('manifest-after.json', new_bytes),
                       ('campaign-before.json', before_ledger), ('campaign-after.json', _serial(updated)),
                       ('request.json', additions.read_bytes())):
        (audit / name).write_bytes(data)
    validate_binding(out, root, updated)
    if ledger.read_bytes() != before_ledger:
        raise RuntimeError('ledger changed during extension')
    save(ledger, updated)
    return migration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'run-root', 'additions', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--interleave', action='store_true',
                   help="alternate new rows with each cell's untouched rows instead of appending at the cell's end")
    a = p.parse_args()
    os.umask(0o077)
    with (a.run_root / 'campaign.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = extend(a.manifest, a.run_root, a.additions, a.out, interleave=a.interleave)
    print(json.dumps(dict(new_manifest_sha256=result['new_manifest_sha256'], added=len(result['added']),
                          quota_added=result['quota_added']), indent=2))


if __name__ == '__main__':
    main()
