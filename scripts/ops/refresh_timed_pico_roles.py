#!/usr/bin/env python3
"""Apply a saved finger review to a copy of an existing timed capture plan, offline."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from collect_timed_pico_capture import verify_plan
from trueskate_ai.collection.pico_seed_library import load_parents


def original_indices(sequence, parent):
    source = sequence['source_recording']
    for field in ('source_id', 'source_recording', 'video_sha256', 'gesture_sha256', 'source_class',
                  'source_split', 'split'):
        if sequence[field] != parent[field]:
            raise ValueError(f'{source}: source identity or split changed ({field})')
    if parent['seed_geometry_status'] != 'as_proposed':
        raise ValueError(f'{source}: source geometry needs review')
    indices = sequence['source_gesture_indices']
    originals = parent['gestures']
    if (not indices or any(type(i) is not int or not 0 <= i < len(originals) for i in indices)
            or indices != list(range(indices[0], indices[-1] + 1))):
        raise ValueError(f'{source}: invalid original gesture indices')
    if len(indices) != len(sequence['gesture_ids']):
        raise ValueError(f'{source}: selected indices and contacts differ')
    if sequence['source_class'] == 'varied_play':
        group = next((g for g in parent['source_groups'] if g['id'] == sequence['source_episode_id']), None)
        if (group is None or group['verdict'] not in ('usable', 'unchecked')
                or group['verdict'] != sequence['source_group_verdict']
                or group['boundaries_checked'] != sequence['source_group_boundaries_checked']
                or indices[0] not in group['indices']):
            raise ValueError(f'{source}: original episode eligibility changed')
        offset = group['indices'].index(indices[0])
        if group['indices'][offset:offset + len(indices)] != indices:
            raise ValueError(f'{source}: excerpt escapes the original episode')
    elif indices != list(range(len(originals))):
        raise ValueError(f'{source}: routine is incomplete')
    if (sequence['source_start_s'] != originals[indices[0]]['onset_s']
            or sequence['source_end_s'] != originals[indices[-1]]['release_s']):
        raise ValueError(f'{source}: excerpt boundaries changed')
    return indices


def refresh_roles(plan, parents, reviewed_sources):
    verify_plan(plan)
    result = deepcopy(plan)
    contacts = {g['gesture_id']: g for g in result['gestures']}
    catalog = {p['source_id']: p for p in parents}
    if len(catalog) != len(parents):
        raise ValueError('ambiguous source identities')
    counts = Counter()
    for seq in result['sequences']:
        if seq['origin'] != 'human-derived':
            continue
        parent = catalog.get(seq['source_id'])
        source = seq['source_recording']
        if parent is None or source not in reviewed_sources:
            raise ValueError(f'{source}: missing original or review recording')
        indices = original_indices(seq, parent)
        for gid, i in zip(seq['gesture_ids'], indices, strict=True):
            g, original = contacts[gid], parent['gestures'][i]
            if (type(g['source_gesture_index']) is not int or g['source_gesture_index'] != i
                    or g['source_onset_s'] != original['onset_s'] or g['source_release_s'] != original['release_s']
                    or not all(math.isfinite(original[f]) for f in ('onset_s', 'release_s'))):
                raise ValueError(f'{source} gesture {i}: original contact identity or times changed')
            role, detail = parent['roles'][i], parent['role_details'][i]
            if (role == 'invalid' or i in parent['unplayable_indices']
                    or detail.get('geometry_status') not in (None, 'original', 'as_proposed')):
                raise ValueError(f'{source} gesture {i}: invalid original contact or unresolved geometry')
            if g['finger'] not in (0, 1):
                raise ValueError(f'{source} gesture {i}: unexpected original programmed finger')
            known = role in ('index', 'middle')
            if known and detail.get('role_source') not in (None, 'manual', 'manual_pattern', 'operator_rule'):
                raise ValueError(f'{source} gesture {i}: assigned finger lacks matching review provenance')
            finger = ('index', 'middle').index(role) if known else g['finger']
            counts['changed_tracks'] += int(finger != g['finger'])
            counts['known' if known else 'unassigned'] += 1
            g.update(finger=finger, role=role or 'unknown', role_known=known,
                     role_source=(detail.get('role_source') or 'operator') if known else 'unassigned',
                     source_review_role_source=detail.get('role_source', 'unassigned'),
                     source_phase=detail.get('phase'), source_geometry_status=detail.get('geometry_status'))
    windows = verify_plan(result)
    result['preflight']['nominal_60hz_windows'] = windows
    result['preflight']['passed'] = True
    return result, {k: counts[k] for k in ('known', 'unassigned', 'changed_tracks')}


def refresh_file(plan_path, roles, evidence_root, out):
    if out.exists():
        raise FileExistsError(f'output already exists: {out}')
    original = plan_path.read_bytes()
    plan = json.loads(original)
    # Autosave can publish a new revision while the original recordings are being hashed.
    snapshot = roles.read_bytes()
    sidecar = json.loads(snapshot)
    parents = load_parents(evidence_root, plan['split'], sidecar)
    reviewed_sources = {r['source_recording'] for r in sidecar['recordings']}
    result, counts = refresh_roles(plan, parents, reviewed_sources)
    result['operator_role_review'] = dict(schema=sidecar['schema'], revision=sidecar.get('revision'),
                                          sha256=hashlib.sha256(snapshot).hexdigest())
    result['role_refresh'] = dict(input_plan_sha256=hashlib.sha256(original).hexdigest(),
        review_sha256=result['operator_role_review']['sha256'], review_revision=sidecar.get('revision'), **counts)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish the complete copy only if no other process has claimed this output.
    with tempfile.NamedTemporaryFile('w', dir=out.parent) as staged:
        json.dump(result, staged, indent=2, allow_nan=False)
        staged.write('\n')
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, out)
    return result['role_refresh']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True, help='existing private capture plan')
    parser.add_argument('--roles', type=Path, required=True, help='human_gesture_roles_v1 export')
    parser.add_argument('--evidence-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new output path')
    args = parser.parse_args()
    try:
        audit = refresh_file(args.plan, args.roles, args.evidence_root, args.out)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'Cannot refresh schedule: {exc}\n')
    print(json.dumps(dict(output=str(args.out), **audit)))


if __name__ == '__main__':
    main()
