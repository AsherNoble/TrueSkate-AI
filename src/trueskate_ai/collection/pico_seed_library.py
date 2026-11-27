"""Recover operator-derived path proposals and isolate their descendants by source recording."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

LIBRARIES = (
    ('SCENE-ROUTINE-20261029', 'labels', 'intake/intake.json'),
    ('SCENE-ROUTINE-20261102', 'labels', 'intake/intake.json'),
    ('SCENE-ROUTINE-20261102', 'labels-failed', 'intake-failed/intake.json'),
    ('SCENE-ROUTINE-20261102', 'labels-plain2', 'intake/intake-plain2.json'),
)
SPLITS = ('train', 'validation', 'test')


def _read(path):
    return json.loads(path.read_text())


def _roles_for(record, review, gestures):
    if not review:
        return [None] * len(gestures)
    if (review['video_sha256'] != record['video_sha256'] or
            review['gesture_sha256'] != record['gesture_sha256']):
        raise ValueError(f"operator review belongs to a different source: {record['source_recording']}")
    assignments = [None] * len(gestures)
    seen = set()
    for row in review['gestures']:
        index = row['gesture_index']
        if type(index) is not int or not 0 <= index < len(gestures) or index in seen:
            raise ValueError('invalid or duplicate reviewed gesture index')
        seen.add(index)
        if row['role'] not in ('index', 'middle', 'invalid', 'unsure', None):
            raise ValueError('unrecognized operator role')
        for field in ('onset_s', 'release_s'):
            if abs(row[field] - gestures[index][field]) > 1e-6:
                raise ValueError('gesture times changed since role review')
        assignments[index] = row['role']
    return assignments


def load_parents(evidence_root, split, roles=None):
    """Select human v4 sources, never using old held-outs for training.

    A deterministic subdivision of historical training sources supplies fresh test
    groups and validation failures, since all historical failed routines were train.
    Exact movie copies and any known shared recording IDs form one family.
    """
    if split not in SPLITS:
        raise ValueError('invalid source split')
    root = Path(evidence_root)
    retained = {r['id']: r for r in _read(root/'SCENE-ROUTINE-20261102'/
                    'touchstate-v4'/'manifest.json')['recordings']}
    reviews = {}
    if roles is not None:
        sidecar = _read(Path(roles))
        if sidecar.get('schema') != 'human_gesture_roles_v1':
            raise ValueError('unknown role export version')
        for r in sidecar['recordings']:
            key = r['source_recording']
            if key in reviews:
                raise ValueError('duplicate operator review source')
            reviews[key] = r
    records = []
    by_key = defaultdict(list)
    for campaign, labels, intake in LIBRARIES:
        directory = root/campaign
        imported = _read(directory/intake)
        hashes = {a['id']: a['sha256'] for a in imported['mapping']}
        raw = _read(directory/labels/'raw.json')
        for row in raw['recordings']:
            rid = row['id']
            if rid not in retained or row['origin'] != 'human':
                continue
            source = row['source_recording']
            legacy_split = retained[rid]['split']
            if not source or legacy_split != row['split'] or legacy_split not in SPLITS:
                raise ValueError(f'inconsistent source split for {rid}')
            path = directory/labels/Path(raw['gesture_files'][rid]).name
            blob = path.read_bytes()
            strokes = json.loads(blob)
            parent = dict(source_id=rid, source_recording=source, video_sha256=hashes[rid],
                          source_split=legacy_split, source_park=row['park'], source_device=row['device'],
                          source_deck=retained[rid].get('deck', row.get('deck', 'unknown')),
                          source_outcome=row.get('outcome') or 'nominal-success',
                          teacher=raw['model1'], gesture_sha256=sha256(blob).hexdigest(),
                          teacher_flags=sorted({f for s in strokes for f in s['flags']}))
            review = reviews.get(source)
            parent['roles'] = _roles_for(parent, review, strokes)
            parent['seed_geometry_status'] = (review or {}).get('seed_geometry_status','as_proposed')
            if parent['seed_geometry_status'] not in ('as_proposed','needs_geometry_review'):
                raise ValueError('unknown seed geometry status')
            role_details = [{} for _ in strokes]
            for item in (review or {}).get('gestures', []):
                fields = {k:item[k] for k in ('role_source','phase','geometry_status') if k in item}
                if fields.get('role_source') not in (
                        None,'manual','manual_pattern','operator_rule','review_exclusion','unassigned'):
                    raise ValueError('unknown role assignment source')
                role_details[item['gesture_index']] = fields
            parent['role_details'] = role_details
            parent['gestures'] = strokes
            index = len(records)
            records.append(parent)
            for key in (('video', hashes[rid]), ('source', source)):
                by_key[key].append(index)
    # Use connected components, including transitive movie and source aliases.
    groups = list(range(len(records)))
    def group(index):
        while groups[index] != index:
            groups[index] = groups[groups[index]]
            index = groups[index]
        return index
    for indices in by_key.values():
        for index in indices[1:]:
            groups[group(index)] = group(indices[0])
    families = defaultdict(list)
    for i, r in enumerate(records):
        families[group(i)].append(r)
    selected = []
    for rows in families.values():
        family = min(row['video_sha256'] for row in rows)
        historical = {row['source_split'] for row in rows}
        if 'test' in historical:
            assigned = 'test'
        elif 'validation' in historical:
            assigned = 'validation'
        else:
            bucket = int(family[:12], 16) % 10
            assigned = ('test', 'validation')[bucket] if bucket < 2 else 'train'
        if assigned == split:
            selected.extend(dict(row, seed_family=family, split=assigned) for row in rows)
    return selected
