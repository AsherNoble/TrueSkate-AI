"""Immutable XR2 skateboard identities; provenance only."""
from pathlib import Path
import os
import hashlib
import json

CATALOGUE = Path(__file__).resolve().parents[3] / 'config' / 'skateboards.json'
ALL_SLOTS = tuple(range(7))
SLOTS = (0, 1, 2, 3, 4, 6)
PARKS = ('Skatepark: Inbound', 'Skateboard GB 2024', 'SLS 2016 Super Crown',
         'SLS 2016 Newark', 'SLS 2013: Super Crown')
# Only an explicitly selected round-4 release enumerates and qualifies all ten parks.
# Historical reports still use their original five-park case matrix and profile digest.
ROUND4_NEW_PARKS = ("SLS 2025 Paris", "The Berrics", "SLS 2015: LosAngeles",
                    "Skatepark: Double Infinity", "SLS 2015: New Jersey")
if os.environ.get("TRUESKATE_PARK_PROFILE") == "round4":
    PARKS = (*PARKS, *ROUND4_NEW_PARKS)



def validate_slot(slot):
    if type(slot) is not int or slot not in SLOTS:
        raise ValueError('skateboard must be an enabled integer slot (0, 1, 2, 3, 4 or 6)')
    return slot


def catalogue(path=CATALOGUE):
    rows = json.loads(Path(path).read_text())['skateboards']
    if (any(type(row['skateboard']) is not int for row in rows)
            or [row['skateboard'] for row in rows] != list(ALL_SLOTS)
            or tuple(row['skateboard'] for row in rows if row.get('enabled', True)) != SLOTS):
        raise ValueError('expected seven catalogue slots with the designated active selection')
    return rows


def condition(row):
    """Keep legacy deck provenance when reading historical recordings."""
    if 'skateboard' in row:
        slot = row['skateboard']
        return {'skateboard': validate_slot(slot) if slot is not None else None}
    return {'deck': row.get('deck') or 'unidentified'}


def condition_name(row):
    identity = condition(row)
    return str(next(iter(identity.values())))


def quotas(rows):
    """Explicit admitted-clip quotas, in canonical park then slot order."""
    result = {}
    for row in rows:
        key = row['park'], validate_slot(row['skateboard'])
        if key[0] not in PARKS or key in result or type(row['clips']) is not int or row['clips'] < 1:
            raise ValueError('invalid or duplicate park/skateboard quota')
        result[key] = row['clips']
    if list(result) != sorted(result, key=lambda k: (PARKS.index(k[0]), k[1])):
        raise ValueError('quotas must follow park then ascending skateboard order')
    return result


def pilot_quotas():
    return [dict(park=PARKS[0], skateboard=slot, clips=9 if slot in (0, 1) else 8) for slot in SLOTS]


def verify_selection(folder, scene, park, slot):
    """Bind the recorded selection to its original screenshot bytes."""
    root = Path(folder).resolve()
    path = root/'scene-selection.json'
    if hashlib.sha256(path.read_bytes()).hexdigest() != scene.get('selection_sha256'):
        raise ValueError('verified scene selection receipt differs')
    selection = json.loads(path.read_text())
    for kind, target in (('park', park), ('skateboard', validate_slot(slot))):
        row = selection[kind]
        if row['target'] != target or row['kind'] != kind:
            raise ValueError('selection target differs from capture condition')
        retained = selection[kind+'_retained']
        screenshots = [row['selected'], row['gameplay'], retained]
        screenshots.extend(e['location'] for e in list(screenshots) if 'location' in e)
        for evidence in screenshots:
            shot = (root/evidence['path']).resolve()
            if not shot.is_relative_to(root) or hashlib.sha256(shot.read_bytes()).hexdigest() != evidence['sha256']:
                raise ValueError('selection screenshot differs or is missing')
    if 'park_detour' in selection:
        detour=selection['park_detour']
        expected=PARKS[0] if park==PARKS[1] else PARKS[1]
        if detour['target']!=expected or detour['kind']!='park':
            raise ValueError('park detour differs from the fixed alternate route')
        for evidence in (detour[k] for k in ('selected','gameplay')):
            shot=(root/evidence['path']).resolve()
            if not shot.is_relative_to(root) or hashlib.sha256(shot.read_bytes()).hexdigest()!=evidence['sha256']:
                raise ValueError('park detour screenshot differs or is missing')
    if 'session_marker' in selection:
        marker=selection['session_marker']
        if (marker['after']!=selection['park_retained'] or marker['after']!=selection['skateboard_retained']
                or marker['scene']['park']['park']!=park or marker['scene']['skateboard']['id']!=slot):
            raise ValueError('session marker does not belong to the retained scene')
        for evidence in (marker[k] for k in ('before','menu','after_set','after')):
            shot=(root/evidence['path']).resolve()
            if not shot.is_relative_to(root) or hashlib.sha256(shot.read_bytes()).hexdigest()!=evidence['sha256']:
                raise ValueError('session marker screenshot differs or is missing')
    if (selection['skateboard_retained']['sha256'] != scene['skateboard']['reference_sha256']
            or hashlib.sha256((root/'skateboard-reference.png').read_bytes()).hexdigest() != scene['skateboard']['reference_sha256']):
        raise ValueError('gameplay skateboard reference differs from the verified selection')
    return selection
