from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

from trueskate_ai.collection import pico_seed_library as seeds
from trueskate_ai.collection import pico_training_schedule as sched

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))
import refresh_timed_pico_roles as refresh


def parents():
    records = []
    for outcome in ('failed', 'nominal-success', 'unrated'):
        records.append(dict(source_id=outcome, source_recording=outcome, split='train', source_split='train',
            source_class='varied_play' if outcome == 'unrated' else 'kickflip_routine', source_outcome=outcome,
            seed_eligible=True, seed_geometry_status='as_proposed', unplayable_indices=[],
            video_sha256='v' + outcome, gesture_sha256='g' + outcome,
            source_groups=[dict(id='episode', indices=[0, 1], verdict='usable', boundaries_checked=True,
                                reviewer='human')],
            roles=['index', 'middle'], role_details=[dict(role_source='manual'), dict(role_source='manual')],
            gestures=[dict(onset_s=1., release_s=1.6, points=[[.51, .50], [.56, .52]], times_ms=[0, 600]),
                      dict(onset_s=1.3, release_s=1.8, points=[[.62, .59], [.55, .61]], times_ms=[0, 500])]))
    return records


@pytest.fixture
def material():
    rows = parents()
    return sched.make_schedule(34, 'train', rows), rows, {r['source_recording'] for r in rows}


def test_keeps_original_geometry_times_indices_and_unresolved_programmed_tracks(material):
    _, rows, reviewed = material
    for parent in rows:
        parent['gestures'][1].update(onset_s=2., release_s=2.5)
    plan = sched.make_schedule(34, 'train', rows)
    for parent in rows:
        parent['roles'] = ['middle', None]
        parent['role_details'] = [dict(role_source='operator_rule'), dict(role_source='unassigned')]
    before = deepcopy(plan)
    result, counts = refresh.refresh_roles(plan, rows, reviewed)
    assert plan == before
    assert result['sequences'] == before['sequences']
    assert result['preflight'] == before['preflight']
    assert counts['changed_tracks'] > 0 and counts['unassigned'] > 0
    for old, new in zip(before['gestures'], result['gestures'], strict=True):
        if 'source_gesture_index' not in old:
            assert old == new
            continue
        for key in ('gesture_id', 'sequence_id', 'source_gesture_index', 'onset_ms', 'xs', 'ys', 'times_ms'):
            assert new[key] == old[key]
        if new['source_gesture_index'] == 1:
            assert new['finger'] == old['finger'] == 1 and new['role_source'] == 'unassigned'
            assert new['role'] == 'unknown' and not new['role_known']
        else:
            assert new['finger'] == 1 and new['role_source'] == 'operator_rule' and new['role_known']


def test_refuses_unsafe_channel_collision_and_invalid_reviews(material):
    plan, rows, reviewed = material
    rows[1]['roles'] = ['middle', 'middle']
    with pytest.raises(ValueError, match='same finger needs a separate lift'):
        refresh.refresh_roles(plan, rows, reviewed)
    rows[1]['roles'] = ['invalid', 'middle']
    with pytest.raises(ValueError, match='invalid original'):
        refresh.refresh_roles(plan, rows, reviewed)
    rows[1]['roles'][0] = 'index'
    rows[1]['role_details'][0]['geometry_status'] = 'possible_split'
    with pytest.raises(ValueError, match='unresolved geometry'):
        refresh.refresh_roles(plan, rows, reviewed)
    rows[1]['role_details'][0] = dict(role_source='unassigned')
    with pytest.raises(ValueError, match='provenance'):
        refresh.refresh_roles(plan, rows, reviewed)
    rows[1]['seed_geometry_status'] = 'needs_geometry_review'
    with pytest.raises(ValueError, match='geometry'):
        refresh.refresh_roles(plan, rows, reviewed)


@pytest.mark.parametrize('field', ['source_id', 'video_sha256', 'gesture_sha256', 'source_episode_id',
                                   'source_gesture_indices', 'source_start_s', 'source_gesture_index', 'source_onset_s'])
def test_refuses_changed_source_index_or_time(material, field):
    plan, rows, reviewed = material
    seq = next(s for s in plan['sequences'] if s.get('source_class') == 'varied_play')
    if field == 'source_gesture_indices':
        seq[field] = [-1]
    elif field in ('source_gesture_index', 'source_onset_s'):
        next(g for g in plan['gestures'] if g['gesture_id'] == seq['gesture_ids'][0])[field] = -1
    else:
        seq[field] = 'changed'
    with pytest.raises(ValueError):
        refresh.refresh_roles(plan, rows, reviewed)


def test_snapshot_verification_and_immutable_output(material, tmp_path, monkeypatch):
    plan, rows, _ = material
    monkeypatch.setattr(seeds, 'human_catalog', lambda root: deepcopy(rows))
    export = dict(schema='human_gesture_roles_v1', revision=6, recordings=[])
    for row in rows:
        export['recordings'].append(dict(source_recording=row['source_recording'], video_sha256=row['video_sha256'],
            gesture_sha256=row['gesture_sha256'], gestures=[dict(gesture_index=i, onset_s=g['onset_s'],
                release_s=g['release_s'], role='unsure', role_source='manual') for i, g in enumerate(row['gestures'])]))
    original, sidecar, output = (tmp_path / s for s in ('original.json', 'review.json', 'output.json'))
    original.write_text(json.dumps(plan))
    sidecar.write_text(json.dumps(export))
    audit = refresh.refresh_file(original, sidecar, tmp_path, output)
    assert audit['input_plan_sha256'] == hashlib.sha256(original.read_bytes()).hexdigest()
    assert audit['review_sha256'] == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert audit['review_revision'] == 6 and audit['known'] == 0 and audit['changed_tracks'] == 0
    new = json.loads(output.read_text())
    assert new['operator_role_review'] == dict(schema=export['schema'], revision=6, sha256=audit['review_sha256'])
    assert all((g['role'], g['role_source'], g['source_review_role_source']) == ('unsure', 'unassigned', 'manual')
               for g in new['gestures'] if 'source_gesture_index' in g)
    with pytest.raises(FileExistsError):
        refresh.refresh_file(original, sidecar, tmp_path, output)
    export['recordings'][1]['gesture_sha256'] = 'changed'
    sidecar.write_text(json.dumps(export))
    new_output = tmp_path / 'rejected.json'
    with pytest.raises(ValueError, match='different source'):
        refresh.refresh_file(original, sidecar, tmp_path, new_output)
    assert not new_output.exists()
