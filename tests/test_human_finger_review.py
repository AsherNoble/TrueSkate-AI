import json

import pytest

from trueskate_ai.model1.curved.capture import file_sha256
from trueskate_ai.model2.scene.finger_review import Review


def source(root, name):
    video = root / (name + '.mp4')
    label = root / (name + '.json')
    video.write_bytes(name.encode())
    gestures = [
        dict(onset_s=.1, release_s=.3, times_ms=[0, 200], points=[[.5, .4], [.3, .5]]),
        dict(onset_s=.2, release_s=.4, times_ms=[0, 200], points=[[.6, .4], [.7, .6]])]
    label.write_text(json.dumps(gestures))
    return dict(id=name, video=video, label=label, gestures=gestures,
                video_sha256=file_sha256(video), gesture_sha256=file_sha256(label))


def test_roles_round_trip_resume_partial_export_and_stale_edits(tmp_path):
    originals = [source(tmp_path, 'a'), source(tmp_path, 'b')]
    out = tmp_path / 'run'
    review = Review(originals, out)
    with pytest.raises(ValueError):
        review.edit('pattern', dict(revision=0, source='b', prior='a'))
    review.edit('edit', dict(revision=0, source='a', index=0, role='middle'))
    with pytest.raises(RuntimeError):
        review.edit('edit', dict(revision=0, source='b', index=0, role='middle'))
    resumed = Review(originals, out)
    assert resumed.state()['roles'] == {'a': {'0': 'middle'}}
    resumed.edit('edit', dict(revision=1, source='a', index=1, role='index'))
    resumed.edit('pattern', dict(revision=2, source='b', prior='a'))
    assert resumed.state()['roles']['b'] == {'0': 'middle', '1': 'index'}
    resumed.edit('undo', dict(revision=3))
    resumed.edit('edit', dict(revision=4, source='b', index=0, role='unsure'))
    with pytest.raises(ValueError):
        resumed.edit('pattern', dict(revision=5, source='b', prior='a'))
    from pathlib import Path
    report = json.loads(Path(resumed.edit('export', dict(revision=5))['path']).read_text())
    assert report['complete'] is False
    assert report['recordings'][0]['video_sha256'] == originals[0]['video_sha256']
    assert report['recordings'][0]['gesture_sha256'] == originals[0]['gesture_sha256']
    assert [row['role'] for row in report['recordings'][1]['gestures']] == ['unsure', None]
    row = report['recordings'][0]['gestures'][1]
    assert (row['gesture_index'], row['onset_s'], row['release_s'], row['role'], row['role_source']) == (1, .2, .4, 'index', 'manual')
    originals[0]['label'].write_text('[]')
    with pytest.raises(ValueError, match='original changed'):
        resumed.edit('export', dict(revision=5))
    altered = [dict(originals[0], gesture_sha256='changed'), originals[1]]
    with pytest.raises(ValueError, match='changed since'):
        Review(altered, out)


def test_kickflip_roles_follow_geometry_keep_manual_and_flag_extras(tmp_path):
    record = source(tmp_path, 'f')
    record['routine'] = '3 pushes then a kickflip'
    def gesture(t, a, b):
        return dict(onset_s=t, release_s=t+.1, points=[a, b], times_ms=[0, 100])
    record['gestures'] = [
        gesture(t, [.8, .3], [.75,.7]) for t in (.2, .6, 1.)
    ] + [gesture(1.4, [.5,.55], [.55,.8]), gesture(1.64, [.6,.5], [.78,.53]),
         gesture(2., [.52,.52], [.52,.50]), gesture(2.16, [.51,.51], [.52,.50]),
         gesture(2.65, [.85,.05], [.86,.05]), gesture(3.4, [.55,.5], [.51,.46])]
    record['label'].write_text(json.dumps(record['gestures']))
    record['gesture_sha256'] = file_sha256(record['label'])
    out = tmp_path / 'role-output'
    review = Review([record], out)
    assert list(review.state()['roles']['f'].values()) == [
        'middle','middle','middle','index','middle','middle','middle','invalid']
    rows = review.report()['recordings'][0]['gestures']
    assert [r['phase'] for r in rows][-4:] == ['catch','catch_fragment','outside_routine','ambiguous_extra']
    assert rows[-1]['role'] is None and rows[6]['geometry_status'] == 'possible_split'
    assert review.report()['recordings'][0]['seed_geometry_status'] == 'needs_geometry_review'
    review.edit('edit', dict(revision=0, source='f', index=0, role='index'))
    assert review.report()['recordings'][0]['gestures'][0]['role_source'] == 'manual'
    review.edit('undo', dict(revision=1))
    assert review.state()['roles']['f']['0'] == 'middle'
    assert json.loads((out / 'role-assignments.json').read_text())['recordings'][0]['gestures'][0]['role_source'] == 'operator_rule'
    from trueskate_ai.model2.scene.finger_rules import kickflip_roles
    close, notes = kickflip_roles(dict(record, gestures=record['gestures'][:5]))
    assert len(close) == 5 and notes == ['no catch extracted']
    same_count = list(record['gestures'][:6])
    same_count[1] = gesture(.6, [.15,.3], [.75,.7])
    decisions, notes = kickflip_roles(dict(record, gestures=same_count))
    assert notes == ['unrecognised push sequence']
    assert [d['role'] for d in decisions] == ['middle'] + [None]*5


def test_varied_catalog_addition_keeps_legacy_state_and_native_provenance(tmp_path):
    import hashlib
    routine = source(tmp_path, 'routine-a')
    broad = dict(source(tmp_path, 'varied-a'), source_class='varied_play', split='validation',
                 source_split='train', source_groups=[{'id':'g1','verdict':'usable','indices':[0,1]}],
                 unplayable_indices=[1], seed_eligible=True)
    out = tmp_path/'saved'
    base = Review([routine], out)
    base.edit('edit', dict(revision=0, source=routine['id'], index=0, role='index'))
    # Exercise an actual pre-expansion progress file with only a combined digest.
    saved = json.loads(base.path.read_text())
    del saved['source_identities']
    base.path.write_text(json.dumps(saved))
    merged = Review([routine, broad], out)
    assert merged.state()['revision'] == 2
    assert merged.saved['history'] == saved['history']
    assert merged.state()['roles'] == {'routine-a': {'0':'index'},'varied-a':{'1':'invalid'}}
    assert merged.report()['recordings'][1]['split'] == 'validation'
    assert merged.report()['recordings'][1]['source_groups'][0]['indices'] == [0,1]
    assert merged.report()['recordings'][1]['gestures'][0]['role_known'] is False
    assert merged.report()['recordings'][0]['gestures'][0]['role_known'] is True
    assert merged.report()['recordings'][1]['seed_geometry_status'] == 'as_proposed'
    assert Review([routine,broad],out).state()['revision'] == 2
    changed = dict(routine, video_sha256=hashlib.sha256(b'new source').hexdigest())
    with pytest.raises(ValueError, match='changed since'):
        Review([changed,broad],out)


def test_pilot_queue_reads_only_requested_train_excerpts_and_rechecks_changes(tmp_path):
    original = dict(source(tmp_path, 'varied'), source_class='varied_play', split='train',
                    source_groups=[{'id':'g','indices':[0,1],'verdict':'usable'}])
    excerpt = dict(source_class='varied_play', source_recording='varied', source_episode_id='g',
                   video_sha256=original['video_sha256'], gesture_sha256=original['gesture_sha256'])
    directory=tmp_path/'plans'
    directory.mkdir()
    train=directory/'pilot-train-0.json'
    other=directory/'pilot-test-0.json'
    def save(path, split, indices, **changes):
        path.write_text(json.dumps(dict(split=split, sequences=[dict(excerpt, source_gesture_indices=indices, **changes)])))
    save(train, 'train', [0,1])
    save(other, 'test', [0])
    review=Review([original], tmp_path/'review', [directory])
    assert review.manifest()['pilot_targets']['varied']['indices'] == [0,1]
    save(train,'train',[1])
    assert review.manifest()['pilot_targets']['varied']['indices'] == [1]
    save(train,'train',[2])
    assert not review.manifest()['pilot_targets'] and review.manifest()['pilot_error']
    save(train,'train',[0],gesture_sha256='changed')
    assert 'different source' in review.manifest()['pilot_error']
    assert 'training plan' in Review([original],tmp_path/'other-review',[other]).manifest()['pilot_error']
    save(other, 'validation', [0])
    validation = Review([dict(original,split='validation')], tmp_path/'valid', [other], plan_split='validation')
    assert validation.manifest()['pilot_targets']['varied']['indices'] == [0]
    assert 'different source' in Review([original], tmp_path/'mismatch', [other], plan_split='validation').manifest()['pilot_error']
    save(other, 'test', [0])
    assert 'validation plan' in validation.manifest()['pilot_error']
