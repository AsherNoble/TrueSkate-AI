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
    assert report['recordings'][0]['gestures'][1] == dict(gesture_index=1, onset_s=.2, release_s=.4, role='index')
    originals[0]['label'].write_text('[]')
    with pytest.raises(ValueError, match='original changed'):
        resumed.edit('export', dict(revision=5))
    altered = [dict(originals[0], gesture_sha256='changed'), originals[1]]
    with pytest.raises(ValueError, match='changed since'):
        Review(altered, out)
