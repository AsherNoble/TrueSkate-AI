from copy import deepcopy

import pytest

from trueskate_ai.model2.scene.finger_visible import RECORDING, display_gestures


def source():
    rid, movie, labels = RECORDING
    return dict(id=rid, video_sha256=movie, gesture_sha256=labels,
                gestures=[dict(onset_s=i, release_s=i+.1) for i in range(16)])


def test_0042_review_windows_bind_to_original_indices_and_preserve_source_labels():
    record = source()
    before = deepcopy(record)
    display = display_gestures(record)
    assert before == record
    assert [i+1 for i, g in enumerate(display) if 'review_visible' in g] == list(range(10, 17))
    assert [g['onset_s'] for g in display] == [g['onset_s'] for g in before['gestures']]
    down, right = [display[i]['review_visible'] for i in (13, 14)]
    assert (down['first_frame'], down['last_frame']) == (490, 497)
    assert (right['first_frame'], right['last_frame']) == (505, 511)
    assert down['release_s'] < right['onset_s']
    assert 'tail' in down['description'] and 'right' in right['description']


@pytest.mark.parametrize('field', ['id', 'video_sha256', 'gesture_sha256'])
def test_different_review_source_cannot_inherit_visual_intervals(field):
    record = source()
    record[field] = 'different'
    assert all('review_visible' not in g for g in display_gestures(record))
