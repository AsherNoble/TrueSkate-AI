import json

import pytest

from trueskate_ai.policy.scene import finger_historical as historical
from trueskate_ai.policy.scene.finger_review import Review, plan_targets


def history(root, monkeypatch):
    root.mkdir(exist_ok=True)
    archive = root / 'from-tmp-20261014'
    archive.mkdir()
    film = archive / 'RPReplay_Final1791028862.MP4'
    film.write_bytes(b'fixture film')
    points = [{'frame': 2, 't': .101, 'kind': 'press', 'x': .4, 'y': .6},
              {'frame': 2, 't': .101, 'kind': 'frame', 'x': .4, 'y': .6},
              {'frame': 3, 't': .12, 'kind': 'extended', 'x': .5, 'y': .6}]
    strokes = {name: points for name in historical.NAMES}
    strokes['flick A'] = [dict(points[0], t=.099), *points[1:]]
    labels = root / 'fixture-label.json'
    labels.write_text(json.dumps(strokes))
    monkeypatch.setattr(historical, 'LABEL', labels)
    monkeypatch.setattr(historical, 'VIDEO_SHA', historical.file_sha256(film))
    monkeypatch.setattr(historical, 'LABEL_SHA', historical.file_sha256(labels))
    monkeypatch.setattr(historical, '_ffprobe_video_times',
                        lambda _: json.dumps(dict(frames=[dict(best_effort_timestamp_time=str(t))
                                                          for t in (0, .017, .101, .12)])))
    return film, labels


def test_historical_paths_preserve_native_clock_phases_and_review_eligibility(tmp_path, monkeypatch):
    assert historical.historical_sources(tmp_path) == []
    film, labels = history(tmp_path, monkeypatch)
    row, = historical.historical_sources(tmp_path)
    assert row['seed_eligible'] is False and row['source_split'] == 'unassigned' and row['split'] == 'review-only'
    assert [g['name'] for g in row['gestures']] == list(historical.NAMES)
    assert row['gestures'][0]['times_ms'] == [0, 19] and row['gestures'][5]['times_ms'] == [0, 2, 21]
    assert row['gestures'][5]['onset_s'] == .099 and row['gestures'][5]['release_s'] == .12
    assert not plan_targets([], {row['id']: row})
    prior = dict(row, id='known-varied', source_class='varied_play', split='validation')
    old = Review([prior], tmp_path/'out')
    old.edit('edit', dict(revision=0, source=prior['id'], index=0, role='middle'))
    combined = Review([prior, row], old.out)
    manifest = combined.manifest()
    assert combined.state()['roles'] == {'known-varied': {'0': 'middle'}}
    assert 'native_review_times' not in manifest['sources'][1]
    exported = combined.report()['recordings'][1]
    assert exported['source_split'] == 'unassigned' and not exported['seed_eligible']
    assert [g['phase'] for g in exported['gestures']] == list(historical.NAMES)
    assert all(g['role'] is None and not g['role_known'] for g in exported['gestures'])
    combined.edit('edit', dict(revision=2, source=row['id'], index=5, role='index'))
    updated = combined.report()['recordings'][1]
    assert updated['gestures'][5]['role_source'] == 'manual' and not updated['seed_eligible']
    film.write_bytes(b'different archive clip')
    with pytest.raises(ValueError, match='archived source'):
        historical.historical_sources(tmp_path)


def test_rejects_conflicting_points_or_offsets_between_v3_and_the_film(tmp_path, monkeypatch):
    _, labels = history(tmp_path, monkeypatch)
    strokes = json.loads(labels.read_text())
    with pytest.raises(ValueError, match='original video'):
        historical.historical_gestures(strokes, [0., .017, .101, .123])
    strokes['push 1'][1]['x'] = .48
    with pytest.raises(ValueError, match='conflicting'):
        historical.historical_gestures(strokes, [0., .017, .101, .12])
