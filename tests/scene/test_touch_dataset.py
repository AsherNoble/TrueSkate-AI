import hashlib
import json

import cv2
import numpy as np
import pytest

from trueskate_ai.policy.touch_dataset import CHUNK, build, chunk_targets, clip_states


def test_targets_are_the_chunk_lag_frames_ahead_and_masked_at_the_end():
    states = np.arange(40*7, dtype=np.float32).reshape(40, 7)
    inputs, targets, mask = chunk_targets(states, lag=4)
    assert inputs.shape == (6, CHUNK, 7) and inputs[1, 0, 0] == states[6, 0]
    assert targets[0, 0, 0] == states[CHUNK+4, 0]          # chunk 0 predicts frames 10..15
    assert mask.tolist() == [True]*5+[False]       # chunk 4 needs frames 34..39 (inside); chunk 5 needs 40..45
    assert targets[3, -1, 0] == states[4*CHUNK+4+CHUNK-1, 0]


def test_clip_states_place_the_finger_and_leave_spin_off():
    g = [dict(onset_s=.1, points=[(.2, .3), (.4, .5)], times_ms=[0, 100])]
    s = clip_states(g, np.array([.05, .15, .25]))
    assert s.shape == (3, 7) and s[:, 0].tolist() == [0, 1, 0] and s[1, 1:3] == pytest.approx([.3, .4])
    assert not s[:, 3:].any()


def test_build_writes_clips_skips_excluded_and_untimed(tmp_path, monkeypatch):
    video = tmp_path/'a.mp4'
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 60, (60, 130))
    for i in range(30):
        w.write(np.full((130, 60, 3), i*8, np.uint8))
    w.release()
    gfile = tmp_path/'g.json'; gfile.write_text(json.dumps([dict(onset_s=.1, points=[(.5, .5), (.6, .6)], times_ms=[0, 100])]))
    bad = tmp_path/'b.json'; bad.write_text(json.dumps([dict(onset_s=.1, release_s=.2)]))
    recs = dict(recordings=[dict(id='a', video=str(video), split='train'), dict(id='b', video=str(video), split='train'),
                            dict(id='c', video=str(video), split='validation')], excluded=[dict(id='c', reason='gap')])
    (tmp_path/'r.json').write_text(json.dumps(recs))
    (tmp_path/'raw.json').write_text(json.dumps(dict(gesture_files=dict(a=str(gfile), b=str(bad), c=str(gfile)))))
    m = build(tmp_path/'r.json', tmp_path/'raw.json', tmp_path/'out', lag=4, video_times=lambda v: np.arange(30)/60)
    assert [r['id'] for r in m['recordings']] == ['a'] and {s['id'] for s in m['skipped']} == {'b', 'c'}
    from trueskate_ai import excluded_footage
    monkeypatch.setitem(excluded_footage.EXCLUDED, hashlib.sha256(video.read_bytes()).hexdigest(),
                        dict(bytes=video.stat().st_size, reason='side camera'))
    ruled_out = build(tmp_path/'r.json', tmp_path/'raw.json', tmp_path/'none', lag=4, video_times=lambda v: np.arange(30)/60)
    assert not ruled_out['recordings'] and ruled_out['skipped'][0] == dict(id='a', reason='side camera')
    d = np.load(tmp_path/'out'/'a.npz')
    assert d['frames'].shape == (30, 224, 104, 3) and d['states'].shape == (30, 7) and d['states'][:, 0].sum() == 6
