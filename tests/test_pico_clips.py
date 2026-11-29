import json

import numpy as np
import pytest

from trueskate_ai.model1 import pico_clips as pc
from trueskate_ai.model1.trick.decoder import score_clip


def recording(frames=600):
    """Finger 0 taps and moves; finger 1 goes down once around frame 400."""
    states = np.zeros((frames, 2, 3), np.float32)
    for a, b in ((20, 40), (70, 71), (150, 200), (260, 300)):
        states[a:b + 1, 0, 0] = 1
        states[a:b + 1, 0, 1] = np.linspace(.3, .6, b - a + 1)
        states[a:b + 1, 0, 2] = .5
    states[400:410, 1] = (1, .7, .7)
    return states, np.arange(frames) / 60


def test_clips_are_single_finger_with_clear_edges():
    states, video_s = recording()
    starts = pc.clip_starts(states, video_s, stride=60)
    assert starts
    for s in starts:
        window = states[s:s + 120]
        assert not window[:, 1, 0].any() and not window[:5, 0, 0].any() and not window[-5:, 0, 0].any()
        assert 1 <= len(pc.runs(window[:, 0, 0] > 0)) <= 4
    assert all(s + 120 <= 400 or s > 410 for s in starts)


def test_targets_and_scorer_agree_on_a_perfect_prediction():
    states, video_s = recording()
    start = pc.clip_starts(states, video_s)[0]
    meta = pc.clip_meta(states, video_s, start, recording="soak-1/segment-0001")
    label = pc.targets(meta, states[start:start + 120])
    assert label["count"] == len(meta["strokes"]) and label["contact"].sum() == (states[start:start + 120, 0, 0] > 0).sum()
    assert np.isclose(label["down"].max(), 1) and np.isclose(label["up"].max(), 1)
    guess = [dict(onset_s=r["onset_s"], release_s=r["release_s"], times_ms=r["times_ms"], points=r["command_points"])
             for r in meta["strokes"]]
    score = score_clip(guess, meta)
    assert score["count_ok"] and all(s["pass_0.02"] for s in score["strokes"])
    assert pc.split_for("soak-1/segment-0001") == pc.split_for("soak-1/segment-0001")


def test_legacy_bundle_remains_inspectable_but_cannot_train(tmp_path):
    (tmp_path/'bundle.json').write_text(json.dumps(dict(kind=pc.KIND,recordings=[])))
    assert json.loads((tmp_path/'bundle.json').read_text())['kind']==pc.KIND
    with pytest.raises(ValueError,match='legacy'):
        pc.PicoClipDataset(tmp_path,'train')
    with pytest.raises(ValueError):pc.expand(tmp_path,tmp_path/'expanded')
