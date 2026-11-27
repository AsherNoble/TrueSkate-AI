import json

import cv2
import numpy as np
import pytest

from trueskate_ai.model1.timed_contacts import SCHEMA, SPIN_XY, query_targets, validate_labels
from trueskate_ai.model2.chunk_training import batch, load_clips
from trueskate_ai.model2.touch_dataset import build, clip_states


def contact(track, down, up, xy):
    return dict(track=track, down_us=down, up_us=up, samples=[[down, *xy]], lift_xy=list(xy))


def labelled():
    return dict(schema=SCHEMA, timebase="native-video-us", tracks_known=[True] * 3, roles_known=[True] * 2,
                source={"kind":"synthetic"}, valid_intervals_us=[[0, 1_000_000]], contacts=[
                    contact(1, 1000, 41000, (.6, .5)), contact(0, 8000, 33000, (.4, .3)),
                    contact(2, 14000, 23000, SPIN_XY), contact(2, 318000, 334000, SPIN_XY)])


def test_reversed_start_three_contacts_and_invisible_pulse_survive():
    labels = validate_labels(labelled())
    times = np.array([.002, .016, .04, .302, .335333])
    state = clip_states(labels, times)
    assert state[:, [0,3,6]].tolist() == [[0,1,0],[1,1,1],[0,1,0],[0,0,0],[0,0,0]]
    target = query_targets(labels, np.arange(300000, 340000, 2000))
    assert target["edges"][:, 2].sum(axis=0).tolist() == [1, 1]
    assert target["level"][:, 2].sum() == 8
    labels["contacts"][0]["samples"][0][1] = float("nan")
    with pytest.raises(ValueError, match="coordinates"):
        validate_labels(labels)


def test_model2_import_reaches_real_minibatch(tmp_path):
    video = tmp_path / "a.mp4"
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),60,(60,130))
    for i in range(42):
        writer.write(np.full((130,60,3),i,np.uint8))
    writer.release()
    labels = labelled()
    lp = tmp_path / "labels.json"
    lp.write_text(json.dumps(labels))
    records = tmp_path / "recordings.json"
    records.write_text(json.dumps(dict(recordings=[dict(id="a", video=str(video), split="train")])))
    raw = tmp_path / "raw.json"
    raw.write_text(json.dumps({"gesture_files":{"a":str(lp)}}))
    outputs = tmp_path / "dataset"
    build(records, raw, outputs, lag=0)
    manifest, clips = load_clips(outputs, "train")
    assert json.loads((outputs / manifest["recordings"][0]["timed_contacts"]).read_text()) == labels
    _, states, targets, valid, _ = batch(clips, "cpu")
    assert states.shape[-1] == targets.shape[-1] == 7 and valid.any()
    assert states[0,0,1, [0,3,6]].tolist() == [1.,1.,1.]
