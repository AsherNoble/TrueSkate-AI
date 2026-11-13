import json

import numpy as np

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


def test_dataset_reads_memory_mapped_frames(tmp_path):
    states, video_s = recording()
    (tmp_path / "frames").mkdir()
    (tmp_path / "labels").mkdir()
    np.save(tmp_path / "frames/r.npy", np.zeros((600, pc.IMAGE_HEIGHT, pc.IMAGE_WIDTH, 3), np.uint8))
    np.savez(tmp_path / "labels/r.npz", states=states, video_s=video_s)
    starts = pc.clip_starts(states, video_s)
    (tmp_path / "bundle.json").write_text(json.dumps(dict(
        kind=pc.KIND, image_width=pc.IMAGE_WIDTH, image_height=pc.IMAGE_HEIGHT, recordings=[dict(
            recording="r", split="train", starts=starts, frames="frames/r.npy", labels="labels/r.npz")])))
    data = pc.PicoClipDataset(tmp_path, "train")
    item = data[0]
    assert len(data) == len(starts)
    assert tuple(item["video"].shape) == (120, 3, pc.IMAGE_HEIGHT, pc.IMAGE_WIDTH)
    assert tuple(item["xy"].shape) == (120, 2) and item["count"] >= 1


def test_expand_and_a_tiny_training_run(tmp_path):
    from trueskate_ai.model1.trick.training import Recipe, train
    states, video_s = recording()
    store = tmp_path / "store"
    (store / "frames").mkdir(parents=True)
    (store / "labels").mkdir()
    rng = np.random.default_rng(0)
    np.savez_compressed(store / "frames/r.npz", frames=rng.integers(0, 255, (600, pc.IMAGE_HEIGHT, pc.IMAGE_WIDTH, 3), np.uint8))
    np.savez(store / "labels/r.npz", states=states, video_s=video_s)
    starts = pc.clip_starts(states, video_s)
    rows = [dict(recording=f"r{s}", split=s, starts=starts, frames="frames/r.npz", labels="labels/r.npz")
            for s in ("train", "validation")]
    (store / "bundle.json").write_text(json.dumps(dict(kind=pc.KIND, image_width=pc.IMAGE_WIDTH,
                                                       image_height=pc.IMAGE_HEIGHT, recordings=rows)))
    local = pc.expand(store, tmp_path / "local")
    assert (local / "frames/r.npy").exists() and pc.bundle_hash(local) == pc.bundle_hash(store)
    train(local, tmp_path / "run", recipe=Recipe(epochs=1, base_channels=4, batch_size=2), pico=True)
    assert json.loads((tmp_path / "run/latest.json").read_text())["complete"]
