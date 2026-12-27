import json

import numpy as np
import torch

from test_timed_teacher import finger_file, labels, synthetic_recursive_bundle  # noqa: F401
from trueskate_ai.idm.timed_augment import SETTINGS, augment_window
from trueskate_ai.idm.timed_contacts import query_targets
from trueskate_ai.idm.timed_dataset import query_grid

POSITIONS = ("xy", "xy_lower", "xy_upper", "edge_xy", "move_xy")


def window(size=(100, 50), frames=4):
    """A dark clip with one bright pixel block where the first finger rests."""
    q = query_grid(0, 34000)
    item = {k: torch.tensor(v)[None] for k, v in query_targets(labels(), q).items()}
    item["video"] = torch.full((1, frames, 3, *size), 20, dtype=torch.uint8)
    return item


def test_same_seed_repeats_and_originals_are_untouched():
    item = window()
    before = {k: v.clone() for k, v in item.items()}
    a, b, c = (augment_window(item, s) for s in ("0/1/0", "0/1/0", "0/1/1"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not torch.equal(a["video"], c["video"])
    assert all(torch.equal(item[k], before[k]) for k in item)


def test_look_never_invents_motion_between_still_frames():
    video = augment_window(window(), 3)["video"]
    assert (video == video[:, :1]).all()


def test_taught_positions_follow_the_picture():
    moved = 0
    for seed in range(20):
        item = window()
        item["video"][..., 50, 25] = 255
        out = augment_window(item, seed)
        y, x = np.argwhere(out["video"][0, 0, 0].numpy() == out["video"][0, 0, 0].numpy().max())[0]
        shift = torch.tensor([(x-25)/50, (y-50)/100], dtype=torch.float32)
        for key in POSITIONS:
            torch.testing.assert_close(out[key]-item[key], shift.expand_as(item[key]), atol=1e-6, rtol=0)
        for key in ("level", "edges", "offsets", "moves", "known", "soft_edges"):
            assert torch.equal(out[key], item[key])
        assert abs(shift[0]) <= SETTINGS["shift_x"] and abs(shift[1]) <= SETTINGS["shift_y"]
        moved += bool(shift.abs().sum())
    assert moved > 10


def test_shift_keeps_touches_near_the_edge_on_screen():
    for seed in range(40):
        item = window()
        held = item["level"][..., 1].bool()
        for key in ("xy_lower", "xy_upper", "xy"):
            item[key][..., 1, 0] = torch.where(held, torch.tensor(.99), item[key][..., 1, 0])
        out = augment_window(item, seed)
        assert float(out["xy_upper"][..., 1, 0][held].max()) <= 1


def test_v4_training_varies_windows_and_records_both_scores(synthetic_recursive_bundle, monkeypatch):  # noqa: F811
    from trueskate_ai.idm import timed_training
    manifest, seen = synthetic_recursive_bundle, []
    real = timed_training.augment_window
    monkeypatch.setattr(timed_training, "augment_window", lambda item, seed: seen.append(seed) or real(item, seed))
    args = dict(epochs=2, width=4, device="cpu")
    history = timed_training.train(manifest, manifest.parent/"varied", unique_windows=True,
                                   fingers=finger_file(manifest), **args)
    assert len(seen) == len(set(seen)) > 0
    for row in history:
        assert row["training"]["reference"] > 0 and 0 <= row["training"]["event_f1"] <= 1
    assert json.loads((manifest.parent/"varied/validation.json").read_text()) == history
    seen.clear()
    timed_training.train(manifest, manifest.parent/"plain", **args)
    assert not seen
    config = [torch.load(manifest.parent/run/"best.pt", weights_only=False)["config"] for run in ("varied", "plain")]
    assert config[0]["augmentation"] == SETTINGS and "augmentation" not in config[1]


def test_training_score_never_reads_other_splits(synthetic_recursive_bundle):  # noqa: F811
    from trueskate_ai.idm.timed_dataset import load_bundle
    from trueskate_ai.idm.timed_training import training_score_regions
    _, records = load_bundle(synthetic_recursive_bundle)
    chosen = training_score_regions(records, 0)
    assert chosen and chosen == training_score_regions(records, 0)
    assert {name for name, _ in chosen} <= {r[0]["id"] for r in records if r[0]["split"] == "train"}
