import json

import numpy as np
import pytest
import torch

from test_timed_teacher import labels, synthetic_recursive_bundle  # noqa: F401
from trueskate_ai.idm import video_training as training
from trueskate_ai.idm.timed_contacts import SCHEMA
from trueskate_ai.idm.timed_training import infer_arrays, load_model, score_episode
from trueskate_ai.idm.video_model import VideoIDM, rotate

SMALL = dict(dim=16, map_blocks=1, finger_dim=16, finger_blocks=1)


def touches(*rows):
    contacts = [dict(track=k, down_us=a, up_us=b, samples=[[a, .3, .4]], lift_xy=[.3, .4]) for k, a, b in rows]
    return dict(schema=SCHEMA, contacts=contacts, tracks_known=[True]*3, roles_known=[True]*2)


def test_board_fingers_become_first_and_second_down_and_spin_is_untouched():
    out = training.unnamed(touches((1, 0, 100_000), (2, 10_000, 90_000), (0, 50_000, 200_000), (1, 150_000, 300_000),
                                   (1, 400_000, 500_000)))
    assert [(c["track"], c["down_us"]) for c in out["contacts"]] == [
        (0, 0), (2, 10_000), (1, 50_000), (0, 150_000), (0, 400_000)]
    assert out["roles_known"] == [False, False]
    assert out["finger_spans"] == [[None, True], [350_000, True]]


def test_fingers_landing_together_may_take_either_output():
    out = training.unnamed(touches((1, 0, 100_000), (0, 10_000, 100_000)))
    assert out["finger_spans"] == [[None, False]]


def test_three_fingers_can_be_down_at_once():
    out = training.unnamed(touches((0, 0, 100_000), (1, 40_000, 90_000), (2, 50_000, 80_000)))
    assert sorted(c["track"] for c in out["contacts"]) == [0, 1, 2]


def test_clips_cover_every_frame_once_and_move_between_epochs():
    row = dict(id="a", split="train", episodes=[[0, 1300], [1400, 200]])
    records = [(row, None, None, None), (dict(row, id="b", split="validation"), None, None, None)]
    one, again, two = (sorted(training.training_clips(records, e, 0)) for e in (1, 1, 2))
    assert one == again != two
    for clips in (one, two):
        assert all(i == 0 and b-a <= training.CLIP_FRAMES for i, a, b in clips)
        frames = np.concatenate([np.arange(a, b) for _, a, b in clips])
        assert len(frames) == len(set(frames)) and set(range(1400, 1600)) <= set(frames)
        assert len(set(range(1300))-set(frames)) < 30


def forward(model, video, times):
    q = torch.arange(0, float(times[0, -1])-.002, .002)[None]
    return model(video, times, q)


def test_outputs_are_independent_fingers_inside_the_screen():
    model = VideoIDM(**SMALL)
    out = forward(model, torch.randint(255, (1, 9, 3, 288, 128), dtype=torch.uint8), torch.arange(9)[None]/60)
    n = out["level"].shape[1]
    assert out["level"].shape == (1, n, 3) and out["xy"].shape == (1, n, 2, 2)
    assert out["edges"].shape == out["offsets"].shape == (1, n, 3, 2) and out["edge_xy"].shape == (1, n, 2, 2, 2)
    assert (out["xy"] >= 0).all() and (out["xy"] <= 1).all()


def test_every_moment_can_use_the_whole_clip():
    torch.manual_seed(0)
    model = VideoIDM(**SMALL).eval()
    video, times = torch.randint(255, (1, 120, 3, 64, 32), dtype=torch.uint8), torch.arange(120)[None]/60
    changed = video.clone()
    changed[:, 110:112] = 0
    with torch.no_grad():
        a, b = forward(model, video, times)["level"], forward(model, changed, times)["level"]
    assert float((a-b)[:, :50].abs().max()) > 1e-6   # 1.7 seconds earlier


def test_time_encoding_depends_only_on_the_distance_between_moments():
    torch.manual_seed(0)
    q, k = torch.randn(1, 1, 4, 8, dtype=torch.float64), torch.randn(1, 1, 4, 8, dtype=torch.float64)
    t = torch.tensor([0., .1, .25, .7], dtype=torch.float64)
    here, later = (rotate(q, t+s)@rotate(k, t+s).transpose(-1, -2) for s in (0., 3.))
    torch.testing.assert_close(here, later, atol=1e-4, rtol=1e-4)


def test_position_reads_the_frames_either_side_of_the_moment():
    model = VideoIDM(**SMALL)
    torch.nn.init.zeros_(model.nudge.weight)
    torch.nn.init.zeros_(model.nudge.bias)
    d, cells = SMALL["dim"], 36*16
    places = torch.zeros(3, cells, d)
    for frame, cell in enumerate((0, 5, cells-1)):
        places[frame, cell] = 50.
    left, frac = torch.tensor([0, 0, 1]), torch.tensor([0., 1., 1.])
    xy = model._positions(places, torch.ones(3, 2, d), left, left+1, frac, (36, 16))
    torch.testing.assert_close(xy[:, 0], torch.tensor([[.5/16, .5/36], [5.5/16, .5/36], [15.5/16, 35.5/36]]))


@pytest.fixture
def one_thread():
    """Sums split between threads can round differently on a busy machine."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_trains_resumes_reloads_and_never_opens_the_test_split(synthetic_recursive_bundle, monkeypatch, one_thread):  # noqa: F811
    monkeypatch.setattr(training, "CLIP_FRAMES", 120)
    manifest, seen = synthetic_recursive_bundle, []
    real = training.evaluate
    monkeypatch.setattr(training, "evaluate", lambda m, r, split, *a, **k: seen.append(split) or real(m, r, split, *a, **k))
    full, part = (manifest.parent/name for name in ("video-full", "video-part"))
    args = dict(epochs=2, device="cpu", shape=SMALL)
    history = training.train(manifest, full, **args)
    assert set(seen) == {"validation", "train"} and [r["epoch"] for r in history] == [1, 2]
    assert json.loads((full/"validation.json").read_text()) == history
    training.train(manifest, part, stop_at=0, **args)
    resumed = training.train(manifest, part, resume=True, **args)
    assert [r["loss"] for r in resumed] == [r["loss"] for r in history]
    for name in ("latest.pt", "best.pt"):
        a, b = (torch.load(folder/name, weights_only=False) for folder in (full, part))
        assert a["epoch"] == b["epoch"] and all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    model, saved = load_model(full/"best.pt", "cpu")
    assert isinstance(model, VideoIDM) and saved["config"]["fingers"] == "unnamed"
    with pytest.raises(ValueError, match="configuration changed"):
        training.train(manifest, full, resume=True, **dict(args, epochs=3))


def test_perfect_answers_score_perfectly_whichever_finger_was_used():
    lab = training.unnamed(labels())
    counts, _, _ = score_episode(lab, lab["contacts"], 0, 34_000)
    assert counts.tolist() == [4, 4, 4, 4, 0]


def test_long_recordings_are_answered_once_per_moment():
    model = VideoIDM(**SMALL).eval()
    model.window, model.context = 40, 20
    frames, t = np.random.default_rng(0).integers(0, 255, (101, 32, 32, 3), np.uint8), np.arange(101)*16_667
    q, _ = infer_arrays(model, frames, t, "cpu")
    assert len(q) == len(set(q.tolist())) and np.all(np.diff(q) == 2_000)


def test_cloud_run_refuses_options_the_video_network_ignores(tmp_path):
    from types import SimpleNamespace
    from scripts.idm.train_trick_modal import execute
    base = dict(command="train", run="v", bundle_hash="1"*64, video=True, timed=True, epochs=2, pico=False, max_seconds=1200,
                approved_budget_usd=5., budget_ledger=tmp_path/"ledger.json", job_file=None)
    for bad in (dict(timed=False), dict(base_channels=12), dict(augment=True), dict(epochs=None),
                dict(epochs=0), dict(patience=0), dict(patience=-1)):
        with pytest.raises(ValueError, match="--video"):
            execute(SimpleNamespace(**{**base, **bad}))
    assert not (tmp_path/"ledger.json").exists()


def test_final_test_uses_unnamed_fingers_once(synthetic_recursive_bundle):  # noqa: F811
    from trueskate_ai.idm.timed_training import test_once as score_test
    manifest = synthetic_recursive_bundle
    run = manifest.parent/"runs/video"
    training.train(manifest, run, epochs=1, device="cpu", shape=SMALL)
    assert set(score_test(manifest, run, "cpu")["test"]["by_condition_and_track"]) >= {"board", "spin"}
    with pytest.raises(FileExistsError):
        score_test(manifest, run, "cpu")


def test_a_finger_landing_as_the_other_lifts_stays_a_separate_touch():
    out = training.unnamed(touches((0, 0, 100_100), (1, 101_600, 200_000), (0, 240_000, 300_000)))
    assert [c["track"] for c in out["contacts"]] == [0, 1, 0]


def test_clip_opening_mid_touch_accepts_either_output_until_that_group_ends():
    lab = training.unnamed(touches((0, 0, 150_000), (1, 100_000, 400_000), (0, 700_000, 800_000)))
    lab["valid_intervals_us"] = [[0, 2_000_000]]
    t = np.arange(120, dtype=np.int64)*16_667
    records = [(dict(split="train"), np.zeros((120, 8, 8, 3), np.uint8), t, lab)]
    whole, cut = (training.load_clip(records, (0, a, 120)) for a in (0, 12))   # 12 frames: 200 ms, second finger alone
    assert not whole["finger_free"].any()
    free, times = cut["finger_free"][0], cut["query_s"][0]+.2
    assert free[times < .5].all() and not free[times > .6].any()


def test_strong_nudges_never_leave_the_screen():
    model = VideoIDM(**SMALL)
    d, cells = SMALL["dim"], 36*16
    for cell, bias in ((0, -99.), (cells-1, 99.)):
        torch.nn.init.zeros_(model.nudge.weight)
        torch.nn.init.constant_(model.nudge.bias, bias)
        places = torch.zeros(2, cells, d)
        places[:, cell] = 50.
        xy = model._positions(places, torch.ones(1, 2, d), torch.tensor([0]), torch.tensor([1]), torch.tensor([.5]), (36, 16))[0]
        assert (xy >= 0).all() and (xy <= 1).all()


@pytest.mark.parametrize("count", [30, 61, 200])
def test_labelling_a_video_sees_the_same_context_as_scoring(count):
    from trueskate_ai.idm.timed_training import StreamingInference
    torch.manual_seed(1)
    model = VideoIDM(**SMALL).eval()
    model.window, model.context = 40, 20
    seen = []
    model.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[1]))
    frames, t = np.random.default_rng(0).integers(0, 255, (count, 64, 32, 3), np.uint8), np.arange(count)*16_667
    whole = infer_arrays(model, frames, t, "cpu")
    clips, seen[:] = list(seen), []
    stream = StreamingInference(model, "cpu")
    for stamp, frame in zip(t, frames):
        stream.push(int(stamp), frame)
    q, contacts = stream.finish()
    assert seen == clips and np.array_equal(q, whole[0]) and contacts == whole[1]
    assert len(stream.frames) <= 40+2*20+1


def test_every_scoring_route_ignores_finger_names(monkeypatch):
    from trueskate_ai.idm import timed_training
    lab = touches((1, 100_000, 200_000), (0, 400_000, 500_000), (2, 250_000, 300_000))
    row = dict(id="a", split="validation", park="Workshop", skateboard=1, episodes=[[0, 60]])
    perfect = training.unnamed(lab)["contacts"]
    monkeypatch.setattr(timed_training, "infer_arrays", lambda *a: (np.arange(0, 980_000, 2_000), perfect))
    record = (row, np.zeros((60, 2, 2, 3), np.uint8), np.arange(60)*16_667, lab)
    assert timed_training.evaluate(VideoIDM(**SMALL), [record], "validation", "cpu")["event_f1"] == 1


def test_cloud_launch_recovers_itself_and_never_takes_over_a_run(tmp_path):
    from trueskate_ai.idm.timed_training import continues_launch
    out = tmp_path/"run"
    assert not continues_launch(out, "call-1")
    assert not continues_launch(out, "call-1")   # restarted before the first epoch was saved
    (out/"latest.pt").touch()
    assert not continues_launch(out, "call-2")   # the trainer refuses this one...
    assert not continues_launch(out, "call-2")   # ...even when it is restarted
    assert continues_launch(out, "call-1")       # and the first still recovers
    assert continues_launch(out, "call-3", resume=True) and continues_launch(out, "call-3", resume=True)


def test_checkpoint_records_how_its_frames_were_resized(synthetic_recursive_bundle):  # noqa: F811
    from trueskate_ai.idm.timed_dataset import frame_transform_version, load_bundle
    manifest = synthetic_recursive_bundle
    training.train(manifest, manifest.parent/"made", epochs=1, device="cpu", shape=SMALL)
    _, saved = load_model(manifest.parent/"made/best.pt", "cpu")
    used = {frame_transform_version(r[0]) for r in load_bundle(manifest)[1] if r[0]["split"] == "train"}
    assert {saved["config"]["frame_transform"]} == used == set(saved["config"]["training_frame_transforms"])


def test_excluded_recordings_are_never_trained_on_or_scored(synthetic_recursive_bundle, monkeypatch):  # noqa: F811
    from trueskate_ai.idm import timed_dataset
    manifest = synthetic_recursive_bundle
    rows = [r[0] for r in timed_dataset.load_bundle(manifest)[1]]
    banned = next(r["id"] for r in rows if r["split"] == "train")
    monkeypatch.setattr(timed_dataset, "excluded_recordings", lambda: {banned: "operator"})
    seen, real = [], training.training_clips
    def spy(records, *a):
        seen.extend(r[0]["id"] for r in records)
        return real(records, *a)
    monkeypatch.setattr(training, "training_clips", spy)
    if sum(r["split"] == "train" for r in rows) > 1:
        training.train(manifest, manifest.parent/"kept", epochs=1, device="cpu", shape=SMALL)
        _, saved = load_model(manifest.parent/"kept/latest.pt", "cpu")
        assert saved["config"]["excluded"] == [banned]
    else:
        with pytest.raises(ValueError, match="train and validation"):
            training.train(manifest, manifest.parent/"kept", epochs=1, device="cpu", shape=SMALL)
    assert banned not in seen


def test_laptop_graphics_chip_is_refused():
    from types import SimpleNamespace
    opt = SimpleNamespace(param_groups=[], zero_grad=lambda **k: None)
    with pytest.raises(ValueError, match="wrong gradients"):
        training.train_step(None, opt, dict(video=SimpleNamespace(device=torch.device("mps"))), lr=0., onoff_weight=1.)


def test_scores_show_two_fingers_at_once_without_naming_them(monkeypatch):
    from trueskate_ai.idm import timed_training
    lab = touches((1, 100_000, 400_000), (0, 200_000, 500_000))
    row = dict(id="a", split="validation", park="Workshop", skateboard=1, episodes=[[0, 60]])
    perfect = training.unnamed(lab)["contacts"]
    monkeypatch.setattr(timed_training, "infer_arrays", lambda *a: (np.arange(0, 980_000, 2_000), perfect))
    record = (row, np.zeros((60, 2, 2, 3), np.uint8), np.arange(60)*16_667, lab)
    report = timed_training.evaluate(VideoIDM(**SMALL), [record], "validation", "cpu")
    assert report["two_finger_identity"]["reference_overlap_bins"] == 100
    assert report["reference_contact_breakdown"]["layout"]["first+second"]["matched"] == 2
    assert "fingers" not in report


def test_interrupted_save_is_finished_on_resume(synthetic_recursive_bundle):  # noqa: F811
    manifest = synthetic_recursive_bundle
    out, args = manifest.parent/"cut", dict(epochs=1, device="cpu", shape=SMALL)
    history = training.train(manifest, out, **args)
    (out/"best.pt").unlink()
    (out/"validation.json").unlink()
    training.train(manifest, out, resume=True, **args)
    assert load_model(out/"best.pt", "cpu")[1]["epoch"] == 1
    assert json.loads((out/"validation.json").read_text()) == history


def test_one_step_dip_gives_two_touches_in_order():
    from trueskate_ai.idm.timed_teacher import decode
    q = np.arange(0, 60_000, 2_000)
    level, edges, offsets = np.full((30, 3), -9.), np.full((30, 3, 2), -9.), np.zeros((30, 3, 2))
    level[3:20, 0] = 9.
    level[10, 0] = -9.                                   # one 2 ms dip holding both a touch-down and a lift
    edges[3, 0, 0] = edges[10, 0, 0] = edges[10, 0, 1] = edges[20, 0, 1] = 9.
    offsets[10, 0] = [.1, .9]                            # touch-down placed before the lift
    found = decode(dict(level=level, edges=edges, offsets=offsets, xy=np.full((30, 2, 2), .5),
                        edge_xy=np.full((30, 2, 2, 2), .5)), q)
    assert len(found) == 2 and found[0]["up_us"] < found[1]["down_us"] == found[1]["samples"][0][0]


def test_where_target_marks_the_finger_or_none():
    lab = training.unnamed(touches((1, 200_000, 400_000)))
    lab["valid_intervals_us"] = [[0, 2_000_000]]
    t = np.arange(60, dtype=np.int64)*16_667
    item = training.load_clip([(dict(split="train"), np.zeros((60, 288, 128, 3), np.uint8), t, lab)], (0, 0, 60))
    x, y = lab["contacts"][0]["samples"][0][1:]
    place = int(y*36)*16+int(x*16)
    where = torch.full((60, 577), -20.)
    where[:, -1] = 20.
    down = (t > 210_000) & (t < 390_000)
    assert training.where_loss(where, item) > 1          # "never a finger" is wrong while one is down
    where[torch.as_tensor(down), -1] = -20.
    where[torch.as_tensor(down), place] = 20.
    assert training.where_loss(where, item) < training.where_loss(where.roll(1, 1), item)/10


def test_a_run_that_reports_nothing_stops_itself(synthetic_recursive_bundle, monkeypatch):  # noqa: F811
    manifest, real = synthetic_recursive_bundle, training.evaluate
    monkeypatch.setattr(training, "evaluate", lambda *a, **k: dict(real(*a, **k), predicted=0))
    history = training.train(manifest, manifest.parent/"blind", epochs=6, device="cpu", shape=SMALL)
    assert len(history) == training.BLIND_EPOCHS


def test_packed_frames_give_back_every_pixel_from_any_place(tmp_path):
    from trueskate_ai.idm.packed_frames import PackedFrames, write_packed
    frames = np.random.default_rng(0).integers(0, 255, (600, 32, 16, 3), np.uint8)
    assert write_packed(tmp_path/"frames.mkv", frames) == 600
    packed = PackedFrames(tmp_path/"frames.mkv")
    assert packed.shape == frames.shape and packed.dtype == np.uint8
    for a, b in ((0, 600), (0, 1), (249, 252), (251, 500), (597, 700), (5, 5)):
        assert np.array_equal(packed[a:b], frames[a:b])
    assert np.array_equal(packed[-1], frames[-1])


def test_packed_bundle_trains_like_the_raw_one_and_can_start_from_a_checkpoint(
        synthetic_recursive_bundle, monkeypatch, one_thread):  # noqa: F811
    from trueskate_ai.idm.packed_frames import write_packed
    monkeypatch.setattr(training, "CLIP_FRAMES", 120)
    manifest = synthetic_recursive_bundle
    args = dict(epochs=1, device="cpu", shape=SMALL)
    raw = training.train(manifest, manifest.parent/"raw", **args)
    data = json.loads(manifest.read_text())
    for row in data["recordings"]:
        old = manifest.parent/row["frames"]
        write_packed(old.with_suffix(".mkv"), np.load(old))
        row["frames"] = str(old.with_suffix(".mkv").relative_to(manifest.parent.resolve() if old.is_absolute() else manifest.parent))
        row.pop("member_sha256", None)
    manifest.write_text(json.dumps(data))
    packed = training.train(manifest, manifest.parent/"packed", **args)
    assert packed[0]["loss"] == raw[0]["loss"] and packed[0]["validation"] == raw[0]["validation"]
    first = manifest.parent/"packed/best.pt"
    more = training.train(manifest, manifest.parent/"more", epochs=1, device="cpu", init=first, lr=1e-9)
    assert abs(more[0]["loss"]-packed[0]["loss"]) > 1e-6  # it did not start again from random weights
    saved = torch.load(manifest.parent/"more/latest.pt", weights_only=False)
    before = torch.load(first, weights_only=False)["model"]
    assert saved["config"]["shape"] == VideoIDM(**SMALL).shape and len(saved["config"]["init"]) == 64
    assert all(torch.allclose(saved["model"][k], before[k], atol=1e-5) for k in before)


def test_position_memory_starts_by_changing_nothing_then_learns(one_thread):
    torch.manual_seed(0)
    plain, follow = VideoIDM(**SMALL), VideoIDM(**SMALL, follow=True)
    assert "follow" not in plain.shape and VideoIDM(**follow.shape).follow  # old checkpoints still load
    left = follow.load_state_dict(plain.state_dict(), strict=False)
    assert not left.unexpected_keys and all(k.startswith("follow.") for k in left.missing_keys)
    video, times = torch.randint(255, (1, 9, 3, 288, 128), dtype=torch.uint8), torch.arange(9)[None]/60
    a, b = forward(plain, video, times), forward(follow, video, times)
    assert all(torch.equal(a[k], b[k]) for k in a)
    b["xy"].sum().backward()
    assert follow.follow[0].tell.weight.grad.abs().sum() > 0


def two_peaks(model, first, second):
    """One output that slightly favours one place over a distant other."""
    d, cells = SMALL["dim"], 36*16
    places = torch.zeros(2, cells, d)
    places[:, first, 0], places[:, second, 0] = 40.4, 40.
    point = torch.zeros(1, 2, d)
    point[..., 0] = 4.
    return model._positions(places, point, torch.tensor([0]), torch.tensor([1]), torch.tensor([.5]), (36, 16))[0]


def test_an_unsure_output_picks_one_finger_instead_of_the_space_between():
    model = VideoIDM(**SMALL).eval()
    torch.nn.init.zeros_(model.nudge.weight)
    torch.nn.init.zeros_(model.nudge.bias)
    first, second = 5*16+2, 30*16+13
    where = lambda cell: torch.tensor([(cell % 16+.5)/16, (cell//16+.5)/36])
    halfway = two_peaks(model, first, second)[0, 0]
    assert (halfway-where(first)).norm() > .1
    model.commit = .12
    torch.testing.assert_close(two_peaks(model, first, second)[0, 0], where(first), atol=1e-3, rtol=0)


def test_teaching_the_place_makes_hedging_cost_more_than_committing():
    item = dict(video=torch.zeros(1, 2, 3, 288, 128), level=torch.ones(1, 1, 3), level_known=torch.ones(1, 1, 3, dtype=torch.bool),
                finger_free=torch.zeros(1, 1, dtype=torch.bool))
    item["xy_lower"] = item["xy_upper"] = torch.tensor([[[[.2, .2], [.8, .8]]]])
    cell = lambda x, y: int(y*36)*16+int(x*16)
    def cost(right):
        share = torch.full((1, 2, 576), 1e-6)
        for k, (mine, other) in enumerate(((cell(.2, .2), cell(.8, .8)), (cell(.8, .8), cell(.2, .2)))):
            share[0, k, mine], share[0, k, other] = right, 1-right+1e-6
        return float(training.choice_loss(share.log(), item))
    assert cost(.99) < cost(.5) < cost(.01)
    assert training.choice_loss(torch.zeros(1, 2, 576), dict(item, finger_free=~item["finger_free"])) == 0
