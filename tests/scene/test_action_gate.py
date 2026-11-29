from types import SimpleNamespace

import torch

from trueskate_ai.model2.scene.policy import (
    ACTION_CHECKPOINT_SCHEMA,
    Config,
    Policy,
    action_gate_loss,
    decode_candidate,
    encode,
    joint_loss,
    load_checkpoint,
    sample_action,
    save_checkpoint,
)
from trueskate_ai.model2.scene.sequence import Gesture, Sequence
from trueskate_ai.model2.scene.training import BalancedActWaitSampler, _optimizer
from trueskate_ai.sim.timed_waypoints import TimedWaypoints


def _sequence(x=.4):
    return Sequence((Gesture(0, TimedWaypoints(((x, .5), (x, .5), (x + .1, .6)), (0, 70, 170))),))


def _stack(targets):
    return {key: torch.stack([target[key] for target in targets]) for key in targets[0]}


def test_action_gate_is_separate_and_ungated_forward_stays_legacy_shaped():
    torch.set_num_threads(2)
    frames = torch.zeros(1, 6, 3, 448, 207)
    legacy = Policy(Config(2, 2, width=64, layers=1)).eval()
    gated = Policy(Config(2, 2, width=64, layers=1, action_gate=True)).eval()
    with torch.inference_mode():
        old_prediction = legacy(frames)
        prediction = gated(frames)
    assert "act_logit" not in old_prediction
    assert prediction["act_logit"].shape == (1,)
    assert prediction["mixture"].shape == (1, 8)
    assert set(prediction) - {"act_logit"} == set(old_prediction)

    # A gate output is not a per-candidate sequence tensor.
    expected = decode_candidate(prediction, gated.cfg, 0).to_dict()
    prediction["act_logit"] = torch.full((1,), float("nan"))
    assert decode_candidate(prediction, gated.cfg, 0).to_dict() == expected


def test_wait_rows_have_zero_sequence_loss_and_train_the_gate():
    cfg = Config(2, 2, width=64, layers=1, action_gate=True)
    act = encode(_sequence(), cfg)
    wait = {key: value.clone() for key, value in encode(_sequence(.8), cfg).items()}
    wait["gesture_mask"].zero_()
    wait["segment_mask"].zero_()
    wait["coordinate_mask"].zero_()
    wait["count"] = torch.tensor(99)  # must never enter the sequence likelihood
    target = _stack((act, wait))
    target["act"] = torch.tensor([1., 0.])

    b, k, g, s = 1, cfg.candidates, cfg.max_gestures, cfg.max_segments
    frames = torch.zeros(2, 6, 3, 448, 207)
    model = Policy(cfg)
    prediction = model(frames)
    single_prediction = {key: value[:1] for key, value in prediction.items()}
    single_target = {key: value[:1] for key, value in target.items()}
    mixed_loss = joint_loss(prediction, target, cfg)
    act_loss = joint_loss(single_prediction, single_target, cfg)
    torch.testing.assert_close(mixed_loss, act_loss)

    gate_loss = action_gate_loss(prediction, target)
    assert torch.isfinite(gate_loss)
    (gate_loss + mixed_loss).backward()
    assert model.action_gate.weight.grad is not None
    assert model.coordinates.weight.grad is not None


def test_sample_action_returns_wait_without_candidate_and_act_with_one():
    cfg = Config(1, 2, width=64, layers=1, action_gate=True)
    model = Policy(cfg).eval()
    prediction = model(torch.zeros(1, 6, 3, 448, 207))
    prediction["act_logit"].fill_(-10)
    wait = sample_action(prediction, cfg)
    assert wait["act"] is False
    assert wait["candidate"] is None and wait["sequence"] is None
    prediction["act_logit"].fill_(10)
    act = sample_action(prediction, cfg)
    assert act["act"] is True
    assert 0 <= act["candidate"] < cfg.candidates
    assert act["sequence"] is not None


def test_v2_and_v3_checkpoint_schemas_round_trip(tmp_path):
    legacy = Policy(Config(2, 2, width=64, layers=1))
    save_checkpoint(tmp_path / "v2.pt", legacy, epoch=1, validation=1., provenance={})
    old = torch.load(tmp_path / "v2.pt", map_location="cpu", weights_only=True)
    assert old["schema"] == "scene_policy_v2"
    assert "action_gate" not in old["config"]
    load_checkpoint(tmp_path / "v2.pt")

    gated = Policy(Config(2, 2, width=64, layers=1, action_gate=True))
    save_checkpoint(tmp_path / "v3.pt", gated, epoch=1, validation=1., provenance={})
    new = torch.load(tmp_path / "v3.pt", map_location="cpu", weights_only=True)
    assert new["schema"] == ACTION_CHECKPOINT_SCHEMA == "scene_policy_v3"
    assert new["config"]["action_gate"] is True
    restored, _ = load_checkpoint(tmp_path / "v3.pt")
    assert restored.cfg.action_gate is True
    assert set(restored.state_dict()) == set(gated.state_dict())


def test_balanced_sampler_visits_each_act_and_pairs_seeded_waits():
    dataset = SimpleNamespace(rows=[
        {"kind": "act"}, {"kind": "wait"}, {"kind": "act"},
        {"kind": "wait"}, {"kind": "wait"},
    ])
    first = BalancedActWaitSampler(dataset, seed=17)
    second = BalancedActWaitSampler(dataset, seed=17)
    indices = list(first)
    assert indices == list(second)
    assert len(indices) == 4
    assert indices[::2] and all(dataset.rows[i]["kind"] == "act" for i in indices[::2])
    assert all(dataset.rows[i]["kind"] == "wait" for i in indices[1::2])
    assert sorted(indices[::2]) == [0, 2]


def test_continuous_outputs_have_their_own_learning_rate():
    model = Policy(Config(2, 2, width=64, layers=1, action_gate=True))
    optimizer = _optimizer(model, 3e-5)
    assert [group["lr"] for group in optimizer.param_groups] == [3e-4, 3e-5]
    continuous_ids = {id(parameter) for parameter in optimizer.param_groups[1]["params"]}
    assert {id(parameter) for parameter in model.coordinates.parameters()} <= continuous_ids
    assert {id(parameter) for parameter in model.duration.parameters()} <= continuous_ids
    assert {id(parameter) for parameter in model.gaps.parameters()} <= continuous_ids
    assert {id(parameter) for parameter in model.action_gate.parameters()}.isdisjoint(continuous_ids)
