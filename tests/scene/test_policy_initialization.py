from dataclasses import asdict

import torch

from trueskate_ai.policy.scene.policy import (
    Config,
    Policy,
    decode_candidate,
    encode,
    initialize_from_sequences,
    load_checkpoint,
    save_checkpoint,
)
from trueskate_ai.policy.scene.sequence import Gesture, Sequence, compile_sequence
from trueskate_ai.sim.timed_waypoints import TimedWaypoints


def _path(points, durations):
    times = [0]
    for duration in durations:
        times.append(times[-1] + duration)
    return TimedWaypoints(tuple(points), tuple(times))


def _diverse_sequences():
    """Eight distinct, safe whole examples plus two duplicates for selection."""
    sequences = []
    size = (414, 896)
    for i in range(8):
        gesture_count = 1 + i % 3
        gestures = []
        onset = 0
        for j in range(gesture_count):
            if j:
                # Some gestures overlap and some share an onset.
                onset += 0 if (i + j) % 4 == 0 else 65 + 15 * j
            x_px, y_px = 155 + 5 * i + 3 * j, 345 + 12 * j
            points = [((x_px + .25) / size[0], (y_px + .25) / size[1])]
            durations = []
            segment_count = 1 + (i + j) % 3
            moved = 0
            for k in range(segment_count):
                durations.append(40 + 10 * ((i + j + k) % 4))
                if (i + j + k) % 3 == 0:
                    points.append(points[-1])  # exact hold
                else:
                    moved += 1
                    points.append(((x_px + 3 * moved + .25) / size[0],
                                   (y_px + 5 * moved + .25) / size[1]))
            gestures.append(Gesture(onset, _path(points, durations)))
        sequences.append(Sequence(tuple(gestures)))
    # Duplicate complete templates make deterministic selection avoid selecting
    # eight copies of the same action when enough distinct training episodes exist.
    return sequences + [sequences[0], sequences[1]]


def _assert_compiled_match(actual, expected):
    assert len(actual.gestures) == len(expected.gestures)
    assert all(abs(a.onset_ms - b.onset_ms) <= 1
               for a, b in zip(actual.gestures, expected.gestures))
    actual_payloads, expected_payloads = compile_sequence(actual), compile_sequence(expected)
    assert len(actual_payloads) == len(expected_payloads)
    for actual_payload, expected_payload in zip(actual_payloads, expected_payloads):
        actual_points = actual_payload["gestures"][0]["waypoints"]
        expected_points = expected_payload["gestures"][0]["waypoints"]
        assert len(actual_points) == len(expected_points)
        for index, (actual_point, expected_point) in enumerate(zip(actual_points, expected_points)):
            assert (actual_point["x"], actual_point["y"]) == (
                expected_point["x"], expected_point["y"])
            if index:
                assert abs(actual_point["duration_ms"] - expected_point["duration_ms"]) <= 1


def test_v1_checkpoint_load_keeps_legacy_gap_forward_and_decode(tmp_path):
    torch.set_num_threads(2)
    cfg = Config(3, 2, width=64, layers=1, timing_mode="end_gap")
    source = Policy(cfg).eval()
    with torch.no_grad():
        for layer in (source.mixture, source.count, source.segments, source.moving,
                      source.coordinates, source.duration, source.gaps):
            if layer is not None:
                layer.weight.zero_()
        source.count.bias.view(8, 3).fill_(-8)
        source.count.bias.view(8, 3)[:, 1] = 8  # two gestures
        source.segments.bias.view(8, 3, 2).fill_(-8)
        source.segments.bias.view(8, 3, 2)[:, :, 0] = 8  # one segment each
        source.moving.bias.fill_(-8)  # exact holds
        source.coordinates.bias.zero_()
        source.duration.bias.zero_()
        source.gaps.bias.fill_(.4)  # v1 value is an end gap in seconds

    legacy_config = asdict(cfg)
    legacy_config.pop("timing_mode")
    checkpoint = tmp_path / "legacy-v1.pt"
    torch.save(dict(
        schema="scene_policy_v1",
        config=legacy_config,
        model=source.state_dict(),
        epoch=7,
        validation=1.25,
        provenance={"raw": 3},
        observation=dict(frames=6, hz=30, width=207, height=448),
    ), checkpoint)

    loaded, _ = load_checkpoint(checkpoint)
    assert loaded.cfg.timing_mode == "end_gap"
    frames = torch.zeros(1, 6, 3, 448, 207)
    with torch.inference_mode():
        expected_pred = source(frames)
        loaded_pred = loaded(frames)
    assert expected_pred.keys() == loaded_pred.keys()
    for key in expected_pred:
        assert torch.equal(expected_pred[key], loaded_pred[key])
    assert decode_candidate(expected_pred, cfg, 0) == decode_candidate(loaded_pred, loaded.cfg, 0)


def test_onset_interval_mode_preserves_overlaps_and_nondecreasing_ties():
    torch.set_num_threads(2)
    cfg = Config(3, 2, width=64, layers=1)
    short = _path(((.45, .45), (.45, .45)), (100,))
    sequence = Sequence((Gesture(0, short), Gesture(20, short), Gesture(20, short)))
    target = encode(sequence, cfg)
    torch.testing.assert_close(target["gaps"], torch.tensor([.02, 0.]))

    model = Policy(cfg).eval()
    with torch.no_grad():
        for layer in (model.count, model.segments, model.moving, model.coordinates,
                      model.duration, model.gaps):
            layer.weight.zero_()
        count_bias = model.count.bias.view(8, 3)
        count_bias.fill_(-8)
        count_bias[:, 2] = 8
        segment_bias = model.segments.bias.view(8, 3, 2)
        segment_bias.fill_(-8)
        segment_bias[:, :, 0] = 8
        model.moving.bias.fill_(-8)
        model.coordinates.bias.zero_()
        model.duration.bias.zero_()
        model.gaps.bias.fill_(-100)  # strongly negative preactivation

    with torch.inference_mode():
        prediction = model(torch.zeros(1, 6, 3, 448, 207))
    assert torch.all(prediction["gaps"] < .001)
    decoded = decode_candidate(prediction, cfg, 0)
    assert [gesture.onset_ms for gesture in decoded.gestures] == [0, 0, 0]
    assert len(compile_sequence(decoded)) == 3


def test_initialized_heads_decode_complete_selected_training_sequences(tmp_path):
    torch.set_num_threads(2)
    cfg = Config(3, 3, width=64, layers=1)
    sequences = _diverse_sequences()
    model = Policy(cfg).eval()

    selected = initialize_from_sequences(model, sequences)
    assert selected == initialize_from_sequences(model, sequences)
    assert len(selected) == cfg.candidates
    assert len(set(selected)) == cfg.candidates

    for layer in (model.mixture, model.count, model.segments, model.moving,
                  model.coordinates, model.duration, model.gaps):
        assert torch.count_nonzero(layer.weight) == 0
    assert torch.equal(model.mixture.bias, torch.zeros_like(model.mixture.bias))

    frames = torch.zeros(1, 6, 3, 448, 207)
    with torch.inference_mode():
        prediction = model(frames)
    for candidate, sequence_index in enumerate(selected):
        decoded = decode_candidate(prediction, cfg, candidate)
        _assert_compiled_match(decoded, sequences[sequence_index])

    checkpoint = tmp_path / "v2.pt"
    save_checkpoint(checkpoint, model, epoch=1, validation=0., provenance={"raw": 8})
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["schema"] == "scene_policy_v2"
    assert saved["config"]["timing_mode"] == "onset_interval"
