"""Pilot orchestration tests; these never execute a training step."""
import json

import pytest
import torch

from scripts.model1 import train_basic_linear_regressor as real_trainer
from scripts.model1 import train_basic_linear_synthetic_pilot as pilot
from trueskate_ai.data.cohort_manifest import seal_manifest
from trueskate_ai.model1.linear.regressor import BasicLinearRegressor
from tests.test_synthetic_linear_dataset import _sample


def _mock_pretraining(kwargs):
    metadata = {"checkpoint_kind": pilot.CHECKPOINT_KIND,
                "synthetic_manifest_sha256": "sha256:synthetic",
                "synthetic_arm": "full_synthetic", "open_skate_sha": "fixture-sha",
                "model_config": pilot._model_config(kwargs["base_channels"]),
                "synthetic_samples": 7, "epochs": kwargs["epochs"], "steps": 4,
                "seed": kwargs["seed"], "batch_size": kwargs["batch_size"],
                "lr": kwargs["lr"], "lr_schedule": kwargs["lr_schedule"],
                "image_width": kwargs["image_width"],
                "image_height": kwargs["image_height"]}
    torch.save({**metadata, "state_dict": {}}, kwargs["checkpoint"])
    return metadata


def _mock_real_result(kwargs):
    config = pilot._model_config(kwargs["base_channels"])
    return {"split_sizes": {"train": 7, "validation": 2, "test": 2},
            "experiment_manifest_fingerprint": "sha256:real-frozen",
            "validation": {"gesture_recovery_accuracy": .1}, "test": None,
            "base_channels": kwargs["base_channels"],
            "image_width": kwargs["image_width"],
            "image_height": kwargs["image_height"],
            "lr_schedule": kwargs["lr_schedule"],
            "endpoint_map_weight": 0.0, "trajectory_map_weight": 0.0,
            "max_grad_norm": None, "cache_frames": False, "decode_mode": "seek",
            **{key: value for key, value in config.items()
               if key not in ("base_channels", "irls_iterations", "huber_delta")},
            "irls_iterations": None, "huber_delta": None,
            "pilot_pretraining": {
                "checkpoint_sha256": pilot._file_sha256(kwargs["pilot_pretraining_checkpoint"]),
                "checkpoint_kind": pilot.CHECKPOINT_KIND,
                "real_finetune_epochs": kwargs["epochs"],
                "real_finetune_seed": kwargs["seed"]},
            "epoch_history": [{"epoch": epoch,
                               "lr": pilot.lr_for_epoch(kwargs["lr"], epoch,
                                                         kwargs["epochs"], kwargs["lr_schedule"])}
                              for epoch in range(1, kwargs["epochs"] + 1)],
            "gradient_norm_history": [{"steps": 2} for _ in range(kwargs["epochs"])]}


def test_pilot_pretraining_checkpoint_requires_matching_architecture_and_hash(tmp_path):
    config = pilot._model_config(8)
    model = BasicLinearRegressor(**config)
    checkpoint = tmp_path / "pretrained.pth"
    torch.save({
        "checkpoint_kind": pilot.CHECKPOINT_KIND,
        "model_config": config, "state_dict": model.state_dict(),
        "synthetic_manifest_sha256": "sha256:manifest",
        "synthetic_arm": "trace_synthetic", "open_skate_sha": "open-sha",
        "epochs": 2, "steps": 6, "seed": 7, "synthetic_samples": 12,
        "image_width": 128, "image_height": 288,
    }, checkpoint)
    digest = real_trainer._file_sha256(checkpoint)
    info = real_trainer._load_pilot_pretraining(
        BasicLinearRegressor(**config), checkpoint,
        checkpoint_sha256=digest, model_config=config,
        image_width=128, image_height=288,
    )
    assert info["checkpoint_sha256"] == digest
    assert info["synthetic_arm"] == "trace_synthetic"
    assert info["steps"] == 6
    with pytest.raises(ValueError, match="incompatible"):
        real_trainer._load_pilot_pretraining(
            BasicLinearRegressor(**config), checkpoint,
            checkpoint_sha256=digest, model_config={**config, "start_onset": .3},
            image_width=128, image_height=288,
        )
    with pytest.raises(ValueError, match="changed"):
        real_trainer._load_pilot_pretraining(
            BasicLinearRegressor(**config), checkpoint,
            checkpoint_sha256="0" * 64, model_config=config,
            image_width=128, image_height=288,
        )


def test_pretraining_step_cap_rejects_before_model_or_optimizer(tmp_path):
    root, _sample_dir, manifest = _sample(tmp_path)
    with pytest.raises(ValueError, match="needs 2 steps"):
        pilot.pretrain_synthetic(
            root=root, manifest=manifest, checkpoint=tmp_path / "unused.pth",
            epochs=2, batch_size=4, lr=1e-3, seed=0,
            base_channels=8, image_width=32, image_height=64, max_steps=1,
        )
    assert not (tmp_path / "unused.pth").exists()


@pytest.mark.parametrize("overrides", [
    {"epochs": True}, {"batch_size": True}, {"base_channels": True},
    {"image_width": True}, {"max_steps": True}, {"seed": True},
    {"lr": True},
])
def test_bool_is_not_a_valid_pretraining_budget(tmp_path, overrides):
    root, _sample_dir, manifest = _sample(tmp_path)
    kwargs = dict(root=root, manifest=manifest, checkpoint=tmp_path / "unused.pth",
                  epochs=1, batch_size=4, lr=1e-3, seed=0,
                  base_channels=8, image_width=32, image_height=64, max_steps=1)
    kwargs.update(overrides)
    with pytest.raises(ValueError, match="invalid bounded synthetic pretraining"):
        pilot.pretrain_synthetic(**kwargs)
    assert not kwargs["checkpoint"].exists()


def test_orchestrator_keeps_real_manifest_and_test_sealed(tmp_path, monkeypatch):
    synthetic_root = tmp_path / "synthetic"
    real_root = tmp_path / "real"
    synthetic_root.mkdir()
    real_root.mkdir()
    experiment = tmp_path / "real_manifest.json"
    experiment.write_text("{}")
    synthetic_manifest = tmp_path / "synthetic_manifest.json"
    synthetic_manifest.write_text("{}")
    out = tmp_path / "out"
    calls = {}

    def fake_budget(path, expected):
        assert path == experiment and expected == 7
        return "sha256:real-frozen", {"train": 7, "validation": 2, "test": 2}

    def fake_pretrain(**kwargs):
        calls["pretrain"] = kwargs
        return _mock_pretraining(kwargs)

    def fake_real(**kwargs):
        calls["real"] = kwargs
        kwargs["out"].write_bytes(b"fine-tuned")
        return _mock_real_result(kwargs)

    monkeypatch.setattr(pilot, "_real_budget", fake_budget)
    monkeypatch.setattr(pilot, "_check_background_isolation", lambda **kwargs: {"checked": True})
    monkeypatch.setattr(pilot, "pretrain_synthetic", fake_pretrain)
    monkeypatch.setattr(pilot, "train", fake_real)
    report = pilot.run_pilot(
        synthetic_root=synthetic_root, synthetic_manifest=synthetic_manifest,
        real_data=real_root, experiment_manifest=experiment, out_dir=out,
        real_train_budget=7, synthetic_epochs=2, real_epochs=3,
        batch_size=4, synthetic_lr=1e-3, real_lr=5e-4, seed=3,
    )
    assert calls["real"]["experiment_manifest"] == experiment
    assert calls["real"]["verify_manifest_content"] is True
    assert calls["real"]["evaluate_test"] is False
    assert calls["real"]["pilot_pretraining_checkpoint"] == out / "synthetic_pretraining.pth"
    assert report["real_data_budget"] == {"train": 7, "validation": 2, "test": 2}
    assert report["test_evaluated"] is False
    assert report["background_isolation"] == {"checked": True}
    assert json.loads((out / "pilot_report.json").read_text()) == report


@pytest.mark.parametrize("change,match", [
    (lambda real: real["epoch_history"][0].update(lr=9e-4), "learning-rate schedule"),
    (lambda real: real["gradient_norm_history"][0].update(steps=1), "optimizer steps"),
    (lambda real: real.update(image_width=64), "configuration"),
    (lambda real: real.update(start_onset=.3), "configuration"),
    (lambda real: real["pilot_pretraining"].update(checkpoint_sha256="0" * 64),
     "provenance"),
])
def test_mocked_real_training_mismatch_cannot_complete_pilot(tmp_path, monkeypatch,
                                                               change, match):
    synthetic_root, real_root = tmp_path / "synthetic", tmp_path / "real"
    synthetic_root.mkdir()
    real_root.mkdir()
    experiment, admission = tmp_path / "experiment.json", tmp_path / "admission.json"
    experiment.write_text("{}")
    admission.write_text("{}")
    monkeypatch.setattr(pilot, "_real_budget", lambda path, expected:
                        ("sha256:real-frozen", {"train": 7, "validation": 2, "test": 2}))
    monkeypatch.setattr(pilot, "_check_background_isolation", lambda **kwargs: {})
    monkeypatch.setattr(pilot, "pretrain_synthetic", lambda **kwargs: _mock_pretraining(kwargs))
    def fake_train(**kwargs):
        kwargs["out"].write_bytes(b"fine-tuned")
        result = _mock_real_result(kwargs)
        change(result)
        return result
    monkeypatch.setattr(pilot, "train", fake_train)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match=match):
        pilot.run_pilot(
            synthetic_root=synthetic_root, synthetic_manifest=admission,
            real_data=real_root, experiment_manifest=experiment, out_dir=out,
            real_train_budget=7, synthetic_epochs=2, real_epochs=3,
            batch_size=4, synthetic_lr=1e-3, real_lr=5e-4, seed=3)
    assert not (out / "pilot_report.json").exists()


def test_synthetic_background_cannot_share_heldout_session_or_media(tmp_path):
    root, _sample_dir, synthetic_manifest = _sample(tmp_path)
    real_root = tmp_path / "real"
    heldout = real_root / "validation-sample"
    heldout.mkdir(parents=True)
    meta_path = heldout / "meta.json"
    meta_path.write_text(json.dumps({"session": "background-session"}))
    (heldout / "frames.mp4").write_bytes(b"different")
    row = lambda path, command: dict(path=path, command_key=command,
                                     content_sha256="sha256:" + command * 64)
    experiment = tmp_path / "experiment.json"
    experiment.write_text(json.dumps(seal_manifest({
        "kind": "model1_experiment", "schema_version": 1,
        "partitions": {
            "train": [row("unused-train", "a")],
            "validation": [row("validation-sample", "b")],
            "test": [row("unused-test", "c")],
        },
    })))
    # The test row needs its source metadata as well, even though no training runs.
    test = real_root / "unused-test"
    test.mkdir()
    (test / "meta.json").write_text(json.dumps({"session": "test-session"}))
    with pytest.raises(ValueError, match="leaks into real validation/test"):
        pilot._check_background_isolation(
            synthetic_root=root, synthetic_manifest=synthetic_manifest,
            real_data=real_root, experiment_manifest=experiment)
    meta_path.write_text(json.dumps({"session": "distinct-session"}))
    (heldout / "frames.mp4").write_bytes(b"video")
    with pytest.raises(ValueError, match="leaks into real validation/test"):
        pilot._check_background_isolation(
            synthetic_root=root, synthetic_manifest=synthetic_manifest,
            real_data=real_root, experiment_manifest=experiment)


def test_background_isolation_finds_nested_heldout_native_movie(tmp_path):
    root, _sample_dir, synthetic_manifest = _sample(tmp_path)
    real_root = tmp_path / "real"
    session = real_root / "cohort-1" / "heldout-session"
    heldout = session / "sample-1"
    heldout.mkdir(parents=True)
    (heldout / "meta.json").write_text(json.dumps({
        "session": "heldout-session", "segment_index": 0,
    }))
    (heldout / "frames.mp4").write_bytes(b"distinct compact clip")
    (session / "segment_00000.json").write_text(json.dumps({
        "mov": "segment_00000.mov",
    }))
    # The synthetic background's exact native movie appears under a nested
    # cohort path, while its session and compact media are different.
    (session / "segment_00000.mov").write_bytes(b"native")
    test = real_root / "test-sample"
    test.mkdir()
    (test / "meta.json").write_text(json.dumps({"session": "test-session"}))
    def row(path, command):
        return dict(path=path, command_key=command,
                    content_sha256="sha256:" + command * 64)
    experiment = tmp_path / "nested-experiment.json"
    experiment.write_text(json.dumps(seal_manifest({
        "kind": "model1_experiment", "schema_version": 1,
        "partitions": {
            "train": [row("unused-train", "a")],
            "validation": [row("cohort-1/heldout-session/sample-1", "b")],
            "test": [row("test-sample", "c")],
        },
    })))
    with pytest.raises(ValueError, match="leaks into real validation/test"):
        pilot._check_background_isolation(
            synthetic_root=root, synthetic_manifest=synthetic_manifest,
            real_data=real_root, experiment_manifest=experiment)
