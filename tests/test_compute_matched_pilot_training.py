"""H2 pilot runs that take a few CPU steps on tiny fixtures: the
real_only_compute_matched arm, and the trainer loading both arms' checkpoints."""
import hashlib
import json
import math
from pathlib import Path

import pytest
import torch

from scripts.model1 import train_basic_linear_regressor as real_trainer
from scripts.model1 import train_basic_linear_synthetic_pilot as pilot
from trueskate_ai.data.cohort_manifest import manifest_entries, write_manifest
from trueskate_ai.model1.linear.dataset import BasicLinearClipDataset
from trueskate_ai.model1.linear.regressor import BasicLinearRegressor
from trueskate_ai.model1.scaling import build_experiment_manifest
from tests.test_model1_scaling_protocol import _cohort
from tests.test_synthetic_linear_dataset import _sample

SIZE = dict(image_width=16, image_height=36)


def _cpu(monkeypatch):
    for module in (pilot, real_trainer):
        monkeypatch.setattr(module, "_device", lambda: torch.device("cpu"))


def _real_experiment(tmp_path):
    """Four train, two validation and two test clips in one sealed manifest."""
    root = tmp_path / "real"
    cohorts = {name: _cohort(root, name, role=role, start=start, count=count)
               for name, role, start, count in (("train", "training", 0, 4),
                                                ("validation", "validation", 100, 2),
                                                ("test", "certification", 50, 2))}
    manifest = tmp_path / "experiment.json"
    sealed = write_manifest(manifest, build_experiment_manifest(
        cohorts["train"], cohorts["validation"], certification_cohort=cohorts["test"],
        name="h2_compute_matched_fixture"))
    paths = {name: {(root / entry["path"]).resolve()
                    for entry in manifest_entries(sealed, partition=name)}
             for name in ("train", "validation", "test")}
    # The H2 leakage guard follows each held-out clip to its session manifest.
    for partition in ("validation", "test"):
        for sample in paths[partition]:
            meta = json.loads((sample / "meta.json").read_text())
            session = next(parent for parent in sample.parents if parent.name == meta["session"])
            (session / f"segment_{meta['segment_index']:05d}.json").write_text(json.dumps({
                "mov": f"segment_{meta['segment_index']:05d}.mov"}))
    return root, manifest, sealed, paths


def _reference(tmp_path, sealed, *, samples=5, epochs=2, batch_size=2, seed=3):
    """A completed synthetic pilot report in run_pilot's layout."""
    report = {
        "schema": pilot.REPORT_SCHEMA,
        "synthetic": {
            "checkpoint_kind": pilot.CHECKPOINT_KIND, "synthetic_arm": "trace_synthetic",
            "open_skate_sha": "a" * 40, "synthetic_manifest_sha256": "sha256:" + "b" * 64,
            "model_config": pilot._model_config(2), "synthetic_samples": samples,
            "epochs": epochs, "steps": math.ceil(samples / batch_size) * epochs,
            "seed": seed, "batch_size": batch_size, "lr": 1e-3, "lr_schedule": "constant",
            **SIZE,
        },
        "real_experiment_manifest_fingerprint": sealed["fingerprint"],
        "real_data_budget": {name: len(manifest_entries(sealed, partition=name))
                             for name in ("train", "validation", "test")},
        "real_finetune_epochs": 1, "real_finetune_seed": seed,
        "real_finetune_steps": math.ceil(4 / batch_size),
        "real_finetune_batch_size": batch_size,
        "real_finetune_lr": 5e-4, "real_finetune_lr_schedule": "constant",
        "real_finetune_model_config": pilot._model_config(2),
        "real_finetune_image_width": SIZE["image_width"],
        "real_finetune_image_height": SIZE["image_height"],
        "real_validation": {"gesture_recovery_accuracy": 0.0}, "test_evaluated": False,
    }
    path = tmp_path / "synthetic-arm" / "pilot_report.json"
    path.parent.mkdir()
    pretraining = path.parent / "synthetic_pretraining.pth"
    torch.save({**report["synthetic"], "state_dict": BasicLinearRegressor(
        **pilot._model_config(2)).state_dict()}, pretraining)
    real = path.parent / "real_finetuned.pth"
    config = pilot._model_config(2)
    torch.save({
        "state_dict": BasicLinearRegressor(**config).state_dict(),
        "split_sizes": report["real_data_budget"],
        "experiment_manifest_fingerprint": sealed["fingerprint"],
        "validation": report["real_validation"], "test": None,
        "base_channels": 2, "lr_schedule": "constant", **SIZE,
        "endpoint_map_weight": 0.0, "trajectory_map_weight": 0.0,
        "max_grad_norm": None, "cache_frames": False, "decode_mode": "seek",
        **{key: value for key, value in config.items()
           if key not in ("base_channels", "irls_iterations", "huber_delta")},
        "irls_iterations": None, "huber_delta": None,
        "pilot_pretraining": {
            "checkpoint_kind": pilot.CHECKPOINT_KIND,
            "checkpoint_sha256": hashlib.sha256(pretraining.read_bytes()).hexdigest(),
            "real_finetune_epochs": 1, "real_finetune_seed": seed},
        "epoch_history": [{"epoch": 1, "lr": 5e-4}],
        "gradient_norm_history": [{"steps": math.ceil(4 / batch_size)}],
    }, real)
    report.update(pretraining_checkpoint=str(pretraining),
                  pretraining_checkpoint_sha256=hashlib.sha256(pretraining.read_bytes()).hexdigest(),
                  real_finetuned_checkpoint=str(real),
                  real_finetuned_checkpoint_sha256=hashlib.sha256(real.read_bytes()).hexdigest())
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return path, report


def _checkpoint(path, **changes):
    """A loader-valid compute-matched checkpoint; ``None`` drops a field."""
    config = pilot._model_config(2)
    payload = {
        "checkpoint_kind": pilot.COMPUTE_MATCHED_CHECKPOINT_KIND, "model_config": config,
        "state_dict": BasicLinearRegressor(**config).state_dict(),
        "experiment_manifest_fingerprint": "sha256:real-frozen",
        "pretraining_partition": "train", "sampling": pilot.COMPUTE_MATCHED_SAMPLING,
        "real_train_samples": 4, "matched_synthetic_samples": 5,
        "reference_pilot_report_sha256": "a" * 64,
        "epochs": 2, "steps": 6, "seed": 3, **SIZE, **changes,
    }
    torch.save({key: value for key, value in payload.items() if value is not None}, path)
    return real_trainer._file_sha256(path)


def _load(path, digest, *, fingerprint="sha256:real-frozen"):
    config = pilot._model_config(2)
    return real_trainer._load_pilot_pretraining(
        BasicLinearRegressor(**config), path, checkpoint_sha256=digest, model_config=config,
        experiment_manifest_fingerprint=fingerprint, **SIZE)


def test_both_pilot_pretraining_checkpoints_load_under_the_trainers_weights_only_loader(
        tmp_path, monkeypatch):
    # Regression: both producers stored torch.__version__ (a TorchVersion), which
    # the weights-only load refuses, so no H2 pilot could reach its real fine-tune.
    _cpu(monkeypatch)
    synthetic_root, _sample_dir, synthetic_manifest = _sample(tmp_path)
    root, manifest, sealed, _paths = _real_experiment(tmp_path)
    synthetic, matched = tmp_path / "synthetic.pth", tmp_path / "matched.pth"
    pilot.pretrain_synthetic(
        root=synthetic_root, manifest=synthetic_manifest, checkpoint=synthetic, epochs=1,
        batch_size=2, lr=1e-3, seed=0, base_channels=2, max_steps=1, **SIZE)
    pilot.pretrain_real_compute_matched(
        data=root, experiment_manifest=manifest, checkpoint=matched,
        reference_pilot_report_sha256="a" * 64, matched_synthetic_samples=1, epochs=1,
        steps=1, batch_size=2, lr=1e-3, seed=0, base_channels=2, **SIZE)
    config = pilot._model_config(2)
    for path in (synthetic, matched):
        info = real_trainer._load_pilot_pretraining(
            BasicLinearRegressor(**config), path, checkpoint_sha256=real_trainer._file_sha256(path),
            model_config=config, experiment_manifest_fingerprint=sealed["fingerprint"], **SIZE)
        assert info["steps"] == 1
        versions = torch.load(path, map_location="cpu", weights_only=True)["library_versions"]
        assert all(type(version) is str for version in versions.values())
        assert versions == real_trainer._library_versions()


def test_loader_accepts_a_train_partition_checkpoint_bound_to_this_split(tmp_path):
    checkpoint = tmp_path / "pretrained.pth"
    digest = _checkpoint(checkpoint)
    info = _load(checkpoint, digest)
    assert info["checkpoint_kind"] == pilot.COMPUTE_MATCHED_CHECKPOINT_KIND
    assert info["pretraining_source"] == "real_train"
    assert info["pretraining_partition"] == "train"
    assert (info["epochs"], info["steps"], info["seed"]) == (2, 6, 3)
    assert info["matched_synthetic_samples"] == 5 and info["real_train_samples"] == 4
    assert "synthetic_arm" not in info and "synthetic_samples" not in info
    with pytest.raises(ValueError, match="incompatible real-train"):
        _load(checkpoint, digest, fingerprint=None)


@pytest.mark.parametrize("change", [
    {"pretraining_partition": "validation"},
    {"pretraining_partition": "test"},
    {"pretraining_partition": None},
    {"sampling": "without_replacement"},
    {"experiment_manifest_fingerprint": "sha256:another-split"},
    {"reference_pilot_report_sha256": "A" * 64},
    {"reference_pilot_report_sha256": "a" * 63},
    {"reference_pilot_report_sha256": None},
    {"matched_synthetic_samples": 0},
    {"real_train_samples": None},
])
def test_loader_rejects_other_partitions_sampling_splits_or_reports(tmp_path, change):
    checkpoint = tmp_path / "pretrained.pth"
    digest = _checkpoint(checkpoint, **change)
    with pytest.raises(ValueError, match="incompatible real-train"):
        _load(checkpoint, digest)


def test_compute_matched_arm_spends_the_reference_budget_on_frozen_train_clips_only(
        tmp_path, monkeypatch):
    root, manifest, sealed, paths = _real_experiment(tmp_path)
    reference, reference_report = _reference(tmp_path, sealed, samples=5, epochs=2, batch_size=2)
    _cpu(monkeypatch)
    phase, reads = ["pretraining"], []
    original_getitem = BasicLinearClipDataset.__getitem__

    def recording_getitem(self, index):
        reads.append((phase[0], self.sample_paths[index]))
        return original_getitem(self, index)

    real_train = pilot.train

    def fine_tune(**kwargs):
        phase[0] = "fine_tune"
        return real_train(**kwargs)

    monkeypatch.setattr(BasicLinearClipDataset, "__getitem__", recording_getitem)
    monkeypatch.setattr(pilot, "train", fine_tune)
    out = tmp_path / "compute-matched"
    report = pilot.run_compute_matched_pilot(
        reference_pilot_report=reference, real_data=root, experiment_manifest=manifest,
        out_dir=out, real_train_budget=4, real_lr=5e-4, real_lr_schedule="constant")

    pretraining_reads = [path for name, path in reads if name == "pretraining"]
    # Five draws per epoch, with replacement, from four frozen train clips.
    assert len(pretraining_reads) == 5 * 2
    assert set(pretraining_reads) <= paths["train"]
    assert not {path for _name, path in reads} & paths["test"]
    checkpoint = torch.load(out / "real_train_pretraining.pth", map_location="cpu",
                            weights_only=True)
    synthetic = reference_report["synthetic"]
    for key in ("epochs", "steps", "seed", "batch_size", "lr", "lr_schedule",
                "model_config", "image_width", "image_height"):
        assert checkpoint[key] == synthetic[key], key
    assert checkpoint["steps"] == 6
    assert checkpoint["matched_synthetic_samples"] == synthetic["synthetic_samples"]
    assert checkpoint["real_train_samples"] == 4
    assert checkpoint["pretraining_partition"] == "train"
    assert checkpoint["sampling"] == "replacement_fixed_examples_per_epoch"
    assert checkpoint["experiment_manifest_fingerprint"] == sealed["fingerprint"]
    assert checkpoint["reference_pilot_report_sha256"] == hashlib.sha256(
        reference.read_bytes()).hexdigest()
    finetuned = torch.load(out / "real_finetuned.pth", map_location="cpu", weights_only=False)
    assert finetuned["pilot_pretraining"]["checkpoint_kind"] == pilot.COMPUTE_MATCHED_CHECKPOINT_KIND
    assert finetuned["pilot_pretraining"]["checkpoint_sha256"] == report["pretraining_checkpoint_sha256"]
    assert finetuned["test"] is None
    assert report["arm"] == "real_only_compute_matched"
    assert report["schema"] == pilot.COMPUTE_MATCHED_REPORT_SCHEMA
    assert report["reference_pilot_report_sha256"] == checkpoint["reference_pilot_report_sha256"]
    assert report["real_data_budget"] == reference_report["real_data_budget"]
    assert report["test_evaluated"] is False
    assert json.loads((out / "pilot_report.json").read_text()) == report


def test_compute_matched_arm_repeats_a_genuine_synthetic_pilot_fine_tune(tmp_path, monkeypatch):
    synthetic_root, _sample_dir, synthetic_manifest = _sample(tmp_path)
    root, manifest, _sealed, _paths = _real_experiment(tmp_path)
    _cpu(monkeypatch)
    calls = []
    real_train = pilot.train

    def recorded_train(**kwargs):
        calls.append(dict(kwargs))
        return real_train(**kwargs)

    monkeypatch.setattr(pilot, "train", recorded_train)
    synthetic = pilot.run_pilot(
        synthetic_root=synthetic_root, synthetic_manifest=synthetic_manifest,
        real_data=root, experiment_manifest=manifest, out_dir=tmp_path / "synthetic-arm",
        real_train_budget=4, synthetic_epochs=2, real_epochs=1, batch_size=2,
        synthetic_lr=1e-3, real_lr=5e-4, seed=3, base_channels=2, **SIZE)
    matched = pilot.run_compute_matched_pilot(
        reference_pilot_report=tmp_path / "synthetic-arm" / "pilot_report.json",
        real_data=root, experiment_manifest=manifest, out_dir=tmp_path / "compute-matched",
        real_train_budget=4, real_lr=5e-4, real_lr_schedule="constant")

    synthetic_call, matched_call = calls
    assert synthetic_call.pop("pilot_pretraining_checkpoint").name == "synthetic_pretraining.pth"
    assert matched_call.pop("pilot_pretraining_checkpoint").name == "real_train_pretraining.pth"
    assert all(call.pop("out").name == "real_finetuned.pth" for call in calls)
    # Apart from its warm start and output path, the real fine-tune is the same call.
    assert matched_call == synthetic_call
    budget = ("epochs", "steps", "seed", "batch_size", "lr", "lr_schedule", "model_config",
              "image_width", "image_height")
    assert ({key: matched["pretraining"][key] for key in budget} ==
            {key: synthetic["synthetic"][key] for key in budget})
    assert matched["pretraining"]["matched_synthetic_samples"] == synthetic["synthetic"]["synthetic_samples"]
    assert matched["reference_synthetic_arm"] == synthetic["synthetic"]["synthetic_arm"]
    assert matched["real_data_budget"] == synthetic["real_data_budget"]
    assert (matched["real_finetune_epochs"], matched["real_finetune_seed"]) == (
        synthetic["real_finetune_epochs"], synthetic["real_finetune_seed"])


@pytest.mark.parametrize("mutate, message", [
    (lambda report: report["synthetic"].pop("batch_size"), "complete fine-tune budget"),
    (lambda report: report["synthetic"].pop("lr_schedule"), "complete fine-tune budget"),
    (lambda report: report["synthetic"].update(seed=True), "complete fine-tune budget"),
    (lambda report: report["synthetic"]["model_config"].update(start_onset=.3),
     "complete fine-tune budget"),
    (lambda report: report.pop("real_finetune_epochs"), "complete fine-tune budget"),
    (lambda report: report["synthetic"].update(steps=5), "step count disagrees"),
    (lambda report: report["synthetic"].update(synthetic_samples=True), "complete fine-tune budget"),
    (lambda report: report["synthetic"].update(epochs=True), "complete fine-tune budget"),
    (lambda report: report["synthetic"].update(batch_size=True), "complete fine-tune budget"),
    (lambda report: report.update(real_finetune_steps=True), "complete fine-tune budget"),
    (lambda report: report.update(real_finetune_steps=3), "real fine-tune steps disagree"),
    (lambda report: report.update(real_finetune_batch_size=True), "complete fine-tune budget"),
    (lambda report: report.update(real_finetune_batch_size=1), "complete fine-tune budget"),
    (lambda report: report.update(real_finetune_image_width=32), "complete fine-tune budget"),
    (lambda report: report["real_finetune_model_config"].update(start_onset=.3),
     "complete fine-tune budget"),
    (lambda report: report.pop("real_finetune_lr"), "complete fine-tune budget"),
    (lambda report: report.update(real_finetune_lr=1e-3), "real checkpoint disagrees"),
    (lambda report: report.update(real_finetune_lr_schedule="cosine"),
     "real checkpoint disagrees"),
    (lambda report: report.update(pretraining_checkpoint_sha256="0" * 64),
     "pretraining checkpoint hash changed"),
    (lambda report: report["synthetic"].update(lr=2e-3),
     "pretraining checkpoint disagrees with report"),
    (lambda report: report.update(real_finetuned_checkpoint_sha256="0" * 64),
     "real_finetuned checkpoint hash changed"),
    (lambda report: report.update(real_experiment_manifest_fingerprint="sha256:other"),
     "different real experiment manifest"),
    (lambda report: report.update(schema=pilot.COMPUTE_MATCHED_REPORT_SCHEMA),
     "completed synthetic pilot"),
    (lambda report: report.update(test_evaluated=True), "completed synthetic pilot"),
])
def test_incomplete_or_foreign_reference_fails_before_any_output(tmp_path, monkeypatch,
                                                                  mutate, message):
    root, manifest, sealed, _paths = _real_experiment(tmp_path)
    reference, report = _reference(tmp_path, sealed)
    mutate(report)
    reference.write_text(json.dumps(report))
    monkeypatch.setattr(pilot, "pretrain_real_compute_matched",
                        lambda **kwargs: pytest.fail("pretraining started"))
    out = tmp_path / "compute-matched"
    with pytest.raises(ValueError, match=message):
        pilot.run_compute_matched_pilot(
            reference_pilot_report=reference, real_data=root, experiment_manifest=manifest,
            out_dir=out, real_train_budget=4, real_lr=5e-4, real_lr_schedule="constant")
    assert not out.exists()


def test_pretraining_rejects_a_plan_off_the_reference_step_budget(tmp_path):
    root, manifest, _sealed, _paths = _real_experiment(tmp_path)
    with pytest.raises(ValueError, match="needs 6 steps, reference spent 5"):
        pilot.pretrain_real_compute_matched(
            data=root, experiment_manifest=manifest, checkpoint=tmp_path / "unused.pth",
            reference_pilot_report_sha256="a" * 64, matched_synthetic_samples=5,
            epochs=2, steps=5, batch_size=2, lr=1e-3, seed=0, base_channels=2, **SIZE)
    assert not (tmp_path / "unused.pth").exists()


@pytest.mark.parametrize("overrides", [
    {"epochs": True}, {"steps": True}, {"matched_synthetic_samples": True},
    {"batch_size": True}, {"base_channels": True}, {"image_height": True},
    {"seed": True}, {"lr": True},
])
def test_bool_is_not_a_compute_matched_pretraining_budget(tmp_path, overrides):
    root, manifest, _sealed, _paths = _real_experiment(tmp_path)
    kwargs = dict(data=root, experiment_manifest=manifest,
                  checkpoint=tmp_path / "unused.pth",
                  reference_pilot_report_sha256="a" * 64,
                  matched_synthetic_samples=5, epochs=2, steps=6,
                  batch_size=2, lr=1e-3, seed=0, base_channels=2, **SIZE)
    kwargs.update(overrides)
    with pytest.raises(ValueError, match="invalid compute-matched pretraining"):
        pilot.pretrain_real_compute_matched(**kwargs)
    assert not kwargs["checkpoint"].exists()


def test_changed_reference_checkpoint_bytes_fail_before_training(tmp_path, monkeypatch):
    root, manifest, sealed, _paths = _real_experiment(tmp_path)
    reference, report = _reference(tmp_path, sealed)
    Path(report["real_finetuned_checkpoint"]).write_bytes(b"changed after report")
    monkeypatch.setattr(pilot, "pretrain_real_compute_matched",
                        lambda **kwargs: pytest.fail("pretraining started"))
    out = tmp_path / "compute-matched"
    with pytest.raises(ValueError, match="real_finetuned checkpoint hash changed"):
        pilot.run_compute_matched_pilot(
            reference_pilot_report=reference, real_data=root,
            experiment_manifest=manifest, out_dir=out, real_train_budget=4,
            real_lr=5e-4, real_lr_schedule="constant")
    assert not out.exists()


@pytest.mark.parametrize("real_lr,real_schedule", [(1e-3, "constant"), (5e-4, "cosine")])
def test_caller_cannot_change_completed_reference_optimizer(tmp_path, monkeypatch,
                                                               real_lr, real_schedule):
    root, manifest, sealed, _paths = _real_experiment(tmp_path)
    reference, _report = _reference(tmp_path, sealed)
    monkeypatch.setattr(pilot, "pretrain_real_compute_matched",
                        lambda **kwargs: pytest.fail("pretraining started"))
    out = tmp_path / "compute-matched"
    with pytest.raises(ValueError, match="differs from reference budget"):
        pilot.run_compute_matched_pilot(
            reference_pilot_report=reference, real_data=root,
            experiment_manifest=manifest, out_dir=out, real_train_budget=4,
            real_lr=real_lr, real_lr_schedule=real_schedule)
    assert not out.exists()


def test_default_trainer_path_is_unchanged_and_pilot_only_replaces_initial_weights(
        tmp_path, monkeypatch):
    root, manifest, sealed, _paths = _real_experiment(tmp_path)
    _cpu(monkeypatch)
    kwargs = dict(data=root, experiment_manifest=manifest, epochs=2, batch_size=2, lr=1e-3,
                  seed=3, base_channels=2, evaluate_test=False, **SIZE)

    def run(name, **extra):
        resume, configs = tmp_path / f"{name}.resume.pth", []

        def capture():
            if resume.exists():  # the trainer also calls back after deleting it
                configs.append(torch.load(resume, map_location="cpu",
                                          weights_only=False)["resume_config"])

        result = real_trainer.train(out=tmp_path / f"{name}.pth", resume_path=resume,
                                    checkpoint_callback=capture, **kwargs, **extra)
        return result, configs

    scratch, scratch_configs = run("scratch")
    assert "pilot_pretraining" not in scratch
    assert len(scratch_configs) == 2
    assert all("pilot_pretraining_checkpoint_sha256" not in config for config in scratch_configs)
    # A warm start holding the scratch initialisation must reproduce the scratch
    # run exactly: the checkpoint replaces weights, nothing else.
    torch.manual_seed(3)
    initial = BasicLinearRegressor(**pilot._model_config(2)).state_dict()
    checkpoint = tmp_path / "scratch-initialisation.pth"
    digest = _checkpoint(checkpoint, state_dict=initial,
                         experiment_manifest_fingerprint=sealed["fingerprint"])
    warm, warm_configs = run("warm", pilot_pretraining_checkpoint=checkpoint)
    assert warm_configs == [{**config, "pilot_pretraining_checkpoint_sha256": digest}
                            for config in scratch_configs]
    assert warm["validation_curve"] == scratch["validation_curve"]
    assert warm["state_dict"].keys() == scratch["state_dict"].keys()
    assert all(torch.equal(warm["state_dict"][key], scratch["state_dict"][key])
               for key in scratch["state_dict"])
    assert warm["pilot_pretraining"]["pretraining_source"] == "real_train"


def test_cli_keeps_synthetic_defaults_and_compute_matched_needs_the_real_optimizer(
        monkeypatch, capsys):
    calls = {}

    def fake(arm):
        def run(**kwargs):
            calls[arm] = kwargs
            return {"arm": arm}
        return run

    monkeypatch.setattr(pilot, "run_pilot", fake("synthetic"))
    monkeypatch.setattr(pilot, "run_compute_matched_pilot", fake("compute_matched"))
    real = ["--real-data", "real", "--experiment-manifest", "experiment.json",
            "--real-train-budget", "4", "--out-dir", "out"]
    pilot.main(real + ["--synthetic-root", "synthetic", "--synthetic-manifest", "admission.json",
                       "--synthetic-epochs", "2", "--real-epochs", "40"])
    assert calls["synthetic"] == dict(
        synthetic_root=Path("synthetic"), synthetic_manifest=Path("admission.json"),
        real_data=Path("real"), experiment_manifest=Path("experiment.json"),
        out_dir=Path("out"), real_train_budget=4, synthetic_epochs=2, real_epochs=40,
        batch_size=8, synthetic_lr=1e-3, real_lr=1e-3, seed=0, base_channels=16,
        image_width=128, image_height=288, synthetic_max_steps=10000,
        synthetic_lr_schedule="constant", real_lr_schedule="constant", real_max_hours=None)
    with pytest.raises(SystemExit) as missing:
        pilot.main(real + ["--synthetic-root", "synthetic"])
    assert missing.value.code == 2 and "--synthetic-manifest" in capsys.readouterr().err
    reference = real + ["--reference-pilot-report", "pilot_report.json"]
    with pytest.raises(SystemExit) as unstated:
        pilot.main(reference + ["--real-lr", "5e-4"])
    assert unstated.value.code == 2 and "--real-lr-schedule" in capsys.readouterr().err
    with pytest.raises(SystemExit) as overridden:
        pilot.main(reference + ["--real-lr", "5e-4", "--real-lr-schedule", "constant",
                                "--seed", "1", "--batch-size", "8"])
    assert overridden.value.code == 2
    assert "--batch-size, --seed" in capsys.readouterr().err
    assert "compute_matched" not in calls
    pilot.main(reference + ["--real-lr", "5e-4", "--real-lr-schedule", "cosine"])
    assert calls["compute_matched"] == dict(
        reference_pilot_report=Path("pilot_report.json"), real_data=Path("real"),
        experiment_manifest=Path("experiment.json"), out_dir=Path("out"),
        real_train_budget=4, real_lr=5e-4, real_lr_schedule="cosine", real_max_hours=None)
