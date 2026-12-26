"""Pilot H2: synthetic Model 1 pretraining, then real-only fine-tuning.

This is an explicit alternative to the unchanged default linear trainer. The
real sealed experiment manifest supplies all fine-tune, validation, and test
samples. The prospective test partition is never scored here.

``--reference-pilot-report`` selects the ``real_only_compute_matched`` arm
instead: it spends a completed synthetic pilot's recorded pretraining budget
on the same manifest's real train partition, then repeats its recorded real
fine-tune budget.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from pathlib import Path

import torch
from torch.torch_version import TorchVersion
from torch.utils.data import DataLoader, RandomSampler

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from scripts.model1.train_basic_linear_regressor import (  # noqa: E402
    LR_SCHEDULES, _atomic_torch_save, _device, _file_sha256,
    _library_versions, lr_for_epoch, train,
)
from trueskate_ai.data.cohort_manifest import manifest_entries, read_manifest  # noqa: E402
from trueskate_ai.data.timing_screen import segment_manifest_path  # noqa: E402
from trueskate_ai.model1.linear.dataset import BasicLinearClipDataset  # noqa: E402
from trueskate_ai.model1.linear.regressor import BasicLinearRegressor  # noqa: E402
from trueskate_ai.model1.linear.synthetic_dataset import (  # noqa: E402
    SyntheticLinearClipDataset, _is_sha256,
)
from trueskate_ai.model1.linear.training import basic_linear_loss  # noqa: E402

CHECKPOINT_KIND = "synthetic_linear_pilot_pretraining_v1"
COMPUTE_MATCHED_CHECKPOINT_KIND = "real_linear_compute_matched_pretraining_v1"
COMPUTE_MATCHED_SAMPLING = "replacement_fixed_examples_per_epoch"
REPORT_SCHEMA = "trueskate-ai-synthetic-pilot-run-v1"
COMPUTE_MATCHED_REPORT_SCHEMA = "trueskate-ai-compute-matched-pilot-run-v1"


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _integer_seed(value: object) -> bool:
    return type(value) is int


def _real_budget(manifest: Path, expected: int) -> tuple[str, dict[str, int]]:
    if not _positive_int(expected):
        raise ValueError("real train budget must be a positive integer")
    payload = read_manifest(manifest)
    if payload.get("kind") != "model1_experiment":
        raise ValueError("real data needs a sealed model1_experiment manifest")
    sizes = {name: len(manifest_entries(payload, partition=name))
             for name in ("train", "validation", "test")}
    if sizes["train"] != expected or min(sizes.values()) < 1:
        raise ValueError(f"real manifest train budget or evaluation partitions differ: {sizes}")
    return str(payload["fingerprint"]), sizes


def _source_identity(dataset: SyntheticLinearClipDataset) -> tuple[str, str]:
    arms = set()
    revisions = set()
    for sample in dataset.sample_paths:
        meta = dataset._meta(sample)
        arms.add(meta["synthetic_arm"])
        revisions.add(str(meta["provenance"]["open_skate_sha"]))
    if len(arms) != 1 or len(revisions) != 1:
        raise ValueError("a pilot pretraining run needs one synthetic arm and Open Skate revision")
    return arms.pop(), revisions.pop()


def _check_background_isolation(*, synthetic_root: Path, synthetic_manifest: Path,
                                real_data: Path, experiment_manifest: Path) -> dict:
    """Reject synthetic train backgrounds shared with real validation/test media."""
    dataset = SyntheticLinearClipDataset(synthetic_root, manifest=synthetic_manifest)
    background_sessions = {trial["session_id"] for trial in dataset.background_trials}
    background_media = {trial["capture"][key] for trial in dataset.background_trials
                        for key in ("sha256", "native_sha256")}
    real = read_manifest(experiment_manifest)
    heldout_sessions = set()
    heldout_media = set()
    for partition in ("validation", "test"):
        for entry in manifest_entries(real, partition=partition):
            relative = entry["path"]
            sample = (real_data / relative).resolve(strict=True)
            if not sample.is_relative_to(real_data) or not sample.is_dir():
                raise ValueError(f"real held-out sample escapes corpus root: {relative}")
            meta = json.loads((sample / "meta.json").read_text())
            session = meta.get("session")
            if not isinstance(session, str) or not session or (
                    entry.get("session") not in (None, session)):
                raise ValueError(f"held-out session provenance missing or changed: {relative}")
            heldout_sessions.add(session)
            for media in (sample / "frames.mp4", sample / "original.mov"):
                if media.is_file():
                    heldout_media.add(_file_sha256(media))
            segment = meta.get("segment_index")
            if isinstance(segment, int) and segment >= 0:
                try:
                    source_manifest = segment_manifest_path(sample, meta).resolve(strict=True)
                except (KeyError, StopIteration, FileNotFoundError) as exc:
                    raise ValueError(f"held-out segment manifest is missing: {relative}") from exc
                if not source_manifest.is_relative_to(real_data) or not source_manifest.is_file():
                    raise ValueError(f"held-out segment manifest escapes corpus root: {relative}")
                segment_meta = json.loads(source_manifest.read_text())
                mov_name = segment_meta.get("mov", f"segment_{segment:05d}.mov")
                if not isinstance(mov_name, str) or Path(mov_name).name != mov_name:
                    raise ValueError(f"held-out segment MOV name is invalid: {relative}")
                native = (source_manifest.parent / mov_name).resolve()
                if not native.is_relative_to(real_data):
                    raise ValueError(f"held-out segment MOV escapes corpus root: {relative}")
                if native.is_file():
                    heldout_media.add(_file_sha256(native))
    overlapping_sessions = background_sessions & heldout_sessions
    overlapping_media = background_media & heldout_media
    if overlapping_sessions or overlapping_media:
        raise ValueError("synthetic background leaks into real validation/test: "
                         f"sessions={sorted(overlapping_sessions)}, media={sorted(overlapping_media)}")
    return dict(background_trials=len(dataset.background_trials),
                background_sessions=sorted(background_sessions),
                background_media_sha256=sorted(background_media),
                heldout_sessions=sorted(heldout_sessions),
                checked_heldout_media=len(heldout_media))


def _checkpoint_library_versions() -> dict[str, str]:
    """Library versions as plain strings. ``torch.__version__`` is a TorchVersion,
    which the trainer's weights-only load of a pilot checkpoint refuses."""
    return {name: str(version) for name, version in _library_versions().items()}


def _model_config(base_channels: int) -> dict:
    return {
        "base_channels": base_channels,
        "start_onset": .24, "start_sigma": .05, "end_onset": .24,
        "temporal_mixer": False, "trajectory_track": False, "line_fit": False,
        "irls_iterations": 3, "huber_delta": .02, "knots": 2,
    }


def _verified_pretraining(path: Path, metadata: dict) -> str:
    """Bind the producer's reported budget to the bytes passed to fine-tuning."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or
            not isinstance(payload.get("state_dict"), dict) or
            {key: value for key, value in payload.items() if key != "state_dict"} != metadata):
        raise RuntimeError("pretraining checkpoint differs from its reported budget")
    return _file_sha256(path)


def _verified_real_finetune(real: dict, *, real_sizes: dict[str, int],
                            real_fingerprint: str, epochs: int, batch_size: int,
                            lr: float, lr_schedule: str, seed: int, base_channels: int,
                            image_width: int, image_height: int,
                            pretraining_sha256: str, checkpoint_kind: str) -> int:
    """Require the trainer to report the exact completed real optimizer budget."""
    steps_per_epoch = math.ceil(real_sizes["train"] / batch_size)
    epoch_history = real.get("epoch_history") if isinstance(real, dict) else None
    gradients = real.get("gradient_norm_history") if isinstance(real, dict) else None
    provenance = real.get("pilot_pretraining") if isinstance(real, dict) else None
    if (not isinstance(real, dict) or real.get("split_sizes") != real_sizes or
            real.get("experiment_manifest_fingerprint") != real_fingerprint or
            real.get("test") is not None or not isinstance(real.get("validation"), dict) or
            real.get("base_channels") != base_channels or
            real.get("image_width") != image_width or
            real.get("image_height") != image_height or
            real.get("lr_schedule") != lr_schedule or
            real.get("endpoint_map_weight") != 0.0 or
            real.get("trajectory_map_weight") != 0.0 or
            real.get("max_grad_norm") is not None or
            real.get("cache_frames") is not False or
            real.get("decode_mode") != "seek" or
            any(real.get(key) != value for key, value in _model_config(base_channels).items()
                if key not in ("base_channels", "irls_iterations", "huber_delta")) or
            real.get("irls_iterations") is not None or real.get("huber_delta") is not None or
            not isinstance(provenance, dict) or
            provenance.get("checkpoint_sha256") != pretraining_sha256 or
            provenance.get("checkpoint_kind") != checkpoint_kind or
            provenance.get("real_finetune_epochs") != epochs or
            provenance.get("real_finetune_seed") != seed or
            not isinstance(epoch_history, list) or len(epoch_history) != epochs or
            not isinstance(gradients, list) or len(gradients) != epochs):
        raise RuntimeError("real fine-tune configuration, split, or provenance changed")
    for index, (epoch, gradient) in enumerate(zip(epoch_history, gradients), 1):
        if (not isinstance(epoch, dict) or epoch.get("epoch") != index or
                epoch.get("lr") != lr_for_epoch(lr, index, epochs, lr_schedule) or
                not isinstance(gradient, dict) or
                not _positive_int(gradient.get("steps")) or
                gradient["steps"] != steps_per_epoch):
            raise RuntimeError("real fine-tune optimizer steps or learning-rate schedule changed")
    return steps_per_epoch * epochs


def pretrain_synthetic(*, root: Path, manifest: Path, checkpoint: Path,
                       epochs: int, batch_size: int, lr: float, seed: int,
                       base_channels: int, image_width: int, image_height: int,
                       max_steps: int, lr_schedule: str = "constant") -> dict:
    """Run only the explicitly admitted synthetic training partition."""
    if (any(not _positive_int(value) for value in
            (epochs, batch_size, base_channels, image_width, image_height, max_steps)) or
            not _integer_seed(seed) or
            isinstance(lr, bool) or not isinstance(lr, (int, float)) or
            lr <= 0 or not math.isfinite(lr) or lr_schedule not in LR_SCHEDULES):
        raise ValueError("invalid bounded synthetic pretraining configuration")
    dataset = SyntheticLinearClipDataset(
        root, manifest=manifest, image_width=image_width, image_height=image_height,
        cache_frames=False,
    )
    projected_steps = math.ceil(len(dataset) / batch_size) * epochs
    if projected_steps > max_steps:
        raise ValueError(f"synthetic plan needs {projected_steps} steps, cap is {max_steps}")
    arm, open_skate_sha = _source_identity(dataset)
    torch.manual_seed(seed)
    device = _device()
    config = _model_config(base_channels)
    model = BasicLinearRegressor(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=generator)
    steps = 0
    final_loss = None
    for epoch in range(1, epochs + 1):
        epoch_lr = lr_for_epoch(lr, epoch, epochs, lr_schedule)
        for group in optimizer.param_groups:
            group["lr"] = epoch_lr
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["frames"].to(device))
            loss = basic_linear_loss(prediction, batch["target"].to(device))
            loss.backward()
            optimizer.step()
            steps += 1
            final_loss = float(loss.detach().cpu())
        print(f"synthetic_epoch={epoch} steps={steps} final_batch_loss={final_loss:.6f}")
    if steps != projected_steps:
        raise RuntimeError("synthetic step count differs from the bounded plan")
    payload = {
        "checkpoint_kind": CHECKPOINT_KIND,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_config": config, "state_dict": model.cpu().state_dict(),
        "synthetic_manifest_sha256": dataset.manifest_fingerprint,
        "synthetic_arm": arm, "open_skate_sha": open_skate_sha,
        "background_trial_sha256": sorted({dataset._meta(sample)["provenance"]["background_trial_sha256"]
                                           for sample in dataset.sample_paths}),
        "synthetic_samples": len(dataset), "epochs": epochs, "steps": steps,
        "seed": seed, "batch_size": batch_size, "lr": lr,
        "lr_schedule": lr_schedule, "image_width": image_width,
        "image_height": image_height, "final_batch_loss": final_loss,
        "library_versions": _checkpoint_library_versions(),
    }
    _atomic_torch_save(payload, checkpoint)
    return {key: value for key, value in payload.items() if key != "state_dict"}


def _reference_budget(report: object, *, real_fingerprint: str,
                      real_sizes: dict[str, int]) -> dict:
    """Read a synthetic pilot report's recorded budget; anything absent fails closed."""
    synthetic = report.get("synthetic") if isinstance(report, dict) else None
    if (not isinstance(synthetic, dict) or report.get("schema") != REPORT_SCHEMA or
            report.get("test_evaluated") is not False or
            synthetic.get("checkpoint_kind") != CHECKPOINT_KIND or
            synthetic.get("synthetic_arm") not in {"trace_synthetic", "full_synthetic"}):
        raise ValueError("reference must be a completed synthetic pilot_report.json")
    if (report.get("real_experiment_manifest_fingerprint") != real_fingerprint or
            report.get("real_data_budget") != real_sizes):
        raise ValueError("reference synthetic pilot used a different real experiment manifest")
    counts = {key: synthetic.get(key) for key in (
        "synthetic_samples", "epochs", "steps", "batch_size", "image_width", "image_height")}
    counts.update(seed=synthetic.get("seed"), real_epochs=report.get("real_finetune_epochs"),
                  real_seed=report.get("real_finetune_seed"),
                  real_steps=report.get("real_finetune_steps"),
                  real_batch_size=report.get("real_finetune_batch_size"),
                  real_image_width=report.get("real_finetune_image_width"),
                  real_image_height=report.get("real_finetune_image_height"))
    config, lr = synthetic.get("model_config"), synthetic.get("lr")
    channels = config.get("base_channels") if isinstance(config, dict) else None
    real_lr = report.get("real_finetune_lr")
    real_schedule = report.get("real_finetune_lr_schedule")
    if (any(not (_integer_seed(value) if key in ("seed", "real_seed")
                 else _positive_int(value)) for key, value in counts.items()) or
            not isinstance(lr, (int, float)) or isinstance(lr, bool) or
            not math.isfinite(lr) or lr <= 0 or
            not isinstance(real_lr, (int, float)) or isinstance(real_lr, bool) or
            not math.isfinite(real_lr) or real_lr <= 0 or
            synthetic.get("lr_schedule") not in LR_SCHEDULES or
            real_schedule not in LR_SCHEDULES or
            not isinstance(channels, int) or isinstance(channels, bool) or channels < 1 or
            config != _model_config(channels) or
            report.get("real_finetune_model_config") != config or
            counts["real_batch_size"] != counts["batch_size"] or
            counts["real_image_width"] != counts["image_width"] or
            counts["real_image_height"] != counts["image_height"]):
        raise ValueError("reference synthetic pilot report lacks a matching complete fine-tune budget")
    if counts["steps"] != (math.ceil(counts["synthetic_samples"] / counts["batch_size"])
                           * counts["epochs"]):
        raise ValueError("reference synthetic step count disagrees with its recorded plan")
    if counts["real_steps"] != (math.ceil(real_sizes["train"] / counts["real_batch_size"])
                                * counts["real_epochs"]):
        raise ValueError("reference real fine-tune steps disagree with its recorded plan")
    for prefix in ("pretraining", "real_finetuned"):
        location = report.get(prefix + "_checkpoint")
        expected_hash = report.get(prefix + "_checkpoint_sha256")
        if (not isinstance(location, str) or not Path(location).is_absolute() or
                not _is_sha256(expected_hash)):
            raise ValueError(f"reference {prefix} checkpoint path/hash is missing")
        try:
            artifact = Path(location).resolve(strict=True)
        except FileNotFoundError as exc:
            raise ValueError(f"reference {prefix} checkpoint is missing") from exc
        if _file_sha256(artifact) != expected_hash:
            raise ValueError(f"reference {prefix} checkpoint hash changed")
    checkpoint = torch.load(report["pretraining_checkpoint"], map_location="cpu",
                            weights_only=True)
    if (not isinstance(checkpoint, dict) or
            not isinstance(checkpoint.get("state_dict"), dict) or
            any(checkpoint.get(key) != synthetic.get(key) for key in
                ("checkpoint_kind", "synthetic_arm", "open_skate_sha",
                 "synthetic_manifest_sha256", "model_config", "synthetic_samples",
                 "epochs", "steps", "seed", "batch_size", "lr", "lr_schedule",
                 "image_width", "image_height"))):
        raise ValueError("reference pretraining checkpoint disagrees with report")
    # Older final trainer checkpoints contain TorchVersion in library_versions.
    # Load only tensor/primitive data and that one string subclass, then check
    # the actual completed fine-tune rather than trusting JSON claims alone.
    try:
        with torch.serialization.safe_globals([TorchVersion]):
            real_checkpoint = torch.load(report["real_finetuned_checkpoint"],
                                         map_location="cpu", weights_only=True)
        observed_real_steps = _verified_real_finetune(
            real_checkpoint, real_sizes=real_sizes,
            real_fingerprint=real_fingerprint, epochs=counts["real_epochs"],
            batch_size=counts["real_batch_size"], lr=real_lr,
            lr_schedule=real_schedule, seed=counts["real_seed"],
            base_channels=channels, image_width=counts["real_image_width"],
            image_height=counts["real_image_height"],
            pretraining_sha256=report["pretraining_checkpoint_sha256"],
            checkpoint_kind=CHECKPOINT_KIND)
    except (RuntimeError, TypeError, ValueError, pickle.UnpicklingError) as exc:
        raise ValueError("reference real checkpoint disagrees with report") from exc
    if (not isinstance(real_checkpoint.get("state_dict"), dict) or
            not real_checkpoint["state_dict"] or
            observed_real_steps != counts["real_steps"] or
            real_checkpoint["validation"] != report.get("real_validation")):
        raise ValueError("reference real checkpoint disagrees with report")
    return dict(counts, lr=lr, lr_schedule=synthetic["lr_schedule"],
                base_channels=channels, synthetic_arm=synthetic["synthetic_arm"],
                real_lr=real_lr, real_lr_schedule=real_schedule,
                reference_pretraining_checkpoint_sha256=report["pretraining_checkpoint_sha256"],
                reference_real_checkpoint_sha256=report["real_finetuned_checkpoint_sha256"])


def pretrain_real_compute_matched(*, data: Path, experiment_manifest: Path, checkpoint: Path,
                                  reference_pilot_report_sha256: str,
                                  matched_synthetic_samples: int, epochs: int, steps: int,
                                  batch_size: int, lr: float, seed: int, base_channels: int,
                                  image_width: int, image_height: int,
                                  lr_schedule: str = "constant") -> dict:
    """Spend a synthetic arm's pretraining budget on the frozen real train partition.

    Each epoch draws ``matched_synthetic_samples`` train clips with replacement,
    so the optimizer takes the synthetic arm's steps at its batch size however
    many real clips exist. Validation and test partitions are never opened here.
    """
    if (any(not _positive_int(value) for value in
            (epochs, steps, matched_synthetic_samples, batch_size, base_channels,
             image_width, image_height)) or not _integer_seed(seed) or
            isinstance(lr, bool) or not isinstance(lr, (int, float)) or
            lr <= 0 or not math.isfinite(lr) or lr_schedule not in LR_SCHEDULES or
            not _is_sha256(reference_pilot_report_sha256)):
        raise ValueError("invalid compute-matched pretraining configuration")
    projected_steps = math.ceil(matched_synthetic_samples / batch_size) * epochs
    if projected_steps != steps:
        raise ValueError(f"compute-matched plan needs {projected_steps} steps, "
                         f"reference spent {steps}")
    dataset = BasicLinearClipDataset(
        data, manifest=experiment_manifest, manifest_partition="train",
        verify_manifest_content=True, image_width=image_width,
        image_height=image_height, cache_frames=False,
    )
    if len(dataset) < 1:
        raise ValueError("compute-matched pretraining needs a non-empty real train partition")
    torch.manual_seed(seed)
    device = _device()
    config = _model_config(base_channels)
    model = BasicLinearRegressor(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(dataset, replacement=True,
                            num_samples=matched_synthetic_samples, generator=generator)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                        generator=generator)
    taken = 0
    final_loss = None
    for epoch in range(1, epochs + 1):
        epoch_lr = lr_for_epoch(lr, epoch, epochs, lr_schedule)
        for group in optimizer.param_groups:
            group["lr"] = epoch_lr
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["frames"].to(device))
            loss = basic_linear_loss(prediction, batch["target"].to(device))
            loss.backward()
            optimizer.step()
            taken += 1
            final_loss = float(loss.detach().cpu())
        print(f"compute_matched_epoch={epoch} steps={taken} final_batch_loss={final_loss:.6f}")
    if taken != projected_steps:
        raise RuntimeError("compute-matched step count differs from the reference plan")
    payload = {
        "checkpoint_kind": COMPUTE_MATCHED_CHECKPOINT_KIND,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_config": config, "state_dict": model.cpu().state_dict(),
        "experiment_manifest_fingerprint": dataset.manifest_fingerprint,
        "pretraining_partition": "train", "sampling": COMPUTE_MATCHED_SAMPLING,
        "real_train_samples": len(dataset),
        "matched_synthetic_samples": matched_synthetic_samples,
        "reference_pilot_report_sha256": reference_pilot_report_sha256,
        "epochs": epochs, "steps": taken, "seed": seed, "batch_size": batch_size,
        "lr": lr, "lr_schedule": lr_schedule, "image_width": image_width,
        "image_height": image_height, "final_batch_loss": final_loss,
        "library_versions": _checkpoint_library_versions(),
    }
    _atomic_torch_save(payload, checkpoint)
    return {key: value for key, value in payload.items() if key != "state_dict"}


def run_pilot(*, synthetic_root: Path, synthetic_manifest: Path,
              real_data: Path, experiment_manifest: Path, out_dir: Path,
              real_train_budget: int, synthetic_epochs: int, real_epochs: int,
              batch_size: int, synthetic_lr: float, real_lr: float, seed: int,
              base_channels: int = 16, image_width: int = 128,
              image_height: int = 288, synthetic_max_steps: int = 10000,
              synthetic_lr_schedule: str = "constant",
              real_lr_schedule: str = "constant",
              real_max_hours: float | None = None) -> dict:
    """Run the pilot once, preserving the real manifest's train/val/test split."""
    if out_dir.exists():
        raise ValueError(f"output directory already exists: {out_dir}")
    synthetic_root = synthetic_root.resolve(strict=True)
    real_data = real_data.resolve(strict=True)
    if synthetic_root.is_relative_to(real_data) or real_data.is_relative_to(synthetic_root):
        raise ValueError("synthetic and real corpus roots must be separate")
    real_fingerprint, real_sizes = _real_budget(experiment_manifest, real_train_budget)
    if (not _positive_int(synthetic_epochs) or not _positive_int(synthetic_max_steps) or
            not _positive_int(real_epochs) or not _positive_int(batch_size) or
            not _positive_int(base_channels) or not _positive_int(image_width) or
            not _positive_int(image_height) or not _integer_seed(seed) or
            isinstance(synthetic_lr, bool) or not isinstance(synthetic_lr, (int, float)) or
            synthetic_lr <= 0 or not math.isfinite(synthetic_lr) or
            synthetic_lr_schedule not in LR_SCHEDULES or
            isinstance(real_lr, bool) or not isinstance(real_lr, (int, float)) or
            real_lr <= 0 or not math.isfinite(real_lr) or
            real_lr_schedule not in LR_SCHEDULES or
            (real_max_hours is not None and
             (isinstance(real_max_hours, bool) or
              not isinstance(real_max_hours, (int, float)) or
              real_max_hours <= 0 or not math.isfinite(real_max_hours)))):
        raise ValueError("invalid real fine-tune plan")
    isolation = _check_background_isolation(
        synthetic_root=synthetic_root, synthetic_manifest=synthetic_manifest,
        real_data=real_data, experiment_manifest=experiment_manifest,
    )
    out_dir.mkdir(parents=True)
    pretrain_path = out_dir / "synthetic_pretraining.pth"
    finetuned_path = out_dir / "real_finetuned.pth"
    synthetic = pretrain_synthetic(
        root=synthetic_root, manifest=synthetic_manifest, checkpoint=pretrain_path,
        epochs=synthetic_epochs, batch_size=batch_size, lr=synthetic_lr, seed=seed,
        base_channels=base_channels, image_width=image_width,
        image_height=image_height, max_steps=synthetic_max_steps,
        lr_schedule=synthetic_lr_schedule,
    )
    pretraining_sha256 = _verified_pretraining(pretrain_path, synthetic)
    real = train(
        data=real_data, out=finetuned_path, epochs=real_epochs,
        batch_size=batch_size, lr=real_lr, seed=seed, base_channels=base_channels,
        image_width=image_width, image_height=image_height,
        experiment_manifest=experiment_manifest, verify_manifest_content=True,
        evaluate_test=False, lr_schedule=real_lr_schedule,
        max_hours=real_max_hours, pilot_pretraining_checkpoint=pretrain_path,
    )
    real_steps = _verified_real_finetune(
        real, real_sizes=real_sizes, real_fingerprint=real_fingerprint,
        epochs=real_epochs, batch_size=batch_size, lr=real_lr,
        lr_schedule=real_lr_schedule, seed=seed, base_channels=base_channels,
        image_width=image_width, image_height=image_height,
        pretraining_sha256=pretraining_sha256, checkpoint_kind=CHECKPOINT_KIND)
    if not finetuned_path.is_file() or _file_sha256(pretrain_path) != pretraining_sha256:
        raise RuntimeError("pilot checkpoint disappeared or changed during fine-tune")
    report = {
        "schema": REPORT_SCHEMA,
        "synthetic": synthetic,
        "pretraining_checkpoint": str(pretrain_path.resolve(strict=True)),
        "pretraining_checkpoint_sha256": pretraining_sha256,
        "real_finetuned_checkpoint": str(finetuned_path.resolve(strict=True)),
        "real_finetuned_checkpoint_sha256": _file_sha256(finetuned_path),
        "real_experiment_manifest_fingerprint": real_fingerprint,
        "real_data_budget": real_sizes,
        "background_isolation": isolation,
        "real_finetune_epochs": real_epochs, "real_finetune_seed": seed,
        "real_finetune_steps": real_steps, "real_finetune_batch_size": batch_size,
        "real_finetune_lr": real_lr, "real_finetune_lr_schedule": real_lr_schedule,
        "real_finetune_model_config": _model_config(base_channels),
        "real_finetune_image_width": image_width,
        "real_finetune_image_height": image_height,
        "real_validation": real["validation"], "test_evaluated": False,
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def run_compute_matched_pilot(*, reference_pilot_report: Path, real_data: Path,
                              experiment_manifest: Path, out_dir: Path,
                              real_train_budget: int, real_lr: float,
                              real_lr_schedule: str,
                              real_max_hours: float | None = None) -> dict:
    """Run ``real_only_compute_matched`` against one completed synthetic pilot.

    The completed reference fixes both training phases. Caller supplied real
    optimizer settings are checked against its recorded fine-tune budget.
    """
    if out_dir.exists():
        raise ValueError(f"output directory already exists: {out_dir}")
    real_data = real_data.resolve(strict=True)
    reference_path = reference_pilot_report.resolve(strict=True)
    reference_bytes = reference_path.read_bytes()
    reference_sha256 = hashlib.sha256(reference_bytes).hexdigest()
    real_fingerprint, real_sizes = _real_budget(experiment_manifest, real_train_budget)
    reference_report = json.loads(reference_bytes)
    budget = _reference_budget(reference_report, real_fingerprint=real_fingerprint,
                               real_sizes=real_sizes)
    if (isinstance(real_lr, bool) or not isinstance(real_lr, (int, float)) or
            real_lr <= 0 or not math.isfinite(real_lr) or
            real_lr != budget["real_lr"] or
            real_lr_schedule != budget["real_lr_schedule"] or
            (real_max_hours is not None and
             (isinstance(real_max_hours, bool) or
              not isinstance(real_max_hours, (int, float)) or
              real_max_hours <= 0 or not math.isfinite(real_max_hours)))):
        raise ValueError("real fine-tune optimizer differs from reference budget")
    out_dir.mkdir(parents=True)
    pretrain_path = out_dir / "real_train_pretraining.pth"
    finetuned_path = out_dir / "real_finetuned.pth"
    pretraining = pretrain_real_compute_matched(
        data=real_data, experiment_manifest=experiment_manifest, checkpoint=pretrain_path,
        reference_pilot_report_sha256=reference_sha256,
        matched_synthetic_samples=budget["synthetic_samples"], epochs=budget["epochs"],
        steps=budget["steps"], batch_size=budget["batch_size"], lr=budget["lr"],
        seed=budget["seed"], base_channels=budget["base_channels"],
        image_width=budget["image_width"], image_height=budget["image_height"],
        lr_schedule=budget["lr_schedule"],
    )
    pretraining_sha256 = _verified_pretraining(pretrain_path, pretraining)
    real = train(
        data=real_data, out=finetuned_path, epochs=budget["real_epochs"],
        batch_size=budget["batch_size"], lr=real_lr, seed=budget["real_seed"],
        base_channels=budget["base_channels"],
        image_width=budget["image_width"], image_height=budget["image_height"],
        experiment_manifest=experiment_manifest, verify_manifest_content=True,
        evaluate_test=False, lr_schedule=real_lr_schedule,
        max_hours=real_max_hours, pilot_pretraining_checkpoint=pretrain_path,
    )
    real_steps = _verified_real_finetune(
        real, real_sizes=real_sizes, real_fingerprint=real_fingerprint,
        epochs=budget["real_epochs"], batch_size=budget["real_batch_size"],
        lr=budget["real_lr"], lr_schedule=budget["real_lr_schedule"],
        seed=budget["real_seed"], base_channels=budget["base_channels"],
        image_width=budget["real_image_width"],
        image_height=budget["real_image_height"],
        pretraining_sha256=pretraining_sha256,
        checkpoint_kind=COMPUTE_MATCHED_CHECKPOINT_KIND)
    if not finetuned_path.is_file() or _file_sha256(pretrain_path) != pretraining_sha256:
        raise RuntimeError("compute-matched checkpoint disappeared or changed during fine-tune")
    if (_file_sha256(reference_path) != reference_sha256 or
            _file_sha256(Path(reference_report["pretraining_checkpoint"])) !=
            budget["reference_pretraining_checkpoint_sha256"] or
            _file_sha256(Path(reference_report["real_finetuned_checkpoint"])) !=
            budget["reference_real_checkpoint_sha256"]):
        raise RuntimeError("reference report or checkpoint changed during compute-matched run")
    report = {
        "schema": COMPUTE_MATCHED_REPORT_SCHEMA,
        "arm": "real_only_compute_matched",
        "pretraining": pretraining,
        "reference_pilot_report": str(reference_path),
        "reference_pilot_report_sha256": reference_sha256,
        "reference_pretraining_checkpoint_sha256": budget["reference_pretraining_checkpoint_sha256"],
        "reference_real_checkpoint_sha256": budget["reference_real_checkpoint_sha256"],
        "reference_synthetic_arm": budget["synthetic_arm"],
        "pretraining_checkpoint": str(pretrain_path.resolve(strict=True)),
        "pretraining_checkpoint_sha256": pretraining_sha256,
        "real_finetuned_checkpoint": str(finetuned_path.resolve(strict=True)),
        "real_finetuned_checkpoint_sha256": _file_sha256(finetuned_path),
        "real_experiment_manifest_fingerprint": real_fingerprint,
        "real_data_budget": real_sizes,
        "real_finetune_epochs": budget["real_epochs"],
        "real_finetune_seed": budget["real_seed"],
        "real_finetune_steps": real_steps,
        "real_finetune_batch_size": budget["real_batch_size"],
        "real_finetune_lr": budget["real_lr"],
        "real_finetune_lr_schedule": budget["real_lr_schedule"],
        "real_finetune_model_config": _model_config(budget["base_channels"]),
        "real_finetune_image_width": budget["real_image_width"],
        "real_finetune_image_height": budget["real_image_height"],
        "real_validation": real["validation"], "test_evaluated": False,
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


# Synthetic-arm CLI requirements and defaults. The compute-matched arm rejects
# every synthetic-only option: its reference report fixes that run instead.
_SYNTHETIC_DEFAULTS = dict(
    batch_size=8, synthetic_lr=1e-3, real_lr=1e-3, seed=0, base_channels=16,
    image_width=128, image_height=288, synthetic_max_steps=10000,
    synthetic_lr_schedule="constant", real_lr_schedule="constant",
)
_SYNTHETIC_REQUIRED = ("synthetic_root", "synthetic_manifest", "synthetic_epochs", "real_epochs")
_SYNTHETIC_ONLY = _SYNTHETIC_REQUIRED + (
    "batch_size", "synthetic_lr", "seed", "base_channels", "image_width", "image_height",
    "synthetic_max_steps", "synthetic_lr_schedule",
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-pilot-report", type=Path,
                        help="Completed synthetic pilot_report.json. Selects the "
                             "real_only_compute_matched arm; both phase budgets and checkpoint "
                             "hashes come from this report")
    parser.add_argument("--synthetic-root", type=Path, help="Synthetic arm only (required)")
    parser.add_argument("--synthetic-manifest", type=Path, help="Synthetic arm only (required)")
    parser.add_argument("--real-data", required=True, type=Path)
    parser.add_argument("--experiment-manifest", required=True, type=Path)
    parser.add_argument("--real-train-budget", required=True, type=int,
                        help="Must equal the sealed real manifest's train partition size")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--synthetic-epochs", type=int, help="Synthetic arm only (required)")
    parser.add_argument("--real-epochs", type=int, help="Synthetic arm only (required)")
    parser.add_argument("--batch-size", type=int, help="Synthetic arm only (default 8)")
    parser.add_argument("--synthetic-lr", type=float, help="Synthetic arm only (default 1e-3)")
    parser.add_argument("--real-lr", type=float,
                        help="Synthetic arm default 1e-3; compute-matched value must equal the reference")
    parser.add_argument("--seed", type=int, help="Synthetic arm only (default 0)")
    parser.add_argument("--base-channels", type=int, help="Synthetic arm only (default 16)")
    parser.add_argument("--image-width", type=int, help="Synthetic arm only (default 128)")
    parser.add_argument("--image-height", type=int, help="Synthetic arm only (default 288)")
    parser.add_argument("--synthetic-max-steps", type=int,
                        help="Synthetic arm only (default 10000)")
    parser.add_argument("--synthetic-lr-schedule", choices=LR_SCHEDULES,
                        help="Synthetic arm only (default constant)")
    parser.add_argument("--real-lr-schedule", choices=LR_SCHEDULES,
                        help="Synthetic arm default constant; compute-matched value must equal the reference")
    parser.add_argument("--real-max-hours", type=float)
    args = parser.parse_args(argv)
    flags = lambda names: ", ".join("--" + name.replace("_", "-") for name in names)
    if args.reference_pilot_report is not None:
        synthetic_only = [name for name in _SYNTHETIC_ONLY if getattr(args, name) is not None]
        if synthetic_only:
            parser.error("the reference pilot report fixes the compute-matched arm; remove "
                         + flags(synthetic_only))
        if args.real_lr is None or args.real_lr_schedule is None:
            parser.error("pass --real-lr and --real-lr-schedule matching the reference "
                         "fine-tune budget")
        report = run_compute_matched_pilot(
            reference_pilot_report=args.reference_pilot_report, real_data=args.real_data,
            experiment_manifest=args.experiment_manifest, out_dir=args.out_dir,
            real_train_budget=args.real_train_budget, real_lr=args.real_lr,
            real_lr_schedule=args.real_lr_schedule, real_max_hours=args.real_max_hours,
        )
    else:
        missing = [name for name in _SYNTHETIC_REQUIRED if getattr(args, name) is None]
        if missing:
            parser.error("the synthetic arm requires " + flags(missing))
        for name, value in _SYNTHETIC_DEFAULTS.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
        report = run_pilot(
            synthetic_root=args.synthetic_root, synthetic_manifest=args.synthetic_manifest,
            real_data=args.real_data, experiment_manifest=args.experiment_manifest,
            out_dir=args.out_dir, real_train_budget=args.real_train_budget,
            synthetic_epochs=args.synthetic_epochs, real_epochs=args.real_epochs,
            batch_size=args.batch_size, synthetic_lr=args.synthetic_lr,
            real_lr=args.real_lr, seed=args.seed, base_channels=args.base_channels,
            image_width=args.image_width, image_height=args.image_height,
            synthetic_max_steps=args.synthetic_max_steps,
            synthetic_lr_schedule=args.synthetic_lr_schedule,
            real_lr_schedule=args.real_lr_schedule,
            real_max_hours=args.real_max_hours,
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
