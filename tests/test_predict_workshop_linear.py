"""Offline checks for sealed inventory and checkpoint-to-row conversion."""
import json
import shutil

import cv2
import numpy as np
import pytest
import torch

from scripts.model1 import predict_workshop_linear as predictor
from trueskate_ai.data.cohort_manifest import seal_manifest, sample_content_fingerprint
from trueskate_ai.model1.linear.regressor import BasicLinearRegressor


def _fixture(tmp_path):
    root = tmp_path / "export"
    (root / "trials").mkdir(parents=True)
    (root / "evidence").mkdir()
    entries = []
    real_entries = {name: [] for name in ("train", "validation", "test")}
    real_data = tmp_path / "real-data"
    for index, split in enumerate(("train", "val", "test"), 1):
        tid = f"trial_{index:02d}"
        (root / "evidence" / tid).mkdir()
        files = {}
        for filename in ("frames.mp4", "original.mov", "wda-timing.json", "execution.json", "planned.json"):
            path = root / "evidence" / tid / filename
            path.write_bytes((tid + filename).encode())
            files[filename] = (f"evidence/{tid}/{filename}", predictor._sha(path))
        segment = root / "evidence" / tid / "segment.json"
        segment.write_text(json.dumps({"evidence": {}}))
        files["segment"] = (f"evidence/{tid}/segment.json", predictor._sha(segment))
        duration = round(.4 + .01 * index, 3)
        command = dict(kind="known_submitted", executor="appium_wda_w3c_actions",
                       contacts=[dict(finger_id="finger_0", points=[
                           dict(t_s=0., x=.2, y=.4, down=True),
                           dict(t_s=duration, x=.6 + .01 * index, y=.45, down=True),
                           dict(t_s=duration, x=.6 + .01 * index, y=.45, down=False)])])
        capture = dict(video_path=files["frames.mp4"][0], sha256=files["frames.mp4"][1],
                       native_video_path=files["original.mov"][0], native_sha256=files["original.mov"][1],
                       timing_evidence_path=files["wda-timing.json"][0],
                       timing_evidence_sha256=files["wda-timing.json"][1],
                       source_sample_path=files["segment"][0], source_sample_sha256=files["segment"][1],
                       execution_path=files["execution.json"][0], execution_sha256=files["execution.json"][1],
                       planned_path=files["planned.json"][0], planned_sha256=files["planned.json"][1],
                       frame_pts_s=[1 + k / 30 for k in range(32)],
                       frame_times_s=[k / 30 for k in range(32)],
                       calibration=dict(accepted=True, method="wda-submitted-two-centre-controls-v2",
                                        visible_onset_pts_s=1.))
        relative = "validation" if split == "val" else split
        sample = real_data / relative
        sample.mkdir(parents=True)
        metadata = {"session": tid, "gesture_distribution": "linear",
                    "tap_calibration": {"accepted": True},
                    "waypoints": [[.2, .4], [.6 + .01 * index, .45]],
                    "duration": duration, "easing_power": 1.,
                    "frame_times": capture["frame_times_s"]}
        (sample / "meta.json").write_text(json.dumps(metadata))
        shutil.copyfile(root / files["frames.mp4"][0], sample / "frames.mp4")
        source_meta = root / "evidence" / tid / "source-meta.json"
        shutil.copyfile(sample / "meta.json", source_meta)
        capture.update(source_meta_path=source_meta.relative_to(root).as_posix(),
                       source_meta_sha256=predictor._sha(source_meta))
        key = ":".join(f"{float(v):.9f}" for point in metadata["waypoints"] for v in point) + \
            f":{duration:.9f}"
        real_entries[relative].append(dict(path=relative, command_key=key,
                                           content_sha256=sample_content_fingerprint(sample)))
        trial = dict(schema="workshop-trial-v1", trial_id=tid, run_id="run", session_id=tid,
                     split=split, action_class="linear", parameter_cell=tid,
                     provenance={"source_corpus_sample": relative},
                     command=command, capture=capture, quality=dict(accepted=True))
        (root / "trials" / f"{tid}.json").write_text(json.dumps(trial))
        entries.append(dict(trial_id=tid, trial_sha256=predictor._canonical(trial),
                            run_id="run", session_id=tid, split=split,
                            action_class="linear", parameter_cell=tid, accepted=True,
                            has_contacts=True, command_sha256=predictor._command_sha(command),
                            source_hashes={k: capture[k] for k in
                                           ("sha256", "native_sha256", "timing_evidence_sha256",
                                            "source_sample_sha256")}))
    (root / "index.json").write_text(json.dumps(dict(schema="workshop-trial-v1",
                                  trials=[f"trials/trial_{i:02d}.json" for i in range(1, 4)])))
    body = dict(schema="workshop-split-manifest-v1", protocol_sha256="a" * 64,
                evaluation=dict(kind="model1_linear", scales=dict(endpoint_xy=.03, duration_s=.10),
                                candidate="trace_synthetic", seed=2026, action_classes=["linear"]),
                trials=entries)
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps({**body, "sha256": predictor._canonical(body)}))
    real = seal_manifest(dict(kind="model1_experiment", schema_version=1,
                              partitions=real_entries))
    real_path = tmp_path / "real.json"
    real_path.write_text(json.dumps(real))
    return root, manifest_path, real_path, real


def _checkpoint(tmp_path, arm, fingerprint):
    model = BasicLinearRegressor(base_channels=8)
    pilot = None
    if arm == "real_only_compute_matched":
        pilot = dict(checkpoint_kind="real_linear_compute_matched_pretraining_v1",
                     pretraining_source="real_train")
    elif arm == "trace_synthetic":
        pilot = dict(checkpoint_kind="synthetic_linear_pilot_pretraining_v1",
                     synthetic_arm="trace_synthetic", pretraining_source="open_skate_synthetic")
    payload = dict(target_schema=predictor.TARGET, knots=2, sequence_length=32,
                   decode_mode="seek", experiment_manifest_fingerprint=fingerprint, test=None,
                   state_dict=model.state_dict(), base_channels=8,
                   image_width=32, image_height=32, start_onset=.24, start_sigma=.05,
                   end_onset=.24, temporal_mixer=False, trajectory_track=False,
                   line_fit=False, split_sizes=dict(train=1, validation=1, test=1),
                   pilot_pretraining=pilot)
    path = tmp_path / f"{arm}.pth"
    torch.save(payload, path)
    return path


def test_inventory_checks_every_trial_and_media_hash(tmp_path):
    root, manifest, _, _ = _fixture(tmp_path)
    checked, trials = predictor._inventory(manifest, root.resolve())
    assert len(trials) == 3 and checked["evaluation"]["seed"] == 2026
    (root / "evidence" / "trial_01" / "original.mov").write_bytes(b"changed train media")
    with pytest.raises(ValueError, match="changed trial evidence"):
        predictor._inventory(manifest, root.resolve())


def test_inventory_rejects_missing_trial_even_if_val_trial_present(tmp_path):
    root, manifest, _, _ = _fixture(tmp_path)
    index = json.loads((root / "index.json").read_text())
    index["trials"].remove("trials/trial_01.json")
    (root / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="inventory differ"):
        predictor._inventory(manifest, root.resolve())


def test_checkpoint_source_kind_and_architecture(tmp_path):
    fingerprint = "sha256:" + "b" * 64
    path = _checkpoint(tmp_path, "trace_synthetic", fingerprint)
    model, payload = predictor._checkpoint(path, "trace_synthetic", fingerprint)
    assert isinstance(model, BasicLinearRegressor) and payload["decode_mode"] == "seek"
    with pytest.raises(ValueError, match="wrong pretraining source"):
        predictor._checkpoint(path, "real_only_compute_matched", fingerprint)
    with pytest.raises(ValueError, match="not an untested"):
        predictor._checkpoint(path, "trace_synthetic", "sha256:" + "c" * 64)


def test_sequential_clip_decode_preserves_32_frame_order(tmp_path):
    path = tmp_path / "frames.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (32, 32))
    assert writer.isOpened()
    for index in range(32):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        frame[:, :, 2] = index * 7
        writer.write(frame)
    writer.release()
    frames = predictor._frames(path, dict(frame_pts_s=list(range(32))), height=32, width=32)
    assert frames.shape == (1, 32, 3, 32, 32)
    assert float(frames[0, 31, 0].mean()) > float(frames[0, 0, 0].mean())


def test_producer_emits_only_sealed_val_rows_and_requires_test_selection(tmp_path, monkeypatch):
    root, manifest, real_path, real = _fixture(tmp_path)
    paths = {arm: _checkpoint(tmp_path, arm, real["fingerprint"]) for arm in predictor.ARMS}
    monkeypatch.setattr(predictor, "_frames", lambda *args, **kwargs: torch.zeros(1, 32, 3, 32, 32))
    class FakeModel:
        def __call__(self, frames):
            return torch.tensor([[.2, .4, .6, .45, .5]])
    monkeypatch.setattr(predictor, "_checkpoint", lambda path, arm, fingerprint: (
        FakeModel(), torch.load(path, map_location="cpu", weights_only=True)))
    val = predictor.produce(manifest_path=manifest, export_root=root,
                            real_manifest_path=real_path, real_data=tmp_path / "real-data",
                            checkpoints=paths)
    assert [r["trial_id"] for r in val["rows"]] == ["trial_02"]
    assert val["rows"][0]["truth"]["duration_s"] == pytest.approx(.42)
    assert set(val["rows"][0]["predictions"]) == set(predictor.ARMS)
    assert val["candidate"] == "trace_synthetic" and val["seed"] == 2026
    test = predictor.produce(manifest_path=manifest, export_root=root,
                             real_manifest_path=real_path, real_data=tmp_path / "real-data",
                             checkpoints=paths, partition="test")
    assert [r["trial_id"] for r in test["rows"]] == ["trial_03"]


def test_separately_relabelled_training_clip_cannot_enter_real_holdout(tmp_path):
    root, manifest_path, real_path, _ = _fixture(tmp_path)
    manifest, trials = predictor._inventory(manifest_path, root.resolve())
    trials["trial_02"]["provenance"]["source_corpus_sample"] = "train"
    with pytest.raises(ValueError, match="sealed real holdout"):
        predictor._real_partition(trials, manifest, real_data=tmp_path / "real-data",
                                  real_manifest_path=real_path, partition="val")
