"""Synthetic pilot admission stays separate from calibrated XR samples."""
import json
import hashlib
import shutil

import cv2
import numpy as np
import pytest

from trueskate_ai.model1.linear.dataset import BasicLinearClipDataset
from trueskate_ai.model1.linear.synthetic_dataset import (
    SyntheticLinearClipDataset, _sha256,
)
from tests.test_workshop_attempt_convert import _fixture


def _sample(tmp_path):
    root = tmp_path / "synthetic"
    sample = root / "trial-1"
    sample.mkdir(parents=True)
    video = sample / "frames.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                             30.0, (32, 64))
    assert writer.isOpened()
    for value in (32, 64, 96, 128):
        writer.write(np.full((64, 32, 3), value, np.uint8))
    writer.release()
    evidence_root = root / "backgrounds" / "bg-1"
    evidence_root.mkdir(parents=True)
    pilot, _, attempts, pilot_path, _, execution, report, planned = _fixture(root / "raw")
    proof_refs = {}
    for name in ("wda-timing.json", "execution.json", "planned.json", "pilot-manifest.json"):
        path = pilot_path if name == "pilot-manifest.json" else attempts / "trial_01" / name
        proof_refs[name] = {"path": path.relative_to(root).as_posix(), "sha256": _sha256(path)}
    segment = {
        "schema": "xr2-workshop-attempt-segment-v1", "device": "iPhone_XR2",
        "park": "The Workshop", "trial_id": "trial_01", "manifest_sha256": pilot["sha256"],
        "evidence": proof_refs, "wda_action_count": len(report["records"]),
        "gestures": [dict(kind=spec["kind"], role=spec.get("role"),
                          payload_sha256=spec["payload_sha256"], wda_action_sequence=i,
                          calibration_control=spec["kind"] == "control")
                     for i, spec in enumerate(s for s in planned["trial"]["commands"]
                                              if s.get("dispatch", True))],
        "no_touch_observation": {
            "accepted": True, "sample_command_dispatched": False,
            "window_pts_s": [1.0, 1.6],
            "method": "sealed_no_dispatch_and_calibrated_schedule_v1",
            "reviewer": "automated_wda_bijection_v1",
            "candidate_sha256": planned["trial"]["candidate_sha256"],
        },
    }
    evidence = {}
    for key, name in (("video", "source-frames.mp4"), ("native", "original.mov"),
                      ("timing", "wda-timing.json"), ("source", "segment.json")):
        path = evidence_root / name
        if key == "source":
            path.write_text(json.dumps(segment))
        elif key == "timing":
            path.write_text(json.dumps(report))
        else:
            path.write_bytes(key.encode())
        evidence[key] = (path.relative_to(root).as_posix(), _sha256(path))
    trial = {
        "schema": "workshop-trial-v1", "split": "train", "device": "iPhone_XR2",
        "park": "The Workshop", "device_logical_size": [414, 896],
        "video_size": [828, 1792],
        "trial_id": "background-1", "session_id": "background-session",
        "initial_state": {"board_pose": "fixture"},
        "command": {"kind": "known_submitted", "contacts": []},
        "quality": {"accepted": True, "training_admission": False},
        "capture": {
            "frame_pts_s": [1.0, 1.1, 1.2, 1.6],
            "frame_times_s": [-0.1, 0.0, 0.1, 0.5],
            "video_path": evidence["video"][0], "sha256": evidence["video"][1],
            "native_video_path": evidence["native"][0], "native_sha256": evidence["native"][1],
            "timing_evidence_path": evidence["timing"][0],
            "timing_evidence_sha256": evidence["timing"][1],
            "source_sample_path": evidence["source"][0],
            "source_sample_sha256": evidence["source"][1],
            "calibration": {"accepted": True, "method": "wda-submitted-two-centre-controls-v2",
                            "visible_onset_pts_s": 1.1},
        },
    }
    trial_path = evidence_root / "trial.json"
    trial_path.write_text(json.dumps(trial))
    original_trial_path = evidence_root / "original-trial.json"
    original_trial_path.write_bytes(trial_path.read_bytes())
    style = dict(color_rgb=[255, 255, 255], radius_px_at_828=5., fade_s=.22,
                 latency_s=0., opacity=.75)
    meta = {
        "schema": "open-skate-model1-synthetic-v1",
        "source": "open_skate_synthetic", "synthetic_arm": "trace_synthetic",
        "gesture_distribution": "linear", "waypoints": [[0.3, 0.4], [0.65, 0.45]],
        "duration": 0.4, "easing_power": 1.0,
        "frame_times": [-0.1, 0.0, 0.1, 0.5], "frames_format": "mp4",
        "n_frames": 4, "provenance": {
            "open_skate_sha": "a" * 40,
            "background_trial_path": trial_path.relative_to(root).as_posix(),
            "background_trial_sha256": _sha256(trial_path),
            "original_background_trial_path": original_trial_path.relative_to(root).as_posix(),
            "original_background_trial_sha256": _sha256(original_trial_path),
            "background_rendering": "recorded_ios",
            "label_clock": "visible_touch_onset_relative_seconds",
            "trace_style": style,
            "trace_style_sha256": hashlib.sha256(json.dumps(style, sort_keys=True).encode()).hexdigest(),
            "initial_state": trial["initial_state"],
        },
        "training_admission": False,
    }
    (sample / "meta.json").write_text(json.dumps(meta))
    manifest = tmp_path / "admission.json"
    payload = {
        "schema": "trueskate-ai-synthetic-pretraining-v1",
        "source": "open_skate_synthetic",
        "admission_scope": "synthetic_pretraining_pilot", "partition": "train",
        "samples": [{"path": "trial-1", "meta_sha256": _sha256(sample / "meta.json"),
                     "video_sha256": _sha256(video)}],
    }
    manifest.write_text(json.dumps(payload))
    return root, sample, manifest


def test_explicit_synthetic_manifest_returns_model1_batch_without_real_admission(tmp_path):
    root, _sample_dir, manifest = _sample(tmp_path)
    assert len(BasicLinearClipDataset(root)) == 0
    dataset = SyntheticLinearClipDataset(root, manifest=manifest, sequence_length=4,
                                         image_height=64, image_width=32)
    batch = dataset[0]
    assert set(batch) == {"frames", "target", "trajectory_xy", "trajectory_mask"}
    assert batch["frames"].shape == (4, 3, 64, 32)
    assert batch["target"].tolist() == pytest.approx([0.3, 0.4, 0.65, 0.45, 0.4])
    assert batch["trajectory_mask"].tolist() == [False, True, True, False]


def test_synthetic_admission_rejects_fake_calibration_and_changed_content(tmp_path):
    root, sample, manifest = _sample(tmp_path)
    meta_path = sample / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["tap_calibration"] = {"accepted": True}
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="content hash changed"):
        SyntheticLinearClipDataset(root, manifest=manifest)
    payload = json.loads(manifest.read_text())
    payload["samples"][0]["meta_sha256"] = _sha256(meta_path)
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="explicitly labelled synthetic"):
        SyntheticLinearClipDataset(root, manifest=manifest)


def test_synthetic_admission_rejects_unverified_or_contact_background(tmp_path):
    root, sample, manifest = _sample(tmp_path)
    meta_path = sample / "meta.json"
    meta = json.loads(meta_path.read_text())
    trial_path = root / meta["provenance"]["background_trial_path"]
    trial = json.loads(trial_path.read_text())
    trial["command"]["contacts"] = [{"finger_id": "unexpected"}]
    trial_path.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="background evidence hash changed"):
        SyntheticLinearClipDataset(root, manifest=manifest)
    meta["provenance"]["background_trial_sha256"] = _sha256(trial_path)
    meta_path.write_text(json.dumps(meta))
    payload = json.loads(manifest.read_text())
    payload["samples"][0]["meta_sha256"] = _sha256(meta_path)
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="no-contact"):
        SyntheticLinearClipDataset(root, manifest=manifest)


def test_synthetic_admission_checks_copied_media_and_source_frame_times(tmp_path):
    root, sample, manifest = _sample(tmp_path)
    trial_path = root / json.loads((sample / "meta.json").read_text())["provenance"]["background_trial_path"]
    trial = json.loads(trial_path.read_text())
    (root / trial["capture"]["native_video_path"]).write_bytes(b"changed native video")
    with pytest.raises(ValueError, match="background evidence hash changed"):
        SyntheticLinearClipDataset(root, manifest=manifest)

    root, sample, manifest = _sample(tmp_path / "fresh")
    meta_path = sample / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["frame_times"][2] += 0.02
    meta_path.write_text(json.dumps(meta))
    admission = json.loads(manifest.read_text())
    admission["samples"][0]["meta_sha256"] = _sha256(meta_path)
    manifest.write_text(json.dumps(admission))
    with pytest.raises(ValueError, match="differ from verified background"):
        SyntheticLinearClipDataset(root, manifest=manifest)


def test_synthetic_admission_rejects_relabelled_active_source(tmp_path):
    root, sample, manifest = _sample(tmp_path)
    meta_path = sample / "meta.json"
    meta = json.loads(meta_path.read_text())
    trial_path = root / meta["provenance"]["background_trial_path"]
    trial = json.loads(trial_path.read_text())
    source_path = root / trial["capture"]["source_sample_path"]
    source = json.loads(source_path.read_text())
    source["gestures"].append({"gesture_distribution": "linear", "waypoints": [[.3, .4], [.6, .5]]})
    source_path.write_text(json.dumps(source))
    trial["capture"]["source_sample_sha256"] = _sha256(source_path)
    trial_path.write_text(json.dumps(trial))
    meta["provenance"]["background_trial_sha256"] = _sha256(trial_path)
    meta_path.write_text(json.dumps(meta))
    admission = json.loads(manifest.read_text())
    admission["samples"][0]["meta_sha256"] = _sha256(meta_path)
    manifest.write_text(json.dumps(admission))
    with pytest.raises(ValueError, match="omitted dispatched"):
        SyntheticLinearClipDataset(root, manifest=manifest)


def _rewrite_meta(sample, manifest, mutate):
    path = sample / "meta.json"
    meta = json.loads(path.read_text())
    mutate(meta)
    path.write_text(json.dumps(meta))
    admission = json.loads(manifest.read_text())
    admission["samples"][0]["meta_sha256"] = _sha256(path)
    manifest.write_text(json.dumps(admission))


def test_trace_only_admission_has_no_physics_or_camera_dependency(tmp_path):
    root, sample, manifest = _sample(tmp_path)
    provenance = json.loads((sample / "meta.json").read_text())["provenance"]
    assert "camera_calibration_sha256" not in provenance
    assert len(SyntheticLinearClipDataset(root, manifest=manifest)) == 1
    _rewrite_meta(sample, manifest, lambda meta: meta.update(synthetic_arm="full_synthetic"))
    with pytest.raises(ValueError, match="full simulation provenance"):
        SyntheticLinearClipDataset(root, manifest=manifest)


def test_synthetic_admission_rejects_hidden_trace_time_shift(tmp_path):
    root, sample, manifest = _sample(tmp_path)
    def shift(meta):
        style = meta["provenance"]["trace_style"]
        style["latency_s"] = .1
        meta["provenance"]["trace_style_sha256"] = hashlib.sha256(
            json.dumps(style, sort_keys=True).encode()).hexdigest()
    _rewrite_meta(sample, manifest, shift)
    with pytest.raises(ValueError, match="shifts visible-onset"):
        SyntheticLinearClipDataset(root, manifest=manifest)


def test_corpus_manifest_can_preserve_independent_background_evidence_roots(tmp_path):
    root, _, manifest = _sample(tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    shutil.move(root, corpus / "source-0001")
    payload = json.loads(manifest.read_text())
    entry = payload["samples"][0]
    entry.update(path="source-0001/" + entry["path"], evidence_root="source-0001")
    manifest.write_text(json.dumps(payload))
    assert len(SyntheticLinearClipDataset(corpus, manifest=manifest)) == 1
    entry["evidence_root"] = ".."
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="evidence root must stay inside"):
        SyntheticLinearClipDataset(corpus, manifest=manifest)
