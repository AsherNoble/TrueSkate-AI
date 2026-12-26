"""Explicit pilot-pretraining admission for Open Skate synthetic linear clips.

The real ``BasicLinearClipDataset`` keeps its XR timing and calibration gate.
This loader has a separate manifest and can only be used for a synthetic
*training* arm; it never supplies validation, test, or device-touch evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from trueskate_ai.data.gesture_sampling import (
    BASIC_LINEAR_MAX_ABS_SLOPE, BASIC_LINEAR_MAX_S, BASIC_LINEAR_MIN_DX,
    BASIC_LINEAR_MIN_S,
)
from trueskate_ai.data.clip_frames import _decode_frames
from trueskate_ai.model1.linear.dataset import BasicLinearClipDataset
from trueskate_ai.data.workshop_attempt_convert import load_no_touch_attempt_evidence

MANIFEST_SCHEMA = "trueskate-ai-synthetic-pretraining-v1"
SAMPLE_SCHEMA = "open-skate-model1-synthetic-v1"
ARMS = frozenset({"trace_synthetic", "full_synthetic"})
BACKGROUND_SCHEMA = "workshop-trial-v1"
BACKGROUND_EVIDENCE = (
    ("video_path", "sha256"),
    ("native_video_path", "native_sha256"),
    ("timing_evidence_path", "timing_evidence_sha256"),
    ("source_sample_path", "source_sample_sha256"),
)
TIMING_METHODS = frozenset({
    "wda-submitted-two-centre-controls-v2",
    "wda-submitted-multi-centre-controls-v1",
})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value))


def _resolve_evidence(root: Path, relative: str, expected_sha256: str) -> Path:
    if (not isinstance(relative, str) or not relative or Path(relative).is_absolute() or
            ".." in Path(relative).parts or
            not _is_sha256(expected_sha256)):
        raise ValueError("background evidence needs a relative path and lowercase SHA-256")
    original = root / relative
    if original.is_symlink():
        raise ValueError(f"background evidence symlink is forbidden: {relative}")
    path = original.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"background evidence escapes synthetic root or is not a file: {relative}")
    if _sha256(path) != expected_sha256:
        raise ValueError(f"background evidence hash changed: {relative}")
    return path


def _background_trial(root: Path, provenance: dict) -> dict:
    trial_path = _resolve_evidence(
        root, provenance.get("background_trial_path"),
        provenance.get("background_trial_sha256"),
    )
    trial = json.loads(trial_path.read_text())
    if (not isinstance(trial, dict) or trial.get("schema") != BACKGROUND_SCHEMA or
            trial.get("split") != "train" or trial.get("device") != "iPhone_XR2" or
            trial.get("park") != "The Workshop" or
            trial.get("device_logical_size") != [414, 896] or
            trial.get("video_size") not in ([828, 1792], None) or
            not isinstance(trial.get("trial_id"), str) or not trial["trial_id"] or
            not isinstance(trial.get("session_id"), str) or not trial["session_id"] or
            not isinstance(trial.get("command"), dict) or
            trial["command"].get("kind") != "known_submitted" or
            trial["command"].get("contacts") != [] or
            not isinstance(trial.get("quality"), dict) or
            trial["quality"].get("accepted") is not True or
            trial["quality"].get("training_admission") is not False or
            not isinstance(trial.get("capture"), dict)):
        raise ValueError("synthetic background must be an accepted no-contact XR2 train trial")
    capture = trial["capture"]
    calibration = capture.get("calibration")
    if (not isinstance(calibration, dict) or calibration.get("accepted") is not True or
            calibration.get("method") not in TIMING_METHODS):
        raise ValueError("background trial lacks accepted XR2 timing calibration")
    pts, times = capture.get("frame_pts_s"), capture.get("frame_times_s")
    if (not isinstance(pts, list) or not isinstance(times, list) or
            len(pts) != len(times) or len(pts) < 2 or
            not all(isinstance(t, (int, float)) and not isinstance(t, bool) and
                    math.isfinite(t) for t in pts + times) or
            pts[0] < 0 or
            any(b <= a for a, b in zip(pts, pts[1:])) or
            any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("background trial lacks exact native and relative frame times")
    onset = calibration.get("visible_onset_pts_s")
    if (not isinstance(onset, (int, float)) or isinstance(onset, bool) or
            not math.isfinite(onset) or onset < 0 or
            any(abs((native - relative) - onset) > 0.00025
                for native, relative in zip(pts, times))):
        raise ValueError("background trial native PTS do not match calibrated visible onset")
    for path_key, hash_key in BACKGROUND_EVIDENCE:
        _resolve_evidence(root, capture.get(path_key), capture.get(hash_key))
    source_manifest_path = _resolve_evidence(
        root, capture["source_sample_path"], capture["source_sample_sha256"])
    relative_root = capture.get("source_evidence_root", ".")
    if (not isinstance(relative_root, str) or Path(relative_root).is_absolute() or
            ".." in Path(relative_root).parts):
        raise ValueError("raw no-touch evidence root escapes synthetic root")
    evidence_root = (root / relative_root).resolve(strict=True)
    if not evidence_root.is_relative_to(root):
        raise ValueError("raw no-touch evidence root escapes synthetic root")
    source_manifest, _, _, _ = load_no_touch_attempt_evidence(
        source_manifest_path, root=evidence_root)
    for filename, key in (("wda-timing.json", "timing_evidence_sha256"),
                           ("execution.json", "execution_sha256"),
                           ("planned.json", "planned_sha256")):
        if key in capture and capture[key] != source_manifest["evidence"][filename]["sha256"]:
            raise ValueError("background and no-touch audit reference different raw evidence")
    gestures = source_manifest.get("gestures") if isinstance(source_manifest, dict) else None
    observation = source_manifest.get("no_touch_observation") if isinstance(source_manifest, dict) else None
    if (not isinstance(source_manifest, dict) or
            source_manifest.get("device") != "iPhone_XR2" or
            source_manifest.get("park") != "The Workshop" or
            not isinstance(gestures, list) or
            any(not isinstance(event, dict) or not (
                event.get("calibration_control") is True or
                event.get("kind") == "reset")
                for event in gestures)):
        raise ValueError("no-touch background source manifest contains unqualified payload actions")
    window = observation.get("window_pts_s") if isinstance(observation, dict) else None
    if (not isinstance(observation, dict) or
            observation.get("accepted") is not True or
            observation.get("sample_command_dispatched") is not False or
            not isinstance(observation.get("method"), str) or not observation["method"] or
            not isinstance(observation.get("reviewer"), str) or not observation["reviewer"] or
            not isinstance(window, list) or len(window) != 2 or
            not all(isinstance(v, (int, float)) and not isinstance(v, bool) and
                    math.isfinite(v) for v in window) or
            window[0] > pts[0] or window[1] < pts[-1]):
        raise ValueError("no-touch background lacks reviewed zero-dispatch source observation")
    return trial


def _validate_provenance(root: Path, provenance: object, *, arm: str) -> dict:
    if (not isinstance(provenance, dict) or
            not isinstance(provenance.get("open_skate_sha"), str) or
            len(provenance["open_skate_sha"]) != 40 or
            any(c not in "0123456789abcdef" for c in provenance["open_skate_sha"]) or
            provenance.get("label_clock") != "visible_touch_onset_relative_seconds"):
        raise ValueError("synthetic provenance lacks source revision or visible-onset clock")
    style = provenance.get("trace_style")
    if (not isinstance(style, dict) or set(style) != {
            "color_rgb", "radius_px_at_828", "fade_s", "latency_s", "opacity"} or
            style.get("latency_s") != 0 or
            not _is_sha256(provenance.get("trace_style_sha256")) or
            hashlib.sha256(json.dumps(style, sort_keys=True).encode()).hexdigest()
            != provenance["trace_style_sha256"]):
        raise ValueError("synthetic trace style is unverified or shifts visible-onset labels")
    for key in ("radius_px_at_828", "fade_s", "opacity", "latency_s"):
        value = style[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("invalid synthetic trace style")
    color = style["color_rgb"]
    if (style["radius_px_at_828"] <= 0 or style["fade_s"] <= 0 or
            not 0 <= style["opacity"] <= 1 or not isinstance(color, list) or len(color) != 3 or
            any(not isinstance(c, (int, float)) or isinstance(c, bool) or
                not math.isfinite(c) or not 0 <= c <= 255 for c in color)):
        raise ValueError("invalid synthetic trace style")
    if arm == "trace_synthetic":
        if provenance.get("background_rendering") != "recorded_ios":
            raise ValueError("trace-only provenance must name its recorded iOS background")
    elif (provenance.get("background_rendering") != "open_skate_physics" or
            not _is_sha256(provenance.get("camera_calibration_sha256")) or
            not _is_sha256(provenance.get("scene_survey_sha256")) or
            not _is_sha256(provenance.get("physics_and_camera_params_sha256")) or
            not isinstance(provenance.get("scene_survey_id"), str) or
            not provenance["scene_survey_id"] or
            not isinstance(provenance.get("scene_source_hashes"), list) or
            not provenance["scene_source_hashes"] or
            not all(_is_sha256(h) for h in provenance["scene_source_hashes"])):
        raise ValueError("full simulation provenance lacks scene, camera or physics identity")
    trial = _background_trial(root, provenance)
    original = _resolve_evidence(root, provenance.get("original_background_trial_path"),
                                 provenance.get("original_background_trial_sha256"))
    original_trial = json.loads(original.read_text())
    def identity(record):
        record = json.loads(json.dumps(record))
        capture = record.get("capture", {})
        for key in list(capture):
            if key.endswith("_path") or key == "source_evidence_root":
                del capture[key]
        return record
    if identity(original_trial) != identity(trial):
        raise ValueError("copied background identity differs from its original trial record")
    if provenance.get("initial_state") != trial.get("initial_state"):
        raise ValueError("synthetic initial state differs from verified background")
    return trial


def _validate_sample(sample: Path, *, root: Path, meta_sha256: str,
                     video_sha256: str) -> dict:
    meta_path, video_path = sample / "meta.json", sample / "frames.mp4"
    if any(path.is_symlink() or not path.is_file() for path in (meta_path, video_path)):
        raise ValueError(f"synthetic sample needs regular meta.json and frames.mp4: {sample}")
    if _sha256(meta_path) != meta_sha256 or _sha256(video_path) != video_sha256:
        raise ValueError(f"synthetic sample content hash changed: {sample}")
    meta = json.loads(meta_path.read_text())
    if (meta.get("schema") != SAMPLE_SCHEMA or
            meta.get("source") != "open_skate_synthetic" or
            meta.get("synthetic_arm") not in ARMS or
            meta.get("training_admission") is not False or
            "tap_calibration" in meta or
            meta.get("gesture_distribution") != "linear" or
            meta.get("frames_format") != "mp4"):
        raise ValueError(f"sample is not an explicitly labelled synthetic linear clip: {sample}")
    trial = _validate_provenance(root, meta.get("provenance"), arm=meta["synthetic_arm"])
    points, times = meta.get("waypoints"), meta.get("frame_times")
    if not isinstance(points, list) or len(points) != 2:
        raise ValueError(f"synthetic command must have two waypoints: {sample}")
    try:
        (x0, y0), (x1, y1) = ([float(v) for v in point] for point in points)
        duration, easing = float(meta["duration"]), float(meta["easing_power"])
        times = [float(t) for t in times]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid synthetic command or frame times: {sample}") from exc
    if (not all(math.isfinite(v) and 0 <= v <= 1 for v in (x0, y0, x1, y1)) or
            not math.isfinite(duration) or not BASIC_LINEAR_MIN_S <= duration <= BASIC_LINEAR_MAX_S or
            not math.isfinite(easing) or abs(easing - 1.0) > 1e-6 or
            abs(x1 - x0) < BASIC_LINEAR_MIN_DX or
            abs((y1 - y0) / (x1 - x0)) > BASIC_LINEAR_MAX_ABS_SLOPE + 1e-6):
        raise ValueError(f"synthetic command is outside strict linear target range: {sample}")
    if (not times or meta.get("n_frames") != len(times) or
            not all(math.isfinite(t) for t in times) or
            any(right <= left for left, right in zip(times, times[1:]))):
        raise ValueError(f"synthetic frame times must be exact and increasing: {sample}")
    if (times[0] >= 0 or times[-1] <= duration or
            sum(0 <= t <= duration for t in times) < 2):
        raise ValueError(f"synthetic frames must span lead-in, the full stroke, and lift-off: {sample}")
    source_times = trial["capture"].get("frame_times_s")
    if (not isinstance(source_times, list) or len(source_times) != len(times) or
            any(abs(float(source) - derived) > 1e-9
                for source, derived in zip(source_times, times))):
        raise ValueError(f"synthetic frame times differ from verified background: {sample}")
    return trial


class SyntheticLinearClipDataset(BasicLinearClipDataset):
    """Same batch contract as Model 1 linear, with disjoint source admission."""

    def __init__(self, root: str | Path, *, manifest: str | Path,
                 sequence_length: int = 32, image_height: int = 288,
                 image_width: int = 128, cache_frames: bool = False,
                 knots: int = 2, decode_mode: str = "sequential") -> None:
        if sequence_length < 1 or image_height < 1 or image_width < 1 or knots < 2:
            raise ValueError("invalid synthetic clip dimensions or knot count")
        if decode_mode != "sequential":
            raise ValueError("synthetic clips require sequential decode to preserve frame order")
        self.root = Path(root).resolve(strict=True)
        manifest_path = Path(manifest).resolve(strict=True)
        payload = json.loads(manifest_path.read_text())
        if (not isinstance(payload, dict) or payload.get("schema") != MANIFEST_SCHEMA or
                payload.get("admission_scope") != "synthetic_pretraining_pilot" or
                payload.get("partition") != "train" or
                payload.get("source") != "open_skate_synthetic"):
            raise ValueError("manifest must explicitly admit synthetic pilot pretraining only")
        entries = payload.get("samples")
        if not isinstance(entries, list) or not entries:
            raise ValueError("synthetic pilot manifest must name samples")
        paths = []
        backgrounds = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("invalid synthetic manifest entry")
            relative = entry.get("path")
            if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
                raise ValueError("synthetic manifest paths must be relative")
            sample = (self.root / relative).resolve(strict=True)
            if not sample.is_relative_to(self.root) or not sample.is_dir() or sample in paths:
                raise ValueError("synthetic manifest has escaping or duplicate sample path")
            local = entry.get("evidence_root", ".")
            if (not isinstance(local, str) or Path(local).is_absolute() or ".." in Path(local).parts):
                raise ValueError("synthetic evidence root must stay inside corpus")
            evidence_root = (self.root / local).resolve(strict=True)
            if not evidence_root.is_relative_to(self.root) or not sample.is_relative_to(evidence_root):
                raise ValueError("synthetic sample or evidence root escapes corpus")
            backgrounds.append(_validate_sample(sample, root=evidence_root,
                                                meta_sha256=entry.get("meta_sha256"),
                                                video_sha256=entry.get("video_sha256")))
            paths.append(sample)
        self.sample_paths = tuple(paths)
        self.background_trials = tuple(backgrounds)
        self.stats = {"accepted_synthetic_pilot": len(paths)}
        self.manifest_fingerprint = "sha256:" + _sha256(manifest_path)
        self.sequence_length = sequence_length
        self.image_height = image_height
        self.image_width = image_width
        self.cache_frames = cache_frames
        self.knots = knots
        self.decode_mode = decode_mode
        self._frame_cache = {}
        self._verified_frame_counts: set[Path] = set()
        self.segment_keys = tuple(f"synthetic:{path.relative_to(self.root)}" for path in paths)
        self.command_keys = tuple(self._command_key(path) for path in paths)

    def __getitem__(self, index: int):
        sample = self.sample_paths[index]
        if sample not in self._verified_frame_counts:
            expected = self._meta(sample)["n_frames"]
            if len(_decode_frames(sample)) != expected:
                raise ValueError(f"synthetic video frame count disagrees with frame_times: {sample}")
            self._verified_frame_counts.add(sample)
        return super().__getitem__(index)
