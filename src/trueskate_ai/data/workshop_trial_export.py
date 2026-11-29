"""Bounded, offline export of accepted XR2 linear clips for Workshop transfer.

This reads existing aligned samples only. Top-level ``video_size`` describes
the native segment MOV; ``capture.sample_video_size`` describes the compact
``capture.video_path`` clip. WDA submission is a commanded touch timeline,
not a measurement of physical screen contact or a game outcome.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trueskate_ai.collection.wda_action_timing import validate_action_timing_report
from trueskate_ai.data.timing_screen import (
    MULTI_ANCHOR_METHOD, TWO_ANCHOR_METHOD, TimingScreen, passes,
    passes_corpus_screen_v1, segment_manifest_path,
)
from trueskate_ai.sim.timed_waypoints import TimedWaypoints

SCHEMA = "workshop-trial-v1"
MAX_TRIALS = 8
DEVICE = "iPhone_XR2"
PARK = "The Workshop"
LOGICAL_SIZE = [414, 896]
SOURCE_SCOPES = frozenset({"model1_strict_linear", "h1_known_command"})


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _probe_video(path: Path) -> tuple[list[float], list[int] | None]:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "frame=best_effort_timestamp_time:stream=width,height",
         "-of", "json", str(path)], capture_output=True, text=True,
    )
    if probe.returncode != 0:
        raise ValueError(f"ffprobe failed for {path}: {probe.stderr.strip()}")
    payload = json.loads(probe.stdout)
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"native MOV has no probeable video frame PTS: {path}")
    pts = [float(frame["best_effort_timestamp_time"]) for frame in frames]
    if not all(math.isfinite(value) for value in pts) or any(
        right <= left for left, right in zip(pts, pts[1:])
    ):
        raise ValueError(f"native MOV PTS are not strictly increasing: {path}")
    streams = payload.get("streams") or []
    size = ([int(streams[0]["width"]), int(streams[0]["height"])]
            if streams and "width" in streams[0] and "height" in streams[0] else None)
    return pts, size


def _native_pts(meta: dict[str, Any], source_pts: list[float]) -> list[float]:
    """Undo the aligner's 4-decimal rounding only when each PTS is unique."""
    relative = meta.get("frame_times")
    if not isinstance(relative, list) or len(relative) < 2:
        raise ValueError("aligned sample has no usable frame_times")
    onset = float(meta["gesture_video_time_s"])
    if not math.isfinite(onset):
        raise ValueError("invalid visible onset")
    selected = []
    previous = -math.inf
    for value in relative:
        rel = float(value)
        if not math.isfinite(rel):
            raise ValueError("invalid relative frame time")
        # The aligner independently rounds visible onset and each relative PTS
        # to 4 decimals. Their difference may therefore shift by 0.0001 s.
        matches = [pts for pts in source_pts if abs(round(pts - onset, 4) - rel) <= 0.000100001]
        if len(matches) != 1 or matches[0] <= previous:
            raise ValueError("sample frame time does not uniquely identify a native MOV PTS")
        previous = matches[0]
        selected.append(previous)
    return selected


def _source_file(parent: Path, name: Any) -> Path:
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError(f"invalid source file name: {name!r}")
    path = parent / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or symlinked source file: {path}")
    return path


@dataclass(frozen=True)
class _Prepared:
    record: dict[str, Any]
    meta: Path
    clip: Path
    mov: Path
    report: Path
    manifest: Path


def _prepare(source_root: Path, sample: Path, *, run_id: str,
             trueskate_sha: str, open_skate_sha: str,
             video_cache: dict[Path, tuple[list[float], list[int] | None]],
             source_scope: str = "model1_strict_linear") -> _Prepared:
    meta_path = _source_file(sample, "meta.json")
    meta = _read_object(meta_path)
    if meta.get("device") != DEVICE or meta.get("park") != PARK:
        raise ValueError(f"sample is not XR2 Workshop: {sample}")
    if [meta.get("device_logical_w"), meta.get("device_logical_h")] != LOGICAL_SIZE:
        raise ValueError(f"sample has wrong XR2 logical size: {sample}")
    if any((sample / marker).exists() for marker in (".menu", ".editor", ".trace_mismatch")):
        raise ValueError("source sample has gameplay or trace contamination marker")
    if source_scope == "model1_strict_linear":
        from trueskate_ai.model1.linear.dataset import _valid_meta
        reason = _valid_meta(sample, meta)
        if reason is not None:
            raise ValueError(f"sample fails strict linear admission: {sample} ({reason})")
    elif source_scope == "h1_known_command":
        if meta.get("gesture_distribution") == "no_touch":
            raise ValueError("existing aligner has no qualified no-touch sample path")
        if (meta.get("gesture_distribution") not in {"linear", "flick"} or
                meta.get("spin_active") or meta.get("use_spin") or
                not isinstance(meta.get("waypoints"), list) or len(meta["waypoints"]) != 2 or
                not isinstance(meta.get("duration"), (int, float)) or
                not 0.05 <= float(meta["duration"]) <= 1.20 or
                not isinstance(meta.get("easing_power"), (int, float)) or
                not math.isclose(float(meta["easing_power"]), 1.0, rel_tol=0, abs_tol=1e-6)):
            raise ValueError("H1 source needs an instrumented, two-point constant-speed, single contact")
        # Check the actual 414x896 quantized path against protected controls.
        TimedWaypoints(tuple(tuple(point) for point in meta["waypoints"]),
                       (0, max(1, int(float(meta["duration"]) * 1000)))).payload(*LOGICAL_SIZE)
    else:
        raise ValueError("unknown export source scope")
    if meta.get("frames_format") != "mp4" or meta.get("capture_offset_source") not in {
        "wda_submitted_two_anchor", "wda_submitted_multi_anchor",
    }:
        raise ValueError("sample lacks exact-frame WDA-aligned compact video")
    if meta.get("n_frames") != len(meta["frame_times"]):
        raise ValueError("aligned sample frame count disagrees with its timeline")
    clip = _source_file(sample, "frames.mp4")
    compact_pts, compact_size = _probe_video(clip)
    if len(compact_pts) != meta["n_frames"]:
        raise ValueError("compact video decodes a different number of frames than its timeline")
    manifest_path = segment_manifest_path(sample, meta)
    if (not manifest_path.is_relative_to(source_root) or
            manifest_path.is_symlink() or not manifest_path.is_file()):
        raise ValueError(f"missing segment manifest: {manifest_path}")
    manifest = _read_object(manifest_path)
    if manifest.get("device") != DEVICE or manifest.get("park") != PARK:
        raise ValueError("segment manifest provenance disagrees with sample")
    if manifest.get("segment_index") != meta.get("segment_index"):
        raise ValueError("segment index disagrees with sample")
    if [manifest.get("device_logical_w"), manifest.get("device_logical_h")] != LOGICAL_SIZE:
        raise ValueError("segment manifest logical size disagrees with sample")
    marker = _source_file(manifest_path.parent, manifest_path.stem + ".aligned")
    if not marker.is_file():
        raise ValueError("segment was not marked aligned")
    calibration = meta["tap_calibration"]
    if calibration.get("method") == TWO_ANCHOR_METHOD:
        if not passes_corpus_screen_v1(meta, manifest):
            raise ValueError("sample fails frozen corpus-screen-v1 timing gate")
    elif calibration.get("method") == MULTI_ANCHOR_METHOD:
        if not passes(meta, TimingScreen(rate_threshold=0.0008, max_error_frames=1)):
            raise ValueError("multi-anchor sample lies outside supported timing interval")
    else:
        raise ValueError("unsupported calibration method")
    if manifest.get("timing_alignment") != meta["capture_offset_source"]:
        raise ValueError("segment timing method disagrees with sample")

    matching = [event for event in manifest.get("gestures", [])
                if event.get("gesture_index") == meta.get("gesture_index")]
    if len(matching) != 1 or matching[0].get("calibration_control"):
        raise ValueError("no unique payload event in segment manifest")
    event = matching[0]
    for key in ("park", "gesture_distribution", "waypoints", "duration", "easing_power", "wda_action_sequence"):
        if event.get(key) != meta.get(key):
            raise ValueError(f"segment command disagrees with sample: {key}")
    report_path = _source_file(manifest_path.parent, manifest.get("wda_action_timing_report"))
    report = _read_object(report_path)
    records = validate_action_timing_report(
        report, expected_revision=str(manifest["wda_timing_revision"]),
        expected_count=int(manifest["wda_action_count"]),
    )
    sequence = meta.get("wda_action_sequence")
    if not isinstance(sequence, int) or not 0 <= sequence < len(records):
        raise ValueError("invalid WDA sequence")
    submitted = records[sequence]["submitted_to_ios"]
    for key, meta_key in (("monotonic_s", "wda_submitted_monotonic_s"),
                          ("epoch_s", "wda_submitted_epoch_s")):
        if not math.isclose(float(submitted[key]), float(meta[meta_key]), rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"WDA {key} disagrees with sample")

    mov = _source_file(manifest_path.parent, manifest.get("mov"))
    if mov not in video_cache:
        video_cache[mov] = _probe_video(mov)
    source_pts, video_size = video_cache[mov]
    if video_size != [828, 1792]:
        raise ValueError(f"unexpected native XR2 video size: {video_size}")
    pts = _native_pts(meta, source_pts)
    visible_onset_pts_s = float(meta["gesture_video_time_s"])
    if any(abs((pts_value - relative) - visible_onset_pts_s) > 0.00025
           for pts_value, relative in zip(pts, meta["frame_times"])):
        raise ValueError("native PTS and aligned timeline disagree with visible onset")
    meta_sha, clip_sha, mov_sha = _sha256(meta_path), _sha256(clip), _sha256(mov)
    report_sha, manifest_sha = _sha256(report_path), _sha256(manifest_path)
    sample_relative = sample.relative_to(source_root).as_posix()
    identity = hashlib.sha256(
        f"{sample_relative}\0{meta_sha}\0{clip_sha}\0{mov_sha}".encode()
    ).hexdigest()[:24]
    waypoints = [[float(x), float(y)] for x, y in meta["waypoints"]]
    # curved_drag passes int(duration*1000) to WDA and divides it across
    # segments; strict linear admission has exactly one segment.
    duration_s = max(1, int(float(meta["duration"]) * 1000)) / 1000
    points = [{"t_s": 0.0, "x": waypoints[0][0], "y": waypoints[0][1], "down": True},
              {"t_s": duration_s, "x": waypoints[1][0], "y": waypoints[1][1], "down": True},
              {"t_s": duration_s, "x": waypoints[1][0], "y": waypoints[1][1], "down": False}]
    record = {
        "schema": SCHEMA, "trial_id": identity, "run_id": run_id,
        "session_id": str(meta["session"]), "split": "pilot", "device": DEVICE,
        "park": PARK, "device_logical_size": LOGICAL_SIZE, "video_size": video_size,
        "settings": {}, "board": {},
        "command": {
            "kind": "known_submitted", "executor": "appium_wda_w3c_curved_drag",
            "contacts": [{"finger_id": "finger_0", "points": points}],
            "source_waypoints_norm": waypoints,
            "source_duration_s": float(meta["duration"]),
            "source_easing_power": float(meta["easing_power"]),
            "wda_action_sequence": sequence,
        },
        "capture": {
            "video_path": f"samples/{identity}/frames.mp4", "sha256": clip_sha,
            "sample_video_size": compact_size,
            "frame_pts_s": pts, "frame_times_s": [float(v) for v in meta["frame_times"]],
            "timing_evidence_path": f"evidence/{report_sha}.wda-action-timings.json",
            "timing_evidence_sha256": report_sha,
            "calibration": {**calibration, "visible_onset_pts_s": visible_onset_pts_s},
            "source_sample_path": f"evidence/{manifest_sha}.segment.json",
            "source_sample_sha256": manifest_sha,
            # Preserve the source metadata as evidence, but never create a
            # meta.json beside frames.mp4: corpus discovery would admit it.
            "source_meta_path": f"evidence/{meta_sha}.source-meta.json",
            "source_meta_sha256": meta_sha,
            "source_mov_path": f"evidence/{mov_sha}.mov", "source_mov_sha256": mov_sha,
            "native_video_path": f"evidence/{mov_sha}.mov", "native_sha256": mov_sha,
            "source_manifest_path": f"evidence/{manifest_sha}.segment.json",
            "wda_submitted_monotonic_s": float(submitted["monotonic_s"]),
            "wda_submitted_epoch_s": float(submitted["epoch_s"]),
            "gesture_video_time_s": float(meta["gesture_video_time_s"]),
        },
        "initial_state": {},
        "quality": {"accepted": True, "reasons": [], "training_admission": False},
        "provenance": {"trueskate_ai_sha": trueskate_sha,
                       "open_skate_sha": open_skate_sha,
                       "source_corpus_sample": sample_relative},
    }
    if source_scope == "h1_known_command":
        record["provenance"]["source_scope"] = source_scope
    return _Prepared(record, meta_path, clip, mov, report_path, manifest_path)


def export_trials(*, source_root: Path, samples: list[str], output: Path,
                  run_id: str, open_skate_sha: str, trueskate_sha: str,
                  source_scope: str = "model1_strict_linear") -> list[dict[str, Any]]:
    """Export an explicit small list; fail before writing if any trial is unqualified."""
    if not 1 <= len(samples) <= MAX_TRIALS or len(set(samples)) != len(samples):
        raise ValueError(f"supply 1-{MAX_TRIALS} distinct sample paths")
    if not run_id or not open_skate_sha or not trueskate_sha:
        raise ValueError("run_id and both repository SHAs are required")
    if source_scope not in SOURCE_SCOPES:
        raise ValueError("unsupported export source scope")
    source_root = source_root.resolve(strict=True)
    output = output.absolute()
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    cache: dict[Path, tuple[list[float], list[int] | None]] = {}
    prepared = []
    for relative in samples:
        if Path(relative).is_absolute():
            raise ValueError("sample paths must be relative to source root")
        sample = (source_root / relative).resolve(strict=True)
        if not sample.is_dir() or not sample.is_relative_to(source_root):
            raise ValueError(f"sample escapes source root: {relative}")
        prepared.append(_prepare(source_root, sample, run_id=run_id,
                                 trueskate_sha=trueskate_sha,
                                 open_skate_sha=open_skate_sha, video_cache=cache,
                                 source_scope=source_scope))
    trial_ids = [item.record["trial_id"] for item in prepared]
    if len(trial_ids) != len(set(trial_ids)):
        raise ValueError("duplicate trial identity")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".workshop-trials-", dir=output.parent))
    try:
        for item in prepared:
            capture = item.record["capture"]
            for source, key in ((item.meta, "source_meta_path"),
                                (item.clip, "video_path"), (item.mov, "source_mov_path"),
                                (item.report, "timing_evidence_path"),
                                (item.manifest, "source_manifest_path")):
                target = stage / capture[key]
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                expected = (capture["source_meta_sha256"] if key == "source_meta_path" else
                            capture["sha256"] if key == "video_path" else
                            capture["source_mov_sha256"] if key == "source_mov_path" else
                            Path(capture[key]).name.split(".", 1)[0])
                if _sha256(target) != expected:
                    raise ValueError(f"copied evidence hash mismatch: {target}")
            trial_path = stage / "trials" / (item.record["trial_id"] + ".json")
            trial_path.parent.mkdir(parents=True, exist_ok=True)
            trial_path.write_text(json.dumps(item.record, indent=2, sort_keys=True) + "\n")
        (stage / "index.json").write_text(json.dumps({
            "schema": SCHEMA, "run_id": run_id, "split": "pilot",
            "trials": [f"trials/{trial_id}.json" for trial_id in trial_ids],
            "training_admission": False,
        }, indent=2, sort_keys=True) + "\n")
        os.replace(stage, output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return [item.record for item in prepared]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--sample", required=True, action="append",
                        help="Explicit sample directory relative to source root; at most 8")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--open-skate-sha", required=True)
    parser.add_argument("--source-scope", choices=sorted(SOURCE_SCOPES),
                        default="model1_strict_linear")
    args = parser.parse_args()
    trueskate_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    records = export_trials(
        source_root=args.source_root, samples=args.sample, output=args.output,
        run_id=args.run_id, open_skate_sha=args.open_skate_sha,
        trueskate_sha=trueskate_sha, source_scope=args.source_scope,
    )
    print(json.dumps({"output": str(args.output.absolute()), "trials": len(records),
                      "training_admission": False}))


if __name__ == "__main__":
    main()
