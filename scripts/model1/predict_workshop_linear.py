"""Offline, evidence-checked Model 1 linear predictions for one frozen partition.

Rows describe submitted two-point commands, never measured physical contacts.
Validation is the default; prospective test needs an explicit partition flag.
This producer neither trains nor selects a checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from trueskate_ai.data.cohort_manifest import manifest_entries, read_manifest  # noqa: E402
from trueskate_ai.data.workshop_attempt_convert import load_no_touch_attempt_evidence  # noqa: E402
from trueskate_ai.model1.linear.regressor import BasicLinearRegressor  # noqa: E402
from trueskate_ai.model1.linear.dataset import BasicLinearClipDataset  # noqa: E402

SCHEMA = "workshop-model1-linear-predictions-v1"
ARMS = ("real_only", "real_only_compute_matched", "trace_synthetic")
EVIDENCE = (("video_path", "sha256"), ("native_video_path", "native_sha256"),
            ("timing_evidence_path", "timing_evidence_sha256"),
            ("source_sample_path", "source_sample_sha256"),
            ("execution_path", "execution_sha256"), ("planned_path", "planned_sha256"),
            ("source_meta_path", "source_meta_sha256"))
TARGET = ["x0", "y0", "x1", "y1", "duration_s"]


def _canonical(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute() or ".." in Path(value).parts:
        raise ValueError(f"invalid export-relative path: {value!r}")
    unresolved = root / value
    if unresolved.is_symlink() or any(part.is_symlink() for part in unresolved.parents if part != root):
        raise ValueError(f"symlinked evidence path: {value}")
    path = unresolved.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"evidence escapes export root or is not a regular file: {value}")
    return path


def _command_sha(command: dict) -> str:
    contacts = []
    for contact in command["contacts"]:
        contacts.append(tuple((int(round(float(p["t_s"]) * 1000)),
                               round(float(p["x"]), 6), round(float(p["y"]), 6),
                               bool(p["down"])) for p in contact["points"]))
    return hashlib.sha256(json.dumps(sorted(contacts), separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _inventory(manifest_path: Path, export_root: Path) -> tuple[dict, dict[str, dict]]:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "workshop-split-manifest-v1" or _canonical(
            {k: v for k, v in manifest.items() if k != "sha256"}) != manifest.get("sha256"):
        raise ValueError("split manifest seal is invalid")
    evaluation = manifest.get("evaluation", {})
    if evaluation.get("kind") != "model1_linear" or set(evaluation.get("scales", {})) != {
            "endpoint_xy", "duration_s"} or evaluation.get("candidate") != "trace_synthetic" or (
            type(evaluation.get("seed")) is not int):
        raise ValueError("expected a sealed trace synthetic Model 1 linear evaluation")
    entries = manifest.get("trials")
    if not isinstance(entries, list) or not entries or len({e["trial_id"] for e in entries}) != len(entries):
        raise ValueError("split manifest inventory is invalid")
    index = json.loads(_file(export_root, "index.json").read_text())
    paths = index.get("trials")
    if index.get("schema") != "workshop-trial-v1" or not isinstance(paths, list) or len(paths) != len(entries):
        raise ValueError("export index and split inventory differ")
    trials: dict[str, dict] = {}
    for relative in paths:
        trial = json.loads(_file(export_root, relative).read_text())
        tid = trial.get("trial_id")
        if not isinstance(tid, str) or tid in trials:
            raise ValueError("duplicate or invalid exported trial ID")
        trials[tid] = trial
    if set(trials) != {e["trial_id"] for e in entries}:
        raise ValueError("export index does not contain the exact sealed trial inventory")
    for entry in entries:
        trial = trials[entry["trial_id"]]
        capture = trial["capture"]
        if (entry.get("trial_sha256") != _canonical(trial) or
                any(entry.get(k) != trial.get(k) for k in
                    ("run_id", "session_id", "split", "action_class", "parameter_cell")) or
                entry.get("accepted") is not trial["quality"]["accepted"] or
                entry.get("has_contacts") is not bool(trial["command"]["contacts"]) or
                entry.get("command_sha256") != _command_sha(trial["command"])):
            raise ValueError(f"trial {entry['trial_id']} differs from sealed inventory")
        expected_hashes = {hash_key: capture.get(hash_key) for _, hash_key in EVIDENCE[:4]}
        if entry.get("source_hashes") != expected_hashes:
            raise ValueError("trial source hashes differ from manifest")
        for path_key, hash_key in EVIDENCE:
            path, digest = capture.get(path_key), capture.get(hash_key)
            if (path is None) != (digest is None) or (path is None and
                    trial["quality"]["accepted"] and (path_key, hash_key) in EVIDENCE[:4]):
                raise ValueError(f"missing trial evidence {path_key}")
            if path is not None and _sha(_file(export_root, path)) != digest:
                raise ValueError(f"changed trial evidence {path_key}")
        if capture.get("source_sample_path"):
            segment = json.loads(_file(export_root, capture["source_sample_path"]).read_text())
            evidence_root = export_root
            if capture.get("source_evidence_root"):
                evidence_root = (export_root / capture["source_evidence_root"]).resolve(strict=True)
                if not evidence_root.is_relative_to(export_root):
                    raise ValueError("segment evidence root escapes export")
            for name, ref in segment.get("evidence", {}).items():
                if (not isinstance(ref, dict) or set(ref) != {"path", "sha256"} or
                        _sha(_file(evidence_root, ref["path"])) != ref["sha256"]):
                    raise ValueError(f"changed raw segment evidence: {name}")
        if not trial["quality"]["accepted"]:
            continue
        calibration = capture.get("calibration", {})
        if (calibration.get("accepted") is not True or calibration.get("method") not in
                {"wda-submitted-two-centre-controls-v2", "wda-submitted-multi-centre-controls-v1"}):
            raise ValueError("accepted trial lacks calibrated timing")
        pts, times = capture["frame_pts_s"], capture["frame_times_s"]
        if not pts or len(pts) != len(times) or any(abs(p - t - calibration["visible_onset_pts_s"]) > .00025
                                                   for p, t in zip(pts, times)):
            raise ValueError("native PTS disagree with visible onset")
        # A no-touch source cannot be made active by editing a derived gesture list.
        if not trial["command"]["contacts"]:
            load_no_touch_attempt_evidence(_file(export_root, capture["source_sample_path"]),
                                           root=evidence_root)
    return manifest, trials


def _checkpoint(path: Path, arm: str, real_fingerprint: str) -> tuple[BasicLinearRegressor, dict]:
    from torch.torch_version import TorchVersion
    with torch.serialization.safe_globals([TorchVersion]):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    provenance = payload.get("pilot_pretraining")
    if (payload.get("target_schema") != TARGET or payload.get("knots") != 2 or
            payload.get("sequence_length") != 32 or
            payload.get("experiment_manifest_fingerprint") != real_fingerprint or
            payload.get("test") is not None or not isinstance(payload.get("state_dict"), dict) or
            not isinstance(payload.get("base_channels"), int) or
            not isinstance(payload.get("image_width"), int) or
            not isinstance(payload.get("image_height"), int)):
        raise ValueError(f"{arm} checkpoint is not an untested, sealed 32-frame linear model")
    if arm == "real_only" and provenance is not None:
        raise ValueError("real-only checkpoint has pretraining provenance")
    if arm != "real_only":
        required_kind = ("real_linear_compute_matched_pretraining_v1" if arm == "real_only_compute_matched"
                         else "synthetic_linear_pilot_pretraining_v1")
        if not isinstance(provenance, dict) or provenance.get("checkpoint_kind") != required_kind:
            raise ValueError(f"{arm} checkpoint has the wrong pretraining source")
        expected_source = "real_train" if arm == "real_only_compute_matched" else "open_skate_synthetic"
        if provenance.get("pretraining_source") != expected_source:
            raise ValueError(f"{arm} checkpoint source provenance is inconsistent")
        if arm == "trace_synthetic" and provenance.get("synthetic_arm") != "trace_synthetic":
            raise ValueError("synthetic checkpoint was not trained on the trace-only arm")
    kwargs = dict(base_channels=payload["base_channels"], start_onset=payload["start_onset"],
                  start_sigma=payload["start_sigma"], end_onset=payload["end_onset"],
                  temporal_mixer=payload["temporal_mixer"], trajectory_track=payload["trajectory_track"],
                  line_fit=payload["line_fit"], knots=payload["knots"])
    if payload["line_fit"]:
        kwargs.update(irls_iterations=payload["irls_iterations"], huber_delta=payload["huber_delta"])
    model = BasicLinearRegressor(**kwargs)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload


def _frames(path: Path, capture: dict, *, height: int, width: int) -> torch.Tensor:
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            okay, frame = video.read()
            if not okay:
                break
            frames.append(cv2.cvtColor(
                frame if frame.shape[:2] == (height, width) else
                cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    finally:
        video.release()
    if len(frames) != 32 or len(capture["frame_pts_s"]) != 32:
        raise ValueError(f"compact clip must decode exactly 32 selected native frames: {path}")
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).unsqueeze(0).float().div_(255)


def _truth(trial: dict) -> dict:
    contacts = trial["command"]["contacts"]
    if len(contacts) != 1:
        raise ValueError("linear model needs exactly one submitted contact")
    points = contacts[0]["points"]
    if (len(points) != 3 or [p["down"] for p in points] != [True, True, False] or
            points[0]["t_s"] != 0 or points[1]["t_s"] != points[2]["t_s"] or
            any(points[1][k] != points[2][k] for k in ("x", "y"))):
        raise ValueError("linear truth must be a two-point constant-speed submitted drag")
    start = [float(points[0][k]) for k in ("x", "y")]
    end = [float(points[1][k]) for k in ("x", "y")]
    duration = float(points[1]["t_s"])
    dx, dy = end[0] - start[0], end[1] - start[1]
    if not (.30 <= duration <= 1.20 and abs(dx) >= .16 and abs(dy / dx) <= 2.5):
        raise ValueError("submitted command is outside the basic-linear training contract")
    return dict(start_xy=start, end_xy=end, duration_s=duration)


def _real_partition(trials: dict[str, dict], manifest: dict, *, real_data: Path,
                     real_manifest_path: Path, partition: str) -> None:
    """Bind exported evaluation rows to the actual strict real-data partition.

    A matching training-manifest fingerprint on a checkpoint alone cannot
    establish that a separately exported trial was held out from training.
    """
    real_data = real_data.resolve(strict=True)
    dataset = BasicLinearClipDataset(
        real_data, manifest=real_manifest_path,
        manifest_partition="validation" if partition == "val" else "test",
        verify_manifest_content=True, decode_mode="sequential")
    expected = {path.relative_to(real_data).as_posix(): path for path in dataset.sample_paths}
    seen = set()
    for entry in manifest["trials"]:
        if entry["split"] != partition or not entry["accepted"] or not entry["has_contacts"]:
            continue
        trial = trials[entry["trial_id"]]
        relative = trial.get("provenance", {}).get("source_corpus_sample")
        if relative not in expected or relative in seen:
            raise ValueError("scored trial is not a unique sample from the sealed real holdout")
        sample = expected[relative]
        meta = json.loads((sample / "meta.json").read_text())
        capture = trial["capture"]
        truth = _truth(trial)
        if (meta.get("session") != trial["session_id"] or
                _sha(sample / "frames.mp4") != capture["sha256"] or
                _sha(sample / "meta.json") != capture.get("source_meta_sha256") or
                meta.get("frame_times") != capture["frame_times_s"] or
                meta.get("waypoints") != [truth["start_xy"], truth["end_xy"]] or
                max(1, int(float(meta["duration"]) * 1000)) / 1000 != truth["duration_s"]):
            raise ValueError("exported trial pixels, command or session differ from real holdout")
        seen.add(relative)
    if seen != set(expected):
        raise ValueError("export does not cover the complete sealed real holdout partition")


def produce(*, manifest_path: Path, export_root: Path, real_manifest_path: Path,
            real_data: Path, checkpoints: dict[str, Path], partition: str = "val") -> dict:
    if partition not in {"val", "test"} or set(checkpoints) != set(ARMS):
        raise ValueError("select val/test and all three frozen arms")
    export_root = export_root.resolve(strict=True)
    manifest, trials = _inventory(manifest_path, export_root)
    real_manifest = read_manifest(real_manifest_path)
    if real_manifest.get("kind") != "model1_experiment":
        raise ValueError("real training source must be a sealed model1_experiment manifest")
    _real_partition(trials, manifest, real_data=real_data,
                     real_manifest_path=real_manifest_path, partition=partition)
    loaded = {arm: _checkpoint(path, arm, real_manifest["fingerprint"])
              for arm, path in checkpoints.items()}
    real_sizes = {name: len(manifest_entries(real_manifest, partition=name))
                  for name in ("train", "validation", "test")}
    if any(payload.get("split_sizes") != real_sizes for _, payload in loaded.values()):
        raise ValueError("checkpoint split sizes differ from the sealed real training manifest")
    configs = {(p["base_channels"], p["image_width"], p["image_height"],
                p["start_onset"], p["start_sigma"], p["end_onset"],
                p["temporal_mixer"], p["trajectory_track"], p["line_fit"],
                p["knots"], _canonical(p["split_sizes"])) for _, p in loaded.values()}
    if len(configs) != 1:
        raise ValueError("the three checkpoint architectures or real split sizes differ")
    rows = []
    for entry in manifest["trials"]:
        if entry["split"] != partition or not entry["accepted"] or not entry["has_contacts"]:
            continue
        trial = trials[entry["trial_id"]]
        truth = _truth(trial)
        reference = next(iter(loaded.values()))[1]
        frames = _frames(_file(export_root, trial["capture"]["video_path"]), trial["capture"],
                         height=reference["image_height"], width=reference["image_width"])
        predictions = {}
        with torch.inference_mode():
            for arm, (model, _) in loaded.items():
                values = model(frames).squeeze(0).tolist()
                if len(values) != 5 or not all(math.isfinite(v) for v in values):
                    raise ValueError(f"{arm} returned an invalid linear prediction")
                predictions[arm] = dict(start_xy=values[:2], end_xy=values[2:4],
                                        duration_s=values[4])
        rows.append(dict(trial_id=entry["trial_id"], session_id=entry["session_id"],
                         action_class=entry["action_class"], trial_sha256=entry["trial_sha256"],
                         truth=truth, predictions=predictions))
    expected = {e["trial_id"] for e in manifest["trials"] if e["split"] == partition
                and e["accepted"] and e["has_contacts"]}
    if {r["trial_id"] for r in rows} != expected:
        raise ValueError("prediction rows do not cover the complete admitted partition")
    return dict(schema=SCHEMA, partition=partition, manifest_sha256=manifest["sha256"],
                kind="model1_linear", scales=manifest["evaluation"]["scales"],
                candidate=manifest["evaluation"]["candidate"], seed=manifest["evaluation"]["seed"],
                truth_source="known_submitted_wda_command_not_measured_contact",
                real_experiment_manifest_fingerprint=real_manifest["fingerprint"],
                real_experiment_manifest_sha256=_sha(real_manifest_path),
                checkpoint_sha256={arm: _sha(path) for arm, path in checkpoints.items()},
                checkpoint_sources={arm: dict(experiment_manifest_fingerprint=p["experiment_manifest_fingerprint"],
                                              pilot_pretraining=p.get("pilot_pretraining"))
                                    for arm, (_, p) in loaded.items()}, rows=rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--trial-export", type=Path, required=True)
    parser.add_argument("--real-experiment-manifest", type=Path, required=True)
    parser.add_argument("--real-data", type=Path, required=True)
    parser.add_argument("--real-only", type=Path, required=True)
    parser.add_argument("--real-only-compute-matched", type=Path, required=True)
    parser.add_argument("--trace-synthetic", type=Path, required=True)
    parser.add_argument("--partition", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    checkpoints = dict(real_only=args.real_only,
                       real_only_compute_matched=args.real_only_compute_matched,
                       trace_synthetic=args.trace_synthetic)
    payload = produce(manifest_path=args.split_manifest, export_root=args.trial_export,
                      real_manifest_path=args.real_experiment_manifest,
                      real_data=args.real_data,
                      checkpoints=checkpoints, partition=args.partition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(args.output)
    print(f"wrote {len(payload['rows'])} {args.partition} rows to {args.output}")


if __name__ == "__main__":
    main()
