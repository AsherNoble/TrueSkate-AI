"""Freeze and export the complete strict XR2 Workshop Model 1 cohort offline.

This is separate from the bounded pilot exporter. Accepted here means that the
existing real corpus and timing gates passed; it does not establish physical
screen contact, game outcome, or permission to train on a transfer JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from trueskate_ai.data.cohort_manifest import (
    manifest_entries, read_manifest, sample_content_fingerprint,
)
from trueskate_ai.data.workshop_trial_export import (
    SCHEMA as TRIAL_SCHEMA, _prepare, _sha256,
)

PLAN_SCHEMA = "xr2-workshop-confirmatory-aligned-plan-v1"
PROTOCOL_SCHEMA = "xr2-workshop-confirmatory-protocol-v1"
ASSIGNMENTS_SCHEMA = "xr2-workshop-confirmatory-assignments-v1"
SPLIT_SCHEMA = "workshop-split-manifest-v1"
PARTITIONS = {"train": "train", "validation": "val", "test": "test"}
EVIDENCE = (("video_path", "sha256"), ("native_video_path", "native_sha256"),
            ("timing_evidence_path", "timing_evidence_sha256"),
            ("source_sample_path", "source_sample_sha256"))


def _object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _git_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) not in (40, 64) or \
            any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{label} must be a full lowercase Git commit SHA")
    return value


def _relative(value: Any, label: str) -> str:
    _nonempty(value, label)
    path = Path(value)
    if path.is_absolute() or "." in path.parts or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"{label} must be a canonical relative path")
    return value


def _source_sample(root: Path, relative: str) -> Path:
    _relative(relative, "source_corpus_sample")
    candidate = root / relative
    if any(part.is_symlink() for part in (candidate, *candidate.parents) if part != root):
        raise ValueError(f"symlinked corpus sample path: {relative}")
    sample = candidate.resolve(strict=True)
    if not sample.is_relative_to(root) or not sample.is_dir():
        raise ValueError(f"corpus sample escapes source root: {relative}")
    return sample


def _cohort(root: Path, manifest: dict) -> dict[str, dict]:
    if manifest.get("kind") != "model1_experiment" or set(manifest.get("partitions", {})) != set(PARTITIONS):
        raise ValueError("a complete sealed model1_experiment train/validation/test cohort is required")
    result = {}
    for partition, split in PARTITIONS.items():
        entries = manifest_entries(manifest, partition=partition)
        if not entries:
            raise ValueError(f"empty real {partition} partition")
        for entry in entries:
            relative = _relative(entry.get("path"), "manifest sample path")
            if relative in result:
                raise ValueError(f"duplicate real cohort sample: {relative}")
            sample = _source_sample(root, relative)
            meta = _object(sample / "meta.json")
            from trueskate_ai.model1.linear.dataset import _valid_meta
            reason = _valid_meta(sample, meta)
            if reason is not None:
                raise ValueError(f"real cohort sample fails strict linear admission: {relative} ({reason})")
            command = ":".join(f"{float(v):.9f}" for point in meta["waypoints"] for v in point) + \
                f":{float(meta['duration']):.9f}"
            if command != entry["command_key"] or sample_content_fingerprint(sample) != entry["content_sha256"]:
                raise ValueError(f"real cohort command/content changed: {relative}")
            result[relative] = {"partition": partition, "split": split,
                                "content_sha256": entry["content_sha256"]}
    return result


def _protocol(value: dict) -> None:
    if value.get("schema") != PROTOCOL_SCHEMA:
        raise ValueError("unsupported confirmatory protocol schema")
    attempts = value.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise ValueError("protocol needs the full attempted-slot inventory")
    ids = set()
    for row in attempts:
        if not isinstance(row, dict):
            raise ValueError("protocol attempt must be an object")
        attempt_id = _nonempty(row.get("attempt_id"), "attempt_id")
        if attempt_id in ids or row.get("split") not in PARTITIONS.values():
            raise ValueError("duplicate attempt ID or invalid protocol split")
        ids.add(attempt_id)
    evaluation = value.get("evaluation")
    if not isinstance(evaluation, dict) or evaluation.get("kind") != "model1_linear" or \
            evaluation.get("candidate") != "trace_synthetic" or \
            set(evaluation.get("scales", {})) != {"endpoint_xy", "duration_s"} or \
            type(evaluation.get("seed")) is not int or evaluation["seed"] < 0:
        raise ValueError("protocol needs frozen trace-only linear evaluation, scales and seed")
    import math
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
           for v in evaluation["scales"].values()):
        raise ValueError("evaluation scales must be positive and finite")
    classes = evaluation.get("action_classes")
    if not isinstance(classes, list) or not classes or any(not isinstance(c, str) or not c for c in classes) \
            or len(classes) != len(set(classes)) or classes != sorted(classes):
        raise ValueError("evaluation action classes must be unique, nonempty and sorted")


def _assignments(protocol: dict, assignments: dict, cohort: dict[str, dict]) -> list[dict]:
    if assignments.get("schema") != ASSIGNMENTS_SCHEMA or not isinstance(assignments.get("attempts"), list):
        raise ValueError("unsupported confirmatory assignments schema")
    expected = {row["attempt_id"]: row["split"] for row in protocol["attempts"]}
    rows = assignments["attempts"]
    actual = [row.get("attempt_id") for row in rows if isinstance(row, dict)]
    if len(rows) != len(expected) or len(actual) != len(rows) or set(actual) != set(expected) \
            or len(actual) != len(set(actual)):
        raise ValueError("assignments do not cover the exact frozen attempt inventory")
    samples = set()
    cells: dict[str, str] = {}
    classes: dict[str, set[str]] = {split: set() for split in PARTITIONS.values()}
    for row in rows:
        split = row.get("split")
        if split != expected[row["attempt_id"]]:
            raise ValueError("assignment changes a frozen attempt split")
        if row.get("disposition") == "excluded":
            _nonempty(row.get("exclusion_reason"), "exclusion_reason")
            if row.get("source_corpus_sample") is not None:
                raise ValueError("excluded attempt cannot claim an admitted corpus sample")
            continue
        if row.get("disposition") != "admitted":
            raise ValueError("attempt disposition must be admitted or excluded")
        relative = _relative(row.get("source_corpus_sample"), "source_corpus_sample")
        if relative not in cohort or relative in samples or cohort[relative]["split"] != split:
            raise ValueError("admitted attempts must map uniquely to their real cohort partition")
        samples.add(relative)
        action_class = _nonempty(row.get("action_class"), "action_class")
        cell = _nonempty(row.get("parameter_cell"), "parameter_cell")
        if action_class not in protocol["evaluation"]["action_classes"]:
            raise ValueError("action class is outside frozen evaluation")
        classes[split].add(action_class)
        if cell in cells and cells[cell] != split:
            raise ValueError("parameter cell leaks across splits")
        cells[cell] = split
        for name in ("settings", "board", "initial_state"):
            if not isinstance(row.get(name), dict) or not row[name]:
                raise ValueError(f"admitted trial needs explicit nonempty {name}")
    if samples != set(cohort):
        raise ValueError("admitted attempts do not cover every strict real cohort sample")
    for split in ("val", "test"):
        if classes[split] != set(protocol["evaluation"]["action_classes"]):
            raise ValueError(f"{split} does not cover every frozen action class")
    return sorted(rows, key=lambda row: row["attempt_id"])


def _evidence_identity(record: dict) -> dict:
    capture = record["capture"]
    return {"trial_id": record["trial_id"], "session_id": record["session_id"],
            "sha256": capture["sha256"],
            "native_sha256": capture["native_sha256"],
            "timing_evidence_sha256": capture["timing_evidence_sha256"],
            "source_sample_sha256": capture["source_sample_sha256"],
            "source_meta_sha256": capture["source_meta_sha256"],
            "frame_pts_s": capture["frame_pts_s"],
            "frame_times_s": capture["frame_times_s"],
            "calibration": capture["calibration"]}


def _prepare_cohort(root: Path, rows: list[dict], *, run_id: str,
                    trueskate_sha: str, open_skate_sha: str) -> list:
    prepared = []
    cache = {}
    for row in rows:
        if row["disposition"] != "admitted":
            continue
        relative = row["source_corpus_sample"]
        sample = _source_sample(root, relative)
        item = _prepare(root, sample, run_id=run_id,
                        trueskate_sha=trueskate_sha, open_skate_sha=open_skate_sha,
                        video_cache=cache, source_scope="model1_strict_linear")
        if item.record["provenance"]["source_corpus_sample"] != relative or \
                len(item.record["capture"]["frame_pts_s"]) != 32:
            raise ValueError(f"sample is not an exact 32-frame real cohort clip: {relative}")
        prepared.append(item)
    return prepared


def freeze_plan(*, source_root: Path, real_manifest_path: Path, protocol_path: Path,
                assignments_path: Path, output: Path, run_id: str,
                trueskate_sha: str, open_skate_sha: str) -> dict:
    """Seal all source identities and explicit classifications before export."""
    if output.exists():
        raise ValueError(f"plan already exists: {output}")
    source_root = source_root.resolve(strict=True)
    manifest = read_manifest(real_manifest_path)
    cohort = _cohort(source_root, manifest)
    protocol = _object(protocol_path)
    _protocol(protocol)
    assignments = _object(assignments_path)
    rows = _assignments(protocol, assignments, cohort)
    _nonempty(run_id, "run_id")
    _git_sha(trueskate_sha, "trueskate_ai_sha")
    _git_sha(open_skate_sha, "open_skate_sha")
    prepared = _prepare_cohort(source_root, rows, run_id=run_id,
                               trueskate_sha=trueskate_sha, open_skate_sha=open_skate_sha)
    evidence = {item.record["provenance"]["source_corpus_sample"]: _evidence_identity(item.record)
                for item in prepared}
    body = {"schema": PLAN_SCHEMA, "run_id": run_id,
            "trueskate_ai_sha": trueskate_sha,
            "open_skate_sha": open_skate_sha,
            "real_manifest_fingerprint": manifest["fingerprint"],
            "real_manifest_sha256": _sha256(real_manifest_path),
            "protocol_sha256": _sha256(protocol_path),
            "assignments_sha256": _sha256(assignments_path),
            "evaluation": protocol["evaluation"], "protocol_attempts": protocol["attempts"],
            "attempts": rows, "cohort": cohort, "source_evidence": evidence}
    plan = {**body, "sha256": _canonical(body)}
    _write(output, plan)
    return plan


def _read_plan(path: Path, *, source_root: Path, real_manifest_path: Path,
               protocol_path: Path, assignments_path: Path) -> dict:
    plan = _object(path)
    if plan.get("schema") != PLAN_SCHEMA or plan.get("sha256") != _canonical(
            {key: value for key, value in plan.items() if key != "sha256"}):
        raise ValueError("confirmatory plan seal is invalid")
    for name, source in (("real_manifest_sha256", real_manifest_path),
                         ("protocol_sha256", protocol_path),
                         ("assignments_sha256", assignments_path)):
        if plan.get(name) != _sha256(source):
            raise ValueError(f"frozen {name} changed")
    manifest = read_manifest(real_manifest_path)
    if manifest["fingerprint"] != plan.get("real_manifest_fingerprint") or \
            _cohort(source_root, manifest) != plan.get("cohort"):
        raise ValueError("frozen real cohort changed")
    protocol = _object(protocol_path)
    _protocol(protocol)
    if protocol["evaluation"] != plan.get("evaluation") or protocol["attempts"] != plan.get("protocol_attempts"):
        raise ValueError("frozen protocol changed")
    if _assignments(protocol, _object(assignments_path), plan["cohort"]) != plan.get("attempts"):
        raise ValueError("frozen attempt assignments changed")
    return plan


def _command_sha(command: dict) -> str:
    contacts = []
    for contact in command["contacts"]:
        contacts.append(tuple((int(round(float(p["t_s"]) * 1000)),
                               round(float(p["x"]), 6), round(float(p["y"]), 6),
                               bool(p["down"])) for p in contact["points"]))
    return hashlib.sha256(json.dumps(sorted(contacts), separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _split_manifest(records: list[dict], plan: dict) -> dict:
    """Mirror Open Skate's canonical model1_linear seal without a runtime repo dependency."""
    sessions: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    commands: dict[str, str] = {}
    cells: dict[str, str] = {}
    entries = []
    for trial in records:
        split = trial["split"]
        session = trial["session_id"]
        if session in sessions and sessions[session] != split:
            raise ValueError("session leaks across confirmatory splits")
        sessions[session] = split
        capture = trial["capture"]
        for key in ("native_sha256", "source_sample_sha256"):
            digest = capture[key]
            if digest in source_hashes and source_hashes[digest] != split:
                raise ValueError(f"{key} leaks across confirmatory splits")
            source_hashes[digest] = split
        command_sha = _command_sha(trial["command"])
        cell = trial["parameter_cell"]
        if command_sha in commands and commands[command_sha] != split:
            raise ValueError("normalized command leaks across confirmatory splits")
        if cell in cells and cells[cell] != split:
            raise ValueError("parameter cell leaks across confirmatory splits")
        commands[command_sha], cells[cell] = split, split
        entries.append({"trial_id": trial["trial_id"], "trial_sha256": _canonical(trial),
                        "run_id": trial["run_id"], "session_id": session,
                        "split": split, "action_class": trial["action_class"],
                        "parameter_cell": cell, "accepted": True, "has_contacts": True,
                        "command_sha256": command_sha,
                        "source_hashes": {hash_key: capture[hash_key]
                                          for _, hash_key in EVIDENCE}})
    entries.sort(key=lambda row: row["trial_id"])
    body = {"schema": SPLIT_SCHEMA, "protocol_sha256": plan["protocol_sha256"],
            "evaluation": plan["evaluation"], "trials": entries}
    return {**body, "sha256": _canonical(body)}


def export_confirmatory(*, source_root: Path, real_manifest_path: Path,
                        protocol_path: Path, assignments_path: Path, plan_path: Path,
                        output: Path) -> list[dict]:
    """Write every admitted aligned sample plus the frozen exclusion inventory."""
    source_root = source_root.resolve(strict=True)
    if output.exists():
        raise ValueError(f"output already exists: {output}")
    plan = _read_plan(plan_path, source_root=source_root,
                      real_manifest_path=real_manifest_path, protocol_path=protocol_path,
                      assignments_path=assignments_path)
    prepared = _prepare_cohort(source_root, plan["attempts"], run_id=plan["run_id"],
                               trueskate_sha=plan["trueskate_ai_sha"],
                               open_skate_sha=plan["open_skate_sha"])
    by_sample = {item.record["provenance"]["source_corpus_sample"]: item for item in prepared}
    if set(by_sample) != set(plan["cohort"]):
        raise ValueError("prepared records do not cover the exact real cohort")
    for row in plan["attempts"]:
        if row["disposition"] != "admitted":
            continue
        relative = row["source_corpus_sample"]
        item = by_sample[relative]
        if _evidence_identity(item.record) != plan.get("source_evidence", {}).get(relative):
            raise ValueError(f"frozen native/timing/sample evidence changed: {relative}")
        record = item.record
        record.update(split=row["split"], action_class=row["action_class"],
                      parameter_cell=row["parameter_cell"], settings=row["settings"],
                      board=row["board"], initial_state=row["initial_state"])
        record["provenance"].update(real_manifest_fingerprint=plan["real_manifest_fingerprint"],
                                    real_manifest_sha256=plan["real_manifest_sha256"],
                                    source_content_sha256=plan["cohort"][relative]["content_sha256"],
                                    confirmatory_plan_sha256=plan["sha256"],
                                    protocol_attempt_id=row["attempt_id"])
    records = [item.record for item in prepared]
    if len(records) != len(plan["cohort"]) or \
            len({item.record["trial_id"] for item in prepared}) != len(prepared):
        raise ValueError("prepared records do not cover the exact real cohort")
    split = _split_manifest(records, plan)
    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".workshop-confirmatory-", dir=output.parent))
    try:
        for item in prepared:
            capture = item.record["capture"]
            for source, key, hash_key in (
                    (item.meta, "source_meta_path", "source_meta_sha256"),
                    (item.clip, "video_path", "sha256"),
                    (item.mov, "native_video_path", "native_sha256"),
                    (item.report, "timing_evidence_path", "timing_evidence_sha256"),
                    (item.manifest, "source_sample_path", "source_sample_sha256")):
                target = stage / capture[key]
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                if _sha256(target) != capture[hash_key]:
                    raise ValueError(f"copied evidence hash mismatch: {target}")
            _write(stage / "trials" / f"{item.record['trial_id']}.json", item.record)
        _write(stage / "index.json", {
            "schema": TRIAL_SCHEMA, "run_id": plan["run_id"],
            "trials": [f"trials/{record['trial_id']}.json" for record in records],
            "excluded_attempts": [row for row in plan["attempts"] if row["disposition"] == "excluded"],
            "attempt_count": len(plan["attempts"]), "real_cohort_count": len(plan["cohort"]),
            "plan_sha256": plan["sha256"], "real_manifest_fingerprint": plan["real_manifest_fingerprint"],
            "training_admission": False,
        })
        _write(stage / "split-manifest.json", split)
        shutil.copyfile(plan_path, stage / "confirmatory-plan.json")
        if _object(stage / "confirmatory-plan.json") != plan:
            raise ValueError("copied confirmatory plan changed during export")
        os.replace(stage, output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("freeze", "export"):
        command = sub.add_parser(name)
        command.add_argument("--source-root", required=True, type=Path)
        command.add_argument("--real-manifest", required=True, type=Path)
        command.add_argument("--protocol", required=True, type=Path)
        command.add_argument("--assignments", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if name == "freeze":
            command.add_argument("--run-id", required=True)
            command.add_argument("--open-skate-sha", required=True)
        else:
            command.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    common = dict(source_root=args.source_root, real_manifest_path=args.real_manifest,
                  protocol_path=args.protocol, assignments_path=args.assignments,
                  output=args.output)
    if args.action == "freeze":
        trueskate_sha = subprocess.run(["git", "rev-parse", "HEAD"],
                                      cwd=Path(__file__).resolve().parents[3],
                                      check=True, capture_output=True, text=True).stdout.strip()
        result = freeze_plan(**common, run_id=args.run_id,
                             trueskate_sha=trueskate_sha, open_skate_sha=args.open_skate_sha)
        print(json.dumps({"plan": str(args.output.absolute()), "sha256": result["sha256"],
                          "attempts": len(result["attempts"]), "cohort": len(result["cohort"])}))
    else:
        records = export_confirmatory(**common, plan_path=args.plan)
        print(json.dumps({"output": str(args.output.absolute()), "trials": len(records),
                          "training_admission": False}))


if __name__ == "__main__":
    main()
