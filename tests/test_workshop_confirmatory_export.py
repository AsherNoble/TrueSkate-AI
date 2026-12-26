"""Offline frozen-cohort export checks; synthetic files are not rig captures."""
import json
import shutil
from pathlib import Path

import pytest

from test_workshop_trial_export import _fixture
from trueskate_ai.data.cohort_manifest import seal_manifest, sample_content_fingerprint
from trueskate_ai.data import workshop_trial_export as pilot
from trueskate_ai.data import workshop_confirmatory_export as confirm


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _prepared_fixture(tmp_path, monkeypatch, *, count=3, excluded=1):
    root, first = _fixture(tmp_path, monkeypatch)
    base_session = root / "sess-1"
    samples = []
    entries = {key: [] for key in ("train", "validation", "test")}
    assignments = []
    protocol_attempts = []
    relative_times = [round(-.17 + index / 30, 4) for index in range(32)]
    native_pts = [round(10.17 + value, 4) for value in relative_times]

    def probe(path):
        return (native_pts, [828, 1792]) if path.suffix == ".mov" else \
            ([index / 30 for index in range(32)], [128, 278])

    monkeypatch.setattr(pilot, "_probe_video", probe)
    partitions = ["train", "validation", "test"]
    for i in range(count):
        session_id = f"sess-{i + 1}"
        if i:
            shutil.copytree(base_session, root / session_id)
        session = root / session_id
        sample = session / "The_Workshop" / "sample_000001"
        meta_path = sample / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["session"] = session_id
        meta["waypoints"] = [[round(.20 + i * .012, 3), .40],
                              [round(.55 + i * .012, 3), .45]]
        meta["frame_times"] = relative_times
        meta["n_frames"] = 32
        _write(meta_path, meta)
        (sample / "frames.mp4").write_bytes(f"compact clip {i}".encode())
        (session / "segment_00000.mov").write_bytes(f"native segment {i}".encode())
        segment_path = session / "segment_00000.json"
        segment = json.loads(segment_path.read_text())
        segment["gestures"][1]["waypoints"] = meta["waypoints"]
        _write(segment_path, segment)
        split = partitions[i % 3]
        relative = sample.relative_to(root).as_posix()
        samples.append(relative)
        command = ":".join(f"{float(v):.9f}" for point in meta["waypoints"] for v in point) + \
            f":{float(meta['duration']):.9f}"
        entries[split].append({"path": relative, "command_key": command,
                               "content_sha256": sample_content_fingerprint(sample)})
        attempt_id = f"attempt_{i + 1:03d}"
        target_split = "val" if split == "validation" else split
        protocol_attempts.append({"attempt_id": attempt_id, "split": target_split})
        assignments.append({"attempt_id": attempt_id, "split": target_split,
                            "disposition": "admitted", "source_corpus_sample": relative,
                            "action_class": "linear", "parameter_cell": f"cell_{i:03d}",
                            "settings": {"setup": "measured-test-fixture"},
                            "board": {"deck": "measured-test-fixture"},
                            "initial_state": {"state": "measured-test-fixture"}})
    for i in range(excluded):
        attempt_id = f"excluded_{i:03d}"
        protocol_attempts.append({"attempt_id": attempt_id, "split": "train"})
        assignments.append({"attempt_id": attempt_id, "split": "train",
                            "disposition": "excluded", "exclusion_reason": "recording failed"})
    real = seal_manifest({"kind": "model1_experiment", "schema_version": 1,
                          "partitions": entries})
    real_path = tmp_path / "real.json"
    _write(real_path, real)
    protocol = {"schema": confirm.PROTOCOL_SCHEMA, "attempts": protocol_attempts,
                "evaluation": {"kind": "model1_linear", "candidate": "trace_synthetic",
                               "scales": {"endpoint_xy": .03, "duration_s": .10},
                               "seed": 2026, "action_classes": ["linear"]}}
    protocol_path = tmp_path / "protocol.json"
    _write(protocol_path, protocol)
    assignments_path = tmp_path / "assignments.json"
    _write(assignments_path, {"schema": confirm.ASSIGNMENTS_SCHEMA, "attempts": assignments})
    return root, real_path, protocol_path, assignments_path, samples


def _freeze(tmp_path, monkeypatch, *, count=3, excluded=1):
    root, real, protocol, assignments, samples = _prepared_fixture(
        tmp_path, monkeypatch, count=count, excluded=excluded)
    plan_path = tmp_path / "plan.json"
    plan = confirm.freeze_plan(source_root=root, real_manifest_path=real,
                               protocol_path=protocol, assignments_path=assignments,
                               output=plan_path, run_id="confirm-1",
                               trueskate_sha="a" * 40, open_skate_sha="b" * 40)
    return root, real, protocol, assignments, samples, plan_path, plan


def _export(tmp_path, frozen):
    root, real, protocol, assignments, _, plan_path, _ = frozen
    output = tmp_path / "export"
    records = confirm.export_confirmatory(source_root=root, real_manifest_path=real,
                                         protocol_path=protocol, assignments_path=assignments,
                                         plan_path=plan_path, output=output)
    return output, records


def test_complete_confirmatory_export_is_predictor_compatible(tmp_path, monkeypatch):
    frozen = _freeze(tmp_path, monkeypatch)
    output, records = _export(tmp_path, frozen)
    assert len(records) == 3
    assert {record["split"] for record in records} == {"train", "val", "test"}
    for record in records:
        assert record["provenance"]["source_corpus_sample"] in frozen[4]
        assert record["provenance"]["confirmatory_plan_sha256"] == frozen[6]["sha256"]
        assert record["quality"]["training_admission"] is False
        assert len(record["capture"]["frame_pts_s"]) == 32
        assert (output / record["capture"]["native_video_path"]).is_file()
    index = json.loads((output / "index.json").read_text())
    assert index["attempt_count"] == 4 and len(index["excluded_attempts"]) == 1
    assert len(index["trials"]) == 3
    assert not list(output.rglob("meta.json"))
    from scripts.model1.predict_workshop_linear import _inventory, _real_partition
    manifest, trials = _inventory(output / "split-manifest.json", output.resolve())
    assert len(trials) == 3 and manifest["evaluation"]["kind"] == "model1_linear"
    for partition in ("val", "test"):
        _real_partition(trials, manifest, real_data=frozen[0],
                        real_manifest_path=frozen[1], partition=partition)


def test_full_cohort_is_not_capped_at_eight(tmp_path, monkeypatch):
    frozen = _freeze(tmp_path, monkeypatch, count=9)
    output, records = _export(tmp_path, frozen)
    assert len(records) == 9
    assert len(json.loads((output / "index.json").read_text())["trials"]) == 9


def test_freeze_rejects_missing_or_relabelled_attempts(tmp_path, monkeypatch):
    root, real, protocol, assignments, _ = _prepared_fixture(tmp_path, monkeypatch)
    payload = json.loads(assignments.read_text())
    payload["attempts"].pop()
    _write(assignments, payload)
    with pytest.raises(ValueError, match="exact frozen attempt inventory"):
        confirm.freeze_plan(source_root=root, real_manifest_path=real,
                            protocol_path=protocol, assignments_path=assignments,
                            output=tmp_path / "plan.json", run_id="x",
                            trueskate_sha="a", open_skate_sha="b")
    payload["attempts"].append({"attempt_id": "excluded_000", "split": "train",
                                "disposition": "excluded", "exclusion_reason": "failed"})
    payload["attempts"][0]["source_corpus_sample"] = payload["attempts"][1]["source_corpus_sample"]
    _write(assignments, payload)
    with pytest.raises(ValueError, match="map uniquely"):
        confirm.freeze_plan(source_root=root, real_manifest_path=real,
                            protocol_path=protocol, assignments_path=assignments,
                            output=tmp_path / "plan.json", run_id="x",
                            trueskate_sha="a", open_skate_sha="b")


def test_export_rejects_changed_cohort_and_missing_native_mov(tmp_path, monkeypatch):
    frozen = _freeze(tmp_path, monkeypatch)
    root, real, protocol, assignments, samples, plan_path, _ = frozen
    output = tmp_path / "export"
    (root / samples[0] / "frames.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="content changed"):
        confirm.export_confirmatory(source_root=root, real_manifest_path=real,
                                    protocol_path=protocol, assignments_path=assignments,
                                    plan_path=plan_path, output=output)
    assert not output.exists()
    (root / samples[0] / "frames.mp4").write_bytes(b"compact clip 0")
    (root / "sess-2" / "segment_00000.mov").unlink()
    with pytest.raises(ValueError, match="missing or symlinked source file"):
        confirm.export_confirmatory(source_root=root, real_manifest_path=real,
                                    protocol_path=protocol, assignments_path=assignments,
                                    plan_path=plan_path, output=output)
    assert not output.exists()


def test_freeze_rejects_missing_native_mov(tmp_path, monkeypatch):
    root, real, protocol, assignments, _ = _prepared_fixture(tmp_path, monkeypatch)
    (root / "sess-2" / "segment_00000.mov").unlink()
    plan_path = tmp_path / "plan.json"
    with pytest.raises(ValueError, match="missing or symlinked source file"):
        confirm.freeze_plan(source_root=root, real_manifest_path=real,
                            protocol_path=protocol, assignments_path=assignments,
                            output=plan_path, run_id="confirm-1",
                            trueskate_sha="a" * 40, open_skate_sha="b" * 40)
    assert not plan_path.exists()


def test_export_rejects_changed_assignment_after_freeze(tmp_path, monkeypatch):
    frozen = _freeze(tmp_path, monkeypatch)
    root, real, protocol, assignments, _, plan_path, _ = frozen
    payload = json.loads(assignments.read_text())
    payload["attempts"][0]["parameter_cell"] = "manually-promoted"
    _write(assignments, payload)
    with pytest.raises(ValueError, match="frozen assignments_sha256 changed"):
        confirm.export_confirmatory(source_root=root, real_manifest_path=real,
                                    protocol_path=protocol, assignments_path=assignments,
                                    plan_path=plan_path, output=tmp_path / "export")


def test_export_rejects_changed_native_or_wda_evidence_after_freeze(tmp_path, monkeypatch):
    frozen = _freeze(tmp_path, monkeypatch)
    root, real, protocol, assignments, _, plan_path, _ = frozen
    output = tmp_path / "export"
    native = root / "sess-1" / "segment_00000.mov"
    native.write_bytes(b"different native movie")
    with pytest.raises(ValueError, match="frozen native/timing/sample evidence changed"):
        confirm.export_confirmatory(source_root=root, real_manifest_path=real,
                                    protocol_path=protocol, assignments_path=assignments,
                                    plan_path=plan_path, output=output)
    assert not output.exists()
    native.write_bytes(b"native segment 0")
    report = root / "sess-1" / "segment_00000.wda-action-timings.json"
    report.write_text(report.read_text() + "\n")
    with pytest.raises(ValueError, match="frozen native/timing/sample evidence changed"):
        confirm.export_confirmatory(source_root=root, real_manifest_path=real,
                                    protocol_path=protocol, assignments_path=assignments,
                                    plan_path=plan_path, output=output)
    assert not output.exists()
