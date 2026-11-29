"""Offline XR2 export contract; no device, collector, or research holdout is used."""
import json
from pathlib import Path

import pytest

from trueskate_ai.collection.wda_action_timing import BOUNDARIES
from trueskate_ai.data import workshop_trial_export as export


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _record(sequence: int, mono: float, epoch: float) -> dict:
    record = {
        "sequence": sequence, "outcome": "success", "session_id": "wda-session",
        "missing_ios_callback": False, "ios_callback_result": True,
    }
    record.update({name: {"monotonic_s": mono + i * 0.01,
                          "epoch_s": epoch + i * 0.01}
                   for i, name in enumerate(BOUNDARIES)})
    return record


def _fixture(tmp_path: Path, monkeypatch) -> tuple[Path, str]:
    root = tmp_path / "corpus"
    sample = root / "sess-1" / "The_Workshop" / "sample_000001"
    sample.mkdir(parents=True)
    (sample / "frames.mp4").write_bytes(b"compact clip")
    session = sample.parent.parent
    (session / "segment_00000.mov").write_bytes(b"native segment")
    (session / "segment_00000.aligned").write_text("{}")
    waypoints = [[0.30, 0.40], [0.65, 0.45]]
    payload = {
        "gesture_index": 1, "park": "The Workshop", "waypoints": waypoints,
        "duration": 0.4, "easing_power": 1.0, "wda_action_sequence": 1,
        "gesture_distribution": "linear", "payload_total_s": 0.4,
    }
    manifest = {
        "device": "iPhone_XR2", "park": "The Workshop",
        "device_logical_w": 414, "device_logical_h": 896,
        "started_at_epoch_s": 1000.0, "segment_index": 0,
        "timing_alignment": "wda_submitted_two_anchor",
        "wda_timing_revision": "revision-a", "wda_action_count": 3,
        "wda_action_timing_report": "segment_00000.wda-action-timings.json",
        "mov": "segment_00000.mov",
        "gestures": [
            {"calibration_control": True, "wda_action_sequence": 0,
             "wda_submitted_epoch_s": 1002.03},
            payload,
            {"calibration_control": True, "wda_action_sequence": 2,
             "wda_submitted_epoch_s": 1055.03},
        ],
    }
    _write(session / "segment_00000.json", manifest)
    _write(session / manifest["wda_action_timing_report"], {
        "schema_version": 1, "build_revision": "revision-a", "dropped_records": 0,
        "records": [_record(0, 100.0, 1002.0), _record(1, 110.0, 1010.0),
                    _record(2, 150.0, 1055.0)],
    })
    meta = {
        **payload, "device": "iPhone_XR2", "device_logical_w": 414,
        "device_logical_h": 896, "segment_index": 0, "session": "sess-1",
        "frames_format": "mp4", "capture_offset_source": "wda_submitted_two_anchor",
        "gesture_video_time_s": 10.17,
        "frame_times": [-0.17, -0.07, 0.03], "n_frames": 3,
        "wda_submitted_monotonic_s": 110.03, "wda_submitted_epoch_s": 1010.03,
        "tap_calibration": {
            "accepted": True, "method": "wda-submitted-two-centre-controls-v2",
            "rate": 1.0001,
            "detections": [
                {"role": "start", "wda_action_sequence": 0,
                 "submitted_to_ios_monotonic_s": 100.03, "onset_video_s": 2.17},
                {"role": "end", "wda_action_sequence": 2,
                 "submitted_to_ios_monotonic_s": 150.03, "onset_video_s": 55.17},
            ],
        },
    }
    _write(sample / "meta.json", meta)

    def probe(path):
        if path.suffix == ".mov":
            return [9.0, 10.0, 10.1, 10.2, 11.0], [828, 1792]
        return [0.0, 0.1, 0.2], [128, 278]

    monkeypatch.setattr(export, "_probe_video", probe)
    return root, sample.relative_to(root).as_posix()


def test_exports_pilot_record_with_native_pts_and_evidence(tmp_path, monkeypatch):
    root, relative = _fixture(tmp_path, monkeypatch)
    out = tmp_path / "export"
    records = export.export_trials(
        source_root=root, samples=[relative], output=out,
        run_id="pilot-1", open_skate_sha="open-sha", trueskate_sha="rig-sha",
    )
    record = records[0]
    assert record["capture"]["frame_pts_s"] == [10.0, 10.1, 10.2]
    assert record["capture"]["frame_times_s"] == [-0.17, -0.07, 0.03]
    assert record["video_size"] == [828, 1792]
    assert record["capture"]["sample_video_size"] == [128, 278]
    assert record["capture"]["calibration"]["visible_onset_pts_s"] == 10.17
    assert record["command"]["contacts"][0]["points"][-1] == {
        "t_s": 0.4, "x": 0.65, "y": 0.45, "down": False,
    }
    assert record["quality"] == {"accepted": True, "reasons": [],
                                  "training_admission": False}
    assert (out / record["capture"]["source_mov_path"]).read_bytes() == b"native segment"
    assert (out / record["capture"]["native_video_path"]).read_bytes() == b"native segment"
    assert (out / record["capture"]["video_path"]).read_bytes() == b"compact clip"
    assert (out / record["capture"]["source_sample_path"]).is_file()
    assert (out / record["capture"]["timing_evidence_path"]).is_file()
    assert (out / record["capture"]["source_meta_path"]).is_file()
    assert not list(out.rglob("meta.json")), "export must not enter Model 1 corpus discovery"
    assert record["provenance"]["source_corpus_sample"] == relative
    assert json.loads((out / "index.json").read_text())["trials"] == [
        f"trials/{record['trial_id']}.json"]


def test_fails_closed_without_native_mov_or_provable_pts(tmp_path, monkeypatch):
    root, relative = _fixture(tmp_path, monkeypatch)
    sample = root / relative
    out = tmp_path / "export"
    (sample.parent.parent / "segment_00000.mov").unlink()
    with pytest.raises(ValueError, match="missing or symlinked source file"):
        export.export_trials(source_root=root, samples=[relative], output=out,
                             run_id="pilot", open_skate_sha="a", trueskate_sha="b")
    assert not out.exists()
    (sample.parent.parent / "segment_00000.mov").write_bytes(b"native segment")
    meta = json.loads((sample / "meta.json").read_text())
    meta["frame_times"][1] = 0.8
    _write(sample / "meta.json", meta)
    with pytest.raises(ValueError, match="uniquely identify"):
        export.export_trials(source_root=root, samples=[relative], output=out,
                             run_id="pilot", open_skate_sha="a", trueskate_sha="b")
    assert not out.exists()


def test_h1_export_accepts_qualified_short_tail_path_outside_model1_range(tmp_path, monkeypatch):
    root, relative = _fixture(tmp_path, monkeypatch)
    sample = root / relative
    meta = json.loads((sample / "meta.json").read_text())
    meta["waypoints"] = [[0.505, 0.56], [0.52, 0.73]]
    meta["duration"] = 0.05
    _write(sample / "meta.json", meta)
    segment = sample.parent.parent / "segment_00000.json"
    manifest = json.loads(segment.read_text())
    manifest["gestures"][1]["waypoints"] = meta["waypoints"]
    manifest["gestures"][1]["duration"] = meta["duration"]
    _write(segment, manifest)
    with pytest.raises(ValueError, match="strict linear admission"):
        export.export_trials(source_root=root, samples=[relative], output=tmp_path / "m1",
                             run_id="pilot", open_skate_sha="a", trueskate_sha="b")
    records = export.export_trials(
        source_root=root, samples=[relative], output=tmp_path / "h1", run_id="pilot",
        open_skate_sha="a", trueskate_sha="b", source_scope="h1_known_command")
    assert records[0]["provenance"]["source_scope"] == "h1_known_command"
    assert records[0]["command"]["contacts"][0]["points"][1]["t_s"] == 0.05


def test_h1_export_rejects_unrepresented_no_touch_and_gameplay_markers(tmp_path, monkeypatch):
    root, relative = _fixture(tmp_path, monkeypatch)
    sample = root / relative
    (sample / ".menu").write_text("")
    with pytest.raises(ValueError, match="contamination marker"):
        export.export_trials(source_root=root, samples=[relative], output=tmp_path / "h1",
                             run_id="pilot", open_skate_sha="a", trueskate_sha="b",
                             source_scope="h1_known_command")
    (sample / ".menu").unlink()
    meta = json.loads((sample / "meta.json").read_text())
    meta["gesture_distribution"] = "no_touch"
    _write(sample / "meta.json", meta)
    with pytest.raises(ValueError, match="no qualified no-touch"):
        export.export_trials(source_root=root, samples=[relative], output=tmp_path / "h1",
                             run_id="pilot", open_skate_sha="a", trueskate_sha="b",
                             source_scope="h1_known_command")


def test_strict_export_rejects_editor_and_unverifiable_evidence(tmp_path, monkeypatch):
    root, relative = _fixture(tmp_path, monkeypatch)
    sample = root / relative
    output = tmp_path / "export"
    args = dict(source_root=root, samples=[relative], output=output,
                run_id="pilot", open_skate_sha="a", trueskate_sha="b")
    marker = sample / ".editor"
    marker.touch()
    with pytest.raises(ValueError, match="contamination marker"):
        export.export_trials(**args)
    marker.unlink()

    meta_path = sample / "meta.json"
    meta = json.loads(meta_path.read_text())
    _write(meta_path, {**meta, "wda_submitted_epoch_s": "NaN"})
    with pytest.raises(ValueError, match="WDA epoch_s disagrees"):
        export.export_trials(**args)
    _write(meta_path, meta)

    original_probe = export._probe_video
    monkeypatch.setattr(export, "_probe_video", lambda path: (
        (original_probe(path)[0], None) if path.suffix == ".mov" else original_probe(path)))
    with pytest.raises(ValueError, match="native XR2 video size"):
        export.export_trials(**args)
    assert not output.exists()
