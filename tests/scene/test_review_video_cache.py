import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

import numpy as np
import pytest

from trueskate_ai.model2.scene import review_video


def _fixture(tmp_path):
    source = tmp_path / "source.mov"
    source.write_bytes(b"original video bytes")
    raw = tmp_path / "raw.json"
    metadata = {"id": "clip-001", "video": str(source), "park": "The Workshop",
                "custom": {"keep": True}}
    raw.write_text(json.dumps({"schema": "scene_labels_v1", "recordings": [metadata],
                               "episodes": [{"id": "episode-1"}]}))
    return raw, source, metadata


def _mock_encoder(monkeypatch, source, *, preview_times=None, fail=False):
    source_times = np.arange(8, dtype=float) / 60
    preview_times = source_times if preview_times is None else np.asarray(preview_times)
    times_by_path = {source.resolve(): source_times}
    calls = []

    def fake_times(path):
        return times_by_path[Path(path).resolve()].copy()

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        output = Path(command[-1])
        output.write_bytes(b"full-size h264 preview")
        times_by_path[output.resolve()] = preview_times
        if fail:
            raise subprocess.CalledProcessError(1, command, stderr=b"synthetic failure")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(review_video, "video_times", fake_times)
    monkeypatch.setattr(review_video.subprocess, "run", fake_run)
    return source_times, calls


def test_builds_full_frame_h264_preview_and_keeps_raw_recording_unchanged(
    tmp_path, monkeypatch, capsys
):
    raw, source, original_metadata = _fixture(tmp_path)
    original_bytes = source.read_bytes()
    raw_bytes = raw.read_bytes()
    source_times, calls = _mock_encoder(monkeypatch, source,
                                        preview_times=np.arange(8, dtype=float) / 60 + 1e-5)

    index_path = review_video.prepare_playback_cache(raw)

    index = json.loads(index_path.read_text())
    entry = index["entries"]["clip-001"]
    command, kwargs = calls[0]
    assert index["schema"] == "scene_review_video_cache_v1"
    assert index["complete"] is True
    assert entry["source_identity"]["path"] == str(source.resolve())
    assert entry["video"] == str((tmp_path / "review-videos" / "clip-001.mp4").resolve())
    assert entry["video_identity"]["path"] == entry["video"]
    assert entry["frame_count"] == len(source_times) == 8
    assert entry["max_timestamp_error_s"] == pytest.approx(1e-5)
    assert "-fps_mode" in command and command[command.index("-fps_mode") + 1] == "passthrough"
    assert "-pix_fmt" in command and command[command.index("-pix_fmt") + 1] == "yuv420p"
    assert "-video_track_timescale" in command
    assert kwargs["check"] is True
    assert source.read_bytes() == original_bytes
    assert raw.read_bytes() == raw_bytes
    assert "[1/1] clip-001: encoded" in capsys.readouterr().out

    original_row = {"id": "clip-001", "video": str(source), "park": "The Workshop",
                    "custom": {"keep": True}, "times": source_times.tolist()}
    paths = review_video.playback_paths(raw, {"clip-001": original_row})
    assert paths == {"clip-001": Path(entry["video"])}
    assert original_row["video"] == original_metadata["video"]
    assert original_row["custom"] == original_metadata["custom"]


def test_reuses_only_matching_source_and_preview_identities(tmp_path, monkeypatch):
    raw, source, _ = _fixture(tmp_path)
    _, calls = _mock_encoder(monkeypatch, source)

    review_video.prepare_playback_cache(raw)
    first_entry = json.loads((tmp_path / "review-video-cache.json").read_text())["entries"]["clip-001"]
    review_video.prepare_playback_cache(raw)
    assert len(calls) == 1

    source.write_bytes(b"changed original video")
    review_video.prepare_playback_cache(raw)
    second_entry = json.loads((tmp_path / "review-video-cache.json").read_text())["entries"]["clip-001"]
    assert len(calls) == 2
    assert second_entry["source_identity"] != first_entry["source_identity"]

    Path(second_entry["video"]).write_bytes(b"preview changed outside builder")
    review_video.prepare_playback_cache(raw)
    assert len(calls) == 3


@pytest.mark.parametrize("preview_times, message", [
    (np.arange(7, dtype=float) / 60, "frame count differs"),
    (np.arange(8, dtype=float) / 60 + 0.001, "PTS differs"),
])
def test_rejects_preview_with_dropped_frame_or_changed_pts_and_cleans_temporary_file(
    tmp_path, monkeypatch, preview_times, message
):
    raw, source, _ = _fixture(tmp_path)
    _mock_encoder(monkeypatch, source, preview_times=preview_times)

    with pytest.raises(ValueError, match=message):
        review_video.prepare_playback_cache(raw)

    output = tmp_path / "review-videos"
    index = json.loads((tmp_path / "review-video-cache.json").read_text())
    assert index["complete"] is False
    assert index["entries"] == {}
    assert list(output.iterdir()) == []


def test_failed_ffmpeg_run_leaves_incomplete_index_and_removes_temporary_preview(
    tmp_path, monkeypatch
):
    raw, source, _ = _fixture(tmp_path)
    _mock_encoder(monkeypatch, source, fail=True)

    with pytest.raises(subprocess.CalledProcessError):
        review_video.prepare_playback_cache(raw)

    index = json.loads((tmp_path / "review-video-cache.json").read_text())
    assert index["complete"] is False
    assert index["entries"] == {}
    assert list((tmp_path / "review-videos").iterdir()) == []


def test_output_path_cannot_overwrite_any_recording_source(tmp_path, monkeypatch):
    raw, source, metadata = _fixture(tmp_path)
    collision = tmp_path / "clip-001.mp4"
    collision.write_bytes(b"second original")
    metadata2 = {"id": "clip-002", "video": str(collision)}
    raw.write_text(json.dumps({"schema": "scene_labels_v1",
                               "recordings": [metadata, metadata2], "episodes": []}))
    monkeypatch.setattr(review_video.subprocess, "run",
                        lambda *args, **kwargs: pytest.fail("encoder must not run"))

    with pytest.raises(ValueError, match="overwrite a source"):
        review_video.prepare_playback_cache(raw, out=tmp_path)

    assert source.read_bytes() == b"original video bytes"
    assert collision.read_bytes() == b"second original"


def test_missing_index_uses_original_and_existing_stale_index_is_rejected(
    tmp_path, monkeypatch
):
    raw, source, _ = _fixture(tmp_path)
    source_times, _ = _mock_encoder(monkeypatch, source)
    row = {"id": "clip-001", "video": str(source), "times": source_times.tolist()}
    original_snapshot = dict(row)

    assert review_video.playback_paths(raw, {"clip-001": row}) == {
        "clip-001": source.resolve()
    }
    assert row == original_snapshot

    review_video.prepare_playback_cache(raw)
    source.write_bytes(b"changed original after cache build")
    with pytest.raises(ValueError, match="source is stale"):
        review_video.playback_paths(raw, {"clip-001": row})
    assert row == original_snapshot


def test_cache_resume_rejects_incomplete_or_incompatible_index(tmp_path, monkeypatch):
    raw, source, _ = _fixture(tmp_path)
    source_times, _ = _mock_encoder(monkeypatch, source, preview_times=np.arange(7) / 60)
    row = {"id": "clip-001", "video": str(source), "times": source_times.tolist()}
    with pytest.raises(ValueError, match="frame count differs"):
        review_video.prepare_playback_cache(raw)
    with pytest.raises(ValueError, match="incomplete or incompatible"):
        review_video.playback_paths(raw, {"clip-001": row})

