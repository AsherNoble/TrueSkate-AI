import json
from types import SimpleNamespace

import numpy as np
import pytest

from trueskate_ai.policy.scene import labelling as m


def _probe_result(times):
    frames = [{"best_effort_timestamp_time": f"{time:.9f}"} for time in times]
    return SimpleNamespace(stdout=json.dumps({"frames": frames}))


def test_repeated_unchanged_source_uses_one_probe(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"video")
    expected = np.arange(8) / 60
    calls = []

    def probe(*args, **kwargs):
        calls.append(args[0])
        return _probe_result(expected)

    monkeypatch.setattr(m.subprocess, "run", probe)

    first = m.video_times(source)
    second = m.video_times(source)

    assert len(calls) == 1
    np.testing.assert_allclose(first, expected)
    np.testing.assert_array_equal(second, first)


def test_changed_source_identity_reprobes(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"first")
    expected = np.arange(8) / 60
    calls = []

    def probe(*args, **kwargs):
        calls.append(args[0])
        return _probe_result(expected)

    monkeypatch.setattr(m.subprocess, "run", probe)

    m.video_times(source)
    source.write_bytes(b"changed source")
    m.video_times(source)

    assert len(calls) == 2


def test_returned_arrays_cannot_mutate_cached_timestamps(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"video")
    expected = np.arange(8) / 60
    calls = []

    def probe(*args, **kwargs):
        calls.append(args[0])
        return _probe_result(expected)

    monkeypatch.setattr(m.subprocess, "run", probe)

    first = m.video_times(source)
    first[:] = -1
    second = m.video_times(source)

    assert len(calls) == 1
    assert not np.shares_memory(first, second)
    np.testing.assert_allclose(second, expected)


def test_invalid_timing_is_not_cached(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"video")
    expected = np.arange(8) / 60
    calls = []

    def probe(*args, **kwargs):
        calls.append(args[0])
        times = [0, 1 / 30] if len(calls) == 1 else expected
        return _probe_result(times)

    monkeypatch.setattr(m.subprocess, "run", probe)

    with pytest.raises(ValueError, match="native ~60 Hz"):
        m.video_times(source)
    np.testing.assert_allclose(m.video_times(source), expected)

    assert len(calls) == 2


def test_source_changed_during_probe_is_rejected_and_not_cached(tmp_path, monkeypatch):
    source = tmp_path / "video.mp4"
    source.write_bytes(b"before")
    expected = np.arange(8) / 60
    calls = []

    def probe(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 1:
            source.write_bytes(b"changed during probe")
        return _probe_result(expected)

    monkeypatch.setattr(m.subprocess, "run", probe)

    with pytest.raises(ValueError, match="changed during timestamp probe"):
        m.video_times(source)
    np.testing.assert_allclose(m.video_times(source), expected)

    assert len(calls) == 2
