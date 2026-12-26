"""Only the short, already-packed qualification replays can omit RGB staging."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ops"))
from test_xr2_cadence_raw_witness import independent_touch_fixture, recording, save
from trueskate_ai.collection import native_decode_cache as native
from v4_device.collect import bind_env
from xr2_timed_paths import export_game_labels as export
from xr2_timed_paths.frame_witness import cadence, stock_cache


def test_bind_environment_is_private_and_checks_every_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv(native.ENV, str(tmp_path / "native"))
    monkeypatch.setenv(stock_cache.ENV, str(tmp_path / "witness"))
    summary = tmp_path / "summary.json"
    save(summary, dict(qualified=True, stock_smoke="base", additional_smokes=["extra"]))
    clocks = [tmp_path / name / "native_pts.json" for name in ("base", "extra")]
    for path in clocks:
        path.parent.mkdir()
        save(path, [i / 60 for i in range(3600)])
    original = dict(os.environ)
    assert bind_env(summary) == {k: v for k, v in original.items() if k != native.ENV}
    assert dict(os.environ) == original
    for path in clocks:
        for invalid in ([i / 60 for i in range(3601)], [], {}, None):
            save(path, invalid)
            assert bind_env(summary) == original
        save(path, [0, 1 / 60])
    clocks[-1].unlink()
    assert bind_env(summary) == original


def test_bind_reproduces_stock_witness_and_still_refuses_changed_pts(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.delenv(stock_cache.ENV, raising=False)
    monkeypatch.delenv(native.ENV, raising=False)
    monkeypatch.setenv("TRUESKATE_LAZY_SCOPE_GRIDS", "1")
    recording(raw)
    receiver = independent_touch_fixture(raw, monkeypatch)
    assert export.publish(raw, receiver, 5000, .02)["status"] == "passed"
    labels = (raw / "labels.json").read_bytes()
    summary = tmp_path / "summary.json"
    save(summary, dict(qualified=True, stock_smoke="raw"))
    monkeypatch.setenv(native.ENV, str(tmp_path / "native"))
    monkeypatch.setenv(stock_cache.ENV, str(tmp_path / "witness"))
    with patch.dict(os.environ, bind_env(summary), clear=True), patch.object(
        cadence, "verify_stock", wraps=cadence.verify_stock
    ) as verify:
        assert export.serialize(export.verify_export(raw)) == labels
        assert not (tmp_path / "native").exists()
        assert verify.call_count == 1
        assert export.serialize(export.verify_export(raw)) == labels
        assert verify.call_count == 1
        clock = raw / "native_pts.json"
        pts = json.loads(clock.read_text())
        pts[30] += .0001
        save(clock, pts)
        with pytest.raises(ValueError, match="does not reproduce"):
            export.verify_export(raw)
        assert verify.call_count == 2
    assert os.environ[native.ENV] == str(tmp_path / "native")
