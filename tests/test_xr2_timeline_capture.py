import importlib.util
import json
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest


HERE = Path(__file__).resolve().parents[1] / "scripts/ops/xr2_touch_timeline"


def module(name, folder=HERE):
    spec = importlib.util.spec_from_file_location(name, folder / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_foreground_loss_allows_player_cleanup():
    helpers = module("capture_utils")
    unsafe = threading.Event()
    with socket.socket() as actual:
        port = helpers.ForegroundPort(actual, unsafe)
        assert port.fileno() == actual.fileno()
        unsafe.set()
        with pytest.raises(RuntimeError, match="foreground"):
            port.fileno()
        assert port.fileno() == actual.fileno()
        assert port.cancel_fileno() == actual.fileno()


@pytest.mark.parametrize("guarded,write_error", [(True, False), (True, True), (False, False)])
def test_late_foreground_loss_cannot_interrupt_emergency_cancel(tmp_path, monkeypatch, guarded, write_error):
    player = module("play_pico_kickflip", HERE.parent)
    unsafe = threading.Event()
    raw = SimpleNamespace(fileno=lambda: 91)
    port = module("capture_utils").ForegroundPort(raw, unsafe) if guarded else raw
    host = player.HostSession(nonce=9)
    writes = []

    def read(fd, size):
        # Normal I/O already passed its foreground check. A separate failure
        # now enters cleanup at the same time as the guard interrupts playback.
        assert fd == 91
        host.session = 44
        unsafe.set()
        raise ValueError("primary read error")

    def write(fd, data):
        writes.append((fd, data))
        if write_error and len(writes) == 2:
            raise OSError("cancel write failed")
        return len(data)

    monkeypatch.setattr(player, "HostSession", lambda **kw: host)
    monkeypatch.setattr(player, "os", SimpleNamespace(read=read, write=write))
    evidence = tmp_path / "receipts.json"
    with pytest.raises(ValueError, match="primary read error"):
        player.run(port, neutral_seconds=.1, evidence_path=evidence)
    cancel = player.motion.Command(player.motion.Type.CANCEL, 44, 0)
    assert len(writes) == 2 and writes[-1] == (91, b"\0" + player.motion.encode(cancel))
    saved = json.loads(evidence.read_text())
    assert saved["summary"]["status"] == "failed"
    assert saved["summary"]["error"] == "primary read error"
    assert saved["execution_receipts"] == []
    if guarded:
        with pytest.raises(RuntimeError, match="foreground"):
            port.fileno()


def test_standalone_receiver_bundle_ids():
    allowed = module("capture_utils").is_timeline_helper
    assert allowed("com.trueskate.research.touchtimeline")
    assert allowed("org.example.touchlogger.physical20261013")
    assert not allowed("com.apple.mobilesafari")


def test_launch_guard_waits_for_foreground_and_fails_if_it_never_arrives(monkeypatch):
    helpers = module("capture_utils")
    monkeypatch.setattr(helpers.time, "sleep", lambda _seconds: None)
    observed = iter(["springboard", "previous", "helper"])
    helpers.wait_for_foreground(lambda: next(observed), "helper")
    with pytest.raises(RuntimeError, match="foreground"):
        helpers.wait_for_foreground(lambda: "previous", "helper", timeout=0)


def test_native_recording_rejects_short_sparse_or_corrupt_capture():
    validate_pts = module("capture_utils").validate_pts
    assert validate_pts([i / 60 for i in range(1_621)], 27) == 27
    for values in ([0, 1], [i / 30 for i in range(811)], [0, float("nan")],
                   [0, .1, .1], [i / 60 for i in range(2_703)]):
        with pytest.raises(ValueError):
            validate_pts(values, 27)


def test_phone_clock_rejects_mismatched_nonce_and_reversed_times():
    class Replies:
        def send(self, encoded):
            request = json.loads(encoded)
            self.replies = [dict(request, nonce="wrong", t2_uptime_s=8.0, t3_uptime_s=8.0),
                            dict(request, t2_uptime_s=8.0, t3_uptime_s=7.0),
                            dict(request, t2_uptime_s=8.0, t3_uptime_s=8.0)]
        def settimeout(self, _):
            pass
        def recv(self, _):
            return json.dumps(self.replies.pop(0)).encode()
    sample = module("clock_probe").sample(Replies(), "pilot", "secret", 2)
    assert sample["phone_receive_s"] == sample["phone_send_s"] == 8.0
    assert sample["holdout"] and sample["host_send_s"] <= sample["host_receive_s"]


def test_recorder_can_name_the_recording_in_event_metadata(tmp_path):
    event = module("capture_utils").event_logger(tmp_path / "events.jsonl")
    event("start-intent", name="helper")
    row = json.loads((tmp_path / "events.jsonl").read_text())
    assert row["event"] == "start-intent" and row["name"] == "helper"


def test_helper_log_only_publishes_complete_records_from_this_run(tmp_path):
    accept = module("capture_utils").accept_helper_log
    staged = tmp_path / "partial"
    final = tmp_path / "phone.jsonl"
    for raw, size in ((b'{"run":"a"}\n', 99), (b'{"run":"a"}', 11), (b'{"run":"b"}\n', 12)):
        staged.write_bytes(raw)
        with pytest.raises(ValueError):
            accept(staged, final, "a", size)
        assert not final.exists()
    staged.write_bytes(b'{"run":"a"}\n')
    accept(staged, final, "a", staged.stat().st_size)
    assert final.read_bytes() == b'{"run":"a"}\n'


@pytest.mark.parametrize("stage", ["send", "recv"])
def test_connected_udp_refusal_while_helper_starts_is_a_missed_sample(stage):
    class Startup:
        def send(self, _):
            if stage == "send":
                raise ConnectionRefusedError()
        def settimeout(self, _):
            pass
        def recv(self, _):
            raise ConnectionRefusedError()
    r = module("clock_probe").sample(Startup(), "pilot", "token", 4)
    assert r["timeout"] and r["seq"] == 4 and r["error"] == "listener-not-ready"
