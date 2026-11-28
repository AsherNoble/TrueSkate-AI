"""Run the shipping host entry point against the real firmware runtime without a phone."""
import importlib.util
import json
from pathlib import Path
import subprocess
import pytest

from test_pico_policy_loop import policy_loop_binary
from trueskate_ai.control import pico_link_protocol as link
from trueskate_ai.control import pico_protocol as motion


class SimulatedPort:
    def __init__(self, runtime):
        self.device = subprocess.Popen([str(runtime)], stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, text=True, bufsize=1)
        self.us = 1_000_000
        self.incoming = bytearray()
        self.operation('service')

    def operation(self, op, data=b''):
        self.device.stdin.write(f'{op} {self.us} {data.hex()}\n')
        self.device.stdin.flush()
        while True:
            line = self.device.stdout.readline()
            if line.startswith('state '):
                break
            assert line.startswith('wire ')
            self.incoming.extend(bytes.fromhex(line.split()[1]))

    def read(self, fd, size):
        self.operation('service')
        data = bytes(self.incoming[:size])
        del self.incoming[:size]
        return data

    def write(self, fd, data):
        self.operation('feed', data)
        return len(data)

    def fileno(self):
        return 1

    def monotonic_ns(self):
        return self.us * 1000

    def monotonic(self):
        return self.us / 1_000_000

    def sleep(self, seconds):
        self.us += round(seconds * 1_000_000)

    def close(self):
        self.device.stdin.close()
        assert self.device.wait(timeout=2) == 0


def test_known_six_contact_routine_through_entire_timed_player(policy_loop_binary, monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts/ops/play_pico_kickflip.py'
    spec = importlib.util.spec_from_file_location('play_pico_kickflip_test', script)
    player = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(player)
    port = SimulatedPort(policy_loop_binary)
    try:
        monkeypatch.setattr(player, 'time', port)
        monkeypatch.setattr(player, 'os', port)
        path = tmp_path / 'receipts.json'
        origin = []
        disarmed = []
        played = player.run(port, trajectory='timed', phase_ms=4, evidence_path=path,
                            on_timed_origin=origin.append, after_disarm=lambda: disarmed.append(port.monotonic()))
        assert played['status'] == 'passed', played
        assert played['submitted'] == played['completed']
        assert played['timed_receipt_check']['expected'] > 500
        saved = json.loads(path.read_text())
        assert origin == [(played['gesture_origin_board_us'] -
                           saved['command_diagnostics']['clock']['minimum_offset_us']) / 1e6]
        assert len(disarmed) == 1 and disarmed[0] > origin[0]
        assert saved['authored_gestures'][4]['times_ms'] == [0, 78]
        windows = saved['scheduled_windows']
        assert len(windows) > 16 and len({c['seq'] for c in windows}) == len(windows)
        assert any(c['segments'] for c in windows)
        assert len(saved['raw_lifts']) == 6
    finally:
        port.close()


def test_reboot_between_anchor_and_stock_refuses_to_arm(policy_loop_binary, monkeypatch, tmp_path):
    script = Path(__file__).resolve().parents[1] / 'scripts/ops/play_pico_kickflip.py'
    spec = importlib.util.spec_from_file_location('pico_boot_guard_test', script)
    player = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(player)
    port = SimulatedPort(policy_loop_binary)
    try:
        monkeypatch.setattr(player,'time',port)
        monkeypatch.setattr(player,'os',port)
        output = tmp_path/'receipts.json'
        with pytest.raises(ValueError,match='rebooted'):
            player.run(port,trajectory='timed',expected_boot=0,evidence_path=output)
        saved = json.loads(output.read_text())
        assert saved['summary']['board_boot_challenge'] != 0
        assert saved['command_diagnostics']['armed_board_us'] is None
        assert not saved['scheduled_windows'] and not saved['raw_lifts']
    finally:
        port.close()


@pytest.mark.parametrize('recover', [True, False])
def test_late_moving_usb_receipt_drains_after_reserve_rejection(
        policy_loop_binary, monkeypatch, tmp_path, recover):
    class OutstandingPort(SimulatedPort):
        saw_down = False
        rejected_at = None
        completed = False

        def write(self, fd, data):
            if self.rejected_at is not None:
                # Even on timeout, only the existing final emergency CANCEL may be written.
                assert data[0] == 0 and motion.decode(data[1:-1]).kind == motion.Type.CANCEL
            if self.saw_down and self.rejected_at is None and motion.decode(data[:-1]).kind == motion.Type.RESERVE:
                # This request is outstanding on the host while a physical report
                # misses its next 2 ms obligation and its 500 us lateness cap.
                self.operation('defer')
                for _ in range(60):
                    self.us += 100
                    self.operation('service')
                self.rejected_at = self.us
            return super().write(fd, data)

        def read(self, fd, size):
            if recover and self.rejected_at is not None and not self.completed and self.us >= self.rejected_at + 3000:
                self.operation('complete')
                self.completed = True
            data = super().read(fd, size)
            if not self.saw_down:
                for packet in data.split(b'\0'):
                    try:
                        message = link.decode(packet)
                    except ValueError:
                        continue
                    if (message.kind == link.Type.EVENT and message.event.kind == link.EventKind.SUBMITTED
                            and message.event.contacts[0].down):
                        self.saw_down = True
            return data

    script = Path(__file__).resolve().parents[1] / 'scripts/ops/play_pico_kickflip.py'
    spec = importlib.util.spec_from_file_location('pico_stopped_player_test', script)
    player = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(player)
    port = OutstandingPort(policy_loop_binary)
    try:
        monkeypatch.setattr(player, 'time', port)
        monkeypatch.setattr(player, 'os', port)
        path = tmp_path / 'receipts.json'
        with pytest.raises(ValueError, match=r'RESERVE was not admitted \(flags 15\)'):
            player.run(port, trajectory='timed', evidence_path=path)
        assert port.rejected_at + 60_000 <= port.us <= port.rejected_at + 62_000
        saved = json.loads(path.read_text())
        assert saved['phase'] == 'stopped' and saved['summary']['status'] == 'failed'
        rows = saved['execution_receipts']
        fault = next(i for i, row in enumerate(rows) if row['kind'] == 'Fault')
        assert rows[fault]['reason'] == '4'
        pending = rows[fault-1]
        assert pending['kind'] == 'Submission' and pending['state'][0][0]
        tail = rows[fault+1:]
        if recover:
            assert [r['kind'] for r in tail] == ['Completion', 'Submission', 'Completion']
            assert tail[0]['report_id'] == pending['report_id'] and tail[0]['success']
            assert tail[1]['report_id'] == tail[2]['report_id'] and tail[2]['success']
            assert not any(c[0] for c in tail[1]['state'])
            assert saved['raw_lifts'][-1]['report_id'] == tail[1]['report_id']
        else:
            assert [r['kind'] for r in tail] == ['Fault']
            assert not saved['raw_lifts']
    finally:
        port.close()


def test_telemetry_delay_before_reserve_preserves_watchdog_and_timed_contacts(
        policy_loop_binary, monkeypatch, tmp_path):
    # Reproduce the two host delays from the failed neutral lead-in. Keep servicing
    # the native board every 500 us, even when the host is occupied or the wire lags.
    class DelayedPort(SimulatedPort):
        def __init__(self, runtime):
            super().__init__(runtime)
            self.read_stall_at = None
            self.resume_write_at = None
            self.sources = {}

        def advance_to(self, deadline):
            while self.us < deadline:
                self.us = min(self.us + 500, deadline)
                self.operation('service')

        def read(self, fd, size):
            if self.read_stall_at is not None and self.us >= self.read_stall_at:
                self.advance_to(self.us + 9_000)
                self.read_stall_at = None
            return super().read(fd, size)

        def write(self, fd, data):
            try:
                command = motion.decode(data[:-1])
            except ValueError:  # Link handshake or emergency cancel delimiter.
                return super().write(fd, data)
            if command.seq == 7 and command.kind == motion.Type.RESERVE:
                # Serial writes follow the decision by one 500 us main-loop sleep.
                self.read_stall_at = self.us - 500 + 33_000
                self.resume_write_at = self.read_stall_at + 101_000
            if command.kind == motion.Type.TIMED_REPLACE:
                self.sources[command.seq] = command.source_us
                if command.seq == 12:
                    self.advance_to(self.resume_write_at)
            return super().write(fd, data)

    script = Path(__file__).resolve().parents[1] / 'scripts/ops/play_pico_kickflip.py'
    spec = importlib.util.spec_from_file_location('pico_watchdog_timed_player_test', script)
    player = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(player)
    port = DelayedPort(policy_loop_binary)
    try:
        monkeypatch.setattr(player, 'time', port)
        monkeypatch.setattr(player, 'os', port)
        path = tmp_path / 'receipts.json'
        played = player.run(port, trajectory='timed', evidence_path=path)
        assert played['status'] == 'passed'
        assert played['timed_receipt_check']['matched']
        assert played['submitted'] == played['completed']
        assert len(json.loads(path.read_text())['raw_lifts']) == 6
        # The prior accepted source remains inside the firmware's 100 ms lease.
        assert 90_000 <= port.resume_write_at - port.sources[10] < 100_000
    finally:
        port.close()
