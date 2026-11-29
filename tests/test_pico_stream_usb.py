"""Host compile real sketch + TinyUSB binding; no target or device claims."""
from pathlib import Path
import re
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def usb_binary(tmp_path_factory):
    compiler = shutil.which("c++")
    assert compiler, "C++17 compiler required"
    binary = tmp_path_factory.mktemp("pico-usb") / "usb"
    build = subprocess.run([
        compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
        "-I", str(ROOT / "tests/fixtures/pico_usb_stubs"), "-I", str(ROOT),
        str(ROOT / "tests/fixtures/pico_stream_usb.cpp"), "-o", str(binary),
    ], capture_output=True, text=True)
    assert build.returncode == 0, build.stdout + build.stderr
    return binary


def invoke(binary, case):
    run = subprocess.run([str(binary), case], capture_output=True, text=True, timeout=5)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout.strip()


def test_descriptor_matches_actual_successful_replay(usb_binary):
    source = (ROOT / "tests/fixtures/pico_replay_reference.ino").read_text()
    def part(name):
        body = re.search(rf"static const uint8_t {name}\[\] = \{{(.*?)\}};", source, re.S)[1]
        return bytes(3 if value.strip() == "kSlots" else int(value.strip(), 0)
                     for value in body.split(",") if value.strip())
    expected = part("kHeader") + 3 * part("kContact") + part("kTail")
    assert bytes.fromhex(invoke(usb_binary, "descriptor")) == expected


@pytest.mark.parametrize("case", [
    "immediate", "callback_filters", "short", "wrong_id", "wrong_payload",
    "failed", "neutral", "bootstrap_failure", "disconnect_pending", "rejects",
    "reenumeration", "sketch_budgets", "physical_profile",
    "edge_at_limit", "edge_past_limit", "uart_overflow", "timing_logic", "usb_preemption", "deadline_rx",
])
def test_real_sketch_binding_with_injected_hardware(usb_binary, case):
    assert invoke(usb_binary, case) == f"{case} passed"


def test_mac_only_cdc_telemetry_is_bounded_and_retains_backpressured_bytes(tmp_path):
    binary=tmp_path/'cdc-telemetry'
    subprocess.run([shutil.which('c++'),'-std=c++17','-Wall','-Wextra','-Werror',
        '-DPICO_STREAM_CDC_TELEMETRY=1','-I',str(ROOT/'tests/fixtures/pico_usb_stubs'),
        '-I',str(ROOT),str(ROOT/'tests/fixtures/pico_stream_usb.cpp'),'-o',str(binary)],
        check=True,capture_output=True,text=True)
    assert invoke(binary,'cdc_telemetry')=='cdc_telemetry passed'


@pytest.mark.parametrize("packet_cost_us", [300, 600])
def test_receive_guard_handles_arrival_phase_with_bounded_synthetic_work(usb_binary, packet_cost_us):
    # This is an algorithmic phase sweep, not evidence of hardware WCET/IRQ bounds.
    # Preserve the original action at4000us and500us cap in both drivers.
    outcomes = {False: [], True: []}
    for guarded in (False, True):
        for phase_us in range(0, 2000, 50):
            result = subprocess.run([str(usb_binary), "deadline_phase", str(phase_us),
                str(packet_cost_us), str(int(guarded))], capture_output=True, text=True, timeout=5)
            assert result.returncode == 0, result.stdout + result.stderr
            outcomes[guarded].append(result.stdout.strip())
    assert outcomes[True] == ["on_time"] * 40
    if packet_cost_us == 600:
        assert "late" in outcomes[False], "negative control must expose byte-only service gaps"


def test_isolated_admission_probe_never_submits_benchmark_states(tmp_path):
    binary=tmp_path/'admission-cost'
    result=subprocess.run([shutil.which('c++'),'-std=c++17','-Wall','-Wextra','-Werror',
        '-DPICO_STREAM_CDC_TELEMETRY=1','-DPICO_STREAM_ADMISSION_BENCH=1',
        '-I',str(ROOT/'tests/fixtures/pico_usb_stubs'),'-I',str(ROOT),
        str(ROOT/'tests/fixtures/pico_stream_usb.cpp'),'-o',str(binary)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert invoke(binary,'admission_cpu')=='admission_cpu passed'


def test_optical_marker_uses_successful_completion_without_changing_usb_contract(tmp_path):
    binary=tmp_path/'optical-marker'
    build=subprocess.run([shutil.which('c++'),'-std=c++17','-Wall','-Wextra','-Werror',
        '-DPICO_STREAM_OPTICAL_MARKER=1','-I',str(ROOT/'tests/fixtures/pico_usb_stubs'),
        '-I',str(ROOT),str(ROOT/'tests/fixtures/pico_stream_usb.cpp'),'-o',str(binary)],
        capture_output=True,text=True)
    assert build.returncode==0,build.stderr
    for case in ('optical_marker','optical_bad_completion','immediate','failed','short','wrong_payload',
                 'disconnect_pending','edge_at_limit','edge_past_limit','deadline_rx','usb_preemption'):
        assert invoke(binary,case)==f'{case} passed'
