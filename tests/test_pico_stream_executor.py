"""Compile portable executor against an injected HID endpoint; no device access."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def compile_executor(directory, *flags):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.fail("C++17 compiler is required for the offline Pico executor contract")
    binary = directory / "executor"
    build = subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
         *flags, "-I", str(ROOT), str(ROOT / "tests/fixtures/pico_stream_executor.cpp"),
         "-o", str(binary)], capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    return binary


@pytest.fixture(scope="module")
def executor_binary(tmp_path_factory):
    return compile_executor(tmp_path_factory.mktemp("pico-executor"))


def test_peer_lift_with_distinct_inactive_ids(tmp_path):
    executable = compile_executor(tmp_path, "-DPICO_STREAM_DISTINCT_INACTIVE_IDS=1")
    subprocess.run([str(executable), "inactive_id_after_peer_lift"], check=True, timeout=5)


@pytest.mark.parametrize("case", [
    "golden", "busy_late", "busy_recovery", "rejection", "cancel_down",
    "cancel_lift", "failed_lift_retry", "wrong_callback", "contradictory",
    "reservation", "admission", "session_and_watchdog", "pending_timeout",
    "ledger", "underrun", "clock_and_disconnect",
    "replacement_during_frozen_execution", "release_busy_and_failure",
    "capacity_and_quantization", "local_repeat_cadence", "repeat_busy_recovery",
    "source_lease", "retained_predecessor_validation", "completion_clock", "inactive_id_after_peer_lift",
    "omit_only_confirmed_neutral_repeats", "omission_prevents_idle_usb_transfer_blocking_press",
    "omission_preserves_watchdog_and_real_cancel",
])
def test_nonblocking_executor_contract(executor_binary, case):
    result = subprocess.run([str(executor_binary), case], capture_output=True,
                            text=True, timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == f"{case} passed"
