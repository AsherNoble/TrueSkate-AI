"""Compile portable executor against an injected HID endpoint; no device access."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def executor_binary(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.fail("C++17 compiler is required for the offline Pico executor contract")
    binary = tmp_path_factory.mktemp("pico-executor") / "executor"
    build = subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
         "-I", str(ROOT), str(ROOT / "tests/fixtures/pico_stream_executor.cpp"),
         "-o", str(binary)], capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    return binary


@pytest.mark.parametrize("case", [
    "golden", "busy_late", "busy_recovery", "rejection", "cancel_down",
    "cancel_lift", "failed_lift_retry", "wrong_callback", "contradictory",
    "reservation", "admission", "session_and_watchdog", "pending_timeout",
    "ledger", "underrun", "clock_and_disconnect",
    "replacement_during_frozen_execution", "release_busy_and_failure",
    "capacity_and_quantization", "local_repeat_cadence", "repeat_busy_recovery",
    "source_lease", "retained_predecessor_validation", "completion_clock",
])
def test_nonblocking_executor_contract(executor_binary, case):
    result = subprocess.run([str(executor_binary), case], capture_output=True,
                            text=True, timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == f"{case} passed"
