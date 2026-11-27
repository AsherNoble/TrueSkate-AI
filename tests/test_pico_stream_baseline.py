"""Compare actual retained replay send()/at() against portable executor output.

Reference sketch is unchanged source from commit
48f2a9bfea1dff7d8b2716a8e937a6a094525bb8, path
hardware/pico_kick_replay/pico_kick_replay.ino. It is the successful unshifted
one-finger replay, not the later offset experiment. No device or firmware build.
"""
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def test_actual_unshifted_replay_payloads_and_submission_times(tmp_path):
    compiler = shutil.which("c++")
    assert compiler, "C++17 compiler required for the Pico baseline contract"
    # The full unchanged original includes this header. Its fake host boundary
    # lives in the fixture before that include; no Arduino library is loaded.
    (tmp_path / "Adafruit_TinyUSB.h").write_text("#pragma once\n")
    binary = tmp_path / "baseline"
    build = subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
         "-ffp-contract=off", "-I", str(tmp_path), "-I", str(ROOT),
         str(ROOT / "tests/fixtures/pico_stream_baseline.cpp"), "-o", str(binary)],
        capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=10)
    assert run.returncode == 0, run.stdout + run.stderr
    result = json.loads(run.stdout)
    assert result["reports"] == 1342
    assert result["presses"] == result["lifts"] == 6
    assert result["empty_reports"] > 0
    assert result["max_queued"] == 32
    assert result["start_us"] == 0
    assert result["terminal_us"] == 2_682_000
    assert result["payload_mismatches"] == result["time_mismatches"] == 0
