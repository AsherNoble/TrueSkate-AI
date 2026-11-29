"""Exercise the timed path's board renderer, admission, and USB schedule."""
from pathlib import Path
import subprocess


def test_timed_firmware(tmp_path):
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "pico-timed"
    subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pedantic",
                    "-I", str(root), str(root / "tests/fixtures/pico_timed_path.cpp"),
                    "-o", str(target)], check=True)
    subprocess.run([target], check=True, timeout=10)
