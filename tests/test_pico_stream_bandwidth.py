"""Paced UART capacity checks; synthetic clocks never establish hardware timing."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def profiles(tmp_path_factory):
    compiler = shutil.which('c++')
    assert compiler, 'C++17 compiler required'
    target = tmp_path_factory.mktemp('pico-bandwidth') / 'bandwidth'
    build = subprocess.run(
        [compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-pedantic',
         '-I', str(ROOT), str(ROOT / 'tests/fixtures/pico_stream_bandwidth.cpp'),
         '-o', str(target)], capture_output=True, text=True,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(target)], capture_output=True, text=True, timeout=15)
    assert run.returncode == 0, run.stderr
    return {row['profile']: row for row in map(json.loads, run.stdout.splitlines())}


def test_two_megabaud_carries_actual_runtime_events_and_admission_replies(profiles):
    row = profiles['fast']
    assert row['steady_events'] == [0, 20, 20, 0, 0, 0, 0, 500, 500, 0, 0, 0]
    assert row['steady_bytes'] == 84_720
    # The finite synthetic episode eventually expires; steady window stays healthy.
    assert row['first_fault_us'] >= 1_200_000


def test_raw_115200_cannot_sustain_receipts_even_with_continuous_tx_progress(profiles):
    row = profiles['slow']
    assert 0 < row['first_fault_us'] < 1_200_000
    assert row['steady_bytes'] < 84_720
    # Continuous slow progress is NOT the zero-progress watchdog condition.
    assert row['max_pending_progress_gap_us'] < 20_000
    assert row['fault_progress_gap_us'] < 20_000
    assert row['fault'] == 1  # Runtime cancels; this is not USB failure.
    # Current Runtime drops the control ACK when its16-frame TX queue is full.
    # Record this failure honestly even though execution events subsequently drain.
    assert row['fed_commands'] == row['commands'] == 6
    assert row['acks'] == 5 and row['rejections'] == 0
    assert row['disarmed_events'] > 0


def test_zero_progress_stall_is_a_separate_failure_mode(profiles):
    row = profiles['stalled']
    # First queued report after the225ms stall begins at226ms. The no-progress
    # timer begins when that frame is queued, not at the artificial stall edge.
    assert row['first_fault_us'] == 246_000
    assert 20_000 <= row['fault_progress_gap_us'] <= 20_100
    assert row['max_pending_progress_gap_us'] >= 20_000
    assert row['disarmed_events'] > 0


@pytest.mark.parametrize('profile', ['fast', 'slow', 'stalled'])
def test_paced_link_preserves_execution_evidence_and_host_credit(profiles, profile):
    row = profiles[profile]
    assert row['one_credit'] and row['drained']
    assert row['decode_errors'] == row['event_sequence_gaps'] == 0
    assert row['events'] > 0 and row['acks'] > 0
    assert row['all_events'][7] == row['all_events'][8] == row['reports']
    assert row['uncertain_events'] == 0
