import json
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'ops'))
from trueskate_ai.collection.pico_training_schedule import TRAINING_INTERVALS
from xr2_timed_paths.frame_witness.distributed import burst_offsets, during_playback


class SyntheticShots:
    """Small evidence producer that can be pickled by macOS's spawn context."""
    def __init__(self, folder):
        self.folder, self.uid, self.run = folder, 'recording', 'run'
        self.path = folder / 'frame-witnesses.json'
        self.shots = [dict(stage='opening')]
        self.persist()

    def __setstate__(self, state):
        # Only the spawned process unpickles this, so the file marks it as running.
        self.__dict__.update(state)
        (self.folder / 'worker-running').touch()

    def persist(self):
        self.path.write_text(json.dumps(dict(recording_uuid=self.uid, run=self.run, shots=self.shots)))

    def collect(self, phone, stage, bundle, count):
        assert stage == 'game' and count == 4
        self.shots.extend(dict(stage=stage) for _ in range(count))
        self.persist()


def wait_until_running(shots):
    """A busy machine can take seconds to start a process; time the slots from then."""
    end = time.monotonic() + 60
    while not (shots.folder / 'worker-running').exists():
        assert time.monotonic() < end, 'the screenshot process never started'
        time.sleep(.01)


def test_targets_span_both_sides_and_inside_all_eligible_training_blocks():
    targets = burst_offsets(TRAINING_INTERVALS)
    assert targets == sorted(set(targets))
    for left_ms, right_ms in TRAINING_INTERVALS:
        left, right = left_ms / 1000, right_ms / 1000
        inside = [t for t in targets if left - .751 <= t <= right + .751]
        assert inside[0] < left and inside[-1] > right
        assert max(b - a for a, b in zip(inside, inside[1:])) <= 1.5 + 1e-9


def test_spawned_process_joins_original_run_with_measured_game_shots(tmp_path):
    shots = SyntheticShots(tmp_path)
    with during_playback(shots, 'phone', [(750, 751)], tmp_path / 'PAUSE') as (worker, send_origin):
        wait_until_running(shots)
        # First slot is in the past and must not be replayed in a burst of catch-up requests.
        send_origin(time.monotonic() - 1)
        worker.join(30)
    runs = json.loads((tmp_path / 'game-witness-schedule.json').read_text())
    assert runs['status'] == 'finished'
    assert runs['attempts'][0]['status'] == 'missed slot'
    assert any(step['status'] == 'acquired' for step in runs['attempts'])
    assert shots.shots[0]['stage'] == 'opening' and shots.shots[-1]['stage'] == 'game'


def test_failed_game_burst_prevents_closing_on_mixed_witness_evidence(tmp_path):
    shots = SyntheticShots(tmp_path)
    pause = tmp_path / 'PAUSE'
    pause.touch()
    with pytest.raises(RuntimeError, match='game screenshot process'):
        with during_playback(shots, 'phone', [(750, 751)], pause) as (worker, send_origin):
            wait_until_running(shots)
            send_origin(time.monotonic())
            worker.join(30)
    assert shots.shots == [dict(stage='opening')]
    report = json.loads((tmp_path / 'game-witness-schedule.json').read_text())
    assert report['status'] == 'failed' and 'paused' in report['error']
