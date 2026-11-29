"""Acquire phone-timestamped screenshots alongside a timed Pico playback."""
import json
import math
import multiprocessing
import time
from contextlib import contextmanager

from collect_timed_pico_capture import save
from record_pico_kickflips import GAME


def burst_offsets(intervals_ms):
    """Cover both sides and the interior of every eligible block on the authored timeline."""
    offsets = []
    for start_ms, stop_ms in intervals_ms:
        start, stop = start_ms / 1000 - .75, stop_ms / 1000 + .75
        # The independent verifier only interpolates across measured transitions <=5 s
        # apart. Attempt a burst at least every 1.5 s to allow a missed transition.
        steps = math.ceil((stop - start) / 1.5)
        offsets.extend(start + (stop - start) * k / steps for k in range(steps + 1))
    return offsets


def collect_game(shots, phone, intervals_ms, pause_file, origin_pipe):
    # Decode, hash and write PNGs outside the process servicing the 1 Mbaud UART.
    with origin_pipe:
        origin = origin_pipe.recv()
    attempts = []
    schedule = dict(estimated_gesture_origin_host_s=origin, offsets_s=burst_offsets(intervals_ms),
                    attempts=attempts, status='acquiring')
    path = shots.folder / 'game-witness-schedule.json'
    save(path, schedule)
    try:
        for offset in schedule['offsets_s']:
            target = origin + offset
            time.sleep(max(0, target - time.monotonic()))
            if pause_file.exists():
                raise RuntimeError('operator paused screenshot acquisition')
            started = time.monotonic()
            attempt = dict(offset_s=offset, request_host_s=started)
            attempts.append(attempt)
            if started - target > .75:
                # Do not queue catch-up bursts while the other process guards foreground.
                attempt['status'] = 'missed slot'
            else:
                before = len(shots.shots)
                shots.collect(phone, 'game', GAME, count=4)
                attempt.update(status='acquired', count=len(shots.shots) - before,
                               reply_host_s=time.monotonic())
            save(path, schedule)
        schedule['status'] = 'finished'
    except Exception as exc:
        schedule.update(status='failed', error=str(exc))
        raise
    finally:
        save(path, schedule)


@contextmanager
def during_playback(shots, phone, intervals_ms, pause_file):
    """Share only a one-shot wake-up time with the independent screenshot process."""
    ctx = multiprocessing.get_context('spawn')
    receiver, sender = ctx.Pipe(duplex=False)
    worker = ctx.Process(target=collect_game, args=(shots, phone, intervals_ms, pause_file, receiver))
    worker.start()
    receiver.close()
    try:
        yield worker, sender.send
        # The last planned screenshot is over six seconds before the end of motion.
        # Refuse late acquisition instead of sacrificing the closing marker or watchdog.
        if worker.exitcode != 0:
            raise RuntimeError('game screenshot process failed or exceeded its capture window')
        manifest = json.loads(shots.path.read_text())
        prior = len(shots.shots)
        if (manifest['run'] != shots.run or manifest['recording_uuid'] != shots.uid
                or manifest['shots'][:prior] != shots.shots
                or not manifest['shots'][prior:]
                or any(row['stage'] != 'game' for row in manifest['shots'][prior:])):
            raise ValueError('missing or unrelated gameplay screenshot burst')
        shots.shots = manifest['shots']
    finally:
        sender.close()
        if worker.is_alive():
            worker.terminate()
        worker.join(1)
        if worker.is_alive():
            worker.kill()
            worker.join()
        worker.close()
