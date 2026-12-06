"""Bounded XR1 lift-spacing diagnostic; requires an exclusive rig/ESP32 booking.

Uses an explicitly selected scene-policy source checkout for its existing capture,
foreground, coordinate and LiveTouch contracts. Start capture first, then gui_run.
No service management, recovery, collection, firmware flashing or model inference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys
import threading
import time

import cv2
import numpy as np

UP = [(0, 0., 0.), (0, 0., 0.)]
STEP = .015
MAX_SECONDS = 20 * 60


def sample(gesture, ms):
    times, points = gesture['times_ms'], gesture['points']
    if not (len(times) == len(points) >= 2 and times[0] == 0
            and all(b > a for a, b in zip(times, times[1:]))
            and 0 < times[-1] <= 300):
        raise ValueError('expected one short timed gesture, starting at zero')
    if not 0 <= ms <= times[-1]:
        return (0, 0., 0.)
    for a, b, ta, tb in zip(points, points[1:], times, times[1:]):
        if ms <= tb:
            f = (ms-ta)/(tb-ta)
            return (1, a[0]+f*(b[0]-a[0]), a[1]+f*(b[1]-a[1]))
    raise AssertionError('unreachable sample')


def schedule(gesture, condition):
    if condition not in ('immediate', 'up15', 'up30'):
        raise ValueError('unknown condition')
    down = [[sample(gesture, k*STEP*1000), UP[1]]
            for k in range(int(gesture['times_ms'][-1]/(STEP*1000))+1)]
    # up30 deliberately holds the SAME last position one extra step.
    return down + ([down[-1], UP] if condition == 'up30' else [UP] if condition == 'up15' else [])


def trial_order(pairs):
    if not 1 <= pairs <= 12:
        raise ValueError('one to twelve pairs allowed')
    order = []
    for i in range(pairs):
        if i % 3 == 0:
            order.append('control')
        order.extend(('immediate', 'up15') if i % 2 == 0 else ('up15', 'immediate'))
    return order


def glow_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 25)
            & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 150))
    mask[:int(.25*len(mask))] = False
    mask[int(.92*len(mask)):] = False
    return mask


def check_reader(reader, visible):
    if reader.error is not None or reader.closed.is_set():
        raise RuntimeError(f'capture closed or failed: {reader.error}')
    latest = reader.latest()
    if latest is None or not visible(latest[2]):
        raise RuntimeError('no verified Workshop gameplay frame')
    # CoreMediaIO can suppress unchanged frames. Silence alone is not a fault;
    # post-reset frame arrival and a visible gesture response are checked below.
    return latest


def settle(reader, visible, after_reset, clock=time.monotonic, sleep=time.sleep):
    start, quiet_from = clock(), None
    while clock()-start < 6:
        latest = check_reader(reader, visible)
        now = clock()
        recent = reader.since(now-.2)
        if latest[0] <= after_reset:
            if now-start > 1:
                raise RuntimeError('no capture response after reset')
            sleep(.02)
            continue
        still = (not recent or max(float(np.abs(f[2].astype(np.int16)-latest[2]).mean())
                                   for f in recent) < .5)
        quiet = still and glow_mask(latest[2]).sum() <= 15
        quiet_from = (now if quiet_from is None else quiet_from) if quiet else None
        if quiet_from is not None and now-quiet_from >= .3 and now-start >= .5:
            return now-start
        sleep(.02)
    raise RuntimeError('reset view did not settle')


def guarded_play(touch, frames, guard, *, clock=time.monotonic, sleep=time.sleep):
    """Keep checking gameplay while board playback blocks; close owner on a fault.

    This requires the candidate firmware's tested CANCEL stop: old firmware can
    re-touch after its owner disconnects. No socket commands race with play().
    """
    result, error = [], []

    def play():
        try:
            result.append(touch.play(frames, STEP, lead_frames=20))
        except BaseException as exc:
            error.append(exc)

    guard()
    worker = threading.Thread(target=play, daemon=True)
    worker.start()
    deadline = clock()+3
    try:
        while worker.is_alive():
            guard()
            if clock() > deadline:
                raise TimeoutError('board playback exceeded bounded deadline')
            sleep(.02)
    except BaseException:
        touch.broken = True
        try:
            touch.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        touch.sock.close()  # bridge CANCEL must stop queue before lifting
        worker.join(1)
        raise
    worker.join()
    if error:
        raise error[0]
    return result[0]


def telemetry(touch, *, expected_count, expected_down, retained):
    touch.sock.sendall(b'TLOG\n')
    end, rows = time.monotonic()+2, []
    while time.monotonic() < end:
        while b'\n' in touch.pending:
            raw, touch.pending = touch.pending.split(b'\n', 1)
            line = raw.decode('ascii', 'replace').strip()
            rows.append(line)
            retained.append(line)
            if line.startswith(('ERR', 'ABORT')):
                touch.broken = True
                raise RuntimeError(line)
            if line.startswith('TLOG_END'):
                validate_telemetry(rows, expected_count=expected_count, expected_down=expected_down)
                return rows
        touch.sock.settimeout(.1)
        try:
            chunk = touch.sock.recv(8192)
        except socket.timeout:
            continue
        if not chunk:
            raise ConnectionError('bridge closed during telemetry')
        touch.pending += chunk
    raise TimeoutError('no complete buffered telemetry')


def validate_telemetry(rows, *, expected_count=None, expected_down=None):
    """Submission success only: Arduino enum1 means no immediate stack error."""
    if not rows or not rows[0].startswith('TLOG_BEGIN '):
        raise ValueError('missing telemetry header')
    count = int(rows[0].split()[1])
    if count < 1 or (expected_count is not None and count != expected_count):
        raise ValueError('wrong telemetry report count')
    reports = [r for r in rows if r.startswith('TLOG ')]
    if len(reports) != count or not rows[-1].startswith(f'TLOG_END {count} overflow=0'):
        raise ValueError('incomplete or overflowing telemetry')
    parsed = []
    for i, report in enumerate(reports):
        fields = report.split()
        values = dict(s.split('=', 1) for s in fields[2:])
        if int(fields[1]) != i or int(values['status']) != 1 or int(values['code']) != 0:
            raise ValueError('notification was not accepted by the stack')
        parsed.append({k: int(v) for k, v in values.items()})
    if expected_down is not None:
        if (sum(r['down_mask'] == 1 for r in parsed) != expected_down
                or sum(r['lift_mask'] == 1 for r in parsed) != 1
                or any(r['down_mask'] not in (0, 1) or r['lift_mask'] not in (0, 1) for r in parsed)):
            raise ValueError('telemetry contact masks differ from the schedule')
    deadlines = [r['scheduled_us'] for r in parsed if r['scheduled_us'] != 0]
    if any((b-a) % 2**32 != 15000 for a, b in zip(deadlines, deadlines[1:])):
        raise ValueError('telemetry cadence differs from the schedule')


def board_clock(touch, n=8):
    rows = []
    for _ in range(n):
        sent = time.monotonic()
        reply = touch._ask('CLOCK', 'CLOCK ', prefix=True)
        received = time.monotonic()
        rows.append(dict(sent_s=sent, received_s=received,
                         board_us=int(reply.split('us=')[1])))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--fifo', required=True)
    parser.add_argument('--gesture', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=12)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root/'src'))
    from trueskate_ai.control.live_touch import LiveTouch
    from trueskate_ai.data.usable_region import path_is_usable
    from trueskate_ai.policy.live_capture import CaptureReader
    from trueskate_ai.policy.live_guard import gameplay_visible

    gesture = json.loads(args.gesture.read_text())
    if not path_is_usable(gesture['points']):
        raise ValueError('gesture leaves existing approved usable region')
    order = trial_order(args.pairs)
    prepared = {c: schedule(gesture, c) for c in ('immediate', 'up15')}
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out/'plan.json').write_text(json.dumps(dict(gesture=gesture, order=order,
        step_s=STEP, lead_frames=20, source_root=str(args.source_root)), indent=2))
    reader = CaptureReader(args.fifo, keep=360).start()
    began = time.monotonic()
    while reader.latest() is None:
        if reader.closed.is_set() or time.monotonic()-began > 15:
            raise RuntimeError('capture did not start')
        time.sleep(.02)
    guard = lambda: check_reader(reader, gameplay_visible)
    outcome = dict(completed=False)
    try:
        with LiveTouch() as touch:
            clock_before = board_clock(touch)
            (args.out/'clock-before.json').write_text(json.dumps(clock_before))
            for i, condition in enumerate(order):
                if time.monotonic()-began > MAX_SECONDS-10:
                    raise TimeoutError('run time box reached')
                row = dict(trial=i, condition=condition, status='intent', telemetry=[], intent_s=time.monotonic())
                path = args.out/f'trial-{i:02}.json'
                path.write_text(json.dumps(row))  # preserve intent before even the reset touch
                start = row['intent_s']
                try:
                    guard()
                    touch.frame(UP)
                    time.sleep(.3)
                    reset_s = time.monotonic()
                    touch.reset_tap()
                    row['settled_s'] = settle(reader, gameplay_visible, reset_s)
                    guard()
                    if condition == 'control':
                        start = time.monotonic()
                    else:
                        frames = prepared[condition]
                        row['play_attempt_s'] = time.monotonic()
                        touch.run_sent_s = None
                        row['board_late_us'] = guarded_play(touch, frames, guard)
                        start = touch.run_sent_s+20*STEP
                        row['start_s'] = start
                        telemetry(touch, expected_count=len(frames)+20+(condition == 'immediate'),
                                  expected_down=sum(f[0][0] for f in frames), retained=row['telemetry'])
                    end = start+3.
                    while time.monotonic() < end:
                        guard()
                        time.sleep(.05)
                    row['status'] = 'completed'
                except BaseException as exc:
                    row.update(status='aborted', error=f'{type(exc).__name__}: {exc}')
                    raise
                finally:
                    if row.get('play_attempt_s') and touch.run_sent_s is not None:
                        start = touch.run_sent_s+20*STEP
                    row.setdefault('start_s', start)
                    captured = [f for f in reader.since(start-.3) if f[0] <= start+3.]
                    masks = [glow_mask(f[2]) for f in captured]
                    glow = [int(m.sum()) for m in masks]
                    row.update(arrival_s=[f[0] for f in captured], index=[int(f[1]) for f in captured],
                               glow=glow, edge=[float(np.nonzero(m)[0].max()/len(m)) if m.any() else None for m in masks])
                    path.write_text(json.dumps(row))
                    if captured:
                        np.savez_compressed(args.out/f'trial-{i:02}.npz',
                            frames=np.stack([f[2] for f in captured]), arrival_s=row['arrival_s'], index=row['index'])
                print(json.dumps(dict(trial=i, condition=condition, glow=max(glow, default=0),
                                      board_late_us=row.get('board_late_us'))), flush=True)
                if condition != 'control' and max(glow, default=0) <= 30:
                    raise RuntimeError('no visible gesture response; stop without recovery/replacement')
            (args.out/'clock-after.json').write_text(json.dumps(board_clock(touch)))
            outcome['completed'] = True
    except BaseException as exc:
        outcome['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # Closing the read descriptor through process exit ends the temporary capture.
        outcome['elapsed_s'] = time.monotonic()-began
        (args.out/'ended.json').write_text(json.dumps(outcome))


if __name__ == '__main__':
    main()
