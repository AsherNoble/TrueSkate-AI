#!/usr/bin/env python3
"""One bounded optical latency pilot; explicit camera-ready file releases playback.

Use gui_run on the rig. Default only writes the schedule. Never starts collection.
The optical firmware must already be installed; its LED marks completed USB reports.
"""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import time

from trueskate_ai.collection import pico_gestures
from play_pico_kickflip import run
from record_pico_kickflips import GAME, http, phone_session
from bench_pico_disarmed_link import run as disarmed_check


def schedule(phase):
    gestures = []
    onset = 1000.

    def add(family, times, xs):
        nonlocal onset
        gestures.append(dict(finger=0, family=family, onset_ms=onset,
                             times_ms=times, xs=xs, ys=[.5] * len(xs)))
        onset += times[-1] + 700

    if phase == 'framing':
        for _ in range(2):
            add('tap', [0, 100], [.5, .5])
    elif phase == 'pilot':
        for _ in range(10):
            add('tap', [0, 100], [.5, .5])
        for duration in (100, 300, 600):
            for reverse in (False, True, False, True):
                xs = [.25, .5, .75]
                add('straight', [0, duration / 2, duration], xs[::-1] if reverse else xs)
        for reverse in (False, True, False, True):
            xs = [.25, .5, .5, .75]
            add('pause', [0, 200, 400, 600], [1-x for x in xs] if reverse else xs)
            xs = [.25, .5, .75, .5, .25]
            add('reverse', [0, 150, 300, 450, 600], [1-x for x in xs] if reverse else xs)
    else:
        raise ValueError('unknown phase')
    seconds = (onset + 1000) / 1000
    knots, first = pico_gestures.knots(gestures, seconds, reset=False)
    assert len(knots) / 60 < 45 and not knots[-1].mask
    return dict(version=1, phase=phase, park='Workshop', seconds=len(knots)/60,
                first_gesture_tick=first, gestures=gestures,
                scheduled_knots=[[k.mask, *k.coords] for k in knots]), knots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--phase', choices=('framing', 'pilot'), default='framing')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--camera-ready', type=Path)
    parser.add_argument('--port')
    parser.add_argument('--tunnel-python')
    parser.add_argument('--phone-ip')
    args = parser.parse_args()
    plan, knots = schedule(args.phase)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'plan.json').write_text(json.dumps(plan) + '\n')
    if not args.execute:
        print(json.dumps(dict(prepared=True, seconds=plan['seconds'], gestures=len(plan['gestures']))))
        return
    if not args.port or not args.tunnel_python or not args.camera_ready:
        parser.error('execution requires port, tunnel-python and camera-ready')
    if args.camera_ready.exists():
        raise RuntimeError('stale camera-ready file; no touches sent')
    daemon = subprocess.run(['launchctl', 'print', 'system/com.trueskate.remotexpc-tunnel'],
                            capture_output=True, text=True, check=True)
    if 'state = running' not in daemon.stdout:
        raise RuntimeError('required recording tunnel daemon is not running')
    import serial
    with serial.Serial(args.port, baudrate=1000000, timeout=0, write_timeout=0,
                       rtscts=False, dsrdtr=False) as port:
        time.sleep(.3)
        port.reset_input_buffer()
        disarmed_check(port, mode='paced', count=8, output=args.out / 'clock-preflight.json',
                       require_clock_progress=True)

    def event(kind, **fields):
        row = dict(event=kind, unix_s=time.time(), **fields)
        with (args.out / 'events.jsonl').open('a') as output:
            output.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)

    def helper(script, *command):
        result = subprocess.run([args.tunnel_python, str(Path(__file__).with_name(script)),
                                 '--rsd', ready['address'], str(ready['rsd_port']), *command],
                                capture_output=True, text=True, timeout=180)
        (args.out / f'{Path(script).stem}.log').write_text(result.stdout + '\n' + result.stderr)
        result.check_returncode()
        return json.loads(result.stdout.strip().splitlines()[-1])

    with phone_session(args.out, args.tunnel_python, args.phone_ip, event) as (ready, phone, base):
        event('waiting-for-camera', seconds=plan['seconds'], gestures=len(plan['gestures']))
        deadline = time.monotonic() + 180
        while not args.camera_ready.exists():
            if time.monotonic() > deadline:
                raise TimeoutError('camera not confirmed; no touches sent')
            time.sleep(.1)
        args.camera_ready.unlink()
        if http(phone + '/wda/activeAppInfo')['value']['bundleId'] != GAME:
            raise RuntimeError('foreground changed; no touches sent')
        recording = http(phone + '/wda/video/start', {'fps': 60})['value']
        (args.out / 'recording.json').write_text(json.dumps(recording) + '\n')
        play_error = None
        try:
            import serial
            time.sleep(.5)
            with serial.Serial(args.port, baudrate=1000000, timeout=0, write_timeout=0,
                               rtscts=False, dsrdtr=False) as port:
                time.sleep(.25)
                port.reset_input_buffer()
                gc.collect()
                gc.disable()
                try:
                    played = run(port, knots=knots, evidence_path=args.out / 'receipts.json')
                finally:
                    gc.enable()
            (args.out / 'player.json').write_text(json.dumps(played) + '\n')
            event('playback-ended', player=played)
            time.sleep(.5)
        except Exception as exc:
            play_error = exc
            played = {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)}
            (args.out / 'player.json').write_text(json.dumps(played) + '\n')
            event('playback-failed', player=played)
        finally:
            stopped = http(phone + '/wda/video/stop', {})['value']
            (args.out / 'recording-stop.json').write_text(json.dumps(stopped) + '\n')
            event('native-recording-stopped')
        movie = args.out / 'native.mp4'
        event('pulled', **helper('pull_phone_file.py', '--path', f"Attachments/{recording['uuid']}",
                                '--output', str(movie)))
        subprocess.run(['/usr/local/bin/ffmpeg', '-v', 'error', '-xerror', '-i', str(movie),
                        '-f', 'null', '-'], capture_output=True, check=True, timeout=90)
        decoded = subprocess.run(['/usr/local/bin/ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                  '-show_frames', '-show_entries', 'frame=best_effort_timestamp_time',
                                  '-of', 'json', str(movie)], capture_output=True, text=True,
                                 check=True, timeout=90)
        pts = [float(frame['best_effort_timestamp_time']) for frame in json.loads(decoded.stdout)['frames']]
        if (len(pts) < 2 or any(b <= a for a, b in zip(pts, pts[1:])) or
                len(pts) < .95 * 60 * (pts[-1]-pts[0]) or
                (play_error is None and pts[-1]-pts[0] < plan['seconds'])):
            raise RuntimeError('native frame validation failed; phone attachment retained')
        (args.out / 'native_pts.json').write_text(json.dumps(pts) + '\n')
        event('video-verified', frames=len(pts), seconds=pts[-1]-pts[0],
              longest_gap_s=max(b-a for a,b in zip(pts,pts[1:])), partial=play_error is not None)
        cleanup_error = None
        try:
            helper('delete_phone_recordings.py', '--uuid', recording['uuid'])
        except Exception as exc:
            cleanup_error = exc
            event('cleanup-failed', error=str(exc), attachment_retained=True)
        if play_error is not None:
            raise play_error
        if cleanup_error is not None:
            raise cleanup_error
        if played['status'] != 'passed':
            raise RuntimeError('player failed; evidence retained, no retry')
        event('complete')


if __name__ == '__main__':
    main()
