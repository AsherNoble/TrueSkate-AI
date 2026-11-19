#!/usr/bin/env python3
"""Pico-played random gestures on a phone with no USB link, one recording a minute.

Each segment: start the phone's native recording over Wi-Fi, tap reset once, play a
random gesture schedule through the Pico, stop, pull the file through the tunnel,
delete it from the phone. Stops after three failed segments in a row or three
recording-start failures. On the rig, launch through gui_run.
"""
import argparse
import gc
import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from play_pico_kickflip import run  # noqa: E402
from record_pico_kickflips import GAME, http, phone_session  # noqa: E402

from trueskate_ai.collection import pico_gestures  # noqa: E402
from trueskate_ai.collection.pico_trajectory import VERSION
from trueskate_ai.model2.execution_trace import Submission  # noqa: E402

HERE = Path(__file__).parent


def transitions(receipts):
    """[board_us, down0, x0, y0, down1, x1, y1] at each change of the first two contacts."""
    rows, last = [], None
    for receipt in receipts:
        if isinstance(receipt, Submission):
            state = [v for contact in receipt.state[:2] for v in (int(contact[0]), contact[1], contact[2])]
            if state != last:
                rows.append([receipt.board_us, *state])
                last = state
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', required=True)
    parser.add_argument('--baud', type=int, default=1000000)
    parser.add_argument('--tunnel-python', required=True)
    parser.add_argument('--phone-ip')
    parser.add_argument('--minutes', type=float, default=2.)
    parser.add_argument('--play-seconds', type=float, default=50.)
    parser.add_argument('--fps', type=int, default=60)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-attempts', type=int, default=440)
    parser.add_argument('--start-failure-budget', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--max-sessions', type=int, default=6, help='sessions that may end in failure')
    parser.add_argument('--session-seconds', type=float, default=840.)
    parser.add_argument('--isolated-cleanup', action='store_true')
    parser.add_argument('--dense-waypoints', action='store_true')
    parser.add_argument('--single-finger', action='store_true')
    parser.add_argument('--pause-file', type=Path, help='default: PAUSE in --out')
    args = parser.parse_args()
    import serial
    args.out.mkdir(parents=True, exist_ok=True)
    pause = args.pause_file or args.out / 'PAUSE'
    held = Path(str(pause) + '.held')     # tells the control dashboard nothing is being played
    held.unlink(missing_ok=True)
    log = (args.out / 'events.jsonl').open('a')

    def event(kind, **fields):
        row = {'event': kind, 'unix_s': round(time.time(), 3), **fields}
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(json.dumps(row), flush=True)

    def helper(script, *command, timeout=320):
        done = subprocess.run([args.tunnel_python, str(HERE / script), '--rsd', ready['address'],
                               str(ready['rsd_port']), *command], capture_output=True, text=True, timeout=timeout)
        if done.returncode:
            raise RuntimeError(f'{script}: {done.stderr.strip()[-300:] or done.stdout.strip()[-300:]}')
        return json.loads(done.stdout.strip().splitlines()[-1])

    rng = random.Random(args.seed)
    end = time.monotonic() + args.minutes * 60
    index = passed = failed_in_a_row = start_failures = 0
    sessions = failed_sessions = 0
    waiting = None
    while time.monotonic() < end and failed_sessions < args.max_sessions and start_failures < args.start_failure_budget and index < args.max_attempts:
      # The root tunnel helper stops itself after 900 s, so each session is replaced before
      # then; a session that ends on three failed segments in a row counts against the cap.
      sessions += 1
      failed_in_a_row = 0
      session_end = time.monotonic() + args.session_seconds - args.play_seconds - 30
      try:
        with phone_session(args.out, args.tunnel_python, args.phone_ip, event) as (ready, phone, base):
            if not args.isolated_cleanup:
                left = helper('delete_phone_recordings.py', '--all', timeout=150)
                if left['before']:
                    event('cleared-leftovers', **left)
            while time.monotonic() < min(end, session_end) and failed_in_a_row < 3 and start_failures < args.start_failure_budget and index < args.max_attempts:
                  # Nothing is played while the operator holds the phone (the pause file) or
                  # while another app is in front; neither counts as a failure.
                  reason = 'pause-file' if pause.exists() else \
                      'not-foreground' if http(phone + '/wda/activeAppInfo')['value']['bundleId'] != GAME else None
                  if reason != waiting:
                      event('waiting' if reason else 'resumed', reason=reason)
                      waiting = reason
                      if reason == 'pause-file':
                          held.touch()
                      else:
                          held.unlink(missing_ok=True)
                  if reason:
                      time.sleep(5)
                      continue
                  index += 1
                  name = f'segment-{index:04d}'
                  recording = None
                  row = {'name': name}
                  try:
                      gestures = pico_gestures.schedule(rng, args.play_seconds, dense=args.dense_waypoints,
                                                        single_finger=args.single_finger)
                      knots, first = pico_gestures.knots(gestures, args.play_seconds)
                      try:
                          recording = http(phone + '/wda/video/start', {'fps': args.fps})['value']
                      except Exception:
                          start_failures += 1
                          raise
                      time.sleep(.5)
                      changes = []
                      with serial.Serial(args.port, baudrate=args.baud, timeout=0, write_timeout=0,
                                         rtscts=False, dsrdtr=False) as port:
                          time.sleep(.25)
                          port.reset_input_buffer()
                          gc.collect()
                          gc.disable()
                          try:
                              played = run(port, knots=knots,
                                           receipt_sink=lambda receipts: changes.extend(transitions(receipts)))
                          finally:
                              gc.enable()
                      time.sleep(.5)
                      stop_unix = time.time()
                      http(phone + '/wda/video/stop', {})
                      row.update(player=played, recording=recording, stop_unix_s=round(stop_unix, 3))
                      (args.out / f'{name}.json').write_text(json.dumps({
                          'name': name, 'recording': recording, 'player': played, 'first_gesture_tick': first,
                          'knot_count': len(knots), 'trajectory_version': VERSION,
                          'scheduled_knots': [[k.mask, *k.coords] for k in knots], 'gestures': gestures, 'transitions': changes}) + '\n')
                      if played['status'] != 'passed':
                          raise RuntimeError(f'player: {played}')
                      movie = args.out / f'{name}.mp4'
                      row['pull'] = helper('pull_phone_file.py', '--path', f"Attachments/{recording['uuid']}",
                                           '--output', str(movie))
                      probe = subprocess.run(
                          ['/usr/local/bin/ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                           'stream=nb_frames,duration', '-of', 'json', str(movie)],
                          capture_output=True, text=True, timeout=60)
                      stream = json.loads(probe.stdout)['streams'][0]
                      row.update(frames=int(stream['nb_frames']), video_s=float(stream['duration']),
                                 gestures=len(gestures))
                      if row['frames'] < .95 * args.fps * row['video_s'] or row['video_s'] < args.play_seconds:
                          raise RuntimeError(f"short video: {row['frames']} frames in {row['video_s']} s")
                      passed += 1
                      failed_in_a_row = 0
                      event('segment', ok=True, **row)
                  except Exception as exc:
                      failed_in_a_row += 1
                      event('segment', ok=False, error=f'{type(exc).__name__}: {exc}'[:500], **row)
                      time.sleep(3)
                  finally:
                      if recording is not None:
                          try:
                              http(phone + '/wda/video/stop', {})   # a no-op when already stopped
                              cleanup = ['--uuid', recording['uuid']]
                              if row.get('frames') and (args.out / f'{name}.mp4').is_file():
                                  cleanup.append('--saved-file')
                              row['delete'] = helper('delete_phone_recordings.py', *cleanup, timeout=150)
                              if row['delete']['after']:
                                  event('leftover', name=name, on_phone=row['delete']['after'])
                          except Exception as exc:
                              event('delete-failed', name=name, error=f'{type(exc).__name__}: {exc}'[:300])
                              if args.isolated_cleanup:
                                  end = time.monotonic()
        failed_sessions += failed_in_a_row >= 3
      except Exception as exc:
        failed_sessions += 1
        event('session-stopped', error=f'{type(exc).__name__}: {exc}'[:300])
        time.sleep(20)
    held.unlink(missing_ok=True)
    event('finished', segments=index, passed=passed, sessions=sessions, failed_sessions=failed_sessions,
          start_failures=start_failures)
    return 0 if passed == index else 1


if __name__ == '__main__':
    raise SystemExit(main())
