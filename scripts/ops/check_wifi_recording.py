#!/usr/bin/env python3
"""XCTest screen recording with no USB link to the phone: WDA starts and stops it over
Wi-Fi, and the file is pulled through the Wi-Fi tunnel. The Pico plays meanwhile."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from record_pico_kickflips import http, phone_session  # noqa: E402

DOMAIN = ['appDataContainer', '--identifier', 'com.apple.testmanagerd']
FOLDERS = ('Attachments', 'tmp/Attachments')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', help='Debug Probe UART; omit to record without touches')
    parser.add_argument('--baud', type=int, default=1000000)
    parser.add_argument('--tunnel-python', required=True)
    parser.add_argument('--phone-ip')
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--fps', type=int, default=60)
    parser.add_argument('--attempts', type=int, default=1, help='kickflip routines to play')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / 'events.jsonl').open('a')

    def event(name, **fields):
        row = {'event': name, 'unix_s': round(time.time(), 3), **fields}
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(json.dumps(row), flush=True)

    def device(*command, timeout=300):
        return subprocess.run([args.tunnel_python, '-m', 'pymobiledevice3', 'developer', 'core-device',
                               *command, '--rsd', ready['address'], str(ready['rsd_port'])],
                              capture_output=True, text=True, timeout=timeout)

    try:
        with phone_session(args.out, args.tunnel_python, args.phone_ip, event) as (ready, phone, base):
            host_start = time.time()
            started = http(phone + '/wda/video/start', {'fps': args.fps})['value']
            event('recording-started', info=started, call_s=round(time.time() - host_start, 3))
            end = time.monotonic() + args.seconds
            for index in range(args.attempts if args.port else 0):
                player = subprocess.run(
                    [sys.executable, str(Path(__file__).with_name('play_pico_kickflip.py')), '--port', args.port,
                     '--baud', str(args.baud), '--reset',
                     '--evidence-output', str(args.out / f'attempt-{index + 1:02d}.receipts.json')],
                    capture_output=True, text=True, timeout=40)
                lines = player.stdout.strip().splitlines()
                event('attempt', index=index + 1, code=player.returncode,
                      player=json.loads(lines[-1]) if lines else None, stderr=player.stderr[-300:])
            time.sleep(max(0., end - time.monotonic()))
            stop_call = time.time()
            stopped = http(phone + '/wda/video/stop', {})['value']
            event('recording-stopped', info=stopped, call_s=round(time.time() - stop_call, 3),
                  recorded_s=round(stop_call - host_start, 3))
            # The phone names the file by the recording's UUID; iOS 18 cannot list the folder.
            uuid = str((stopped or started)['uuid'])
            movie = args.out / 'recording.mp4'
            for folder in FOLDERS:
                pull_start = time.time()
                pulled = device('read-file', *DOMAIN, f'{folder}/{uuid}', '--output', str(movie))
                size = movie.stat().st_size if movie.exists() else 0
                event('pulled', folder=folder, code=pulled.returncode, seconds=round(time.time() - pull_start, 2),
                      megabytes=round(size / 1e6, 2), stderr=pulled.stderr[-300:])
                if size:
                    break
            else:
                raise RuntimeError('recording could not be pulled from the phone')
            probe = subprocess.run(
                ['/usr/local/bin/ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                 '-show_entries', 'stream=width,height,codec_name,nb_read_frames,duration,avg_frame_rate',
                 '-of', 'json', str(movie)], capture_output=True, text=True, timeout=300)
            event('video', stream=json.loads(probe.stdout)['streams'][0] if probe.stdout.strip() else None,
                  stderr=probe.stderr[-200:])
            return 0
    except Exception as exc:
        event('stopped', error=f'{type(exc).__name__}: {exc}')
        return 1
    finally:
        event('finished')


if __name__ == '__main__':
    raise SystemExit(main())
