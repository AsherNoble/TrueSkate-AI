#!/usr/bin/env python3
"""Record streamed Pico kickflips on XR2 over Wi-Fi, with nobody at the rig.

XR2's only port holds the Pico, so the rig reaches the phone by Wi-Fi: the
sudo-wrapped RemotePairing tunnel (install_xr2_wifi_tunnel_sudo.sh) starts the
installed WDA runner, WDA's MJPEG stream is saved around each attempt, and
play_pico_kickflip.py sends the touches. Each attempt becomes one MP4 plus its
receipts. This script judges nothing: the operator says what a clip shows.
Run it through scripts/ops/gui_run so the player keeps precise timers.
"""
import argparse
import base64
import contextlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import urllib.request

WRAPPER = '/usr/local/libexec/trueskate/xr2-wifi-tunnel'
RUNNER = os.environ.get('XR2_WDA_RUNNER_BUNDLE_ID', 'com.asher.WebDriverAgentRunner.xctrunner')
GAME = 'com.trueaxis.skate'


def http(url, payload=None, timeout=20):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


# A WDA reply that never arrives. On a long-running phone WDA sometimes answers
# a status read or a tap several seconds late; the request itself may have run.
WDA_REPLY_TIMEOUT_S = 4.


def is_reply_timeout(exc):
    """True for a request whose reply did not arrive in time (read or connect timeout)."""
    return isinstance(exc, TimeoutError) or isinstance(getattr(exc, 'reason', None), TimeoutError)


def wda_read(url, budget, *, cap=WDA_REPLY_TIMEOUT_S, request=None):
    """Idempotent WDA status read (GET): up to `cap` s per try and one retry after a
    lost reply, each bounded by budget() (which raises once the caller's time is up).
    Only for reads: never use for taps, pushes or app switches."""
    request = request or http
    try:
        return request(url, timeout=min(cap, budget()))
    except Exception as exc:
        if not is_reply_timeout(exc):
            raise
    return request(url, timeout=min(cap, budget()))


class Mjpeg(threading.Thread):
    """Keep every JPEG and its arrival time; decode only after the attempt."""

    def __init__(self, host, port=9100):
        super().__init__(daemon=True)
        self.address, self.frames, self.stop, self.error = (host, port), [], threading.Event(), None

    def run(self):
        try:
            with socket.create_connection(self.address, timeout=5) as sock:
                sock.sendall(b'GET / HTTP/1.1\r\nHost: xr2\r\n\r\n')
                sock.settimeout(1)
                buffer = bytearray()
                while not self.stop.is_set():
                    try:
                        chunk = sock.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buffer.extend(chunk)
                    while True:
                        start = buffer.find(b'\xff\xd8')
                        end = buffer.find(b'\xff\xd9', start + 2) if start >= 0 else -1
                        if end < 0:
                            break
                        self.frames.append((time.monotonic(), bytes(buffer[start:end + 2])))
                        del buffer[:end + 2]
        except OSError as exc:
            self.error = str(exc)


def write_clip(frames, path, *, save_arrivals=False):
    import cv2
    import numpy as np
    if len(frames) < 2:
        return {'frames': len(frames)}
    seconds = frames[-1][0] - frames[0][0]
    fps = (len(frames) - 1) / seconds
    first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'avc1'), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError('could not open Workshop movie writer')
    arrivals_ns = []
    for timestamp, jpeg in frames:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is not None and image.shape[:2] == (height, width):
            writer.write(image)
            arrivals_ns.append(round(timestamp * 1e9))
    writer.release()
    if save_arrivals:
        path.with_suffix('.arrivals.json').write_text(json.dumps(arrivals_ns) + '\n')
        decoded = cv2.VideoCapture(str(path))
        try:
            count = 0
            while decoded.read()[0]:
                count += 1
        finally:
            decoded.release()
        if count < 2 or count != len(arrivals_ns):
            raise ValueError('Workshop movie and frame arrival counts differ')
    gaps = [b[0] - a[0] for a, b in zip(frames, frames[1:])]
    return {'frames': len(arrivals_ns), 'seconds': round(seconds, 2), 'fps': round(fps, 1),
            'size': [width, height], 'longest_gap_ms': round(max(gaps) * 1000)}


@contextlib.contextmanager
def phone_session(out, tunnel_python, phone_ip, event):
    """Wi-Fi tunnel, installed WDA runner and True Skate in the foreground; yields (ready, phone, base)."""
    tunnel = wda = None
    try:
        tunnel = subprocess.Popen(['sudo', '-n', WRAPPER, *([phone_ip] if phone_ip else [])], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        ready = None
        for line in tunnel.stdout:
            if line.startswith('{'):
                row = json.loads(line)
                if row['event'] == 'pmd3-tunnel-ready':
                    ready = row
                    break
                if row['event'] == 'pmd3-tunnel-error':
                    raise RuntimeError('tunnel: ' + row['error'])
        if ready is None:
            raise RuntimeError('tunnel helper exited before it was ready')
        event('tunnel-ready', interface=ready['interface'])

        def drain():   # an undrained pipe fills after ~15 minutes and stalls the tunnel
            with (out / 'tunnel.log').open('a') as sink:
                for text in tunnel.stdout:
                    sink.write(text)
                    sink.flush()
        threading.Thread(target=drain, daemon=True).start()
        phone = f"http://{ready['host']}:8100"

        def wda_ready():
            try:
                return http(phone + '/status', timeout=3)['value']['ready'] is True
            except Exception:
                return False

        if not wda_ready():
            wda = subprocess.Popen(
                [tunnel_python, '-m', 'pymobiledevice3', 'developer', 'dvt', 'xcuitest', RUNNER,
                 '--rsd', ready['address'], str(ready['rsd_port'])],
                stdout=(out / 'wda.log').open('w'), stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 90
            while not wda_ready():
                if wda.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('installed WDA runner did not become ready; see wda.log')
                time.sleep(1)
        event('wda-ready', launched=wda is not None)
        session = http(phone + '/session', {'capabilities': {'alwaysMatch': {}}})['value']['sessionId']
        base = f'{phone}/session/{session}'
        # System alerts (one per failed runner launch, for example) sit over the game.
        dismissed = 0
        while dismissed < 100:
            try:
                text = http(base + '/alert/text', timeout=5)['value']
                http(base + '/alert/accept', {})
            except Exception:
                break
            dismissed += 1
            event('alert-dismissed', text=str(text)[:120])
            time.sleep(.5)
        if http(phone + '/wda/activeAppInfo')['value']['bundleId'] != GAME:
            http(base + '/wda/apps/activate', {'bundleId': GAME})
            time.sleep(4)
        active = http(phone + '/wda/activeAppInfo')['value']['bundleId']
        (out / 'before.png').write_bytes(base64.b64decode(http(phone + '/screenshot')['value']))
        event('foreground', bundle=active)
        if active != GAME:
            raise RuntimeError('True Skate is not in the foreground; no touches sent')
        yield ready, phone, base
    finally:
        if wda is not None:
            wda.terminate()
            try:
                wda.wait(timeout=10)
            except subprocess.TimeoutExpired:
                wda.kill()
        if tunnel is not None:
            try:
                tunnel.stdin.close()   # the root helper stops when its stdin closes
                tunnel.wait(timeout=15)
            except Exception:
                pass


def paired_attempts():
    """Five matched pairs with identical reset, settle, phase and footage duration."""
    for pair, phase in enumerate((0, 4, 8, 12, 0), 1):
        order = ("legacy", "timed") if pair % 2 else ("timed", "legacy")
        for trajectory in order:
            yield pair, str(phase), trajectory


@contextlib.contextmanager
def paired_phone_session(args, event):
    from xr2_timed_paths.run_comparison import connection

    with connection(args, args.out):
        phone = f"http://{args.phone_ip}:8100"
        if http(phone + '/wda/locked')['value']:
            raise RuntimeError('XR2 is locked')
        session = http(phone + '/session', {'capabilities': {'alwaysMatch': {}}})['value']['sessionId']
        base = f'{phone}/session/{session}'
        if http(phone + '/wda/activeAppInfo')['value']['bundleId'] != GAME:
            http(base + '/wda/apps/activate', {'bundleId': GAME})
            time.sleep(4)
        if http(phone + '/wda/activeAppInfo')['value']['bundleId'] != GAME:
            raise RuntimeError('True Skate did not enter the foreground')
        (args.out / 'before.png').write_bytes(base64.b64decode(http(phone + '/screenshot')['value']))
        event('foreground', bundle=GAME)
        yield {'host': args.phone_ip}, phone, base


def settled_frame(frames, receipts):
    """Find the last settled view before the first push, on the rig monotonic clock."""
    begins = []
    was_down = False
    for row in receipts["execution_receipts"]:
        if row["kind"] != "Submission":
            continue
        down = row["state"][0][0]
        if down and not was_down:
            begins.append(row["received_at_host_ns"] / 1e9)
        was_down = down
    if len(begins) != 7:
        raise ValueError(f"expected reset and six contacts, saw {len(begins)} begins")
    push = begins[1]
    for timestamp, jpeg in reversed(frames):
        if push - .60 <= timestamp <= push - .30:
            return jpeg
    raise ValueError("missing video in settled interval before first push")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', required=True, help='Debug Probe UART serial device')
    parser.add_argument('--baud', type=int, choices=(1000000, 2000000), default=2000000)
    parser.add_argument('--phases', default='0', help='one attempt per listed phase in ms')
    parser.add_argument('--tunnel-python', required=True, help='Python 3.13 with pymobiledevice3')
    parser.add_argument('--player', type=Path,
                        default=Path(__file__).with_name('play_pico_kickflip.py'))
    parser.add_argument('--judge-seconds', type=float, default=5.)
    parser.add_argument('--phone-ip', help="XR2's IPv4 address when its name does not resolve")
    parser.add_argument('--neutral-seconds', type=float, default=0.)
    parser.add_argument('--setup-only', action='store_true', help='tunnel, WDA and a screenshot')
    parser.add_argument('--paired-timed', action='store_true',
                        help='play five legacy/timed pairs from the same Workshop reset')
    parser.add_argument('--workshop-reference', type=Path, help='known Workshop screenshot')
    parser.add_argument('--rsd', nargs=2, help='reuse the verified XR2 tunnel for paired playback')
    parser.add_argument('--runner', default=RUNNER, help='installed XR2 WDA runner for paired playback')
    parser.add_argument('--device-id-file', default='/usr/local/libexec/trueskate/xr2.udid')
    args = parser.parse_args()
    if args.paired_timed and (not args.phone_ip or not args.workshop_reference or args.baud != 1000000
                              or args.neutral_seconds or args.phases != '0' or args.setup_only):
        parser.error('paired comparison requires --phone-ip, --workshop-reference and --baud 1000000')
    args.out.mkdir(parents=True, exist_ok=False)
    log = (args.out / 'events.jsonl').open('a')

    def event(event_name, **details):
        row = {'event': event_name, 't': round(time.time(), 3), **details}
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(json.dumps(row), flush=True)

    try:
        target = (paired_phone_session(args, event) if args.paired_timed else
                  phone_session(args.out, args.tunnel_python, args.phone_ip, event))
        with target as (ready, phone, base):
            if args.setup_only:
                return 0
            if args.paired_timed:
                from collect_pico_gestures import verify_gameplay, verify_workshop
                # True Skate shows a short Workshop fly-through when cold launched.
                # Wait for the same scenery check to pass on an actual gameplay frame.
                shot = args.out / 'before.png'
                until = time.monotonic() + 16
                while True:
                    try:
                        park = verify_workshop(shot, args.workshop_reference)
                        break
                    except ValueError:
                        if time.monotonic() >= until:
                            raise
                    time.sleep(1)
                    shot.write_bytes(base64.b64decode(http(phone + '/screenshot')['value']))
                event('park', **park)
            http(base + '/appium/settings', {'settings': {
                'mjpegServerFramerate': 30, 'mjpegScalingFactor': 50,
                'mjpegServerScreenshotQuality': 40}})
            attempts = (paired_attempts() if args.paired_timed else
                        ((None, phase, 'legacy') for phase in args.phases.split()))
            settled_reference = None
            for index, (pair, phase, trajectory) in enumerate(attempts, 1):
                if http(phone + '/wda/activeAppInfo')['value']['bundleId'] != GAME:
                    raise RuntimeError('True Skate left the foreground; stopping')
                name = f'attempt-{index:02d}-phase-{phase}'
                if args.paired_timed:
                    name += f'-{trajectory}'
                    shot = args.out / f'{name}-before.png'
                    shot.write_bytes(base64.b64decode(http(phone + '/screenshot')['value']))
                    verify_gameplay(shot)
                    event('attempt-start', name=name, pair=pair, trajectory=trajectory, phase_ms=phase)
                video = Mjpeg(ready['host'])
                video.start()
                time.sleep(.5)
                if len(video.frames) < 2 or video.error:
                    video.stop.set()
                    video.join(timeout=5)
                    raise RuntimeError('no live video; no touches sent')
                mode_args = (['--neutral-seconds', str(args.neutral_seconds)]
                             if args.neutral_seconds else ['--reset'])
                if trajectory == 'timed':
                    mode_args += ['--trajectory', 'timed']
                receipts = args.out / f'{name}.receipts.json'
                try:
                    player = subprocess.run(
                        [sys.executable, str(args.player), '--port', args.port, '--baud', str(args.baud), '--phase-ms', phase,
                         *mode_args, '--evidence-output', str(receipts)],
                        capture_output=True, text=True, timeout=40)
                    (args.out / f'{name}.player.stdout').write_text(player.stdout)
                    (args.out / f'{name}.player.stderr').write_text(player.stderr)
                    time.sleep(args.judge_seconds)
                finally:
                    video.stop.set()
                    video.join(timeout=5)
                    clip = write_clip(video.frames, args.out / f'{name}.mp4', save_arrivals=args.paired_timed)
                    if args.paired_timed:
                        event('attempt-video', name=name, pair=pair, trajectory=trajectory, clip=clip)
                summary = player.stdout.strip().splitlines()[-1] if player.stdout.strip() else '{}'
                event('attempt', name=name, player=json.loads(summary), clip=clip,
                      video_error=video.error)
                if player.returncode:
                    raise RuntimeError('player failed; stopping the batch')
                if args.paired_timed:
                    if clip['frames'] < 2 or video.error:
                        raise RuntimeError('incomplete Workshop video')
                    still = args.out / f'{name}-settled.jpg'
                    still.write_bytes(settled_frame(video.frames, json.loads(receipts.read_text())))
                    if settled_reference is None:
                        verify_gameplay(still)
                        settled_reference = still
                    else:
                        event('matched-start', name=name, **verify_workshop(still, settled_reference))
            return 0
    except Exception as exc:
        event('stopped', error=f'{type(exc).__name__}: {exc}')
        return 1
    finally:
        event('finished')


if __name__ == '__main__':
    raise SystemExit(main())
