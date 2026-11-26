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


def write_clip(frames, path):
    import cv2
    import numpy as np
    if len(frames) < 2:
        return {'frames': len(frames)}
    seconds = frames[-1][0] - frames[0][0]
    fps = (len(frames) - 1) / seconds
    first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'avc1'), fps, (width, height))
    for _, jpeg in frames:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is not None and image.shape[:2] == (height, width):
            writer.write(image)
    writer.release()
    gaps = [b[0] - a[0] for a, b in zip(frames, frames[1:])]
    return {'frames': len(frames), 'seconds': round(seconds, 2), 'fps': round(fps, 1),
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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    log = (args.out / 'events.jsonl').open('a')

    def event(event_name, **details):
        row = {'event': event_name, 't': round(time.time(), 3), **details}
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(json.dumps(row), flush=True)

    try:
        with phone_session(args.out, args.tunnel_python, args.phone_ip, event) as (ready, phone, base):
            if args.setup_only:
                return 0
            http(base + '/appium/settings', {'settings': {
                'mjpegServerFramerate': 30, 'mjpegScalingFactor': 50,
                'mjpegServerScreenshotQuality': 40}})
            for index, phase in enumerate(args.phases.split(), 1):
                if http(phone + '/wda/activeAppInfo')['value']['bundleId'] != GAME:
                    raise RuntimeError('True Skate left the foreground; stopping')
                name = f'attempt-{index:02d}-phase-{phase}'
                video = Mjpeg(ready['host'])
                video.start()
                time.sleep(.5)
                if len(video.frames) < 2 or video.error:
                    video.stop.set()
                    video.join(timeout=5)
                    raise RuntimeError('no live video; no touches sent')
                mode_args = (['--neutral-seconds', str(args.neutral_seconds)]
                             if args.neutral_seconds else ['--reset'])
                player = subprocess.run(
                    [sys.executable, str(args.player), '--port', args.port, '--baud', str(args.baud), '--phase-ms', phase,
                     *mode_args, '--evidence-output', str(args.out / f'{name}.receipts.json')],
                    capture_output=True, text=True, timeout=40)
                (args.out / f'{name}.player.stdout').write_text(player.stdout)
                (args.out / f'{name}.player.stderr').write_text(player.stderr)
                time.sleep(args.judge_seconds)
                video.stop.set()
                video.join(timeout=5)
                clip = write_clip(video.frames, args.out / f'{name}.mp4')
                summary = player.stdout.strip().splitlines()[-1] if player.stdout.strip() else '{}'
                event('attempt', name=name, player=json.loads(summary), clip=clip,
                      video_error=video.error)
                if player.returncode:
                    raise RuntimeError('player failed; stopping the batch')
            return 0
    except Exception as exc:
        event('stopped', error=f'{type(exc).__name__}: {exc}')
        return 1
    finally:
        event('finished')


if __name__ == '__main__':
    raise SystemExit(main())
