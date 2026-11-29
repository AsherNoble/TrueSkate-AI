"""Single screenshots and gestures for True Skate menus, run on the rig.

  shot  XR1|XR2 OUT.png        WDA screenshot; no session, no input.
  tap   XR1|XR2 X Y            One normalized tap.
  path  XR1|XR2 MS JSON        One gesture through normalized [[x,y],...] over MS ms.

Each gesture starts its own loopback Appium, attaches to the running WDA without
launching or resetting the app, sends one W3C action and closes everything. It
refuses while the collection lease exists or a collector runs, requires 414x896
portrait, and never retries. AGENT_MENU_LOG (default /private/tmp) gets one JSON
line per gesture. See docs/XR_CONTROL.md for the operator loop and watch pages.
"""
import base64
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

LEASE = Path('/Users/training-server/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording')
ENV = Path('/Users/training-server/trueskate-ai/.env')
DEVICES = {'XR1': ('IPHONE_XR_UDID', 8100, 14723), 'XR2': ('IPHONE_XR2_UDID', 8103, 14726)}
BUNDLE = 'com.trueaxis.skate'
LOG = Path(os.environ.get('AGENT_MENU_LOG', '/private/tmp/agent-menu-actions.jsonl'))
WIDTH, HEIGHT = 414, 896


def gesture_steps(points, duration):
    """W3C touch steps for one contact; a single point is a stationary press."""
    if not points or not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in points):
        raise ValueError('coordinates outside the screen')
    if not 30 <= duration <= 3000:
        raise ValueError('duration must be 30-3000 ms')
    pixels = [(round(x*WIDTH), round(y*HEIGHT)) for x, y in points]
    steps = [{'type': 'pointerMove', 'duration': 0, 'origin': 'viewport', 'x': pixels[0][0], 'y': pixels[0][1]},
             {'type': 'pointerDown', 'button': 0}]
    if len(pixels) == 1:
        steps.append({'type': 'pause', 'duration': duration})
    for x, y in pixels[1:]:
        steps.append({'type': 'pointerMove', 'duration': max(1, duration//(len(pixels)-1)),
                      'origin': 'viewport', 'x': x, 'y': y})
    steps.append({'type': 'pointerUp', 'button': 0})
    return pixels, steps


def call(method, url, body=None, timeout=20):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())['value']


def guard():
    if LEASE.exists():
        sys.exit('REFUSED: collection lease present')
    procs = subprocess.run(['/bin/ps', '-axo', 'command='], capture_output=True, text=True, check=True).stdout
    if re.search(r'command_recovery_batch|collect_[\w-]+\.py|rig_collect|rig_run', procs):
        sys.exit('REFUSED: collector process running')


def env(key):
    for line in ENV.read_text().splitlines():
        if line.startswith(key + '='):
            return line.split('=', 1)[1].strip().strip('"\'')
    sys.exit(f'REFUSED: {key} missing')


def shot(name, out):
    _, wda, _ = DEVICES[name]
    Path(out).write_bytes(base64.b64decode(call('GET', f'http://127.0.0.1:{wda}/screenshot')))
    print('SHOT_OK', out)


def gesture(name, points, duration):
    try:
        pixels, steps = gesture_steps(points, duration)
    except ValueError as exc:
        sys.exit(f'REFUSED: {exc}')
    guard()
    key, wda, port = DEVICES[name]
    for _ in range(40):  # The previous call's Appium can take a few seconds to release its port.
        try:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
            break
        except OSError:
            time.sleep(.25)
    else:
        sys.exit('REFUSED: helper Appium port still in use')
    log = open(f'/private/tmp/agent-menu-appium-{name}.log', 'w')
    appium = subprocess.Popen(['/usr/local/bin/appium', '--address', '127.0.0.1', '--port', str(port)],
                              stdout=log, stderr=subprocess.STDOUT)
    session = None
    base = f'http://127.0.0.1:{port}'
    try:
        for _ in range(80):
            try:
                call('GET', base + '/status', timeout=1)
                break
            except OSError:
                time.sleep(.25)
        else:
            sys.exit('FAILED: Appium startup timeout')
        caps = {'platformName': 'iOS', 'appium:automationName': 'XCUITest', 'appium:udid': env(key),
                'appium:bundleId': BUNDLE, 'appium:webDriverAgentUrl': f'http://127.0.0.1:{wda}',
                'appium:autoLaunch': False, 'appium:noReset': True, 'appium:fullReset': False,
                'appium:forceAppLaunch': False, 'appium:shouldTerminateApp': False,
                'appium:useNewWDA': False, 'appium:newCommandTimeout': 60}
        session = call('POST', base + '/session', {'capabilities': {'alwaysMatch': caps}}, timeout=60)['sessionId']
        rect = call('GET', f'{base}/session/{session}/window/rect')
        if (rect['width'], rect['height']) != (WIDTH, HEIGHT):
            sys.exit('REFUSED: not 414x896 portrait')
        call('POST', f'{base}/session/{session}/actions',
             {'actions': [{'type': 'pointer', 'id': 'agent-finger', 'parameters': {'pointerType': 'touch'},
                           'actions': steps}]})
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open('a') as stream:
            stream.write(json.dumps(dict(time=time.time(), device=name, points=points, duration_ms=duration)) + '\n')
        print('GESTURE_OK', name, pixels[0], pixels[-1], len(pixels), duration)
    finally:
        if session:
            try:
                call('DELETE', f'{base}/session/{session}')
            except Exception:
                pass
        appium.terminate()
        try:
            appium.wait(timeout=10)
        except subprocess.TimeoutExpired:
            appium.kill()
        log.close()


if __name__ == '__main__':
    mode, name, *rest = sys.argv[1:]
    if name not in DEVICES:
        sys.exit('unknown device')
    if mode == 'shot':
        shot(name, rest[0])
    elif mode == 'tap':
        gesture(name, [(float(rest[0]), float(rest[1]))], 80)
    elif mode == 'path':
        gesture(name, [tuple(map(float, p)) for p in json.loads(rest[1])], int(rest[0]))
    else:
        sys.exit('unknown mode')
