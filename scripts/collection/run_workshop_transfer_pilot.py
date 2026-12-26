"""XR2-only bounded Workshop capture on an already-running, exclusively owned rig.

No service, WDA build, tunnel, lock, XR1, training, or corpus operation exists in
this command. Trial 01 is a technical qualification smoke; no trick outcome is
inferred. All attempts and native MOVs stay in the fixed experiment root.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import urllib.request

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))

from trueskate_ai.research.workshop_transfer_pilot import (  # noqa: E402
    BOARD_OWNER, exclusive_board_request, review_allows_trial, verify_manifest,
)
from trueskate_ai.research.workshop_transfer_live import run_frozen_trial  # noqa: E402

RIG_BOARD_PATH = Path('/Users/training-server/Desktop/RIG-BOARD.json')
TUNNEL_REGISTRY = 'http://127.0.0.1:42314/remotexpc/tunnels/'
WDA_PORT = 8103
APPIUM_PORT = 4726
RIG_EXPERIMENT_ROOT = Path('/Users/training-server/Desktop/XR2-WORKSHOP-TRANSFER-PILOT')
QUALIFICATION_SCHEMA = 'xr2-workshop-trial-qualification-v1'
QUALIFICATION_FLAGS = ('native_pts_verified', 'wda_event_bijection',
                       'two_anchor_calibration_passed', 'middle_control_heldout_passed',
                       'sample_crop_excludes_resets')
QUALIFICATION_FILES = ('original.mov', 'wda-timing.json', 'execution.json',
                       'planned.json', 'reservation.json')


def board_grant(path: Path = RIG_BOARD_PATH) -> dict:
    """Re-read the authoritative board; tests may inject a local fixture path."""
    raw = Path(path).read_bytes()
    board = json.loads(raw)
    request = exclusive_board_request(board)
    if request is None:
        raise RuntimeError('RIG-BOARD needs one unambiguous exclusive granted/active request')
    return {'board_sha256': hashlib.sha256(raw).hexdigest(),
            'owner': BOARD_OWNER, 'request_status': request['status'],
            'exclusive': True, 'now': board['now']}


def _sessions(request_json, appium_base: str) -> list[str]:
    result = request_json(appium_base + '/appium/sessions').get('value')
    if not isinstance(result, list) or any(not isinstance(item, dict) or
                                           not isinstance(item.get('id'), str) or
                                           not item['id'] for item in result):
        raise RuntimeError('Appium session discovery is unavailable')
    return [item['id'] for item in result]


def _recording_cleanup_ready(udid: str) -> None:
    """Only read existing tunnel/attachment state; never start or clean either."""
    daemon = subprocess.check_output(
        ['launchctl', 'print', 'system/com.trueskate.remotexpc-tunnel'], text=True)
    if 'state = running' not in daemon:
        raise RuntimeError('existing RemoteXPC tunnel daemon is unavailable')
    with urllib.request.urlopen(TUNNEL_REGISTRY + udid, timeout=5) as response:
        tunnel = response.read().decode()
    if udid not in tunnel:
        raise RuntimeError('existing XR2 RemoteXPC tunnel is unavailable')
    listing = subprocess.run(
        ['appium', 'driver', 'run', 'xcuitest', 'cleanup-videos', '--', '--udid', udid, '--dry-run'],
        capture_output=True, text=True, timeout=180)
    found = re.search(r'Found (\d+) UUID-shaped attachment', listing.stdout + listing.stderr)
    if listing.returncode or not found or int(found.group(1)):
        raise RuntimeError('XR2 recording attachments are not confirmed empty')


def _attempts_root(manifest: dict) -> Path:
    """Bind the one canonical rig experiment directory to one sealed schedule."""
    root = RIG_EXPERIMENT_ROOT
    if root.is_symlink() or (root / 'attempts').is_symlink():
        raise RuntimeError('canonical XR2 experiment root may not be a symlink')
    binding = root / 'manifest-binding.json'
    if root.exists():
        if not binding.is_file():
            raise RuntimeError('canonical XR2 experiment root exists without manifest binding')
        value = json.loads(binding.read_text())
        if value != {'experiment': manifest['experiment'], 'manifest_sha256': manifest['sha256']}:
            raise RuntimeError('canonical XR2 experiment root is bound to another manifest')
    else:
        root.mkdir(parents=True, exist_ok=False)
        with binding.open('x') as stream:
            json.dump({'experiment': manifest['experiment'], 'manifest_sha256': manifest['sha256']}, stream)
            stream.write('\n')
    attempts = root / 'attempts'
    attempts.mkdir(exist_ok=True)
    return attempts


def _trial_01_qualified(manifest: dict, attempts_root: Path) -> None:
    """Require independently reviewed native technical evidence before trial 02."""
    directory = attempts_root / 'trial_01'
    path = directory / 'qualification.json'
    if not path.is_file():
        raise RuntimeError('trial_01 native qualification is required before --remaining')
    value = json.loads(path.read_text())
    if (value.get('schema') != QUALIFICATION_SCHEMA or value.get('trial_id') != 'trial_01' or
            value.get('manifest_sha256') != manifest['sha256'] or value.get('accepted') is not True or
            value.get('training_admission') is not False or
            not isinstance(value.get('technical_capture'), dict) or
            any(value['technical_capture'].get(flag) is not True for flag in QUALIFICATION_FLAGS) or
            set(value.get('source_sha256', {})) != set(QUALIFICATION_FILES)):
        raise RuntimeError('trial_01 native qualification is invalid')
    for name in QUALIFICATION_FILES:
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if value['source_sha256'][name] != actual:
            raise RuntimeError(f'trial_01 qualification source changed: {name}')


def _remaining(manifest: dict, attempts_root: Path, selected: str | None) -> list[dict]:
    trials = manifest['trials']
    completed = 0
    for trial in trials:
        directory = attempts_root / trial['trial_id']
        if not directory.exists():
            break
        record = directory / 'execution.json'
        if (not record.is_file() or not (directory / 'original.mov').is_file() or
                not (directory / 'wda-timing.json').is_file() or
                not (directory / 'reservation.json').is_file() or
                not (directory / 'planned.json').is_file()):
            raise RuntimeError(f'prior attempt incomplete; no replacement: {trial["trial_id"]}')
        execution = json.loads(record.read_text())
        reservation = json.loads((directory / 'reservation.json').read_text())
        planned = json.loads((directory / 'planned.json').read_text())
        if (execution.get('trial_id') != trial['trial_id'] or
                execution.get('manifest_sha256') != manifest['sha256'] or
                reservation.get('trial_id') != trial['trial_id'] or
                reservation.get('manifest_sha256') != manifest['sha256'] or
                planned.get('manifest_sha256') != manifest['sha256'] or
                planned.get('trial') != trial or
                execution.get('error') is not None or
                (directory / 'live-failure.json').exists()):
            raise RuntimeError(f'prior attempt failed or changed; no replacement: {trial["trial_id"]}')
        for name in ('original.mov', 'wda-timing.json'):
            actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
            if execution.get('artifacts_sha256', {}).get(name) != actual:
                raise RuntimeError(f'prior attempt artifact changed; no replacement: {trial["trial_id"]}')
        completed += 1
    if any((attempts_root / trial['trial_id']).exists() for trial in trials[completed + 1:]):
        raise RuntimeError('attempt directories have a gap; no automatic continuation')
    if selected is not None:
        if completed >= len(trials) or trials[completed]['trial_id'] != selected:
            raise ValueError('single trial must be the next unreserved frozen slot')
        return [trials[completed]]
    return trials[completed:]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--trial-id', help='Run only the next unreserved trial; use trial_01 for smoke')
    choice.add_argument('--remaining', action='store_true', help='Run only remaining frozen slots, stopping on first failure')
    args = parser.parse_args(argv)
    if 'training-server' not in socket.gethostname():
        raise RuntimeError('live XR2 runner belongs on training-server only')
    manifest = verify_manifest(json.loads(args.manifest.read_text()), repo=REPO)
    if (manifest['device'] != 'iPhone_XR2' or manifest['park'] != 'The Workshop' or
            manifest['operator_review'].get('status') != 'reviewed' or
            not all(manifest[key] for key in ('settings', 'board', 'initial_state')) or
            type(manifest['settings'].get('allow_idle_navigation')) is not bool):
        raise ValueError('measured XR2 Workshop context and reviewed candidates must be frozen')
    if not review_allows_trial(manifest, args.trial_id):
        raise ValueError('frozen review scope does not authorize the requested trial or --remaining')
    from dotenv import dotenv_values
    env_file = REPO / '.env'
    if not env_file.is_file():
        raise RuntimeError('existing rig .env with XR2 UDID is required')
    # Read only the rig .env; inherited process variables cannot redirect a device.
    device_ids = dotenv_values(env_file)
    udid, xr1_udid = device_ids.get('IPHONE_XR2_UDID'), device_ids.get('IPHONE_XR_UDID')
    if not udid or not xr1_udid or udid == xr1_udid:
        raise RuntimeError('distinct XR2 and XR1 UDIDs are required from rig .env')
    from appium import webdriver
    from appium.options.ios import XCUITestOptions
    from trueskate_ai.collection.gameplay_filter import _to_rgb01, is_editor_frame, is_menu_frame
    from trueskate_ai.collection.scene_settle import wait_for_centre_settle
    from trueskate_ai.collection.wda_action_timing import WDAActionTimingCapture, _http_json
    from trueskate_ai.collection.xctest_capture import XCTestScreenRecorder
    from trueskate_ai.sim.device import BUNDLE_ID

    wda_base = f'http://127.0.0.1:{WDA_PORT}'
    appium_base = f'http://127.0.0.1:{APPIUM_PORT}'
    board_grant()
    attempts_root = _attempts_root(manifest)
    selected = _remaining(manifest, attempts_root, args.trial_id)
    if not selected:
        raise ValueError('all 24 frozen attempts are already reserved')
    if args.remaining or selected[0]['trial_id'] != 'trial_01':
        _trial_01_qualified(manifest, attempts_root)
    if _sessions(_http_json, appium_base):
        raise RuntimeError('XR2 Appium session is already owned; no start attempted')
    if _http_json(wda_base + '/status').get('sessionId'):
        raise RuntimeError('XR2 WDA session is already owned; no start attempted')
    if _http_json(wda_base + '/wda/activeAppInfo')['value']['bundleId'] != BUNDLE_ID:
        raise RuntimeError('True Skate must already be frontmost on XR2')
    if _http_json(wda_base + '/wda/video').get('value') is not None:
        raise RuntimeError('XR2 recorder is not idle')
    _recording_cleanup_ready(udid)
    board_grant()
    options = XCUITestOptions()
    options.platform_name = 'iOS'
    options.automation_name = 'XCUITest'
    options.bundle_id = BUNDLE_ID
    options.udid = udid
    options.wda_local_port = WDA_PORT
    options.use_prebuilt_wda = True
    options.skip_log_capture = True
    options.no_reset = True
    options.set_capability('webDriverAgentUrl', wda_base)
    options.set_capability('autoLaunch', False)
    options.set_capability('forceAppLaunch', False)
    options.set_capability('shouldTerminateApp', False)
    options.set_capability('useNewWDA', False)
    driver = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        driver = webdriver.Remote(appium_base, options=options)
        actual_udid = driver.capabilities.get('udid') or driver.capabilities.get('appium:udid')
        size = driver.get_window_size()
        if actual_udid != udid or size.get('width') != 414 or size.get('height') != 896:
            raise RuntimeError('XR2 session UDID or 414x896 logical size mismatched')
        wda_session = _http_json(wda_base + '/status').get('sessionId')
        if not wda_session:
            raise RuntimeError('XR2 WDA session did not attach')
        timing_url = wda_base + '/session/' + wda_session + '/wda/actionTiming'
        def ownership_guard():
            if _sessions(_http_json, appium_base) != [driver.session_id] or \
                    _http_json(wda_base + '/status').get('sessionId') != wda_session:
                raise RuntimeError('XR2 Appium/WDA session ownership changed')
            if (driver.query_app_state(BUNDLE_ID) != 4 or
                    _http_json(wda_base + '/wda/activeAppInfo')['value']['bundleId'] != BUNDLE_ID):
                raise RuntimeError('True Skate foreground lost')
        def screenshot():
            return base64.b64decode(_http_json(wda_base + '/screenshot')['value'])
        def guard():
            ownership_guard()
            image = screenshot()
            pixels = _to_rgb01(image)  # One decode shared by both detectors.
            if (is_editor_frame(pixels) or is_menu_frame(
                    pixels, allow_idle_navigation=manifest['settings']['allow_idle_navigation'])):
                raise RuntimeError('gameplay contamination')
            return image
        def settle(max_wait_s):
            return wait_for_centre_settle(screenshot, threshold=2., max_wait_s=max_wait_s)
        def perform(spec):
            return driver.execute('actions', spec['payload'])
        for trial in selected:
            board_grant()  # Also checks ownership between finished trials.
            ownership_guard()
            if _http_json(wda_base + '/wda/video').get('value') is not None:
                raise RuntimeError('XR2 recorder became busy between trials')
            timing_info = _http_json(timing_url).get('value')
            if (not isinstance(timing_info, dict) or timing_info.get('schema_version') != 1 or
                    timing_info.get('build_revision') != manifest['wda_revision'] or
                    timing_info.get('enabled') is not False):
                raise RuntimeError('installed XR2 WDA timing revision/schema is unqualified or active')
            _recording_cleanup_ready(udid)
            guard()
            run_frozen_trial(
                manifest=manifest, trial_id=trial['trial_id'], repo=REPO,
                out=attempts_root / trial['trial_id'],
                recorder=XCTestScreenRecorder(driver, fps=30),
                timing=WDAActionTimingCapture(wda_port=WDA_PORT,
                                              expected_revision=manifest['wda_revision']),
                perform=perform, screenshot=screenshot, guard=guard, settle=settle,
                board_guard=board_grant,
            )
            print(f'{trial["trial_id"]}: native MOV and WDA report retained; no admission', flush=True)
        print('bounded XR2 workload complete', flush=True)
    finally:
        if driver is not None:
            driver.quit()


if __name__ == '__main__':
    main()
