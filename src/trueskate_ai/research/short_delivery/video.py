"""One isolated minute of the 20 diagnostic commands, never training data.

Shared lifecycle checks mirror trick.live. Sub-contract gestures stay here, with
no admission override in the training collector. One recorder start per attempt.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

from trueskate_ai.model1.trick import live
from trueskate_ai.model1.trick.ownership import device_resource
from trueskate_ai.model1.trick.schedule import CONTROL_SLOTS, RESET_SLOTS
from trueskate_ai.research.audit_execution import deadline_sleep
from .diagnostic import patterns


def capture(root, *, device, parent, token, env_file, ready_note, appium_port=None):
    from dotenv import load_dotenv
    from trueskate_ai.sim.device import DEVICES, DeviceSession, BUNDLE_ID
    from trueskate_ai.collection.wda_action_timing import (_http_json, WDAActionTimingCapture,
                                                           validate_action_timing_report)
    from trueskate_ai.collection.xctest_capture import XCTestScreenRecorder
    from trueskate_ai.research.curved_audit import marker_payload, reset_payload
    live.require_rig()
    if device not in live.PHONES or not ready_note:
        raise ValueError("operator-confirmed device and Inbound readiness required")
    root = Path(root)
    if not root.is_absolute():
        raise ValueError("absolute isolated output required")
    root.mkdir(parents=True, exist_ok=False)
    load_dotenv(env_file, override=True)
    cfg = dict(next(d for d in DEVICES if d['name'] == device), appium_port=appium_port or (4723 if device=='iPhone_XR' else 4726))
    udid = os.environ[cfg['env_key']]
    base = f"http://127.0.0.1:{cfg['wda_port']}"
    appium = f"http://127.0.0.1:{cfg['appium_port']}"
    def sessions():
        values = _http_json(appium+'/appium/sessions').get('value')
        if not isinstance(values,list): raise RuntimeError('session discovery unavailable')
        return [s['id'] for s in values]
    if 'state = running' not in subprocess.check_output(
            ['launchctl','print','system/com.trueskate.remotexpc-tunnel'],text=True):
        raise RuntimeError('root tunnel is not running')
    if shutil.disk_usage(root).free < live.MIN_FREE_BYTES:
        raise RuntimeError('less than 8 GiB free')
    live.attachments_clear(udid,device)
    if sessions() or _http_json(base+'/status').get('sessionId'):
        raise RuntimeError('device already owned')
    if _http_json(base+'/wda/video').get('value') is not None:
        raise RuntimeError('recorder not idle')
    if _http_json(base+'/wda/activeAppInfo')['value']['bundleId'] != BUNDLE_ID:
        raise RuntimeError('True Skate not foreground')
    started = time.monotonic()
    with device_resource(parent,token,device):
        worker = DeviceSession(cfg,new_command_timeout_s=900)
        events, failures, video, report = [], [], None, None
        recorder = timing = None
        recording = False
        try:
            worker.connect()
            driver = worker.driver
            owned = _http_json(base+'/status').get('sessionId')
            actual = driver.capabilities.get('udid') or driver.capabilities.get('appium:udid')
            if actual != udid: raise RuntimeError('device identity mismatch')
            def guard():
                if sessions() != [driver.session_id] or _http_json(base+'/status').get('sessionId') != owned:
                    raise RuntimeError('session ownership changed')
                if _http_json(base+'/wda/activeAppInfo')['value']['bundleId'] != BUNDLE_ID:
                    raise RuntimeError('foreground lost')
            state = _http_json(base+f'/session/{owned}/wda/actionTiming')['value']
            revision = state['build_revision']
            if state.get('schema_version') != 1 or state.get('enabled'):
                raise RuntimeError('timing unavailable or already owned')
            timing = WDAActionTimingCapture(wda_port=cfg['wda_port'],expected_revision=revision)
            recorder = XCTestScreenRecorder(driver,fps=60)
            guard(); driver.execute('actions',reset_payload()); time.sleep(3); guard()
            slots = [(slot,dict(kind='control',role=role,payload=marker_payload())) for role,slot in CONTROL_SLOTS]
            slots += [(slot,dict(kind='reset',payload=reset_payload())) for slot in RESET_SLOTS]
            slots += [(4+2*i if i<10 else 32+2*(i-10),dict(kind='diagnostic',**path))
                      for i,path in enumerate(patterns())]
            (root/'plan.json').write_text(json.dumps(dict(device=device,park='Skatepark: Inbound',
                park_source=ready_note,diagnostic_only=True,training_excluded=True,slots=slots),indent=2))
            timing.start()
            before = time.monotonic(); recorder.start(); recording=True; origin=time.monotonic()
            if origin-before > 1: raise RuntimeError('recorder start exceeded reserved lead')
            for slot,spec in sorted(slots,key=lambda s:s[0]):
                deadline_sleep(max(0,origin+slot-.5-time.monotonic())); guard()
                deadline_sleep(max(0,origin+slot-time.monotonic()))
                if time.monotonic()-origin-slot > .1: raise RuntimeError('schedule overrun')
                event = dict(kind=spec['kind'],id=spec.get('id'),role=spec.get('role'),
                             host_start_epoch_s=time.time(),host_start_monotonic_s=time.monotonic())
                events.append(event)
                if spec['kind']=='diagnostic':
                    request = urllib.request.Request(base+'/wda/perform_trick_gestures',method='POST',
                        data=json.dumps(spec['payload']).encode(),headers={'Content-Type':'application/json'})
                    with urllib.request.urlopen(request,timeout=10) as response: result=json.load(response)
                else: result=driver.execute('actions',spec['payload'])
                event.update(host_return_epoch_s=time.time(),response=result)
                if isinstance(result,dict) and (result.get('error') or isinstance(result.get('value'),dict)
                                                   and result['value'].get('error')):
                    raise RuntimeError('WDA response error')
            deadline_sleep(max(0,before+59-time.monotonic())); guard()
        except BaseException as exc:
            failures.append(f'{type(exc).__name__}: {exc}')
        finally:
            if recording:
                try: video = asdict(recorder.stop_and_save(root/'original.mov'))
                except BaseException as exc: failures.append(f'recorder stop: {exc}')
            if timing is not None and timing.active:
                try:
                    report=timing.stop()
                    validate_action_timing_report(report,expected_revision=revision,expected_count=5)
                except BaseException as exc: failures.append(f'timing: {exc}')
            worker.disconnect()
            (root/'execution.json').write_text(json.dumps(dict(events=events,failures=failures,video=video,
                timing=report,active_s=time.monotonic()-started),indent=2,default=str))
    if failures: raise RuntimeError('; '.join(failures))
    return str(root)
