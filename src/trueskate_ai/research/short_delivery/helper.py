"""Finite physical helper dispatch through the current direct route; no WDA rebuild."""
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

from trueskate_ai.model1.trick import live
from trueskate_ai.model1.trick.ownership import device_resource
from .diagnostic import requests, analyze
from .native_analysis import read_batches


def _append(path, row):
    with path.open('a') as stream:
        stream.write(json.dumps(row,default=str)+'\n'); stream.flush(); os.fsync(stream.fileno())


def w3c(payload):
    points=payload['gestures'][0]['waypoints']
    actions=[dict(type='pointerMove',duration=0,origin='viewport',x=points[0]['x'],y=points[0]['y']),
             dict(type='pointerDown',button=0)]
    actions += [dict(type='pointerMove',duration=p['duration_ms'],origin='viewport',x=p['x'],y=p['y'])
                for p in points[1:]]
    actions.append(dict(type='pointerUp',button=0))
    return dict(actions=[dict(type='pointer',id='helper-reference',parameters=dict(pointerType='touch'),actions=actions)])


def dispatch(root, *, device, parent, token, env_file, bundle, appium_port):
    from dotenv import load_dotenv
    from trueskate_ai.sim.device import DEVICES, DeviceSession, BUNDLE_ID
    from trueskate_ai.collection.wda_action_timing import (_http_json, WDAActionTimingCapture,
                                                           validate_action_timing_report)
    live.require_rig()
    if device not in live.PHONES or not bundle or not Path(root).is_absolute():
        raise ValueError('device, helper bundle and absolute output required')
    root=Path(root); root.mkdir(parents=True,exist_ok=False)
    load_dotenv(env_file,override=True)
    cfg=dict(next(d for d in DEVICES if d['name']==device),appium_port=appium_port)
    udid=os.environ[cfg['env_key']]; base=f"http://127.0.0.1:{cfg['wda_port']}"
    def sessions():
        values=_http_json(f'http://127.0.0.1:{appium_port}/appium/sessions').get('value')
        if not isinstance(values,list): raise RuntimeError('session discovery unavailable')
        return [s['id'] for s in values]
    if sessions() or _http_json(base+'/status').get('sessionId'):
        raise RuntimeError('device already owned')
    if _http_json(base+'/wda/video').get('value') is not None:
        raise RuntimeError('recorder not idle')
    if 'state = running' not in subprocess.check_output(['launchctl','print','system/com.trueskate.remotexpc-tunnel'],text=True):
        raise RuntimeError('root tunnel not running')
    live.attachments_clear(udid,device)
    receipts=[]; worker=DeviceSession(cfg,new_command_timeout_s=900)
    started=time.monotonic(); activated=None; error=None
    with device_resource(parent,token,device):
        try:
            worker.connect(); driver=worker.driver
            owned=_http_json(base+'/status').get('sessionId')
            actual=driver.capabilities.get('udid') or driver.capabilities.get('appium:udid')
            if actual != udid: raise RuntimeError('device identity mismatch')
            state=_http_json(base+f'/session/{owned}/wda/actionTiming')['value']
            if state.get('enabled') or state.get('schema_version') != 1:
                raise RuntimeError('timing capture already owned or unavailable')
            revision=state['build_revision']
            timing=WDAActionTimingCapture(wda_port=cfg['wda_port'],expected_revision=revision)
            # Fresh helper launch; retained old logs are never erased.
            driver.execute_script('mobile: terminateApp',dict(bundleId=bundle))
            activated=time.time()
            driver.execute_script('mobile: activateApp',dict(bundleId=bundle)); time.sleep(2)
            def guard():
                if sessions()!=[driver.session_id] or _http_json(base+'/status').get('sessionId')!=owned:
                    raise RuntimeError('session ownership changed')
                if _http_json(base+'/wda/activeAppInfo')['value']['bundleId']!=bundle:
                    raise RuntimeError('helper not foreground')
            for spec in requests():
                if time.monotonic()-started>1700: raise RuntimeError('bounded helper runtime exhausted')
                guard()
                _append(root/'attempts.jsonl',dict(request_id=spec['request_id'],started_epoch_s=time.time()))
                if spec['reference']: timing.start()
                receipt=dict(spec,host_start_epoch_s=time.time(),host_start_monotonic_s=time.monotonic(),wda=None)
                try:
                    if spec['reference']: response=driver.execute('actions',w3c(spec['payload']))
                    else:
                        request=urllib.request.Request(base+'/wda/perform_trick_gestures',method='POST',
                            data=json.dumps(spec['payload']).encode(),headers={'Content-Type':'application/json'})
                        with urllib.request.urlopen(request,timeout=10) as stream: response=json.load(stream)
                    receipt.update(host_return_epoch_s=time.time(),host_return_monotonic_s=time.monotonic(),response=response)
                    if isinstance(response,dict) and (response.get('error') or isinstance(response.get('value'),dict)
                                                           and response['value'].get('error')):
                        raise RuntimeError('WDA response error')
                    if spec['reference']:
                        receipt['wda']=validate_action_timing_report(timing.stop(),expected_revision=revision,expected_count=1)[0]
                    _append(root/'receipts.jsonl',receipt); receipts.append(receipt)
                finally:
                    if timing.active: timing.cleanup()
                time.sleep(1)
        except BaseException as exc:
            error=f'{type(exc).__name__}: {exc}'
        finally:
            if worker.driver is not None:
                try: worker.driver.execute_script('mobile: activateApp',dict(bundleId=BUNDLE_ID))
                except BaseException as exc: error=(error or '')+f'; restore game: {exc}'
            worker.disconnect()
            (root/'status.json').write_text(json.dumps(dict(error=error,completed=len(receipts),
                activated_epoch_s=activated,active_s=time.monotonic()-started),indent=2))
    if error: raise RuntimeError(error)
    return str(root)


def retrieve(root, *, env_file, device, bundle):
    """Read-only retrieval and ordered binding; can be resumed without sending touches."""
    from dotenv import load_dotenv
    from trueskate_ai.sim.device import DEVICES
    load_dotenv(env_file,override=True)
    cfg=next(d for d in DEVICES if d['name']==device); udid=os.environ[cfg['env_key']]
    root=Path(root); destination=root/'logs'; destination.mkdir(exist_ok=True)
    args=['--device',udid,'--domain-type','appDataContainer','--domain-identifier',bundle]
    listing=root/'device-files.json'
    subprocess.run(['xcrun','devicectl','device','info','files',*args,'--subdirectory','Documents',
                    '--json-output',str(listing)],check=True,capture_output=True,timeout=120)
    for entry in json.loads(listing.read_text())['result']['files']:
        name=entry['name']
        if not name.startswith('touches-') or not name.endswith('.jsonl'): continue
        if not (destination/name).exists():
            subprocess.run(['xcrun','devicectl','device','copy','from',*args,'--source','Documents/'+name,
                            '--destination',str(destination/name)],check=True,capture_output=True,timeout=120)
    status=json.loads((root/'status.json').read_text())
    choices=[]
    for path in destination.glob('*.jsonl'):
        header,batches=read_batches(path)
        if header['epoch']>=status['activated_epoch_s']-2: choices.append((header,batches))
    if len(choices)!=1: raise ValueError('unique current helper launch log required')
    receipts=[json.loads(line) for line in (root/'receipts.jsonl').read_text().splitlines()]
    result=analyze(receipts,*choices[0])
    (root/'analysis.json').write_text(json.dumps(result,indent=2))
    return dict(device=device,diagnose_before_bulk=result['diagnose_before_bulk'])
