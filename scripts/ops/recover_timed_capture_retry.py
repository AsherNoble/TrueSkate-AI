#!/usr/bin/env python3
"""Prove an interrupted stock capture is safe to leave behind, never admit it.

This route cannot recover an ambiguous recorder start or remove attachments. The
ordinary exact-UUID recovery remains manual for incomplete native exports.
"""
import argparse
import base64
import fcntl
import json
from pathlib import Path
import subprocess
import time
import uuid

from collect_timed_pico_capture import (GAME, RUNNER, board_probe, connection, file_hash,
                                        http, load, save, service_for, validate_scene,
                                        verify_gameplay, wda_session_id, idle_navigation_options, verify_plan)
from trueskate_ai.collection.reset_menu import is_reset_menu
from fixed_scene_selector import LEASE, profile_digest, qualified_profile, read_profile
from trueskate_ai.collection.skateboards import validate_slot, verify_selection


def failed_capture_evidence(folder, park, slot, profile, qualification):
    """Only failures after a complete, independently checked selection qualify."""
    if (folder/'capture.json').exists():
        raise ValueError('completed capture is not a retry candidate')
    events = [json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    if not events or events[-1]['event'] != 'stopped':
        raise ValueError('no completed exception/cleanup record; interrupted or unknown state')
    scene = load(folder/'scene.json')
    selection = verify_selection(folder, scene, park, slot)
    if (selection['profile_sha256'] != profile_digest(profile)
            or selection['qualification_sha256'] != file_hash(qualification)
            or scene['park']['park'] != park
            or scene['park']['screenshot_sha256'] != file_hash(folder/'before.png')
            or scene['park']['reference_sha256'] != file_hash(folder/'park-reference.png')):
        raise ValueError('failed capture scene receipt differs')
    uid = None
    if (folder/'start-intent.json').exists():
        # Merely finding no active recording now is insufficient after an
        # ambiguous start. Require the successfully exported, exact owned UUID.
        uid = str(uuid.UUID(load(folder/'recording.json')['uuid'])).upper()
        export = load(folder/'export.json')
        if (export['uuid'] != uid or export['bytes'] != (folder/'native.mp4').stat().st_size
                or file_hash(folder/'native.mp4') != export['sha256']
                or load(folder/'cleanup.json')['remaining_uuids']
                or not (folder/'native-clock.json').is_file() or not (folder/'native_pts.json').is_file()):
            raise ValueError('owned native export and cleanup not proven; use exact-UUID recovery')
        if not any(e['event']=='verified-export' and e.get('uuid')==uid for e in events):
            raise ValueError('strict owned native export completion event missing')
        if load(folder/'attachments-before.json')['remaining_uuids']:
            raise ValueError('recording did not have an isolated attachment baseline')
    elif (folder/'recording.json').exists() or any(e['event']=='player-started' for e in events):
        raise ValueError('missing start intent')
    idle=scene['park'].get('idle_navigation_allowed') is True
    if idle:
        verify_plan(load(folder/'plan.json'))
    return dict(recording_uuid=uid, scene_sha256=file_hash(folder/'scene.json'),
                events_sha256=file_hash(folder/'events.jsonl'),
                **({'idle_navigation_allowed':True} if idle else {}))


def prove_and_restore(args, folder, service, identity):
    """Require fresh idle state, disarm, and the *same* independently checked scene."""
    phone = 'http://'+args.phone_ip+':8100'
    args.allow_idle_navigation=identity.get('idle_navigation_allowed') is True
    idle=idle_navigation_options(args)
    def guard():
        if LEASE.read_text().strip()!=args.rig_owner or args.pause_file.exists():
            raise ValueError('collection lease lost or paused')
        if (http(phone+'/wda/locked',timeout=3)['value']
                or http(phone+'/wda/video',timeout=3)['value'] is not None
                or http(phone+'/wda/activeAppInfo',timeout=3)['value']['bundleId']!=GAME):
            raise ValueError('retry recovery requires idle, unlocked gameplay')
    def empty():
        if service('delete_phone_recordings.py')['remaining_uuids']:
            raise ValueError('recording attachments not empty; no automatic retry')
    guard()
    empty()
    board_probe(args,'retry')
    expected=dict(schema='xr2-fixed-state-v1',profile_sha256=profile_digest(args.selector_profile),
                  ready=False,park=args.park,skateboard=args.skateboard)
    if load(args.selector_state)!=expected:
        raise ValueError('selector state is not the failed capture’s known selection')
    session=None
    menu_closed=False
    def phone_base():
        nonlocal session
        guard()
        if session is None:
            session=wda_session_id(phone,http)
            rect=http(phone+'/session/'+session+'/window/rect',timeout=5)['value']
            if (rect['width'],rect['height'])!=(414,896):
                raise ValueError('retry utility control requires exact XR viewport')
        guard()
        return phone+'/session/'+session
    def screenshot(label):
        guard()
        shot=args.out/(label+'.png')
        shot.write_bytes(base64.b64decode(http(phone+'/screenshot',timeout=5)['value'],validate=True))
        return shot
    def observe(i):
        nonlocal menu_closed
        shot=screenshot(f'scene-{i}')
        if is_reset_menu(shot):
            if menu_closed:
                raise ValueError('RESET menu returned after one guarded close')
            menu_closed=True
            http(phone_base()+'/wda/tap',{'x':26,'y':40},timeout=8)
            time.sleep(read_profile(args.selector_profile)['tap_wait'])
            shot=screenshot(f'scene-{i}-after-reset-menu-close')
        verify_gameplay(shot,**idle)
        try:
            return validate_scene(shot,folder/'park-reference.png',args.park,None,None,
                                  skateboard=args.skateboard,skateboard_reference=folder/'skateboard-reference.png',**idle)
        except ValueError:
            return None
    match=observe(0)
    # A positively checked gameplay screenshot is required before every
    # press. At most five short 50 ms presses while recorder remains idle.
    for attempt in range(1,6):
        if match is not None:
            break
        http(phone_base()+'/wda/touchAndHold',{'x':207,'y':50,'duration':.05},timeout=8)
        time.sleep(read_profile(args.selector_profile)['tap_wait'])
        for i in range(6):
            match=observe(f'{attempt}-{i}')
            if match is not None:
                break
            time.sleep(.5)
    if match is None:
        raise ValueError('failed capture scene still differs; operator must verify selection')
    guard()
    empty()
    guard()
    if load(args.selector_state)!=expected:
        raise ValueError('selector state changed during recovery')
    proof=dict(status='clean-failed-capture',scene=match,**identity)
    save(args.out/'proof.json',proof)
    # Restoring only the verified identical selection permits the NEXT capture
    # to take its complete ordinary preflight. The failed one is never admitted.
    save(args.selector_state,dict(expected,ready=True))
    return proof


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('folder','selector-profile','selector-qualification','selector-state','pause-file'):
        p.add_argument('--'+arg,type=Path,required=True)
    for arg in ('park','phone-ip','port','tunnel-python','rig-owner'):
        p.add_argument('--'+arg,required=True)
    p.add_argument('--skateboard',type=int,required=True)
    p.add_argument('--cleanup-python')
    p.add_argument('--attachment-directory',choices=('Attachments','tmp/Attachments'))
    p.add_argument('--runner',default=RUNNER)
    p.add_argument('--rsd',nargs=2)
    p.add_argument('--device-id-file',default='/usr/local/libexec/trueskate/xr2.udid')
    args=p.parse_args()
    validate_slot(args.skateboard)
    qualified_profile(args.selector_profile,args.selector_qualification)
    daemon=subprocess.run(['launchctl','print','system/com.trueskate.remotexpc-tunnel'],check=True,text=True,capture_output=True)
    if 'state = running' not in daemon.stdout:
        raise RuntimeError('root recording tunnel daemon is not running')
    folder=args.folder.resolve()
    args.out=folder/'retry-recovery'
    with (Path.home()/'.trueskate-pico-collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=failed_capture_evidence(folder,args.park,args.skateboard,args.selector_profile,args.selector_qualification)
        args.out.mkdir(exist_ok=False)  # one recovery attempt; never overwrite old raw evidence
        with connection(args,args.out) as rsd:
            result=prove_and_restore(args,folder,service_for(args,rsd),identity)
        print(json.dumps(result))


if __name__=='__main__':
    main()
