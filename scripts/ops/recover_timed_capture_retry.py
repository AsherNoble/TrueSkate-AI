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
                                        verify_gameplay, wda_session_id, idle_navigation_options, verify_plan,
                                        validate_raw_acquisition, previous_cleanup_verified,
                                        native_decode_material, validate_duration)
from trueskate_ai.collection.reset_menu import is_reset_menu
from fixed_scene_selector import LEASE, profile_digest, qualified_profile, read_profile
from trueskate_ai.collection.skateboards import validate_slot, verify_selection


class PredecessorPending(ValueError):
    """The sole predecessor's deferred finalizer has not (yet) proven its exact final cleanup."""


def deferred_failure_predecessor(folder,uid,export,baseline,cleanup,*,rig_owner,attachment_directory):
    """Prove the sole older attachment in a failed deferred attempt was finalized."""
    if (not rig_owner or attachment_directory not in ('Attachments','tmp/Attachments')
            or load(folder/'start-intent.json').get('attachment_directory')!=attachment_directory):
        raise ValueError('recording did not have an isolated attachment baseline or known deferred owner')
    def listed(receipt):
        if receipt.get('locations')!=[attachment_directory]:
            raise ValueError('deferred failed attachment directory differs')
        result=[str(uuid.UUID(x)).upper() for x in receipt['remaining_uuids']]
        if len(result)!=len(set(result)):
            raise ValueError('duplicated deferred failed attachment')
        return result
    before=listed(baseline);at_start=listed(load(folder/'attachments-at-start.json'));after=listed(cleanup)
    # Either the sole predecessor stayed throughout, or its own deferred
    # finalizer removed it before this recorder started (then nothing else
    # may have been present at start or after cleanup).
    finalized_before_start=len(before)==1 and at_start==[] and after==[]
    if len(before)!=1 or uid in before or not (before==at_start==after or finalized_before_start):
        raise ValueError('deferred failed cleanup does not retain the exact sole predecessor')
    intent=load(folder/'cleanup-intent.json')
    if (intent!=dict(uuid=uid,directory=attachment_directory,sha256=export['sha256'])
            or (cleanup.get('asked')!=1 and cleanup.get('already_absent_after_exact_request') is not True)):
        raise ValueError('deferred failed exact cleanup not proven')
    prior_uid=before[0]
    matches=[]
    for path in folder.parent.glob('*/raw-acquisition.json'):
        if path.parent.resolve()==folder.resolve():continue
        candidate=load(path)
        if candidate.get('recording_uuid')==prior_uid:matches.append(path)
    if len(matches)!=1:
        raise ValueError('deferred failed cleanup lacks exactly one matching sibling raw receipt')
    path=matches[0]
    prior=validate_raw_acquisition(path.parent)
    if (prior['recording_uuid']!=prior_uid or prior['rig_owner']!=rig_owner
            or prior['attachment_directory']!=attachment_directory
            or path.parent.resolve().parent!=folder.resolve().parent
            or not previous_cleanup_verified(path.parent,prior_uid,attachment_directory)
            or load(path.parent/'cleanup.json')['remaining_uuids']):
        raise PredecessorPending('deferred predecessor exact final cleanup not proven')
    from finalize_deferred_native import FINAL,verify_deferred_finalization
    if not (path.parent/FINAL).is_file():
        raise PredecessorPending('deferred predecessor exact final cleanup not proven')
    final=verify_deferred_finalization(path.parent)
    if final['recording_uuid']!=prior_uid:
        raise ValueError('deferred predecessor final UUID differs')
    return dict(folder=path.parent.name,recording_uuid=prior_uid,raw_sha256=file_hash(path),
                finalization_sha256=file_hash(path.parent/'native-finalization.json'))


def verify_later_export(folder, events):
    """The ordinary --recover CLI may finish the same stopped UUID on a new tunnel."""
    if ([e['event'] for e in events[-2:]] != ['stopped', 'verified-export']
            or not (folder/'start-intent.json').is_file() or not (folder/'recovery.json').is_file()):
        raise ValueError('no completed exception/cleanup record; interrupted or unknown state')
    uid = str(uuid.UUID(load(folder/'recording.json')['uuid'])).upper()
    native = native_decode_material(folder, uid)
    event = events[-1]
    directory = load(folder/'start-intent.json').get('attachment_directory')
    intent = dict(uuid=uid, directory=directory, sha256=native['movie_sha256'])
    if (event.get('uuid') != uid or event.get('frames') != native['frames']
            or directory not in ('Attachments', 'tmp/Attachments')
            or load(folder/'stop.json') != dict(uuid=uid, confirmed=True)
            or load(folder/'cleanup-intent.json') != intent
            or load(folder/'recovery.json') != validate_duration(load(folder/'native_pts.json'), 0)):
        raise ValueError('later native recovery does not match the stopped UUID and decoded movie')


def failed_capture_evidence(folder, park, slot, profile, qualification, *, rig_owner=None, attachment_directory=None):
    """Only failures after a complete, independently checked selection qualify."""
    if (folder/'capture.json').exists():
        raise ValueError('completed capture is not a retry candidate')
    events = [json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    if not events or events[-1]['event'] != 'stopped':
        verify_later_export(folder, events)
    scene = load(folder/'scene.json')
    selection = verify_selection(folder, scene, park, slot)
    if (selection['profile_sha256'] != profile_digest(profile)
            or selection['qualification_sha256'] != file_hash(qualification)
            or scene['park']['park'] != park
            or scene['park']['screenshot_sha256'] != file_hash(folder/'before.png')
            or scene['park']['reference_sha256'] != file_hash(folder/'park-reference.png')):
        raise ValueError('failed capture scene receipt differs')
    uid = None
    predecessor=None
    if (folder/'raw-acquisition.json').exists():
        raise ValueError('completed raw acquisition is not a retry candidate')
    if (folder/'start-intent.json').exists():
        # Merely finding no active recording now is insufficient after an
        # ambiguous start. Require the successfully exported, exact owned UUID.
        uid = str(uuid.UUID(load(folder/'recording.json')['uuid'])).upper()
        export = load(folder/'export.json')
        cleanup=load(folder/'cleanup.json')
        baseline=load(folder/'attachments-before.json')
        if (export['uuid'] != uid or export['bytes'] != (folder/'native.mp4').stat().st_size
                or file_hash(folder/'native.mp4') != export['sha256']
                or uid in {str(uuid.UUID(x)).upper() for x in cleanup['remaining_uuids']}
                or not (folder/'native-clock.json').is_file() or not (folder/'native_pts.json').is_file()):
            raise ValueError('owned native export and cleanup not proven; use exact-UUID recovery')
        if not any(e['event']=='verified-export' and e.get('uuid')==uid for e in events):
            raise ValueError('strict owned native export completion event missing')
        if baseline['remaining_uuids'] or cleanup['remaining_uuids']:
            predecessor=deferred_failure_predecessor(folder,uid,export,baseline,cleanup,
                          rig_owner=rig_owner,attachment_directory=attachment_directory)
    elif (folder/'recording.json').exists() or any(e['event']=='player-started' for e in events):
        raise ValueError('missing start intent')
    idle=scene['park'].get('idle_navigation_allowed') is True
    if idle:
        verify_plan(load(folder/'plan.json'))
    return dict(recording_uuid=uid, scene_sha256=file_hash(folder/'scene.json'),
                events_sha256=file_hash(folder/'events.jsonl'),
                **({'deferred_predecessor':predecessor} if predecessor else {}),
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


def wait_for_predecessor(evidence,bound,*,clock=time.monotonic,sleep=time.sleep,poll=5.0):
    """Poll read-only evidence while only the predecessor's final cleanup is pending.

    Any other refusal propagates at once. The full proof is still re-run under
    the lock afterwards; this only waits, it never relaxes a check."""
    end=clock()+max(0.0,bound)
    while True:
        try:
            return evidence()
        except PredecessorPending:
            if clock()>=end:raise
            sleep(poll)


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
    p.add_argument('--predecessor-wait',type=float,default=0,
                   help='seconds to poll (read-only) for the predecessor deferred finalizer before refusing')
    p.add_argument('--device-id-file',default='/usr/local/libexec/trueskate/xr2.udid')
    args=p.parse_args()
    validate_slot(args.skateboard)
    qualified_profile(args.selector_profile,args.selector_qualification)
    daemon=subprocess.run(['launchctl','print','system/com.trueskate.remotexpc-tunnel'],check=True,text=True,capture_output=True)
    if 'state = running' not in daemon.stdout:
        raise RuntimeError('root recording tunnel daemon is not running')
    folder=args.folder.resolve()
    args.out=folder/'retry-recovery'
    evidence=lambda:failed_capture_evidence(folder,args.park,args.skateboard,args.selector_profile,args.selector_qualification,
                                            rig_owner=args.rig_owner,attachment_directory=args.attachment_directory)
    wait_for_predecessor(evidence,args.predecessor_wait)
    with (Path.home()/'.trueskate-pico-collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=evidence()  # authoritative proof, unchanged, under the lock
        args.out.mkdir(exist_ok=False)  # one recovery attempt; never overwrite old raw evidence
        with connection(args,args.out) as rsd:
            result=prove_and_restore(args,folder,service_for(args,rsd),identity)
        print(json.dumps(result))


if __name__=='__main__':
    main()
