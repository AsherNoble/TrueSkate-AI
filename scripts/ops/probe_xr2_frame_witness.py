#!/usr/bin/env python3
"""Measure XR2 screenshot acquisition in one recording, optionally after one Workshop push."""
import argparse
import fcntl
from functools import cache
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
from types import SimpleNamespace

from collect_timed_pico_capture import (finish_recording, load, recorder_deadline, save, service_for,
                                        start_recording, verify_dispatched_scene)
from record_pico_kickflips import GAME, http, wda_read
from xr2_timed_paths.frame_witness.capture import Witnesses, check_route
from xr2_timed_paths.frame_witness.instruments import InstrumentsWitnesses, compare
from xr2_timed_paths.game_witness import verify_game
from xr2_timed_paths.run_comparison import connection
from xr2_timed_paths.workshop_bookends import Bookends
from xr2_touch_timeline.capture_utils import event_logger
from trueskate_ai.collection.skateboards import PARKS


@cache
def workshop_push():
    from trueskate_ai.research.kickflip_repeatability import KICKFLIP,direct_gesture
    return direct_gesture('push',[KICKFLIP['push_start'],KICKFLIP['push_end']],[KICKFLIP['push_s']])


def push_once(args,phone,recording,expires,expired,event,*,before_send=None):
    gesture=workshop_push()
    scene_args = SimpleNamespace(out=args.out,park=getattr(args, "park", "Workshop"),park_reference=args.one_workshop_push,
                                 deck=None,deck_reference=None,allow_idle_navigation=((getattr(args,'allow_idle_navigation',False) or
                                     getattr(args,'method',None)=='rolling-reentry') and getattr(args,'park','Workshop') in PARKS))
    proof = verify_dispatched_scene(scene_args,phone,min(time.monotonic()+4,expires-10),event)
    if before_send is not None:
        proof_ready=time.monotonic()
        before_send()
        if time.monotonic()-proof_ready>.5:
            # The passive observer arrived later than the scene. Renew the ordinary
            # Workshop check before issuing the single possible gesture.
            proof=verify_dispatched_scene(scene_args,phone,min(time.monotonic()+4,expires-10),event)
            before_send()
    if getattr(args, 'method', None) == 'pip-metal':
        from xr2_timed_paths.pip_probe import verify_push_clear
        proof['pip'] = verify_push_clear(args.out/'before-dispatch.png', gesture)
    def budget():
        left = expires-10-time.monotonic()
        if left <= 0 or expired.is_set():
            raise RuntimeError('single push lost recording, foreground, pause or time precondition')
        return left
    active = wda_read(phone+'/wda/video',budget,request=http)['value']
    if (not active or uuid.UUID(active['uuid']) != uuid.UUID(recording['uuid'])
            or wda_read(phone+'/wda/activeAppInfo',budget,request=http)['value']['bundleId'] != GAME
            or expired.is_set() or args.pause_file.exists() or time.monotonic() >= expires-10):
        raise RuntimeError('single push lost recording, foreground, pause or time precondition')
    # Record the attempt before posting. An ambiguous response can never trigger a retry.
    intent = dict(gesture=gesture,scene=proof,recording_uuid=recording['uuid'])
    with (args.out/'push-intent.json').open('x') as f:
        json.dump(intent,f,allow_nan=False)
    # A late reply still fails the take (admission requires the acknowledgement);
    # allow up to 5 s within the remaining time before calling it lost.
    response = http(phone+'/wda/perform_trick_gestures',gesture['payload'],timeout=max(3.,min(5.,expires-10-time.monotonic())))
    if response['value'] is not None:
        raise RuntimeError('unexpected WDA push response; inspect evidence before any further motion')
    save(args.out/'push-response.json',dict(acknowledged=True,recording_uuid=recording['uuid']))


def coast_push(args,phone,recording,expired,ordinal,deadline,*,check=None):
    """One unlabelled, protected push during an already authenticated diagnostic coast."""
    from collect_pico_gestures import verify_gameplay
    from trueskate_ai.data.control_hitboxes import segment_is_safe
    from PIL import Image
    import base64
    if (args.method!='rolling-reentry' or not getattr(args,'coast_pushes',False)
            or not getattr(args,'absolute_display_phase',False) or args.game_coast_seconds!=12 or ordinal not in (1,2)):
        raise ValueError('extra coast motion requires the explicit 12-second rolling diagnostic')
    gesture=workshop_push()
    if not all(segment_is_safe(a,b) for a,b in zip(gesture['points'],gesture['points'][1:])):
        raise ValueError('known coast push crosses a protected control')
    folder=args.out/f'coast-push-{ordinal:02d}'
    folder.mkdir(mode=0o700)
    uid=str(uuid.UUID(recording['uuid']))
    guards=[]
    def budget(cap=1.):
        left=deadline-time.monotonic()
        if left<=0 or expired.is_set() or args.pause_file.exists():
            raise RuntimeError('coast push lost recording budget or operator pause')
        return min(cap,left)
    def guard():
        active=http(phone+'/wda/video',timeout=budget())['value']
        if (not active or uuid.UUID(active['uuid'])!=uuid.UUID(uid) or
                http(phone+'/wda/activeAppInfo',timeout=budget())['value']['bundleId']!=GAME):
            raise RuntimeError('coast push lost exact active UUID or game foreground')
        budget()
        stamp=time.monotonic()
        guards.append(stamp)
        if check is not None:
            check(stamp)
    guard()
    idle=None
    park=getattr(args,'park','Workshop')
    if park in PARKS:
        from xr2_timed_paths.replaykit.game_coast import coast_idle_navigation_proof
        reference=args.one_workshop_push
        if not reference or not reference.is_file():
            raise ValueError('idle coast navigation needs the original qualified park reference')
        idle=coast_idle_navigation_proof(args.out,uid,park,hashlib.sha256(reference.read_bytes()).hexdigest())
    begin=time.monotonic()
    shot=folder/'before-push.png'
    shot.write_bytes(base64.b64decode(http(phone+'/screenshot',timeout=budget())['value'],validate=True))
    received=time.monotonic()
    with Image.open(shot) as image:
        width,height=image.size
        if abs(width/height-414/896)>.02:
            raise ValueError('unexpected viewport for coast push')
    navigation={'allow_idle_navigation':True} if idle is not None else {}
    shot_hash=verify_gameplay(shot,**navigation)
    guard()
    intent=dict(recording_uuid=uid,ordinal=ordinal,gesture=gesture,screenshot_sha256=shot_hash,
                screenshot_begin_host_s=begin,screenshot_end_host_s=received,dispatch_host_s=time.monotonic(),
                guard_checks_host_s=list(guards))
    if idle is not None:
        intent['idle_navigation_provenance']=idle
    with (folder/'push-intent.json').open('x') as f:
        json.dump(intent,f,allow_nan=False)
    response=http(phone+'/wda/perform_trick_gestures',gesture['payload'],timeout=budget(2.))
    if response['value'] is not None:
        raise RuntimeError('unexpected coast push response; never repeat')
    save(folder/'push-response.json',dict(recording_uuid=uid,ordinal=ordinal,acknowledged=True,
                                          host_s=time.monotonic()))
    # Preserve the actual WDA acknowledgement before the independent closing
    # guard. A failed/ambiguous request is never attempted again in this movie.
    guard()
    save(folder/'post-guard.json',dict(recording_uuid=uid,ordinal=ordinal,game=GAME,
                                      host_s=guards[-1]))
    return dict(ordinal=ordinal,folder=folder.name,guard_checks_host_s=guards)


def motion_evidence(folder):
    if (folder/'push-intent.json').exists():
        intents=[folder/'push-intent.json',*folder.glob('coast-push-*/push-intent.json')]
        return dict(contacts_commanded=len(intents),transport='WDA',
                    acknowledged=all((p.parent/'push-response.json').exists() for p in intents))
    return dict(contacts=0)


def probe(args, rsd, event):
    out = args.out
    phone = 'http://'+args.phone_ip+':8100'
    service = service_for(args, rsd)
    instruments = args.method == 'instruments'
    rolling = args.method == 'rolling-reentry'
    pip = args.method in ('pip-metal','pip-media')
    if args.method=='pip-media':
        if args.one_workshop_push or not args.pip_media_asset or not args.pip_media_asset.is_file():
            raise ValueError('media PiP requires the signed build asset and zero game gestures')
        shutil.copy2(args.pip_media_asset,out/'pip-media-asset.mp4')
    if args.method == 'xctest':
        check_route(phone)
    if (http(phone+'/wda/locked')['value']
            or http(phone+'/wda/activeAppInfo')['value']['bundleId'] != GAME
            or http(phone+'/wda/video')['value'] is not None):
        raise RuntimeError('probe requires unlocked foreground True Skate and an idle recorder')
    baseline = service('delete_phone_recordings.py')
    save(out/'attachments-before.json',baseline)
    if baseline['remaining_uuids']:
        raise RuntimeError('existing recording attachments require reconciliation')
    session = http(phone+'/session',{'capabilities':{'alwaysMatch':{}}})['value']['sessionId']
    marks = Bookends(args.phone_ip,phone+'/session/'+session,args.marker_helper,out,service)
    save(out/'marker-intent.json',dict(run=marks.run,helper=marks.helper))
    recording = None
    try:
        if pip:
            marks.prepare(pip_clock=True)
        elif not rolling:
            marks.prepare()
        start = time.monotonic()
        save(out/'start-intent.json',dict(monotonic_s=start,attachment_directory=args.attachment_directory))
        recording = start_recording(phone,60,event,'rolling-reentry' if rolling else 'pip-clock' if pip else 'screenshot-width-probe')
        save(out/'recording.json',recording)
        expires = start+45
        with recorder_deadline(out,phone,expires,event) as expired:
            if rolling:
                from xr2_timed_paths.frame_witness.rolling import capture
                capture(args,phone,rsd,marks,recording,expires,expired,event,push_once)
            elif pip:
                from xr2_timed_paths.pip_probe import capture_phases
                capture_phases(args,phone,marks,recording,expires,expired,event,push_once)
            else:
                shots = (InstrumentsWitnesses(args,rsd,recording['uuid'],marks.run) if instruments
                         else Witnesses(out,recording['uuid'],marks.run))
                for phase,bundle in (('opening',marks.helper),('game',GAME),('closing',marks.helper)):
                    if expired.is_set() or args.pause_file.exists() or recording.get('recovered_start'):
                        raise RuntimeError('recording stopped or operator pause')
                    if phase == 'game':
                        marks.opening()
                        if args.one_workshop_push:
                            push_once(args,phone,recording,expires,expired,event)
                    elif phase == 'closing':
                        marks.closing()
                    shots.collect(phone,phase,bundle)
                    timing = shots.timing(5000)
                    save(out/'screenshot-call-widths.json',timing)
                    # Exceptionally short calls can complete a whole burst between two native
                    # refreshes. Sample two more bursts during this same coast only if useful.
                    if phase=='game' and args.one_workshop_push and timing['game']['pairs_within_twice_budget']:
                        for _ in range(2):
                            if expired.is_set() or args.pause_file.exists() or time.monotonic() >= expires-20:
                                break
                            shots.collect(phone,phase,bundle)
                            save(out/'screenshot-call-widths.json',shots.timing(5000))
                if expired.is_set():
                    raise RuntimeError('screenshot feasibility recording expired')
    finally:
        try:
            if marks.launched:
                if recording:
                    save(out/'marker-bookends.json',marks.export(recording))
                elif marks.foreground() == marks.helper:
                    marks.activate(GAME)
        finally:
            if recording:
                finish_recording(out,phone,service,args.ffprobe,0,event,args.attachment_directory)
    try:
        if rolling and getattr(args,'absolute_display_phase',False):
            from xr2_timed_paths.frame_witness.cadence import opt_in_diagnostic_profile
            opt_in_diagnostic_profile(out,bt709=getattr(args,'bt709_screenshots',False))
        return analyze(out,args.method)
    except ModuleNotFoundError as exc:
        if exc.name not in ('av','cv2'):
            raise
        return dict(status='captured; offline decoder required',method=args.method,
                    missing_module=exc.name,**({} if pip or rolling else dict(device_call_timing_ms=shots.timing(5000))),**motion_evidence(out))


def analyze(out,method,*,absolute_display_phase=False):
    if method=='rolling-reentry':
        from xr2_timed_paths.frame_witness.cadence import check_prelude,measure,diagnostic_profile,DIAGNOSTIC_EQUAL_PAIR_PROFILE
        profile=diagnostic_profile(out,uuid.UUID(load(out/'recording.json')['uuid']))
        if profile is None and absolute_display_phase:
            profile=DIAGNOSTIC_EQUAL_PAIR_PROFILE
        result=measure(out,alignment_profile=profile) if profile else measure(out)
        check_prelude(out,uuid.UUID(result['recording_uuid']))
        return dict(result,status='matched moving game frames to physical display swaps',
                    training_admission=False,**motion_evidence(out))
    if method=='pip-media':
        from xr2_timed_paths.pip_media import analyze
        return analyze(out)
    if method == 'pip-metal':
        from xr2_timed_paths.pip_clock import analyze as analyze_pip
        return analyze_pip(out, feasibility=not (out/'push-response.json').exists())
    try:
        verification = compare(out) if method=='instruments' else verify_game(out,5000)
        status = 'diagnostic only' if method=='instruments' else 'matched held-out game intervals'
    except ValueError as exc:
        verification = dict(reason=str(exc))
        status = 'unqualified'
    return dict(status=status,method=method,verification=verification,
                device_call_timing_ms=load(out/'screenshot-call-widths.json'),budget_us=5000,**motion_evidence(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--method',choices=('instruments','xctest','pip-metal','pip-media','rolling-reentry'),default='instruments',
                   help='the developer service works with the existing WDA runner')
    p.add_argument('--analyze-only',action='store_true',help='verify saved native frames offline')
    p.add_argument('--absolute-display-phase',action='store_true',help='opt into absolute held-swap phase for rolling diagnostics')
    p.add_argument('--coast-pushes',action='store_true',help='two additional protected unlabelled pushes in a 12-second rolling coast')
    p.add_argument('--phone-ip')
    p.add_argument('--rsd',nargs=2)
    p.add_argument('--tunnel-python')
    p.add_argument('--cleanup-python')
    p.add_argument('--attachment-directory',choices=('Attachments','tmp/Attachments'))
    p.add_argument('--runner',help='installed staged runner bundle to start only if WDA is idle')
    p.add_argument('--device-id-file',default='/usr/local/libexec/trueskate/xr2.udid')
    p.add_argument('--marker-helper')
    p.add_argument('--pip-game-seconds',type=int,choices=range(4,21),default=12,
                   help='bounded observation between independently captured game screenshots')
    p.add_argument('--pip-media-asset',type=Path,help='PipClockVideo.mp4 from the same signed media helper build')
    p.add_argument('--park', default='Workshop', help='independently identified park for the reference-guarded push')
    p.add_argument('--one-workshop-push', '--one-park-push',type=Path,metavar='VERIFIED_PARK_REFERENCE',
                   help='one reference-guarded 130 ms WDA push for an XCTest or PiP diagnostic')
    p.add_argument('--pause-file',type=Path)
    p.add_argument('--game-coast-seconds',type=int,choices=range(4,13),default=8,metavar='4..12',
                   help='foreground observation after the rolling game resumes')
    p.add_argument('--ffprobe',default=shutil.which('ffprobe') or '/usr/local/bin/ffprobe')
    args = p.parse_args()
    os.umask(0o077)
    args.out = args.out.resolve()
    if args.coast_pushes and (args.method!='rolling-reentry' or args.game_coast_seconds!=12 or not args.absolute_display_phase):
        p.error('coast pushes require rolling re-entry, 12-second coast and absolute phase')
    if args.analyze_only:
        report = analyze(args.out,args.method,absolute_display_phase=args.absolute_display_phase)
        report_path=args.out/('witness-probe-absolute.json' if args.absolute_display_phase else 'witness-probe.json')
        if args.absolute_display_phase and report_path.exists():
            raise FileExistsError(report_path)
        save(report_path,report)
        print(json.dumps(report))
        return
    if not args.phone_ip or not args.tunnel_python or not args.marker_helper:
        p.error('capture requires --phone-ip, --tunnel-python and --marker-helper')
    if args.method=='pip-media' and (args.pip_media_asset is None or not args.pip_media_asset.is_file()):
        p.error('media PiP requires --pip-media-asset from the exact signed build')
    if args.method=='rolling-reentry' and not args.one_workshop_push:
        p.error('rolling re-entry requires one reference-guarded Workshop push')
    if args.one_workshop_push and (args.method not in ('xctest','pip-metal','rolling-reentry') or not args.one_workshop_push.is_file()):
        p.error('single push needs a supported method and an existing verified Workshop reference')
    from trueskate_ai.collection.skateboards import PARKS
    if args.park not in ('Workshop', 'The Workshop', *PARKS):
        p.error('park must be an independently identified supported park')
    if args.park not in ('Workshop', 'The Workshop') and args.method != 'rolling-reentry':
        p.error('non-Workshop park qualification uses rolling-reentry')
    args.pause_file = args.pause_file or args.out.parent/'PAUSE'
    state = subprocess.check_output(['launchctl','print','system/com.trueskate.remotexpc-tunnel'],text=True)
    if 'state = running' not in state or args.pause_file.exists():
        raise RuntimeError('root recorder tunnel is down or operator pause is set')
    with (Path.home()/'.trueskate-pico-collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        args.out.mkdir(parents=True,exist_ok=False)
        event = event_logger(args.out/'events.jsonl')
        with connection(args,args.out) as rsd:
            result = probe(args,rsd,event)
        save(args.out/'witness-probe.json',result)
        print(json.dumps(result))


if __name__=='__main__':
    main()
