"""One operator-started ReplayKit diagnostic with optional simultaneous native recording."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, nullcontext

from collect_timed_pico_capture import (cleanup_step, finish_recording, recorder_deadline, save,
                                        service_for, start_recording)
from probe_xr2_frame_witness import push_once
from record_pico_kickflips import GAME, http
from xr2_timed_paths.replaykit.live import launch_marker_picker, picker_session, source_deadline, wait_for_broadcast
from xr2_timed_paths.replaykit.game_coast import record_coast
from xr2_timed_paths.replaykit.marker_liveness import wait_for_live_markers
from xr2_timed_paths.replaykit.receive import operator_wait_seconds
from xr2_timed_paths.replaykit.start_broadcast import start_on_verified_sheet
from xr2_timed_paths.run_comparison import connection
from xr2_timed_paths.workshop_bookends import Bookends
from xr2_touch_timeline.capture_utils import event_logger, wait_for_foreground


@contextmanager
def inline_broadcast(args,marks,session,event):
    folder=args.out
    wait_seconds=getattr(args,'operator_wait',90)
    picker=getattr(args,'in_app_picker',False)
    cmd=[sys.executable,str(Path(__file__).parent/'xr2_timed_paths/replaykit/receive.py'),
         '--config',str(args.config),'--phone-ip',args.phone_ip,'--out',str(folder/'broadcast'),
         '--wait-seconds',str(wait_seconds)]
    receive_until=None
    receiver=subprocess.Popen(cmd)
    try:
        if picker:
            marks.picker_nonce=launch_marker_picker(marks.base,args.marker_helper,http)
            wait_for_foreground(marks.foreground,args.marker_helper,timeout=4)
        with picker_session(folder,session,args.marker_helper) if picker else nullcontext():
            deadline=time.monotonic()+wait_seconds
            event('waiting-for-operator-broadcast')
            if picker:
                start_on_verified_sheet(args,session,http,event,deadline)
            first=wait_for_broadcast(folder/'broadcast',receiver,args.pause_file,deadline)
            receive_until=time.monotonic()+65
            event('broadcast-start-received')
        yield receiver,first,receive_until
    finally:
        with cleanup_step('retain bounded source samples',event):
            while (receive_until is not None and receiver.poll() is None
                   and not args.pause_file.exists() and time.monotonic()<receive_until
                   and marks.foreground() in (GAME,args.marker_helper)):
                try:
                    receiver.wait(timeout=min(.5, max(.001, receive_until-time.monotonic())))
                except subprocess.TimeoutExpired:
                    pass
        if receiver.poll() is None:
            receiver.terminate()
            receiver.wait(timeout=5)
        if picker:
            with cleanup_step('restore foreground game',event):
                if marks.foreground()==args.marker_helper:
                    marks.activate(GAME)


def capture(args,rsd,event,*,active_broadcast=None,picker_nonce=None):
    folder=args.out
    phone='http://'+args.phone_ip+':8100'
    allowed={GAME}
    if active_broadcast is not None:
        # The iOS picker belongs to SpringBoard. A freshly started WDA runner
        # can also be visible briefly before it activates the game.
        allowed.update((args.marker_helper,'com.apple.springboard'))
        if getattr(args,'runner',None):
            allowed.add(args.runner)
        if args.pause_file.exists() or active_broadcast[0].poll() is not None:
            raise RuntimeError('operator pause or broadcast ended before new control became available')
    if (http(phone+'/wda/locked')['value'] or http(phone+'/wda/activeAppInfo')['value']['bundleId'] not in allowed
            or http(phone+'/wda/video')['value'] is not None):
        raise RuntimeError('expected unlocked XR2 on the game or its active picker and an idle recorder')
    service=service_for(args,rsd)
    if args.native:
        baseline=service('delete_phone_recordings.py')
        save(folder/'attachments-before.json',baseline)
        if baseline['remaining_uuids']:
            raise RuntimeError('existing native recording attachment requires reconciliation')
    session=http(phone+'/session',{'capabilities':{'alwaysMatch':{}}})['value']['sessionId']
    marks=Bookends(args.phone_ip,phone+'/session/'+session,args.marker_helper,folder,service)
    marks.picker_nonce=picker_nonce
    save(folder/'marker-intent.json',dict(run=marks.run,helper=marks.helper))
    picker=getattr(args,'in_app_picker',False)
    recording=None
    source=nullcontext(active_broadcast) if active_broadcast is not None else inline_broadcast(args,marks,session,event)
    with source as (receiver,first,receive_until):
        at_picker=bool(marks.picker_nonce) and marks.foreground()==args.marker_helper
        if picker and not at_picker and marks.foreground()!=GAME:
            marks.activate(GAME)
        # An armed foreground picker opens its marker page in place. The normal
        # opening bookend then switches to the game and verifies foreground.
        limit=time.monotonic()+8
        while not at_picker and http(phone+'/wda/activeAppInfo',timeout=2)['value']['bundleId']!=GAME:
            if args.pause_file.exists() or time.monotonic()>limit:
                raise RuntimeError('stock game did not resume after system broadcast consent')
            time.sleep(.2)
        try:
            marks.prepare_broadcast()
            source_limit=receive_until
            if active_broadcast is not None:
                source_limit=min(source_limit,source_deadline(first,folder/'phone-clock.jsonl',marks.run))
            proof=wait_for_live_markers(folder,marks.run,receiver,args.pause_file,min(time.monotonic()+3,source_limit))
            save(folder/'live-source-markers.json',proof)
            with ExitStack() as stack:
                start=time.monotonic()
                capture_until=start+35
                if active_broadcast is not None:
                    # The extension's clock started before this fresh control lease.
                    # Only opening phone exchanges can attest its remaining runtime.
                    capture_until=min(capture_until,source_limit)
                    # Scheduled marker/game waits take 7.55 s. A guarded push
                    # also requires 10 s left after the opening game transition.
                    if capture_until-start < (12 if args.one_workshop_push else 8) + getattr(args,'game_coast_seconds',4)-4:
                        raise RuntimeError('broadcast has insufficient time for the scheduled diagnostic')
                if args.pause_file.exists() or receiver.poll() is not None:
                    raise RuntimeError('broadcast ended or operator paused before native start')
                if args.native:
                    save(folder/'start-intent.json',dict(monotonic_s=start,attachment_directory=args.attachment_directory))
                    recording=start_recording(phone,60,event,'replaykit-coexistence')
                    save(folder/'recording.json',recording)
                    expired=stack.enter_context(recorder_deadline(folder,phone,capture_until,event))
                    if recording.get('recovered_start'):
                        raise RuntimeError('ambiguous native start; no motion')
                    paired=wait_for_live_markers(folder,marks.run,receiver,args.pause_file,
                                                 min(time.monotonic()+3,capture_until))
                    save(folder/'live-source-markers-native.json',dict(recording_uuid=recording['uuid'],**paired))
                if args.pause_file.exists() or receiver.poll() is not None:
                    raise RuntimeError('broadcast ended or operator paused')
                time.sleep(1)
                marks.opening()
                if args.one_workshop_push:
                    if time.monotonic()+getattr(args,'game_coast_seconds',4)+8 >= capture_until:
                        raise RuntimeError('insufficient time for one guarded push, coast and closing markers')
                    push_once(args,phone,recording,capture_until,expired,event)
                record_coast(args,phone,marks,recording,receiver,capture_until)
                marks.closing()
                time.sleep(1)
                if args.native and expired.is_set():
                    raise RuntimeError('native recording expired')
        finally:
            try:
                if marks.launched:
                    with cleanup_step('ReplayKit marker export',event):
                        output='marker-bookends.json' if recording else 'standalone-marker-windows.json'
                        save(folder/output,marks.export(recording))
            finally:
                if recording:
                    with cleanup_step('native movie and exact attachment',event):
                        finish_recording(folder,phone,service,args.ffprobe,0,event,args.attachment_directory)
        event('bookends-complete-stop-broadcast')
        if active_broadcast is None and receiver.wait(timeout=70)!=0:
            raise RuntimeError('broadcast receiver has incomplete evidence')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True,help='private WitnessConfig.plist embedded in this extension')
    p.add_argument('--phone-ip',required=True)
    p.add_argument('--tunnel-python',required=True)
    p.add_argument('--cleanup-python')
    p.add_argument('--attachment-directory',choices=('Attachments','tmp/Attachments'))
    p.add_argument('--rsd',nargs=2)
    p.add_argument('--runner')
    p.add_argument('--device-id-file',default='/usr/local/libexec/trueskate/xr2.udid')
    p.add_argument('--marker-helper',required=True)
    p.add_argument('--pause-file',type=Path)
    p.add_argument('--native',action='store_true',help='attempt exactly one simultaneous native WDA recording')
    p.add_argument('--in-app-picker',action='store_true',help='show the system broadcast picker scoped to this extension')
    p.add_argument('--start-broadcast',type=Path,metavar='VERIFIED_SHEET_PNG',
                   help='tap Start Broadcast once on the verified selected XR2 Frame Witness sheet')
    p.add_argument('--defer-control',action='store_true',help='open a fresh control connection after broadcast consent')
    p.add_argument('--operator-wait',type=operator_wait_seconds,default=90,help='seconds to wait for consent before acquisition (1–1800)')
    p.add_argument('--one-workshop-push',type=Path,help='one existing reference-guarded WDA stroke; needs --native')
    p.add_argument('--game-coast-seconds',type=int,choices=range(4,21),default=4,metavar='4..20',
                   help='bounded foreground-game observation after the optional push')
    p.add_argument('--ffprobe',default=shutil.which('ffprobe') or '/usr/local/bin/ffprobe')
    args=p.parse_args()
    if args.start_broadcast and not args.in_app_picker:
        p.error('--start-broadcast requires --in-app-picker')
    if args.defer_control and (not args.in_app_picker or args.rsd):
        p.error('--defer-control requires --in-app-picker and manages its own control connections')
    if args.one_workshop_push and (not args.native or not args.one_workshop_push.is_file()):
        p.error('guarded motion requires --native and a saved Workshop reference')
    os.umask(0o077)
    args.out=args.out.resolve()
    args.pause_file=args.pause_file or args.out.parent/'PAUSE'
    state=subprocess.check_output(['launchctl','print','system/com.trueskate.remotexpc-tunnel'],text=True)
    if 'state = running' not in state or args.pause_file.exists():
        raise RuntimeError('root rig tunnel is down or operator pause is set')
    with (Path.home()/'.trueskate-pico-collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        args.out.mkdir(parents=True,exist_ok=False)
        event=event_logger(args.out/'events.jsonl')
        if args.defer_control:
            from xr2_timed_paths.replaykit.deferred import deferred_capture
            deferred_capture(args,event,capture)
        else:
            with connection(args,args.out) as rsd:
                capture(args,rsd,event)
