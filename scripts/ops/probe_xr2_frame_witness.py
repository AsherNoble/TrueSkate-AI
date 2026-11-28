#!/usr/bin/env python3
"""One native helper/game/helper recording measuring screenshot acquisition on XR2. Zero contacts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from collect_timed_pico_capture import (finish_recording, load, recorder_deadline, save, service_for,
                                        start_recording)
from record_pico_kickflips import GAME, http
from xr2_timed_paths.frame_witness.capture import Witnesses, check_route
from xr2_timed_paths.frame_witness.instruments import InstrumentsWitnesses, compare
from xr2_timed_paths.game_witness import verify_game
from xr2_timed_paths.run_comparison import connection
from xr2_timed_paths.workshop_bookends import Bookends
from xr2_touch_timeline.capture_utils import event_logger


def probe(args, rsd, event):
    out = args.out
    phone = 'http://'+args.phone_ip+':8100'
    service = service_for(args, rsd)
    instruments = args.method == 'instruments'
    if not instruments:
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
        marks.prepare()
        start = time.monotonic()
        save(out/'start-intent.json',dict(monotonic_s=start,attachment_directory=args.attachment_directory))
        recording = start_recording(phone,60,event,'screenshot-width-probe')
        save(out/'recording.json',recording)
        with recorder_deadline(out,phone,start+45,event) as expired:
            shots = (InstrumentsWitnesses(args,rsd,recording['uuid'],marks.run) if instruments
                     else Witnesses(out,recording['uuid'],marks.run))
            for phase,bundle in (('opening',marks.helper),('game',GAME),('closing',marks.helper)):
                if expired.is_set() or args.pause_file.exists() or recording.get('recovered_start'):
                    raise RuntimeError('recording stopped or operator pause')
                if phase == 'game':
                    marks.opening()
                elif phase == 'closing':
                    marks.closing()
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
        return analyze(out,args.method)
    except ModuleNotFoundError as exc:
        if exc.name not in ('av','cv2'):
            raise
        return dict(status='captured; offline decoder required',method=args.method,
                    missing_module=exc.name,device_call_timing_ms=shots.timing(5000),contacts=0)


def analyze(out,method):
    try:
        verification = compare(out) if method=='instruments' else verify_game(out,5000)
        status = 'diagnostic only' if method=='instruments' else 'matched held-out game intervals'
    except ValueError as exc:
        verification = dict(reason=str(exc))
        status = 'unqualified'
    return dict(status=status,method=method,verification=verification,
                device_call_timing_ms=load(out/'screenshot-call-widths.json'),budget_us=5000,contacts=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--method',choices=('instruments','xctest'),default='instruments',
                   help='the developer service works with the existing WDA runner')
    p.add_argument('--analyze-only',action='store_true',help='verify saved native frames offline')
    p.add_argument('--phone-ip')
    p.add_argument('--rsd',nargs=2)
    p.add_argument('--tunnel-python')
    p.add_argument('--cleanup-python')
    p.add_argument('--attachment-directory',choices=('Attachments','tmp/Attachments'))
    p.add_argument('--runner',help='installed staged runner bundle to start only if WDA is idle')
    p.add_argument('--device-id-file',default='/usr/local/libexec/trueskate/xr2.udid')
    p.add_argument('--marker-helper')
    p.add_argument('--pause-file',type=Path)
    p.add_argument('--ffprobe',default=shutil.which('ffprobe') or '/usr/local/bin/ffprobe')
    args = p.parse_args()
    os.umask(0o077)
    args.out = args.out.resolve()
    if args.analyze_only:
        report = analyze(args.out,args.method)
        save(args.out/'witness-probe.json',report)
        print(json.dumps(report))
        return
    if not args.phone_ip or not args.tunnel_python or not args.marker_helper:
        p.error('capture requires --phone-ip, --tunnel-python and --marker-helper')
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
