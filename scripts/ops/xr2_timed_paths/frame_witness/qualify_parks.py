"""Run one bounded rolling-reentry display diagnostic for each remaining selected park.

The operator supplies an exclusive rig booking, manually seeded selector state,
and previously identified settled screenshots. No data collection, Pico
gestures, firmware changes or automatic retry are performed.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
import time

import probe_xr2_frame_witness as motion_probe
from collect_pico_gestures import verify_gameplay, verify_workshop
from collect_timed_pico_capture import board_probe, file_hash, save, settled_gameplay_receipt, short_reset_press
from fixed_scene_selector import LEASE, Selector, qualified_profile
from trueskate_ai.collection.skateboards import PARKS
from xr2_timed_paths.run_comparison import connection
from xr2_touch_timeline.capture_utils import event_logger
from .cadence import qualify_diagnostic

PARKS_TO_QUALIFY=PARKS[1:]
OBSERVER=Path(__file__).with_name('dvt_transition.py')


def read_references(path, parks):
    data=json.loads(path.read_text())
    if any(park not in PARKS_TO_QUALIFY for park in parks) or len(set(parks))!=len(parks) or not parks:
        raise ValueError('choose distinct parks from the four remaining selected parks')
    result={}
    for park in parks:
        row=data[park]
        name=row['park_reference'] if isinstance(row,dict) else row
        file=(path.parent/name).resolve()
        if not file.is_file():
            raise ValueError('missing independently identified park reference: '+park)
        result[park]=file
    return result


def select_start(selector, park, reference):
    """One guarded short reset, optional fixed reload and four extra short presses."""
    if park not in PARKS_TO_QUALIFY:
        raise ValueError('unknown park for fixed cadence diagnostic')
    if selector.current()['park']!=park:
        selected=selector.select('park',park)
    else:
        selected=selector.verify_game('park',park)
    idle={"allow_idle_navigation":True}  # known fixed park; subsequent push preflight protects every segment
    def checked(label, *, guard=False):
        receipt=selector.shot(label)
        receipt,_=settled_gameplay_receipt(selector,label,receipt,
            allow_hub_dismissal=False,verify=lambda p:verify_gameplay(p,**idle),
            allow_transient=not guard)
        if receipt is None:
            return None
        path=selector.out.parent/receipt['path']
        try:
            proof=verify_workshop(path,reference,closed_door=False,**idle)
        except ValueError:
            return None
        return dict(proof,park=park)
    def short_reset(label,*,strict=False):
        # A fresh known game screenshot is mandatory before each press.
        guard=selector.shot(label+'-before-reset')
        verify_gameplay(selector.out.parent/guard['path'],**idle)
        short_reset_press(selector)
        for _ in range(6):
            selector.sleep(.5)
            proof=checked(label+'-after-reset',guard=strict)
            if proof is not None:
                return proof
        return None
    proof=checked('diagnostic-start',guard=True)
    if proof is None:
        proof=short_reset('diagnostic-start')
    detour=None
    if proof is None:
        # Same-park selection/reset can retain a moved board if no session
        # marker exists. Reload by the same qualified alternate route as the
        # collector, never by changing the target reference or retrying motion.
        guard=selector.shot('diagnostic-before-park-detour')
        verify_gameplay(selector.out.parent/guard['path'],**idle)
        alternate=PARKS[0] if park==PARKS[1] else PARKS[1]
        detour=selector.select('park',alternate)
        verify_gameplay(selector.out.parent/detour['gameplay']['path'],**idle)
        selected=selector.select('park',park)
        proof=checked('diagnostic-start-after-detour',guard=True)
        for _ in range(5):
            if proof is not None:
                break
            selector.sleep(.5)
            proof=checked('diagnostic-start-after-detour')
        # Unmarked parks can cycle among several stock reset locations.
        # Never send these extra presses during an active recording.
        for i in range(4):
            if proof is not None:
                break
            proof=short_reset(f'diagnostic-detour-cycle-{i+1}',strict=True)
    if proof is None:
        raise ValueError('fixed park start failed independent scenery check after one alternate park detour: '+park)
    return dict(selection=selected,scene=proof,**({'park_detour':detour} if detour is not None else {}))


def observe_and_probe(args,rsd,event):
    """Existing recorder owns export and cleanup; one passive observer per recording."""
    cmd=[args.tunnel_python,str(OBSERVER),str(args.out),'--device-id-file',
         str(args.device_id_file),'--game-first','--capture-seconds','44']
    with (args.out/'observer.log').open('x') as log:
        child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        try:
            result=motion_probe.probe(args,rsd,event)
            code=child.wait(timeout=30)
            if code:
                raise RuntimeError(f'owned display observer failed ({code})')
            return result
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=3)


def run(args):
    references=read_references(args.references,args.parks)
    qualified_profile(args.selector_profile,args.selector_qualification)
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    deadline=time.monotonic()+args.minutes*60
    pause=args.pause_file or root/'PAUSE'
    def guard():
        if LEASE.read_text().strip()!=args.rig_owner or pause.exists() or time.monotonic()>=deadline:
            raise RuntimeError('exclusive diagnostic reservation lost, paused or expired')
    guard()
    state=subprocess.check_output(['launchctl','print','system/com.trueskate.remotexpc-tunnel'],text=True)
    if 'state = running' not in state:
        raise RuntimeError('root recorder tunnel is not running')
    result={}
    errors={}
    # Same lock as the bounded native collector; no other rig owner can capture.
    with (Path.home()/'.trueskate-pico-collection.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for park,reference in references.items():
            guard()
            folder=root/f'park-{PARKS.index(park):02d}'
            folder.mkdir(mode=0o700)
            row=SimpleNamespace(**vars(args))
            row.out=folder
            row.method='rolling-reentry'
            row.park=park
            row.one_workshop_push=reference
            row.pause_file=pause
            event=event_logger(folder/'events.jsonl')
            try:
                with connection(row,folder) as rsd:
                    board_probe(row,'menu-preflight')
                    selector=Selector('http://'+row.phone_ip+':8100',row.selector_profile,
                        folder/'scene-selection',guard,state=row.selector_state)
                    save(folder/'diagnostic-selection.json',select_start(selector,park,reference))
                    guard()
                    if deadline-time.monotonic()<65:
                        raise RuntimeError('insufficient reservation time to start a new diagnostic')
                    report=observe_and_probe(row,rsd,event)
                    save(folder/'witness-probe.json',report)
                    board_probe(row,'menu-postflight')
                # The same independent qualifier used by the training collector.
                qualification=qualify_diagnostic(folder,park=park,reference=reference,
                                                  cache_dir=args.qualification_cache)
                result[park]=dict(park_reference=str(reference),display_cadence_qualification=str(folder))
                save(folder/'qualification.json',qualification)
                save(root/'park-inputs.json',result)
            except Exception as exc:
                # Fail closed rather than repeatedly starting the recorder.
                errors[park]=str(exc)
                save(root/'diagnostic-status.json',dict(passed=list(result),errors=errors,complete=False))
                raise
    save(root/'diagnostic-status.json',dict(passed=list(result),errors=errors,complete=True))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('references','out','selector-profile','selector-qualification','selector-state'):
        p.add_argument('--'+field,type=Path,required=True)
    for field in ('phone-ip','tunnel-python','marker-helper','port','rig-owner'):
        p.add_argument('--'+field,required=True)
    p.add_argument('--parks',nargs='+',choices=PARKS_TO_QUALIFY,default=PARKS_TO_QUALIFY)
    p.add_argument('--cleanup-python')
    p.add_argument('--attachment-directory',choices=('Attachments','tmp/Attachments'),required=True)
    p.add_argument('--rsd',nargs=2)
    p.add_argument('--runner')
    p.add_argument('--device-id-file',default='/usr/local/libexec/trueskate/xr2.udid')
    p.add_argument('--ffprobe',default=shutil.which('ffprobe') or '/usr/local/bin/ffprobe')
    p.add_argument('--pause-file',type=Path)
    p.add_argument('--game-coast-seconds',type=int,choices=range(4,13),default=8)
    p.add_argument('--qualification-cache',type=Path)
    p.add_argument('--absolute-display-phase',action='store_true',help='explicit new held-swap phase for moving diagnostics')
    p.add_argument('--bt709-screenshots',action='store_true',help='compare tagged sRGB screenshots with full-range BT.709 diagnostic video')
    p.add_argument('--coast-pushes',action='store_true',help='two extra protected unlabelled pushes during a 12-second coast')
    p.add_argument('--minutes',type=int,choices=range(5,61),default=30)
    p.add_argument('--check-only',action='store_true',help='verify input paths and selector proof only')
    args=p.parse_args()
    if args.bt709_screenshots and not args.absolute_display_phase:
        p.error('BT.709 screenshot comparison requires explicit absolute display phase')
    if args.coast_pushes and (args.game_coast_seconds!=12 or not args.absolute_display_phase):
        p.error('coast pushes require 12 seconds and absolute display phase')
    os.umask(0o077)
    args.out=args.out.resolve()
    if args.check_only:
        refs=read_references(args.references,args.parks)
        qualified_profile(args.selector_profile,args.selector_qualification)
        print(json.dumps({k:file_hash(v) for k,v in refs.items()},indent=2))
    else:
        print(json.dumps(run(args),indent=2))


if __name__=='__main__':
    main()
