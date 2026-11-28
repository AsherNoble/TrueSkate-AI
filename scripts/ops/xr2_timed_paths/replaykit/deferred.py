"""Acquire two short XR2 control connections around one independently retained broadcast."""
from concurrent.futures import ThreadPoolExecutor, wait
import json
from pathlib import Path
import subprocess
import sys
import time

from collect_timed_pico_capture import cleanup_step
from record_pico_kickflips import GAME, http
from xr2_timed_paths.run_comparison import connection
from xr2_touch_timeline.capture_utils import is_timeline_helper, wait_for_foreground, wda_session_id
from .live import launch_marker_picker, picker_session, wait_for_broadcast
from .start_broadcast import start_on_verified_sheet


def authenticated_start(folder, receiver, pause, deadline):
    start = wait_for_broadcast(folder, receiver, pause, deadline)
    return start, time.monotonic()+65


def sheet_shown(folder, session):
    shown = folder/'picker-shown.json'
    if not shown.exists():
        return False
    row = json.loads(shown.read_text())
    if row.get('schema') != 'xr2-picker-shown-v1' or row.get('session_id') != session:
        raise ValueError('picker-shown receipt belongs to a different control session')
    return True


def wait_for_sheet(folder, session, start_task, pause, deadline):
    while True:
        if pause.exists():
            raise RuntimeError('operator paused before picker handoff')
        if sheet_shown(folder,session):
            return True
        if start_task.done():
            start_task.result()
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(.1)


def show_picker(args, start_task, wait_deadline, event):
    phone = 'http://'+args.phone_ip+':8100'
    def foreground():
        return http(phone+'/wda/activeAppInfo',timeout=2)['value']['bundleId']
    if (http(phone+'/wda/locked',timeout=2)['value'] or foreground()!=GAME
            or http(phone+'/wda/video',timeout=2)['value'] is not None):
        raise RuntimeError('picker setup needs unlocked foreground True Skate and an idle recorder')
    session = wda_session_id(phone,http)
    base = phone+'/session/'+session
    nonce=launch_marker_picker(base,args.marker_helper,http)
    wait_for_foreground(foreground,args.marker_helper,timeout=4)
    with picker_session(args.out,session,args.marker_helper):
        event('waiting-for-operator-broadcast',consent_deadline_host_s=wait_deadline)
        start_on_verified_sheet(args,session,http,event,wait_deadline)
        if not wait_for_sheet(args.out,session,start_task,args.pause_file,min(wait_deadline,time.monotonic()+45)):
            if time.monotonic() >= wait_deadline:
                raise TimeoutError('no operator-started broadcast within the consent window')
            if http(phone+'/wda/locked',timeout=2)['value'] or foreground()!=args.marker_helper:
                raise RuntimeError('unconfirmed picker is no longer visible on the unlocked phone')
            event('waiting-on-visible-helper-picker')
    return session,nonce


def flush_receiver(receiver, deadline, pause):
    while receiver.poll() is None and time.monotonic() < deadline and not pause.exists():
        try:
            receiver.wait(timeout=max(.001,min(.5,deadline-time.monotonic())))
        except subprocess.TimeoutExpired:
            pass
    if receiver.poll()!=0 or pause.exists():
        raise RuntimeError('operator paused or source receiver did not finish within its original budget')


def deferred_capture(args, event, paired_capture):
    if args.rsd or not args.in_app_picker or not is_timeline_helper(args.marker_helper):
        raise ValueError('deferred control needs the signed helper picker and two newly opened XR2 connections')
    if args.pause_file.exists():
        raise RuntimeError('operator paused before starting the source receiver')
    folder = args.out
    picker_dir, capture_dir = folder/'picker-control', folder/'capture-control'
    picker_dir.mkdir()
    command = [sys.executable,str(Path(__file__).with_name('receive.py')),
               '--config',str(args.config),'--phone-ip',args.phone_ip,'--out',str(folder/'broadcast'),
               '--wait-seconds',str(args.operator_wait)]
    wait_deadline = time.monotonic()+args.operator_wait
    with (folder/'broadcast-receiver.log').open('x') as log, ThreadPoolExecutor(max_workers=1) as executor:
        receiver = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        start_task = executor.submit(authenticated_start,folder/'broadcast',receiver,args.pause_file,wait_deadline)
        try:
            picker_owner = None
            nonce = None
            with connection(args,picker_dir):
                if args.pause_file.exists():
                    raise RuntimeError('operator paused during picker setup')
                if not start_task.done():
                    picker_owner,nonce = show_picker(args,start_task,wait_deadline,event)
                else:
                    # A real start can arrive through Control Center before WDA is ready.
                    start_task.result()
            event('picker-control-released')
            start, source_deadline = start_task.result()
            event('broadcast-start-received')
            if picker_owner is not None:
                sheet_shown(folder,picker_owner)  # A late optional acknowledgement must also match its owner.
            if args.pause_file.exists() or receiver.poll() is not None or time.monotonic()>=source_deadline:
                raise RuntimeError('source ended or operator paused before opening capture control')
            capture_dir.mkdir()
            with connection(args,capture_dir) as rsd:
                if args.pause_file.exists() or receiver.poll() is not None or time.monotonic()>=source_deadline:
                    raise RuntimeError('source ended or operator paused while establishing fresh capture control')
                return paired_capture(args,rsd,event,active_broadcast=(receiver,start,source_deadline),picker_nonce=nonce)
        finally:
            try:
                # The authenticated receiver may have flushed START just before a
                # control failure, while its first-packet observer is still asleep.
                samples = folder/'broadcast'/'samples.jsonl'
                if not start_task.done() and samples.exists() and samples.stat().st_size:
                    wait((start_task,),timeout=.5)
                if start_task.done() and start_task.exception() is None:
                    _, source_deadline = start_task.result()
                    with cleanup_step('retain deferred source samples',event):
                        flush_receiver(receiver,source_deadline,args.pause_file)
            finally:
                if receiver.poll() is None:
                    receiver.terminate()
                    receiver.wait(timeout=5)
