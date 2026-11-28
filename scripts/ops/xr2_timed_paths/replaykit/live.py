"""Coordinate the independently timed source without extending the native recorder budget."""
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import time

from record_pico_kickflips import GAME, http
from xr2_touch_timeline.capture_utils import wait_for_foreground
from .start_broadcast import start_on_verified_sheet


def wait_for_broadcast(folder, receiver, pause, deadline):
    samples = folder/'samples.jsonl'
    while time.monotonic() < deadline:
        if pause.exists() or receiver.poll() is not None:
            raise RuntimeError('operator paused or local broadcast receiver ended')
        if samples.exists():
            with samples.open() as stream:
                first = stream.readline()
            if first.endswith('\n') and json.loads(first).get('kind') == 'start':
                return json.loads(first)
        time.sleep(.2)
    raise TimeoutError('no operator-started XR2 broadcast received')


@contextmanager
def picker_session(folder, session_id, helper):
    """Expose the capture-owned WDA session only while the operator can open the picker."""
    path = folder/'picker-session.json'
    with tempfile.NamedTemporaryFile(mode='w', dir=folder, prefix='.picker-session-') as private:
        json.dump(dict(schema='xr2-broadcast-picker-session-v1',session_id=session_id,helper=helper),private)
        private.flush()
        os.link(private.name,path)
        try:
            yield path
        finally:
            path.unlink(missing_ok=True)


def launch_marker_picker(base, helper, request):
    """Arm only this picker process for a later in-place marker start."""
    nonce=secrets.token_hex(24)
    request(base+'/wda/apps/terminate',{'bundleId':helper},timeout=4)
    request(base+'/wda/apps/launch',{'bundleId':helper,'shouldWaitForQuiescence':False,
            'arguments':['--picker-nonce',nonce,'--timeline-metal']},timeout=5)
    return nonce


@contextmanager
def stock_broadcast(args, phone, marks, event, session_id):
    folder = args.out/'broadcast'
    wait_seconds = getattr(args,'operator_wait',90)
    picker = getattr(args,'in_app_picker',False)
    command = [sys.executable, str(Path(__file__).with_name('receive.py')),
               '--config', str(args.replaykit_config), '--phone-ip', args.phone_ip, '--out', str(folder),
               '--wait-seconds', str(wait_seconds)]
    receiver = subprocess.Popen(command)
    try:
        if picker:
            marks.picker_nonce=launch_marker_picker(marks.base,marks.helper,http)
            wait_for_foreground(marks.foreground,marks.helper,timeout=4)
        with picker_session(args.out,session_id,marks.helper) if picker else nullcontext():
            deadline=time.monotonic()+wait_seconds
            event('waiting-for-operator-broadcast')
            if picker:
                start_on_verified_sheet(args,session_id,http,event,deadline)
            start = wait_for_broadcast(folder, receiver, args.pause_file, deadline)
            if getattr(args,'start_broadcast',None):
                event('broadcast-start-received',stream=start['stream'])
        if picker and marks.foreground() != GAME:
            marks.activate(GAME)
        deadline = time.monotonic()+8
        while http(phone+'/wda/activeAppInfo', timeout=2)['value']['bundleId'] != GAME:
            if args.pause_file.exists() or receiver.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('game did not resume after system broadcast consent')
            time.sleep(.2)
        yield receiver, start
        if receiver.wait(timeout=70) != 0:
            raise RuntimeError('broadcast receiver did not retain a complete source stream')
    finally:
        if receiver.poll() is None:
            receiver.terminate()
            receiver.wait(timeout=5)
        if picker and marks.foreground() == marks.helper:
            marks.activate(GAME)


def source_deadline(start, opening_log, run):
    # The repeated first packet includes the actual extension launch uptime.
    # A packet's arrival on the Mac could be seconds late during network consent.
    began = float(start['uptime'])
    rows = (json.loads(line) for line in opening_log.read_text().splitlines())
    bounds = [row['host_send_s'] + 60-(row['phone_send_s']-began)
              for row in rows if row['stage']=='opening' and row['run']==run and not row.get('timeout')
              and 0 < began <= row['phone_receive_s'] <= row['phone_send_s']]
    if not bounds or not all(math.isfinite(b) for b in bounds):
        raise ValueError('cannot bound remaining broadcast time from opening phone clock exchanges')
    return min(bounds) - .1
