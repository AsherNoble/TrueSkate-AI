"""Capture-owned passive display trace and one unlabelled rolling re-entry."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from uuid import UUID

from record_pico_kickflips import GAME
from .dvt_transition import save_ready


@contextmanager
def observer(args, rsd, event):
    from collect_timed_pico_capture import cleanup_step
    control=args.out/'capture-control'
    control.mkdir(mode=0o700,exist_ok=True)
    endpoint=control/'observer-rsd.json'
    save_ready(endpoint,dict(address=rsd[0],port=int(rsd[1])))
    cmd=[args.tunnel_python,str(Path(__file__).with_name('dvt_transition.py')),str(args.out),
         '--device-id-file',str(args.device_id_file),'--game-first','--capture-seconds','59']
    try:
        with (control/'observer.log').open('x') as log:
            child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            try:
                yield child
            finally:
                endpoint.unlink(missing_ok=True)
                with cleanup_step('display observer',event):
                    # The observer may still be waiting for a never-created native UUID.
                    if child.poll() is None and not (args.out/'recording.json').exists():
                        child.terminate()
                    try:
                        status=child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=3)
                        raise RuntimeError('owned display observer did not finish its bounded trace')
                    event('display-observer-closed',returncode=status)
                    if status:
                        raise RuntimeError(f'owned display observer failed ({status})')
    finally:
        endpoint.unlink(missing_ok=True)


def prepare_reentry(args, phone, marks, recording, child, latest_dispatch, stop_deadline, expired, event):
    from probe_xr2_frame_witness import push_once
    uid=UUID(recording['uuid'])
    ready=args.out/'capture-control'/'observer-ready.json'
    limit=min(latest_dispatch-3.,time.monotonic()+10.)
    def guard():
        if (expired.is_set() or args.pause_file.exists() or child.poll() is not None
                or time.monotonic()>=limit or recording.get('recovered_start')):
            raise RuntimeError('display observer, pause or native time budget prevents stock prelude')
    while not ready.is_file():
        guard()
        time.sleep(.04)
    guard()
    receipt=json.loads(ready.read_text())
    now=time.monotonic()
    began=receipt['trace_started_host_s']
    if (UUID(receipt['recording_uuid'])!=uid or not math.isfinite(began) or
            not now-12<=began<=now or marks.foreground()!=GAME):
        raise RuntimeError('stock cadence prelude lost observer identity or game foreground')
    folder=args.out/'cadence-prelude'
    folder.mkdir(mode=0o700)
    options=SimpleNamespace(out=folder,one_workshop_push=args.park_reference,pause_file=args.pause_file)
    event('pre-switch-push-begin',recording_uuid=str(uid))
    # The stock guard retains its own dispatch-scene event and image after re-entry.
    push_once(options,phone,recording,min(stop_deadline,limit+10),expired,
              lambda kind,**fields:event('prelude-'+kind,**fields))
    event('pre-switch-push-acknowledged',recording_uuid=str(uid))
    guard()
    marks.prepare()
    event('opening-helper-ready',recording_uuid=str(uid))
