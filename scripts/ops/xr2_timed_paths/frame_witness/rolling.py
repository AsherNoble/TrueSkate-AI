"""Record genuine game motion across foreground re-entry and independently observed display swaps."""
import json
import math
import time
from uuid import UUID

from record_pico_kickflips import GAME
from ..replaykit.game_coast import record_coast
from .dvt_transition import save_ready


def capture(args, phone, rsd, marks, recording, expires, expired, event, push):
    if not args.one_workshop_push or recording.get('recovered_start'):
        raise RuntimeError('rolling re-entry needs a verified Workshop reference and unambiguous native start')
    control=args.out/'capture-control'
    control.mkdir(mode=0o700,exist_ok=True)
    endpoint=control/'observer-rsd.json'
    uid=UUID(recording['uuid'])
    save_ready(endpoint,dict(address=rsd[0],port=int(rsd[1]),recording_uuid=str(uid)))
    try:
        deadline=min(time.monotonic()+12,expires-23)
        ready=control/'observer-ready.json'
        while not ready.exists():
            if expired.is_set() or args.pause_file.exists() or time.monotonic()>=deadline:
                raise RuntimeError('display observer did not become ready before the rolling re-entry budget')
            time.sleep(.05)
        receipt=json.loads(ready.read_text())
        now=time.monotonic()
        began=receipt['trace_started_host_s']
        if (UUID(receipt['recording_uuid'])!=uid or not math.isfinite(began)
                or not now-12<=began<=now or now>=deadline or marks.foreground()!=GAME
                or args.pause_file.exists() or expired.is_set()):
            raise RuntimeError('rolling re-entry lost scene, clock, recorder, observer or pause precondition')
        event('pre-switch-push-begin')
        push(args,phone,recording,expires,expired,event)
        event('pre-switch-push-acknowledged')
        marks.prepare()
        event('opening-helper-ready')
        if expired.is_set() or args.pause_file.exists():
            raise RuntimeError('operator paused before rolling game re-entry')
        event('game-reentry-begin')
        marks.opening()
        event('game-reentry-foreground')
        if getattr(args,'coast_pushes',False):
            from probe_xr2_frame_witness import coast_push
            record_coast(args,phone,marks,recording,None,expires,
                         coast_push=lambda ordinal,deadline,check:coast_push(args,phone,recording,expired,ordinal,deadline,check=check))
        else:
            record_coast(args,phone,marks,recording,None,expires)
        event('game-reentry-coast-complete')
        marks.closing()
        if expired.is_set():
            raise RuntimeError('native recording expired before closing marker')
    finally:
        endpoint.unlink(missing_ok=True)
