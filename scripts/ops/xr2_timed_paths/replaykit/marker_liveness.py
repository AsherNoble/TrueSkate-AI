"""Require live changing helper pixels before starting a native recording or motion."""
import json
import math
import os
import time
import uuid

from .analyze import decode_cells


def opening_clock(folder, run, now):
    rows=[json.loads(line) for line in (folder/'phone-clock.jsonl').read_text().splitlines()]
    if not rows or any(r.get('stage')!='opening' or r.get('run')!=run for r in rows):
        raise ValueError('missing same-run opening clock exchanges')
    good=[r for r in rows if not r.get('timeout')]
    if not good:
        raise ValueError('opening phone clock did not reply')
    r=good[-1]
    h1,d2,d3,h4=(r[k] for k in ('host_send_s','phone_receive_s','phone_send_s','host_receive_s'))
    if not all(math.isfinite(t) for t in (h1,d2,d3,h4)) or not (0<h1<=h4<=now and 0<d2<=d3):
        raise ValueError('invalid final opening clock reply')
    return r


def wait_for_live_markers(folder, run, receiver, pause_file, deadline):
    """Observe four consecutive advancing codes in new packets, bounded to three seconds."""
    entered=time.monotonic()
    if not math.isfinite(deadline):
        raise ValueError('finite marker sampling deadline required')
    until=min(entered+3,deadline)
    def check():
        if pause_file.exists() or receiver.poll() is not None:
            raise RuntimeError('operator paused or broadcast receiver ended before changing helper markers')
        if time.monotonic()>=until:
            raise TimeoutError('no fresh sequence of changing helper markers before recording deadline')
    check()
    clock=opening_clock(folder,run,entered)
    path=folder/'broadcast'/'samples.jsonl'
    with path.open('rb') as stream:
        # The receiver has already authenticated the key, peer and stream. Mark the exact
        # file boundary before scanning, so an old prefix can never satisfy the gate.
        boundary=os.fstat(stream.fileno()).st_size
        start=json.loads(stream.readline())
        if (start.get('kind')!='start' or start.get('schema')!='xr2-replaykit-pts-v1'
                or start.get('sequence')!=0 or not 0<start['uptime']<=clock['phone_receive_s']):
            raise ValueError('missing authenticated broadcast start before opening clock')
        uid=str(uuid.UUID(start['stream']))
        last_seq=0
        pending=b''
        begun_at=stream.tell()
        streak=[]
        while True:
            check()
            chunk=stream.read(65536)
            if not chunk:
                time.sleep(max(0,min(.02,until-time.monotonic())))
                continue
            lines=(pending+chunk).split(b'\n')
            pending=lines.pop()
            if len(pending)>2048:
                raise ValueError('oversized ReplayKit packet')
            for line in lines:
                new=begun_at>=boundary
                begun_at+=len(line)+1
                row=json.loads(line)
                seq=row['sequence']
                if row.get('stream')!=start['stream'] or type(seq)!=int or seq<=last_seq:
                    raise ValueError('mixed or reordered ReplayKit packet during marker check')
                if row.get('kind')!='video':
                    raise RuntimeError('broadcast ended, paused or yielded unsupported samples during marker check')
                contiguous=seq==last_seq+1
                last_seq=seq
                if not new:
                    continue
                f=row.get('flags')
                if (type(row.get('pts'))!=int or type(row.get('epoch'))!=int
                        or type(row.get('scale'))!=int or row['scale']<=0
                        or type(f)!=int or not f&1 or f&28):
                    raise ValueError('invalid new source CMTime during marker check')
                cb=float(row['callback_uptime_s'])
                pts=row['pts']/row['scale']
                if not math.isfinite(cb+pts):
                    raise ValueError('invalid source clock during marker check')
                # Mac send precedes phone receive. Transport delay makes this an early
                # bound on a callback's host time. A buffered pre-gate callback fails.
                earliest=clock['host_send_s']+(cb-clock['phone_receive_s'])
                code,_=decode_cells(row['cells'])
                if (cb<=clock['phone_send_s'] or earliest<entered
                        or earliest>time.monotonic()+.005 or code is None):
                    streak=[]
                    continue
                if streak:
                    prior=streak[-1]
                    if (not contiguous or row['epoch']!=prior['epoch'] or not 0<pts-prior['pts_s']<=.025
                            or cb<=prior['callback_uptime_s'] or code!=prior['code']+1):
                        streak=[]
                streak.append(dict(sequence=seq,code=code,epoch=row['epoch'],pts_s=pts,callback_uptime_s=cb))
            # Consume all records already available before accepting. A terminal packet
            # in the same receive batch invalidates an earlier streak.
            if len(streak)>=4 and not pending and stream.tell()==os.fstat(stream.fileno()).st_size:
                check()
                return dict(schema='xr2-replaykit-live-markers-v1',run=run,stream=uid,
                    opening_clock_seq=clock['seq'],gate_host_s=entered,verified_host_s=time.monotonic(),
                    marker_samples=streak[-4:])
