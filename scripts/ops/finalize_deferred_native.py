#!/usr/bin/env python3
"""Finalize only an exact, already stopped, durably acquired XR2 recording.

The existing secure tunnel/file transfer and strict native decode run while
the next physical owner may record. Exact deletion is serialized with
recorder startup and waits for WDA to report idle. No motion, recorder stop,
WDA launch, firmware operation or campaign ledger mutation is authorized here.
"""
import argparse
from contextlib import contextmanager
import fcntl
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
import uuid


SCHEMA='pico-timed-native-finalization-v1'
RAW='raw-acquisition.json'
FINAL='native-finalization.json'
EVENTS='native-finalize-events.jsonl'
DEVICE_ID_FILE='/usr/local/libexec/trueskate/xr2.udid'


def canonical(value):
    return str(uuid.UUID(value)).upper()


def require_tunnel():
    result=subprocess.run(['launchctl','print','system/com.trueskate.remotexpc-tunnel'],
                          check=True,text=True,capture_output=True)
    if 'state = running' not in result.stdout:
        raise RuntimeError('root recording tunnel daemon is not running')


def settings(folder,config):
    directory=config.get('attachment_directory')
    if directory not in ('Attachments','tmp/Attachments'):
        raise ValueError('deferred export requires the exact selected attachment directory')
    if any(not isinstance(config.get(k),str) or not config[k] for k in ('phone_ip','tunnel_python','rig_owner')):
        raise ValueError('deferred export requires explicit registered phone, Python and rig owner')
    rsd=config.get('rsd')
    if not isinstance(rsd,(tuple,list)) or len(rsd)!=2 or not all(isinstance(x,str) and x for x in rsd):
        raise ValueError('deferred export requires the explicit shared, parent-owned RSD endpoint')
    wait=float(config.get('cleanup_wait_seconds',120))
    if not math.isfinite(wait) or not 1<=wait<=180:
        raise ValueError('bounded idle cleanup wait required (1–180 s)')
    return SimpleNamespace(out=Path(folder),phone_ip=config['phone_ip'],tunnel_python=config['tunnel_python'],
       cleanup_python=config.get('cleanup_python'),rsd=rsd,attachment_directory=directory,
       device_id_file=config.get('device_id_file') or DEVICE_ID_FILE,rig_owner=config['rig_owner'],
       ffprobe=config.get('ffprobe') or shutil.which('ffprobe') or '/usr/local/bin/ffprobe',cleanup_wait_seconds=wait,
       runner=None)


@contextmanager
def idle_cleanup(folder,phone,uid,wait_seconds,*,known_ready=lambda:True,request=None,lock_factory=None,monotonic=time.monotonic,sleep=time.sleep):
    """Hold the same attachment transition lock across idle check and delete.

    If the next physical recording is active, release the lock and keep the
    existing attachment. An ambiguous status cannot authorize cleanup.
    """
    if request is None:
        from record_pico_kickflips import http
        request=http
    if lock_factory is None:
        from collect_timed_pico_capture import attachment_transition_lock
        lock_factory=attachment_transition_lock
    deadline=monotonic()+wait_seconds
    while monotonic()<deadline:
        with lock_factory(folder):
            if monotonic()>=deadline:
                raise TimeoutError('attachment transition lock exceeded bounded deferred cleanup wait')
            active=request(phone+'/wda/video',timeout=min(3.,max(.1,deadline-monotonic())))['value']
            if active is None:
                # A newer stopped UUID is not an unrelated orphan merely
                # because the collector has not completed its anchors yet.
                # Release the lock until its durable raw receipt exists.
                if known_ready():
                    yield
                    return
            elif not isinstance(active,dict) or not active.get('uuid'):
                raise ValueError('cannot identify active recorder while awaiting deferred exact cleanup')
            elif canonical(active['uuid'])==uid:
                raise ValueError('deferred recording UUID is unexpectedly still active; never stop it from export worker')
            # Never stop, delete, or otherwise work on the other active UUID.
        sleep(min(1.,max(0.,deadline-monotonic())))
    raise TimeoutError('recorder did not become idle before bounded deferred cleanup')


def check_raw(folder,raw,args):
    from collect_timed_pico_capture import load
    uid=canonical(raw['recording_uuid'])
    names=raw['stopped_attachments']
    if (raw.get('schema')!='pico-timed-raw-acquisition-v1' or raw.get('status')!='raw-acquired' or raw['recording_uuid']!=uid
            or raw['attachment_directory']!=args.attachment_directory or raw['rig_owner']!=args.rig_owner
            or raw['capture'].get('status')!='captured' or 'video' in raw['capture']
            or not isinstance(names,list) or not 1<=len(names)<=2 or len(set(names))!=len(names)
            or uid not in names or any(canonical(n)!=n for n in names)):
        raise ValueError('deferred export identity, owner, directory or bounded stopped attachment receipt differs')
    plan=load(folder/'plan.json')
    minimum=float(raw['minimum_seconds'])
    if not math.isfinite(minimum) or not 0<minimum<=180 or minimum!=plan['duration_ms']/1000:
        raise ValueError('deferred export minimum duration differs from exact acquisition plan')
    stop=load(folder/'stop.json')
    if canonical(load(folder/'recording.json')['uuid'])!=uid or canonical(stop['uuid'])!=uid or stop.get('confirmed') is not True:
        raise ValueError('deferred export does not own exact stopped recording')
    return uid,minimum


def known_other_receipt(folder,raw,remaining,*,validate):
    """Bind any single non-owned stopped UUID to an exact sibling raw receipt.

    Return False only while the known successor may still be publishing its
    raw receipt. Never permit cleanup or start on that provisional result.
    """
    from collect_timed_pico_capture import file_hash,load
    folder=Path(folder).resolve();own=raw['recording_uuid']
    other=set(map(canonical,remaining))-{own}
    if len(other)>1 or len(set(map(canonical,remaining)))!=len(remaining):
        raise ValueError('deferred cleanup sees excess or duplicated attachment UUIDs')
    if not other:return True
    target,=other
    prior=raw.get('previous_raw')
    if prior and target==prior['recording_uuid']:
        sibling=folder.parent/prior['folder']
        if not (sibling/RAW).is_file() or file_hash(sibling/RAW)!=prior['sha256']:
            raise ValueError('deferred cleanup predecessor receipt changed')
        candidate=validate(sibling)
        return (candidate['recording_uuid']==target and candidate['rig_owner']==raw['rig_owner']
                and candidate['attachment_directory']==raw['attachment_directory'])
    expected=dict(folder=folder.name,recording_uuid=own,sha256=file_hash(folder/RAW))
    matches=[]
    for path in folder.parent.glob('*/'+RAW):
        if path.parent==folder:continue
        candidate=load(path)
        if candidate.get('recording_uuid')!=target:continue
        if (candidate.get('previous_raw')!=expected or candidate.get('rig_owner')!=raw['rig_owner']
                or candidate.get('attachment_directory')!=raw['attachment_directory']):
            raise ValueError('deferred cleanup residual UUID lacks exact linked successor receipt')
        matches.append(path.parent)
    if len(matches)>1:raise ValueError('duplicate successor raw recording UUID')
    if not matches:return False
    candidate=validate(matches[0])
    return candidate.get('recording_uuid')==target and candidate.get('previous_raw')==expected


def finalized_material(folder,raw,raw_hash,uid,minimum):
    """Bind exact strict decoder/cleanup output before capture.json is published."""
    from collect_timed_pico_capture import file_hash,load,validate_duration,validate_raw_acquisition
    exp=load(folder/'export.json');movie=folder/'native.mp4'
    if (exp['uuid']!=uid or type(exp['bytes']) is not int or exp['bytes']<=0
            or movie.stat().st_size!=exp['bytes'] or file_hash(movie)!=exp['sha256']):
        raise ValueError('deferred native export does not reproduce exact saved backup')
    timeline=load(folder/'native-clock.json');pts=load(folder/'native_pts.json')
    ticks=timeline['pts'];scale=Fraction(timeline['time_base'])
    if (scale<=0 or len(ticks)<2 or any(type(t) is not int for t in ticks)
            or any(a>=b for a,b in zip(ticks,ticks[1:])) or pts!=[float(t*scale) for t in ticks]
            or any(type(timeline[k]) is not int or timeline[k]<=0 for k in ('width','height'))):
        raise ValueError('deferred native rational PTS or dimensions differ from strict decoder receipt')
    codec=raw['capture'].get('native_codec')
    if codec and timeline.get('codec_name')!=codec:
        raise ValueError('deferred native codec differs from acquired request')
    video=validate_duration(pts,minimum)
    intent=load(folder/'cleanup-intent.json');cleanup=load(folder/'cleanup.json')
    remaining={canonical(r) for r in cleanup['remaining_uuids']}
    if (intent!=dict(uuid=uid,directory=raw['attachment_directory'],sha256=exp['sha256'])
            or cleanup.get('locations')!=[raw['attachment_directory']]
            or uid in remaining or len(remaining)>1 or len(remaining)!=len(cleanup['remaining_uuids'])
            or (cleanup.get('asked')!=1 and cleanup.get('already_absent_after_exact_request') is not True)):
        raise ValueError('deferred native exact cleanup did not reproduce verified saved recording')
    if not known_other_receipt(folder,raw,cleanup['remaining_uuids'],validate=validate_raw_acquisition):
        raise ValueError('deferred native cleanup residual lacks durable linked raw receipt')
    events=[json.loads(line) for line in (folder/EVENTS).read_text().splitlines()]
    verified=[r for r in events if r.get('event')=='verified-export']
    if not verified or any(canonical(r['uuid'])!=uid or r['frames']!=len(pts) for r in verified):
        raise ValueError('missing exact deferred export event')
    material=dict(schema=SCHEMA,recording_uuid=uid,raw_acquisition_sha256=raw_hash,
                  evidence={name:file_hash(folder/name) for name in ('export.json','native-clock.json','native_pts.json',
                                                                    'cleanup-intent.json','cleanup.json',EVENTS)},
                  capture=dict(raw['capture'],video=video))
    return material


def verify_deferred_finalization(folder):
    """Read-only final evidence revalidation for the ordinary campaign assembler."""
    from collect_timed_pico_capture import file_hash,load,validate_raw_acquisition
    folder=Path(folder).resolve()
    raw=validate_raw_acquisition(folder)
    uid=canonical(raw['recording_uuid']);minimum=float(raw['minimum_seconds'])
    material=finalized_material(folder,raw,file_hash(folder/RAW),uid,minimum)
    if load(folder/FINAL)!=material or load(folder/'capture.json')!=material['capture']:
        raise ValueError('stored deferred finalization or capture bytes changed')
    return material


def finalize(folder,config,*,validate=None,connect=None,exporter=None,service_factory=None,tunnel_check=require_tunnel,guard=idle_cleanup):
    """Worker-side exact idempotent finalization; never alters campaign ledger."""
    from collect_timed_pico_capture import file_hash,load,save
    from xr2_touch_timeline.capture_utils import event_logger
    if validate is None:
        from collect_timed_pico_capture import validate_raw_acquisition
        validate=validate_raw_acquisition
    if connect is None:
        from xr2_timed_paths.run_comparison import connection
        connect=connection
    if exporter is None:
        from collect_timed_pico_capture import export_stopped_recording
        exporter=export_stopped_recording
    if service_factory is None:
        from collect_timed_pico_capture import service_for
        service_factory=service_for
    folder=Path(folder).resolve();args=settings(folder,config)
    if not folder.is_dir():raise ValueError('deferred worker requires existing acquired folder')
    with (folder/'native-finalization.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raw=validate(folder);raw_hash=file_hash(folder/RAW)
        uid,minimum=check_raw(folder,raw,args)
        final=folder/FINAL;capture=folder/'capture.json'
        if final.exists():
            # Recovery after interruption between the two atomic publications
            # needs no new phone connection or removal operation.
            material=finalized_material(folder,raw,raw_hash,uid,minimum)
            if load(final)!=material:raise ValueError('stored deferred finalization evidence changed')
        else:
            if capture.exists():raise ValueError('ordinary capture exists without bound deferred native finalization')
            tunnel_check()
            session=folder/f'native-finalize-connection-{time.time_ns()}'
            session.mkdir()
            event=event_logger(folder/EVENTS)
            with connect(args,session,require_wda=False) as rsd:
                raw_service=service_factory(args,rsd)
                before_cleanup=[]
                def service(script,*values):
                    # The guard's exact successful listing is still under
                    # the shared transition lock. Reuse it once as the
                    # unchanged export helper's pre-cleanup listing.
                    if script=='delete_phone_recordings.py' and not values and before_cleanup:
                        return before_cleanup.pop()
                    return raw_service(script,*values)
                phone='http://'+args.phone_ip+':8100'
                def known_ready():
                    listing=raw_service('delete_phone_recordings.py')
                    if listing.get('locations')!=[args.attachment_directory]:
                        raise ValueError('deferred cleanup listing differs from selected attachment directory')
                    ready=known_other_receipt(folder,raw,listing['remaining_uuids'],validate=validate)
                    if ready:before_cleanup[:]=[listing]
                    return ready
                def cleanup_guard():
                    # Called only after secure transfer, full strict decode,
                    # and native timeline publication. Flush the actual saved
                    # backup before the existing exact removal is authorized.
                    with (folder/'native.mp4').open('rb') as backup:os.fsync(backup.fileno())
                    return guard(folder,phone,uid,args.cleanup_wait_seconds,known_ready=known_ready)
                result=exporter(folder,service,args.ffprobe,minimum,event,args.attachment_directory,
                                cleanup_guard=cleanup_guard)
            if file_hash(folder/RAW)!=raw_hash or validate(folder)!=raw:
                raise ValueError('raw physical acquisition changed during deferred native finalization')
            material=finalized_material(folder,raw,raw_hash,uid,minimum)
            if material['capture']['video']!=result:
                raise ValueError('deferred native result differs from exact strict decode')
            save(final,material)
        if capture.exists():
            if load(capture)!=material['capture']:
                raise ValueError('published deferred capture changed')
        else:save(capture,material['capture'])
        return material['capture']


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True,help='private exact registered XR2 connection/owner options')
    a=p.parse_args(argv);os.umask(0o077)
    result=finalize(a.folder,json.loads(a.config.read_text()))
    print(json.dumps(result))


if __name__=='__main__':main()
