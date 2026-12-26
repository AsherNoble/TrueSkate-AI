#!/usr/bin/env python3
"""Persistent bounded offline proof/pack worker, independent of phone/RSD lifetime.

Only the exact named, quota-reserved, fully finalized host recording is
eligible. Never operates a phone, tunnel, firmware, selector, or campaign
ledger. The physical owner consumes the ordinary proof/registration receipt.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import threading
import time

from collect_timed_pico_capture import file_hash,load,save


PENDING='awaiting ordered independent admission'
MAX_BACKLOG=24


def manifest_rows(manifest):
    rows=load(manifest)['recordings'];result={r['id']:r for r in rows}
    if not rows or len(result)!=len(rows) or any(not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',rid) for rid in result):
        raise ValueError('invalid finite label-worker recording identities')
    return result


def proof_status(folder,*,pack_pending):
    clock=folder/'clock-evidence.json';labels=folder/'labels.json';marker=folder/'worker-registration.json'
    if not clock.is_file():
        if (folder/'admission.json').exists() or marker.exists():
            raise ValueError('registered recording lacks independent clock proof')
        return 'publish'
    proof=load(clock)
    if proof.get('status')=='withheld':
        if labels.exists() or marker.exists() or (folder/'admission.json').exists():
            raise ValueError('withheld independent clock conflicts with admitted evidence')
        return None
    if proof.get('status')!='passed' or not labels.is_file():
        raise ValueError('positive independent clock lacks exact label evidence')
    return 'pack' if pack_pending and not marker.is_file() else None


def max_reserved_clips(entry):
    """Largest per-recording clip cap: 20 per 42 s of plan (scaled for 2-/3-minute profiles)."""
    from run_timed_pico_campaign import continuous_profile,scaled_cap
    try:
        profile=continuous_profile(load(Path(entry['plan'])))
    except (KeyError,OSError,ValueError):
        profile=None
    return scaled_cap(20,profile)


def choose_work(manifest,root,rows,identity,backlog,*,pack_pending):
    """Choose only presently reserved complete native captures, in ledger order."""
    if file_hash(manifest)!=identity:raise ValueError('offline label worker manifest changed')
    path=root/'campaign.json'
    if not path.is_file():return None
    state=load(path)
    if state.get('manifest_sha256')!=identity:
        raise ValueError('offline label worker ledger belongs to another manifest')
    pending=state.get('pending_exports',[])
    ids=[r['id'] for r in pending]
    if (len(ids)>backlog or len(ids)!=len(set(ids)) or not set(ids)<=set(rows)):
        raise ValueError('offline label queue exceeds bounded named reservations')
    for reservation in pending:
        rid=reservation['id'];entry=rows[rid]
        if (state['recordings'].get(rid)!=PENDING
                or (reservation['park'],reservation['skateboard'])!=(entry['park'],entry['skateboard'])
                or type(reservation['reserved_clips']) is not int or not 1<=reservation['reserved_clips']<=max_reserved_clips(entry)):
            raise ValueError('offline label worker pending reservation is not exact: '+rid)
        folder=root/rid;capture=folder/'capture.json'
        if not capture.is_file():
            # Known stopped phone attachment belongs to the independent
            # native export worker. Never wait on or manipulate its UUID.
            if not (folder/'raw-acquisition.json').is_file():
                raise ValueError('pending label reservation lacks a complete raw acquisition: '+rid)
            continue
        if load(capture).get('status')!='captured':
            raise ValueError('offline label worker found non-completed native capture')
        action=proof_status(folder,pack_pending=pack_pending)
        if action:return rid,folder,entry,reservation,state,action
    return None


def finish_choice(manifest, root, identity, chosen, receivers, *, publish_fn, pack_fn, verify_final):
    from campaign_worker_registration import resolved_entry
    from run_timed_pico_campaign import matching_receivers

    rid,folder,entry,reservation,state,action=chosen
    before=file_hash(folder/'capture.json')
    transfer=verify_final(folder) if (folder/'raw-acquisition.json').is_file() else None
    if action=='publish':
        first,*other=matching_receivers(folder,receivers)
        # Only the V4 collector can opt a freshly verified native transfer
        # into an early refusal. Historic exports and packing stay unchanged.
        options={}
        if transfer and os.environ.get('TRUESKATE_V4_EARLY_PHASE_CHECK')=='1':
            options['fresh_transfer']=transfer
        proof=publish_fn(folder,first,5000,.02,other,**options)
        # A positive proof may be packed next; no positive label
        # field is silently synthesized or accepted here.
        if proof_status(folder,pack_pending=False) is not None:
            raise ValueError('ordinary proof did not finalize native recording')
    else:
        # Rebind the precise reservation at dispatch. Physical
        # callbacks may update OTHER queue rows concurrently.
        latest=load(root/'campaign.json')
        if (latest.get('manifest_sha256')!=identity or latest['recordings'].get(rid)!=PENDING
                or reservation not in latest.get('pending_exports',[])):
            raise ValueError('label pack reservation changed before dispatch')
        proof=pack_fn(manifest,root,resolved_entry(manifest,entry),latest,reservation)
        if proof_status(folder,pack_pending=True) is not None:
            raise ValueError('ordinary pack did not publish exact registration receipt')
    if file_hash(manifest)!=identity or file_hash(folder/'capture.json')!=before:
        raise ValueError('source manifest or completed native capture changed during offline proof')
    return proof


def run(manifest,root,control,receivers,deadline,nice_level,token,*,pack_pending=True,backlog=MAX_BACKLOG,
        poll=.8,publish_fn=None,pack_fn=None,verify_final=None):
    from campaign_worker_registration import pack_reserved
    if publish_fn is None:
        from xr2_timed_paths.export_game_labels import publish
        publish_fn=publish
    if pack_fn is None:pack_fn=pack_reserved
    if verify_final is None:
        from finalize_deferred_native import verify_deferred_finalization
        verify_final=verify_deferred_finalization
    manifest,root,control=map(lambda p:Path(p).resolve(),(manifest,root,control))
    receivers=[Path(p).resolve() for p in receivers]
    if (not math.isfinite(deadline) or deadline<=time.time() or not 0<=nice_level<=19
            or not isinstance(token,str) or not token or type(backlog) is not int or not 2<=backlog<=MAX_BACKLOG
            or not .1<=poll<=10 or not receivers or not all(p.is_dir() for p in receivers)):
        raise ValueError('offline label worker needs explicit bounded deadline, queue, calibrated receivers and token')
    root.mkdir(parents=True,exist_ok=True);control.mkdir(parents=True,exist_ok=True)
    if root==control:raise ValueError('label worker control must be separate from campaign root')
    os.nice(nice_level)
    cap=os.environ.get('TRUESKATE_CAPTURE_AHEAD_WORKER_THREADS')
    if cap is not None:
        if cap not in ('1','2','3','4'):raise ValueError('invalid worker CPU thread cap')
        import cv2
        cv2.setNumThreads(int(cap))
    identity=file_hash(manifest);rows=manifest_rows(manifest)
    state_path=control/'worker-status.json'
    # This lock is campaign-wide, not per-RSD renewal directory. A second
    # persistent label worker cannot race the same admission or label files.
    with (root/'offline-label-worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=dict(status='running',processed={},manifest_sha256=identity,worker_token=token,
                    pid=os.getpid(),heartbeat_epoch_s=time.time(),proof_backlog=backlog)
        status_lock=threading.Lock();finished=threading.Event();heartbeat_errors=[]
        def update(**values):
            with status_lock:
                status.update(values);status['heartbeat_epoch_s']=time.time();save(state_path,status)
        update()
        def heartbeat():
            while not finished.wait(5):
                try:update()
                except BaseException as exc:
                    heartbeat_errors.append(exc);return
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:
            while time.time()<deadline and not (control/'STOP').exists() and not (root/'PAUSE').exists():
                if heartbeat_errors:raise RuntimeError('offline label worker heartbeat failed') from heartbeat_errors[0]
                chosen=choose_work(manifest,root,rows,identity,backlog,pack_pending=pack_pending)
                if chosen is None:
                    time.sleep(poll);continue
                rid,folder,entry,reservation,state,action=chosen
                update(active_id=rid,active_action=action,active_started_epoch_s=time.time())
                proof=finish_choice(manifest,root,identity,chosen,receivers,publish_fn=publish_fn,
                                    pack_fn=pack_fn,verify_final=verify_final)
                with status_lock:
                    status['processed'][rid]=proof['status']
                    for k in ('active_id','active_action','active_started_epoch_s'):status.pop(k,None)
                    status['heartbeat_epoch_s']=time.time();save(state_path,status)
            update(status='stopped')
        except BaseException as exc:
            update(status='fault',reason=str(exc));raise
        finally:
            finished.set();thread.join(6)
        return status


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--state-dir',type=Path,required=True);p.add_argument('--receiver',type=Path,action='append',required=True)
    p.add_argument('--deadline-epoch-s',type=float,required=True);p.add_argument('--nice',type=int,default=10)
    p.add_argument('--worker-token',required=True);p.add_argument('--worker-pack',action='store_true')
    p.add_argument('--proof-backlog',type=int,default=MAX_BACKLOG);p.add_argument('--poll',type=float,default=.8)
    a=p.parse_args(argv);os.umask(0o077)
    result=run(a.manifest,a.out,a.state_dir,a.receiver,a.deadline_epoch_s,a.nice,a.worker_token,
               pack_pending=a.worker_pack,backlog=a.proof_backlog,poll=a.poll)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
