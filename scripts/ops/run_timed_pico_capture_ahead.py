#!/usr/bin/env python3
"""Finite capture-ahead supervisor with one low-priority, offline label worker.

Run this blocking child inside the rig's detached firmware install/restore
transaction; never detach the firmware-owning parent from its cleanup. The
worker has no device commands and independently publishes only completed named
manifest recordings. Each physical runner invocation is bounded to one new
attempt so a newly recovered hardware fault stops further concurrent capture.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from collect_timed_pico_capture import file_hash,load,save
from trueskate_ai.collection.skateboards import quotas,pilot_quotas
from build_recursive_pico_campaign import targets

HERE=Path(__file__).resolve().parent
SCHEMA='timed-pico-capture-ahead-v1'
HANDOFF='physical attempt cap; native transfers saved; decode and exact cleanup handed to the next batch'
CONCURRENT_FAULT='new hardware fault during concurrent offline export or dispatch'
FINAL={'admitted','withheld independent timing evidence','no admitted episodes','incomplete smoke; quality evidence only'}
CONTROLLED={'--manifest','--out','--receiver','--minutes','--max-captures','--pending-exports','--admission-only','--pending-worker-pack','--defer-native-export'}


def rows_for(manifest):
    rows=load(manifest)['recordings'];ids=[r['id'] for r in rows]
    if not ids or len(set(ids))!=len(ids) or any(not isinstance(rid,str) or not rid or
            not all(c.isascii() and (c.isalnum() or c in '-_') for c in rid) for rid in ids):
        raise ValueError('invalid finite manifest recording identities')
    return rows


def ready(folder,require_pack=False):
    proof=folder/'clock-evidence.json'; labels=folder/'labels.json'
    if not proof.is_file():return False
    status=load(proof).get('status')
    if status=='withheld':
        if labels.exists():raise ValueError('withheld evidence conflicts with labels')
        return True
    if status=='passed':
        return labels.is_file() and (not require_pack or (folder/'worker-registration.json').is_file())
    raise ValueError('unknown independent clock proof status')


def offline_worker(manifest,root,control,receivers,deadline,nice_level,token,poll=.8,pack_pending=False,native_config=None,native_only=False):
    from xr2_timed_paths.export_game_labels import publish
    if native_only and not native_config:raise ValueError('native-only worker requires exact shared RSD configuration')
    os.nice(nice_level)
    cap=os.environ.get('TRUESKATE_CAPTURE_AHEAD_WORKER_THREADS')
    if cap is not None:
        if cap not in ('1','2','3','4'):raise ValueError('invalid worker CPU thread cap')
        import cv2
        cv2.setNumThreads(int(cap))
    state_path=control/'worker-status.json'
    with (control/'offline-worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=file_hash(manifest);rows=rows_for(manifest)
        status=dict(status='running',processed={},manifest_sha256=identity,worker_token=token)
        save(state_path,status)
        try:
            while time.time()<deadline and not (control/'STOP').exists() and not (root/'PAUSE').exists():
                if file_hash(manifest)!=identity:raise ValueError('worker manifest changed')
                chosen=None
                ledger=load(root/'campaign.json') if (pack_pending or native_config) and (root/'campaign.json').exists() else {}
                if (pack_pending or native_config) and ledger and ledger['manifest_sha256']!=identity:
                    raise ValueError('worker packing ledger manifest changed')
                reservations={r['id']:r for r in ledger.get('pending_exports',[])}
                if native_config:
                    # Acquisition fetch/decode/cleanup always takes priority
                    # over labels/packing once a known stopped UUID is queued.
                    from run_timed_pico_campaign import physical_completion
                    acquisitions=[]
                    for row in rows:
                        rid=row['id'];folder=root/rid
                        if rid in reservations and physical_completion(folder,allow_deferred=True)=='deferred':
                            receipt=load(folder/'raw-acquisition.json')
                            acquisitions.append((rid,folder,row,receipt))
                    if acquisitions:
                        if len(acquisitions)>2:raise ValueError('too many known deferred native acquisitions')
                        ids={r[3]['recording_uuid'] for r in acquisitions}
                        # Physical predecessor order can differ from manifest
                        # order when an earlier quota needs a later replay.
                        first=[r for r in acquisitions if (r[3].get('previous_raw') or {}).get('recording_uuid') not in ids]
                        if len(first)!=1:raise ValueError('deferred native predecessor chain is ambiguous')
                        rid,folder,row,_=first[0];chosen=(rid,folder,row,'native')
                for row in rows if chosen is None and not native_only else ():
                    rid=row['id'];folder=root/rid;cap=folder/'capture.json'
                    if not cap.is_file():continue
                    if load(cap).get('status')!='captured':raise ValueError('worker saw non-completed capture receipt')
                    if ready(folder):
                        if (pack_pending and rid in reservations and not ready(folder,require_pack=True)
                                and load(folder/'clock-evidence.json')['status']=='passed'):
                            chosen=(rid,folder,row,'pack');break
                        continue
                    if (folder/'admission.json').exists():raise ValueError('admitted recording lacks its independent proof')
                    chosen=(rid,folder,row,'publish');break
                if chosen is None:
                    time.sleep(poll);continue
                rid,folder,row,action=chosen
                status['active_id']=rid;status['active_action']=action;save(state_path,status)
                if action=='native':
                    before=file_hash(folder/'raw-acquisition.json')
                    from finalize_deferred_native import finalize
                    result=finalize(folder,native_config)
                    if (file_hash(folder/'raw-acquisition.json')!=before or result.get('status')!='captured'
                            or load(folder/'capture.json').get('status')!='captured'):
                        raise ValueError('exact deferred native export did not finalize completed raw')
                    status['processed'][rid]='captured';status.pop('active_id',None);status.pop('active_action',None)
                    save(state_path,status);continue
                before=file_hash(folder/'capture.json')
                if action=='publish':
                    from run_timed_pico_campaign import matching_receivers
                    first,*other=matching_receivers(folder,receivers)
                    proof=publish(folder,first,5000,.02,other)
                else:
                    from campaign_worker_registration import pack_reserved,resolved_entry
                    proof=pack_reserved(manifest,root,resolved_entry(manifest,row),ledger,reservations[rid])
                if file_hash(folder/'capture.json')!=before or not ready(folder,require_pack=action=='pack'):
                    raise ValueError('completed raw acquisition changed during offline export/registration')
                status['processed'][rid]=proof['status'];status.pop('active_id',None);status.pop('active_action',None);save(state_path,status)
            status['status']='stopped';save(state_path,status)
        except BaseException as exc:
            status.update(status='fault',reason=str(exc));save(state_path,status);raise


def snapshot(manifest,root,rows,require_pack=False,allow_deferred=False,max_pending=2,per_cell_order=False):
    path=root/'campaign.json'
    state=load(path) if path.exists() else dict(recordings={})
    if path.exists() and state['manifest_sha256']!=file_hash(manifest):raise ValueError('campaign manifest changed')
    ids={r['id'] for r in rows};by_id={r['id']:r for r in rows};order={r['id']:i for i,r in enumerate(rows)}
    if not set(state['recordings'])<=ids:raise ValueError('campaign ledger contains unknown recording')
    pending=state.get('pending_exports',[])
    if len(pending)>max_pending or len({r['id'] for r in pending})!=len(pending) or not {r['id'] for r in pending}<=ids:
        raise ValueError('pending capture reservation differs from bounded manifest')
    if [order[r['id']] for r in pending]!=sorted(order[r['id']] for r in pending):
        raise ValueError('pending reservation order differs from finite manifest')
    from run_timed_pico_campaign import physical_completion
    for row in pending:
        entry=by_id[row['id']]
        if ((row['park'],row['skateboard'])!=(entry['park'],entry['skateboard'])
                or type(row['reserved_clips']) is not int or row['reserved_clips']<=0):
            raise ValueError('pending reservation condition or count differs from named manifest row')
        if physical_completion(root/row['id'],allow_deferred=allow_deferred) is None:
            raise ValueError('pending reservation has no complete physical capture/acquisition')
    folders={rid for rid in ids if (root/rid).exists()}
    stages={rid:physical_completion(root/rid,allow_deferred=allow_deferred) for rid in folders}
    native_pending={rid for rid,stage in stages.items() if stage=='deferred'}
    if len(native_pending)>2:raise RuntimeError('more than two exact known stopped native acquisitions')
    unresolved=[rid for rid,stage in stages.items() if stage is None and rid not in state.get('capture_failures',{})]
    if unresolved:raise RuntimeError('unreconciled partial physical capture; no capture-ahead: '+','.join(sorted(unresolved)))
    admitted={rid for rid,value in state['recordings'].items() if value=='admitted'}
    clips=sum(len(load(root/rid/'admission.json')['episodes']) for rid in admitted)
    ready_ids={row['id'] for row in pending if ready(root/row['id'],require_pack=require_pack)}
    if per_cell_order:
        first={}
        for row in pending:first.setdefault((row['park'],row['skateboard']),row['id'])
        heads=set(first.values())&ready_ids
    else:heads={pending[0]['id']} & ready_ids if pending else set()
    return dict(state=state,folders=folders,pending=pending,native_pending=native_pending,
                ready=ready_ids,ready_heads=heads,clips=clips,head_ready=bool(heads),
                finalized={rid for rid,value in state['recordings'].items() if value in FINAL},
                faults=set(state.get('capture_failures',{})))


def forward_args(values):
    if values and values[0]=='--':values=values[1:]
    if any(value.split('=',1)[0] in CONTROLLED for value in values):
        raise ValueError('capture-ahead wrapper owns manifest, root, receiver, deadline, reservation and attempt caps')
    return values


def native_options(forward):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--phone-ip',required=True);parser.add_argument('--tunnel-python',required=True)
    parser.add_argument('--rig-owner',required=True)
    parser.add_argument('--attachment-directory',choices=('Attachments','tmp/Attachments'),required=True)
    parser.add_argument('--cleanup-python');parser.add_argument('--rsd',nargs=2,required=True)
    args,_=parser.parse_known_args(forward)
    return {k:v for k,v in vars(args).items() if v is not None}


def independently_recovered_predispatch(root,state,ids):
    from collect_timed_pico_capture import file_hash
    for rid in ids:
        folder=root/rid;path=folder/'retry-recovery'/'proof.json'
        if not path.is_file() or file_hash(path)!=state['capture_failures'][rid]['proof_sha256']:
            return False
        proof=load(path);events=folder/'events.jsonl'
        if (proof.get('status')!='clean-failed-capture'
                or any((folder/name).exists() for name in ('receipts.json','raw-acquisition.json','capture.json'))
                or not events.is_file() or file_hash(events)!=proof.get('events_sha256')
                or any(json.loads(line).get('event')=='player-started' for line in events.read_text().splitlines() if line.strip())):
            return False
        if proof.get('recording_uuid') is not None:
            cleanup=folder/'cleanup.json'
            if not cleanup.is_file() or load(cleanup)['remaining_uuids']:return False
        elif any((folder/name).exists() for name in ('start-intent.json','recording.json')):
            return False
    return bool(ids)


def consecutive_fault_cap(root,rows,state):
    cap=state.get('retry_clean_faults')
    if not cap:return False
    old=set(state.get('physical_epoch',{}).get('descriptor',{}).get('prior_failure_sha256',{}))
    if state.get('software_predispatch_failures'):
        from reclassify_idle_navigation_predispatch import validated_software_faults
        old.update(validated_software_faults(root,state))
    count=0
    for row in rows:
        rid=row['id']
        if rid in state.get('capture_failures',{}) and rid not in old:count+=1
        elif (root/rid/'capture.json').is_file():count=0
    return count>=cap


def smoke_ready(manifest,root,forward):
    from supervise_recursive_bulk import campaign_progress
    targets_here=quotas(load(manifest)['quotas'])
    ledger=load(root/'campaign.json') if (root/'campaign.json').exists() else {}
    if ledger.get('round_epoch'):
        from recursive_round import validate_binding as validate_round
        validate_round(manifest,root,ledger)
        return targets_here
    if targets_here==quotas(pilot_quotas()):
        progress=campaign_progress(manifest,root,targets_here)
        if not progress['smoke'] or progress['stop']:raise ValueError('capture-ahead requires the already proven pilot smoke')
    elif targets_here==quotas(targets('bulk')):
        state=load(root/'campaign.json') if (root/'campaign.json').exists() else {}
        if state.get('prior_pilot_smoke'):
            from prior_pilot_smoke import validate_binding
            validate_binding(manifest,state['prior_pilot_smoke'])
        else:
            if '--prior-pilot-smoke' not in forward:raise ValueError('bulk capture-ahead requires the completed prior pilot binding')
            at=forward.index('--prior-pilot-smoke')
            pilot_manifest,pilot_root=map(Path,forward[at+1:at+3])
            check=campaign_progress(pilot_manifest.resolve(),pilot_root.resolve(),quotas(pilot_quotas()))
            if not check['complete']:raise ValueError('bulk capture-ahead pilot is incomplete')
            # The ordinary runner deep-verifies and persists its binding before
            # the first physical attempt; worker cannot touch the phone.
    else:raise ValueError('capture-ahead only applies to exact recursive pilot or bulk')
    return targets_here


def worker_alive(worker,control):
    path=control/'worker-status.json'
    if worker.poll() is not None:raise RuntimeError('offline label worker ended before capture-ahead finished')
    if path.exists() and load(path).get('status')=='fault':raise RuntimeError('offline label worker reported a fault')


def attached_label_worker(control,token,identity,backlog):
    status=load(control/'worker-status.json')
    if (status.get('status')!='running' or status.get('worker_token')!=token
            or status.get('manifest_sha256')!=identity or status.get('proof_backlog')!=backlog):
        raise RuntimeError('persistent offline label worker identity or state differs')
    pid=status.get('pid')
    if pid is not None:
        try:os.kill(pid,0)
        except OSError as exc:raise RuntimeError('persistent offline label worker exited') from exc
    return status


def progress_signature(snapshot):
    return (frozenset(snapshot['folders']),tuple((r['id'],r['reserved_clips']) for r in snapshot['pending']),
            frozenset(snapshot['native_pending']),frozenset(snapshot['ready']),snapshot['clips'],frozenset(snapshot['faults']))


def native_transferred(folder):
    """The exact stopped UUID's movie is saved locally and bound by export.json,
    and its exact phone cleanup has not begun. Decode and the unchanged
    decode-before-delete cleanup then need no more of this RSD tunnel's time:
    the next batch's native worker resumes them (finalize skips the pull)."""
    proof,movie,raw=folder/'export.json',folder/'native.mp4',folder/'raw-acquisition.json'
    if not (proof.is_file() and movie.is_file() and raw.is_file()) or (folder/'cleanup-intent.json').exists():return False
    saved=load(proof)
    return saved.get('uuid')==load(raw).get('recording_uuid') and movie.stat().st_size==saved.get('bytes')


RETRY_GRACE_S=150  # campaign starts no take with < recording+5 s left (65 s at one minute): retries end 85 s (25 s at two minutes) after the cutoff


def supervise(args):
    from supervise_recursive_bulk import campaign_progress
    root,manifest,control=args.out.resolve(),args.manifest.resolve(),args.state_dir.resolve()
    root.mkdir(parents=True,exist_ok=True);control.mkdir(parents=True,exist_ok=True)
    receivers=[p.resolve() for p in args.receiver]
    if not receivers or not all(p.is_dir() for p in receivers):raise ValueError('existing calibrated receiver required')
    forward=forward_args(args.campaign_args)
    per_cell_order='--defer-exhausted-cells' in forward
    expected=smoke_ready(manifest,root,forward)
    ledger=load(root/'campaign.json') if (root/'campaign.json').exists() else {}
    if ledger.get('physical_epoch'):
        from physical_profile_epoch import validate_epoch
        epoch=validate_epoch(manifest,root,ledger)
        if Path(epoch['qualification']['receiver']).resolve() not in receivers:
            raise ValueError('capture-ahead lacks exact independently qualified new epoch receiver')
    if ledger.get('round_epoch') and Path(ledger['round_epoch']['receiver']).resolve() not in receivers:
        raise ValueError('capture-ahead lacks the round receiver')
    rows=rows_for(manifest);identity=file_hash(manifest)
    state_path=control/'supervisor.json'
    config=dict(manifest_sha256=identity,forward=forward,receivers=list(map(str,receivers)),minutes=args.minutes,
                max_new_captures=args.max_new_captures,max_invocations=args.max_invocations,nice=args.nice)
    worker_threads=getattr(args,'worker_threads',None)
    if worker_threads is not None:config['worker_threads']=worker_threads
    worker_pack=bool(getattr(args,'worker_pack',False))
    native=bool(getattr(args,'defer_native_export',False))
    backlog=getattr(args,'proof_backlog',2);label_control=getattr(args,'label_worker_control',None)
    label_token=getattr(args,'label_worker_token',None)
    split=label_control is not None or label_token is not None
    if split:
        if not native or not worker_pack or label_control is None or not label_token:
            raise ValueError('persistent label worker requires deferred native and exact worker pack')
        label_control=Path(label_control).resolve()
        if label_control==control:raise ValueError('persistent label worker needs separate control directory')
        attached_label_worker(label_control,label_token,identity,backlog)
    if not 2<=backlog<=24 or backlog>2 and not split:
        raise ValueError('large proof backlog requires separately persistent label/pack worker')
    native_config=native_options(forward) if native else None
    drain_seconds=getattr(args,'native_drain_seconds',120) if split else 0
    if split:config.update(proof_backlog=backlog,label_worker_control=str(label_control),label_worker_token=label_token,native_drain_seconds=drain_seconds)
    # Optional earlier cutoff for launching new physical takes. The deadline
    # still bounds admission and the native drain, so the last take and its
    # exact native cleanup fit inside one tunnel lifetime. A clean-fault
    # retry inside the last callback may start up to RETRY_GRACE_S later.
    cutoff_minutes=getattr(args,'physical_cutoff_minutes',None)
    if cutoff_minutes is not None:
        if not split or not 0<cutoff_minutes<args.minutes:
            raise ValueError('physical cutoff needs the split native drain and must precede the deadline')
        config['physical_cutoff_minutes']=cutoff_minutes
    handoff=bool(getattr(args,'native_handoff',False))
    if handoff:
        if cutoff_minutes is None:raise ValueError('native handoff needs the split native drain and a physical cutoff')
        config['native_handoff']=True
    if getattr(args,'native_capacity_wait',False):
        if cutoff_minutes is None or not native:raise ValueError('native capacity wait needs deferred native export and a physical cutoff')
        config['native_capacity_wait']=True
    handed_off=[]
    if native:config['defer_native_export']=True
    if worker_pack:
        config['worker_pack']=True
        # Repair only proven historical finalized empty rows before the
        # worker sees the queue; otherwise even an empty chooser could write
        # a needless marker during interrupted-callback reconciliation.
        from campaign_worker_registration import resolved_entry
        from run_timed_pico_campaign import reconcile_historical_empty_pending
        if (root/'campaign.json').is_file():
            with (root/'campaign.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                current=load(root/'campaign.json')
                if reconcile_historical_empty_pending(root,[resolved_entry(manifest,r) for r in rows],current,manifest):
                    save(root/'campaign.json',current)
    state=load(state_path) if state_path.exists() else dict(schema=SCHEMA,config=config,status='running',
                                  deadline_epoch_s=time.time()+args.minutes*60,attempts=0,invocations=[])
    if state['config']!=config:raise ValueError('capture-ahead bounds or command changed; use a distinct supervisor root')
    if any(row['status']=='running' for row in state['invocations']):
        raise RuntimeError('previous physical callback interrupted; reconcile exact raw recorder/firmware before resume')
    if state['status']!='running':return state
    save(state_path,state)
    deadline=state['deadline_epoch_s']
    cutoff=deadline-(args.minutes-cutoff_minutes)*60 if cutoff_minutes is not None else None
    def stop(reason,blocked=False):
        state.update(status='blocked' if blocked else 'stopped',reason=reason);save(state_path,state);return state
    if (control/'STOP').exists():return stop('existing worker stop marker')
    if time.time()>=deadline or (root/'PAUSE').exists():return stop('deadline or operator pause')
    token=uuid.uuid4().hex
    worker_cmd=[sys.executable,str(Path(__file__).resolve()),'--offline-worker','--manifest',str(manifest),
                '--out',str(root),'--state-dir',str(control),'--deadline-epoch-s',str(deadline+drain_seconds),'--nice',str(args.nice),'--worker-token',token]
    for p in receivers:worker_cmd.extend(('--receiver',str(p)))
    if worker_pack and not split:worker_cmd.append('--worker-pack')
    if split:worker_cmd.append('--native-only')
    if native:
        config_path=control/'native-export-config.json'
        if config_path.is_file() and load(config_path)!=native_config:raise ValueError('deferred native worker config changed')
        if not config_path.exists():save(config_path,native_config)
        worker_cmd.extend(('--native-export-config',str(config_path)))
    env=None
    if worker_threads is not None:
        env=dict(os.environ)
        for key in ('TRUESKATE_CAPTURE_AHEAD_WORKER_THREADS','TRUESKATE_NATIVE_DECODE_THREADS','TRUESKATE_SWSCALE_THREADS',
                    'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
            env[key]=str(worker_threads)
    with (control/'worker.log').open('ab') as log:
        options=dict(stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        if env is not None:options['env']=env
        worker=subprocess.Popen(worker_cmd,**options)
        try:
            # Wait for the worker's fresh boot before allowing a physical callback.
            until=time.monotonic()+15
            while (not (control/'worker-status.json').exists() or
                   load(control/'worker-status.json').get('worker_token')!=token):
                worker_alive(worker,control)
                if time.monotonic()>until:raise RuntimeError('offline worker did not start')
                time.sleep(.1)
            advanced=False;first=True;last_callback=None
            while True:
                if (root/'PAUSE').exists():return stop('operator pause')
                if time.time()>=deadline:
                    if split:
                        # No more physical attempts. Preserve the independent
                        # label worker and drain exact stopped native UUIDs
                        # while the parent-owned RSD context is still live.
                        while time.time()<deadline+drain_seconds:
                            worker_alive(worker,control)
                            now=snapshot(manifest,root,rows,require_pack=worker_pack,allow_deferred=native,max_pending=backlog,per_cell_order=per_cell_order)
                            if not now['native_pending']:return stop('physical deadline; native attachments drained')
                            if handoff and all(native_transferred(root/rid) for rid in now['native_pending']):
                                handed_off.append(True);return stop(HANDOFF)
                            if (root/'PAUSE').exists():return stop('operator pause during native drain')
                            time.sleep(1.)
                        return stop('physical deadline; known native attachments still deferred',blocked=True)
                    return stop('deadline or operator pause')
                worker_alive(worker,control)
                if split:attached_label_worker(label_control,label_token,identity,backlog)
                before=snapshot(manifest,root,rows,require_pack=worker_pack,allow_deferred=native,max_pending=backlog,per_cell_order=per_cell_order)
                if before['clips']==sum(expected.values()):
                    exact=campaign_progress(manifest,root,expected)
                    if not exact['complete']:raise ValueError('campaign quota does not reproduce')
                    state.update(status='complete',clips=exact['clips']);save(state_path,state);return state
                if len(state['invocations'])>=args.max_invocations:return stop('bounded callback cap',blocked=True)
                remaining=args.max_new_captures-state['attempts']
                if cutoff is not None and time.time()>=cutoff:remaining=0
                if split and remaining<=0:
                    # Tunnel/physical attempt batch ends as soon as exact
                    # native attachments are drained. Do not hold the phone
                    # or kill the independent label worker at a proof backlog.
                    if not before['native_pending']:return stop('physical attempt cap; native attachments drained')
                    if handoff and all(native_transferred(root/rid) for rid in before['native_pending']):
                        handed_off.append(True);return stop(HANDOFF)
                    time.sleep(1.);continue
                # One additional capture may start while first export runs,
                # but only after real preceding progress and below two reservations.
                if split:
                    signature=progress_signature(before)
                    capacity=remaining>0 and len(before['pending'])<backlog and len(before['native_pending'])<2
                    # Native completion is actual progress even if the oldest
                    # independent label proof remains busy for many recordings.
                    if before['pending'] and not before['head_ready'] and not (capacity and (first or advanced or signature!=last_callback)):
                        advanced=False;time.sleep(1.5);continue
                    last_callback=signature
                elif before['pending'] and not before['head_ready'] and not (advanced and remaining>0 and len(before['pending'])<2):
                    advanced=False;time.sleep(1.5);continue
                if remaining<=0 and not before['pending']:return stop('physical attempt cap')
                if not first and not advanced and not before['head_ready'] and not before['pending']:
                    return stop('no actual capture or admission progress',blocked=True)
                minutes=min(480.,(deadline-time.time())/60)
                if cutoff is not None and remaining>0:
                    minutes=min(minutes,(cutoff+RETRY_GRACE_S-time.time())/60)
                if minutes<=0:return stop('deadline')
                command=[sys.executable,str(HERE/'run_timed_pico_campaign.py'),'--manifest',str(manifest),
                    '--out',str(root),'--pending-exports',str(backlog),'--max-captures','1','--minutes',str(minutes),*forward]
                if native:command.append('--defer-native-export')
                if worker_pack:command.append('--pending-worker-pack')
                if remaining<=0:command.append('--admission-only')
                elif native and cutoff is not None and getattr(args,'native_capacity_wait',False):
                    # Admit the ready head, then wait (until the physical cutoff)
                    # for native capacity and take in the same callback.
                    command.extend(('--native-capacity-wait-until',str(cutoff)))
                serial=len(state['invocations'])+1
                worker_busy=bool(load(control/'worker-status.json').get('active_id') or
                                 (split and attached_label_worker(label_control,label_token,identity,backlog).get('active_id')) or
                                 any(r['id'] not in before['ready'] for r in before['pending']))
                invocation=dict(status='running',number=serial,before_clips=before['clips'],started_epoch_s=time.time())
                state['invocations'].append(invocation);save(state_path,state)
                with (control/f'campaign-{serial:04d}.log').open('xb') as campaign_log:
                    code=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=campaign_log,stderr=subprocess.STDOUT).returncode
                after=snapshot(manifest,root,rows,require_pack=worker_pack,allow_deferred=native,max_pending=backlog,per_cell_order=per_cell_order)
                new=set(after['folders'])-set(before['folders'])
                state['attempts']+=len(new)
                invocation.update(status='returned',returncode=code,new_capture_ids=sorted(new),after_clips=after['clips'])
                save(state_path,state);first=False
                if code:return stop(f'physical campaign callback failed ({code})',blocked=True)
                new_faults=after['faults']-before['faults']
                if new_faults:
                    if worker_busy or not independently_recovered_predispatch(root,after['state'],new_faults):
                        return stop(CONCURRENT_FAULT,blocked=True)
                    if consecutive_fault_cap(root,rows,after['state']):
                        return stop('consecutive hardware fault cap',blocked=True)
                if len(new)>1 or state['attempts']>args.max_new_captures:raise ValueError('physical attempt cap exceeded')
                if after['clips']<before['clips']:raise ValueError('admitted quota progress regressed')
                advanced=bool(new or after['clips']>before['clips'] or after['finalized']-before['finalized'])
                if not advanced and after['ready_heads'] & before['ready_heads']:
                    return stop('ready independent proof made no actual admission/disposition progress',blocked=True)
                if not advanced and not after['pending']:
                    return stop('no actual capture or admission progress',blocked=True)
        except BaseException as exc:
            stop(str(exc),blocked=True);raise
        finally:
            (control/'STOP').touch()
            if handed_off and getattr(worker,'pid',None):
                # Handoff: the native-only worker is mid-decode of a saved
                # movie. End its whole session (and ffprobe) now; the next
                # batch's worker re-decodes it and owns the exact cleanup.
                try:os.killpg(worker.pid,signal.SIGTERM)
                except ProcessLookupError:pass
            try:worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                # This is the offline CPU worker only, never the recorder or
                # firmware owner. Its atomic export can be reproduced later.
                worker.terminate();worker.wait(timeout=10)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--receiver',type=Path,action='append',required=True)
    p.add_argument('--state-dir',type=Path)
    p.add_argument('--minutes',type=float,default=240)
    p.add_argument('--max-new-captures',type=int,default=1)
    p.add_argument('--max-invocations',type=int)
    p.add_argument('--nice',type=int,default=15)
    p.add_argument('--defer-native-export',action='store_true',help='single worker fetch/decode exact stopped prior attachment while next physical runs')
    p.add_argument('--native-export-config',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--native-only',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--proof-backlog',type=int,choices=range(2,25),default=2,help='bounded native-finalized proof reservation backlog')
    p.add_argument('--label-worker-control',type=Path,help='persistent label worker control, independent of RSD batch')
    p.add_argument('--label-worker-token',help='exact persistent label worker token')
    p.add_argument('--physical-cutoff-minutes',type=float,help='no new physical take starts after this many minutes; drain and admission keep --minutes')
    p.add_argument('--native-drain-seconds',type=int,choices=range(30,181),default=120,help='bounded exact native cleanup after physical deadline')
    p.add_argument('--native-handoff',action='store_true',help='after the cutoff, end the batch once every stopped native movie is saved; the next batch decodes and cleans it up')
    p.add_argument('--native-capacity-wait',action='store_true',help='with a physical cutoff, a callback that finds two stopped movies waits for native capacity instead of returning empty')
    p.add_argument('--worker-pack',action='store_true',help='single offline worker also performs ordinary exact reserved registration/packing')
    p.add_argument('--worker-threads',type=int,choices=(1,2,3,4),help='explicit bounded background decoder/BLAS/OpenCV threads; physical runner unchanged')
    p.add_argument('--offline-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--deadline-epoch-s',type=float,help=argparse.SUPPRESS)
    p.add_argument('--worker-token',help=argparse.SUPPRESS)
    p.add_argument('campaign_args',nargs=argparse.REMAINDER,help='ordinary campaign options after --')
    a=p.parse_args();os.umask(0o077)
    a.state_dir=a.state_dir or a.out/'capture-ahead'
    if not 1<=a.nice<=19:p.error('offline worker needs positive low priority')
    if a.offline_worker:
        if not a.deadline_epoch_s or not a.worker_token:p.error('offline worker requires absolute deadline and fresh token')
        offline_worker(a.manifest.resolve(),a.out.resolve(),a.state_dir.resolve(),[x.resolve() for x in a.receiver],a.deadline_epoch_s,a.nice,a.worker_token,pack_pending=a.worker_pack,
                       native_config=load(a.native_export_config) if a.native_export_config else None,native_only=a.native_only)
        return
    if not 0<a.minutes<=1440 or not 1<=a.max_new_captures<=10000:p.error('expected finite deadline and capture cap')
    a.max_invocations=a.max_invocations or a.max_new_captures*3+5
    if not 1<=a.max_invocations<=30005:p.error('expected finite callback cap')
    a.state_dir.mkdir(parents=True,exist_ok=True)
    with (a.state_dir/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=supervise(a)
    print(json.dumps({k:result.get(k) for k in ('status','reason','clips','attempts')},indent=2))
    raise SystemExit(2 if result['status']=='blocked' else 0)


if __name__=='__main__':main()
