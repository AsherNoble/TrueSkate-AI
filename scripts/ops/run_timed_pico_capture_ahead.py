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
import subprocess
import sys
import time
import uuid

from collect_timed_pico_capture import file_hash,load,save
from trueskate_ai.collection.skateboards import quotas,pilot_quotas
from build_recursive_pico_campaign import targets

HERE=Path(__file__).resolve().parent
SCHEMA='timed-pico-capture-ahead-v1'
FINAL={'admitted','withheld independent timing evidence','no admitted episodes','incomplete smoke; quality evidence only'}
CONTROLLED={'--manifest','--out','--receiver','--minutes','--max-captures','--pending-exports','--admission-only','--pending-worker-pack'}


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


def offline_worker(manifest,root,control,receivers,deadline,nice_level,token,poll=.8,pack_pending=False):
    from xr2_timed_paths.export_game_labels import publish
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
                ledger=load(root/'campaign.json') if pack_pending and (root/'campaign.json').exists() else {}
                if pack_pending and ledger and ledger['manifest_sha256']!=identity:
                    raise ValueError('worker packing ledger manifest changed')
                reservations={r['id']:r for r in ledger.get('pending_exports',[])}
                for row in rows:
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


def snapshot(manifest,root,rows,require_pack=False):
    path=root/'campaign.json'
    state=load(path) if path.exists() else dict(recordings={})
    if path.exists() and state['manifest_sha256']!=file_hash(manifest):raise ValueError('campaign manifest changed')
    ids={r['id'] for r in rows}
    if not set(state['recordings'])<=ids:raise ValueError('campaign ledger contains unknown recording')
    pending=state.get('pending_exports',[])
    if len(pending)>2 or len({r['id'] for r in pending})!=len(pending) or not {r['id'] for r in pending}<=ids:
        raise ValueError('pending capture reservation differs from bounded manifest')
    for row in pending:
        cap=root/row['id']/'capture.json'
        if not cap.is_file() or load(cap).get('status')!='captured':raise ValueError('pending reservation has no complete physical capture')
    folders={rid for rid in ids if (root/rid).exists()}
    unresolved=[rid for rid in folders if not (root/rid/'capture.json').is_file() and rid not in state.get('capture_failures',{})]
    if unresolved:raise RuntimeError('unreconciled partial physical capture; no capture-ahead: '+','.join(sorted(unresolved)))
    admitted={rid for rid,value in state['recordings'].items() if value=='admitted'}
    clips=sum(len(load(root/rid/'admission.json')['episodes']) for rid in admitted)
    return dict(state=state,folders=folders,pending=pending,
                ready={row['id'] for row in pending if ready(root/row['id'],require_pack=require_pack)},clips=clips,
                head_ready=bool(pending and ready(root/pending[0]['id'],require_pack=require_pack)),
                finalized={rid for rid,value in state['recordings'].items() if value in FINAL},
                faults=set(state.get('capture_failures',{})))


def forward_args(values):
    if values and values[0]=='--':values=values[1:]
    if any(value.split('=',1)[0] in CONTROLLED for value in values):
        raise ValueError('capture-ahead wrapper owns manifest, root, receiver, deadline, reservation and attempt caps')
    return values


def smoke_ready(manifest,root,forward):
    from supervise_recursive_bulk import campaign_progress
    targets_here=quotas(load(manifest)['quotas'])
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


def supervise(args):
    from supervise_recursive_bulk import campaign_progress
    root,manifest,control=args.out.resolve(),args.manifest.resolve(),args.state_dir.resolve()
    root.mkdir(parents=True,exist_ok=True);control.mkdir(parents=True,exist_ok=True)
    receivers=[p.resolve() for p in args.receiver]
    if not receivers or not all(p.is_dir() for p in receivers):raise ValueError('existing calibrated receiver required')
    forward=forward_args(args.campaign_args)
    expected=smoke_ready(manifest,root,forward)
    ledger=load(root/'campaign.json') if (root/'campaign.json').exists() else {}
    if ledger.get('physical_epoch'):
        from physical_profile_epoch import validate_epoch
        epoch=validate_epoch(manifest,root,ledger)
        if Path(epoch['qualification']['receiver']).resolve() not in receivers:
            raise ValueError('capture-ahead lacks exact independently qualified new epoch receiver')
    rows=rows_for(manifest);identity=file_hash(manifest)
    state_path=control/'supervisor.json'
    config=dict(manifest_sha256=identity,forward=forward,receivers=list(map(str,receivers)),minutes=args.minutes,
                max_new_captures=args.max_new_captures,max_invocations=args.max_invocations,nice=args.nice)
    worker_threads=getattr(args,'worker_threads',None)
    if worker_threads is not None:config['worker_threads']=worker_threads
    worker_pack=bool(getattr(args,'worker_pack',False))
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
    def stop(reason,blocked=False):
        state.update(status='blocked' if blocked else 'stopped',reason=reason);save(state_path,state);return state
    if (control/'STOP').exists():return stop('existing worker stop marker')
    if time.time()>=deadline or (root/'PAUSE').exists():return stop('deadline or operator pause')
    token=uuid.uuid4().hex
    worker_cmd=[sys.executable,str(Path(__file__).resolve()),'--offline-worker','--manifest',str(manifest),
                '--out',str(root),'--state-dir',str(control),'--deadline-epoch-s',str(deadline),'--nice',str(args.nice),'--worker-token',token]
    for p in receivers:worker_cmd.extend(('--receiver',str(p)))
    if worker_pack:worker_cmd.append('--worker-pack')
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
            advanced=False;first=True
            while True:
                if (root/'PAUSE').exists() or time.time()>=deadline:return stop('deadline or operator pause')
                worker_alive(worker,control)
                before=snapshot(manifest,root,rows,require_pack=worker_pack)
                if before['clips']==sum(expected.values()):
                    exact=campaign_progress(manifest,root,expected)
                    if not exact['complete']:raise ValueError('campaign quota does not reproduce')
                    state.update(status='complete',clips=exact['clips']);save(state_path,state);return state
                if len(state['invocations'])>=args.max_invocations:return stop('bounded callback cap',blocked=True)
                remaining=args.max_new_captures-state['attempts']
                # One additional capture may start while first export runs,
                # but only after real preceding progress and below two reservations.
                if before['pending'] and not before['head_ready'] and not (advanced and remaining>0 and len(before['pending'])<2):
                    advanced=False;time.sleep(1.5);continue
                if remaining<=0 and not before['pending']:return stop('physical attempt cap')
                if not first and not advanced and not before['head_ready'] and not before['pending']:
                    return stop('no actual capture or admission progress',blocked=True)
                minutes=min(480.,(deadline-time.time())/60)
                if minutes<=0:return stop('deadline')
                command=[sys.executable,str(HERE/'run_timed_pico_campaign.py'),'--manifest',str(manifest),
                    '--out',str(root),'--pending-exports','2','--max-captures','1','--minutes',str(minutes),*forward]
                if worker_pack:command.append('--pending-worker-pack')
                if remaining<=0:command.append('--admission-only')
                serial=len(state['invocations'])+1
                invocation=dict(status='running',number=serial,before_clips=before['clips'],started_epoch_s=time.time())
                state['invocations'].append(invocation);save(state_path,state)
                with (control/f'campaign-{serial:04d}.log').open('xb') as campaign_log:
                    code=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=campaign_log,stderr=subprocess.STDOUT).returncode
                after=snapshot(manifest,root,rows,require_pack=worker_pack)
                new=set(after['folders'])-set(before['folders'])
                state['attempts']+=len(new)
                invocation.update(status='returned',returncode=code,new_capture_ids=sorted(new),after_clips=after['clips'])
                save(state_path,state);first=False
                if code:return stop(f'physical campaign callback failed ({code})',blocked=True)
                if after['faults']-before['faults']:return stop('new hardware fault during concurrent offline export',blocked=True)
                if len(new)>1 or state['attempts']>args.max_new_captures:raise ValueError('physical attempt cap exceeded')
                if after['clips']<before['clips']:raise ValueError('admitted quota progress regressed')
                advanced=bool(new or after['clips']>before['clips'] or after['finalized']-before['finalized'])
                if not advanced and after['head_ready'] and before['head_ready'] and after['pending'][0]['id']==before['pending'][0]['id']:
                    return stop('ready independent proof made no actual admission/disposition progress',blocked=True)
                if not advanced and not after['pending']:
                    return stop('no actual capture or admission progress',blocked=True)
        except BaseException as exc:
            stop(str(exc),blocked=True);raise
        finally:
            (control/'STOP').touch()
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
        offline_worker(a.manifest.resolve(),a.out.resolve(),a.state_dir.resolve(),[x.resolve() for x in a.receiver],a.deadline_epoch_s,a.nice,a.worker_token,pack_pending=a.worker_pack)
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
