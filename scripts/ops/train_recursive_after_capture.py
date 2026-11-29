"""Wait for the exact admitted 600-clip recursive corpus, then run bounded Modal training.

No Modal access until the full assembler and both original/compact checks pass.
Run on the collection Mac, using a new output directory and the approved shared
budget ledger. An interrupted launcher with no known job ID is never relaunched.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

from trueskate_ai.collection.skateboards import PARKS, SLOTS, quotas
from trueskate_ai.model1.timed_dataset import file_hash

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT/'scripts/model1'
OPS = ROOT/'scripts/ops'
sys.path.insert(0, str(MODEL))
from train_trick_modal import hourly_usd, OVERHEAD_USD, save_atomic, MODELS_VOLUME, TIMED_RUNS

EXPECTED = {(p,b):20 for p in PARKS for b in SLOTS}
TOTAL = 600
WIDTH = 12
TERMINAL = {'SUCCESS','TERMINATED','TIMEOUT','FAILURE','INIT_FAILURE','CANCELLED','CANCELED'}


def load(path):
    return json.loads(path.read_text())


def utc_deadline(value):
    stamp = datetime.fromisoformat(value.replace('Z','+00:00'))
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise argparse.ArgumentTypeError('absolute UTC deadline required (e.g. 2026-11-30T18:00:00Z)')
    return stamp.timestamp()


def progress(campaigns):
    """Cheap ledger gate; the assembler must still independently verify receipts."""
    target, actual = Counter(), Counter()
    for manifest, root in campaigns:
        declared = quotas(load(manifest).get('quotas', []))
        if not declared:
            raise ValueError('recursive handoff requires explicit quotas, not legacy captures')
        target.update(declared)
        state_path = root/'campaign.json'
        if not state_path.exists():
            continue
        state = load(state_path)
        if state['manifest_sha256'] != file_hash(manifest):
            raise ValueError('campaign ledger belongs to different manifest')
        for row in state.get('quota_progress', []):
            key = row['park'], row['skateboard']
            n = row['clips']
            if key not in declared or type(n) is not int or not 0 <= n <= declared[key]:
                raise ValueError('invalid admitted quota progress')
        rows = state.get('quota_progress', [])
        if len({(r['park'],r['skateboard']) for r in rows}) != len(rows):
            raise ValueError('duplicate quota progress rows')
        actual.update({(r['park'],r['skateboard']):r['clips'] for r in rows})
    if dict(target) != EXPECTED or sum(target.values()) != TOTAL:
        raise ValueError('requires exactly 20 clips in every one of the 30 park/skateboard cells')
    return actual


def check_coverage(coverage):
    def cells(rows):
        result = {(r['park'],r['skateboard']):r['clips'] for r in rows}
        if len(result)!=len(rows):
            raise ValueError('duplicate corpus cell')
        return result
    if (coverage.get('mode')!='full' or cells(coverage['target']) != EXPECTED or
            cells(coverage['park_skateboard_episodes']) != EXPECTED or
            sum(coverage['episodes'].values()) != TOTAL or
            set(coverage['split_episodes']) != {'train','validation','test'}):
        raise ValueError('assembled corpus lacks the exact authorized full coverage')


def check_preflight(full, compact):
    if (full['episodes']!=TOTAL or compact['episodes']!=TOTAL or
            not full['trainable'] or not compact['trainable'] or
            full['width']!=WIDTH or compact['width']!=WIDTH or
            full['splits']!=compact['splits'] or
            any(not compact['splits'][s]['contacts'] for s in ('train','validation','test'))):
        raise ValueError('original/compact preflight does not preserve the fully admitted corpus')


def reserved(ledger):
    rows = load(ledger) if ledger.exists() else []
    cents = [round(r['reserved_usd']*100) for r in rows]
    if any(n<0 for n in cents):
        raise ValueError('invalid shared budget ledger')
    return sum(cents)/100


def runtime_cap(ledger, budget, deadline, max_seconds, *, now=None):
    now = time.time() if now is None else now
    remaining = min(19.99,budget)-reserved(ledger)-OVERHEAD_USD
    seconds = min(max_seconds, math.floor(remaining*3600/hourly_usd()),
                  math.floor(deadline-now-120))
    # Existing reserve_timed_budget rounds each reservation upward to cents.
    while seconds>=60 and math.ceil((seconds*hourly_usd()/3600+OVERHEAD_USD)*100)/100 + reserved(ledger)>min(19.99,budget)+1e-9:
        seconds-=1
    return max(0,seconds)


def child(args, log, deadline):
    """Run the existing checked CLI; retain both its outputs, not just a success marker."""
    left = deadline-time.time()
    if left<=0:
        raise TimeoutError('absolute handoff deadline expired')
    # The frozen worktree's code wins, but rig-local dependency directories
    # (PyAV and selector packages) remain importable in every child stage.
    paths = [str(ROOT/'src'),str(OPS)]
    if os.environ.get('PYTHONPATH'):
        paths.append(os.environ['PYTHONPATH'])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths))
    with log.open('wb') as out, log.with_suffix('.stderr.log').open('wb') as err:
        result = subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,env=env,
                                stdout=out,stderr=err,timeout=left)
    if result.returncode:
        raise RuntimeError(f'child failed ({result.returncode}); see {log.with_suffix(".stderr.log")}')
    return load(log)


class ModalStatus:
    """Created only after local full admission; reads existing jobs and checkpoints."""
    def __init__(self):
        import modal
        self.modal=modal

    def require_new_run(self, run):
        volume=self.modal.Volume.from_name(MODELS_VOLUME)
        try:
            existing=volume.listdir(f'{TIMED_RUNS}/{run}')
        except (FileNotFoundError, self.modal.exception.NotFoundError):
            return
        if existing:
            raise ValueError('remote run already has files; use a fresh run name')

    def status(self, job):
        graph=self.modal.FunctionCall.from_id(job).get_call_graph()
        matches=[r.status.name for r in graph if r.function_call_id==job]
        return matches[0] if len(matches)==1 else 'PENDING'

    def cancel(self,job):
        self.modal.FunctionCall.from_id(job).cancel(terminate_containers=True)

    def fetch(self, run, out):
        volume=self.modal.Volume.from_name(MODELS_VOLUME)
        with TemporaryDirectory(dir=out.parent) as temp:
            folder=Path(temp)/'checkpoint'
            folder.mkdir()
            for name in ('best.pt','latest.pt','validation.json'):
                with (folder/name).open('wb') as stream:
                    for chunk in volume.read_file(f'{TIMED_RUNS}/{run}/{name}'):
                        stream.write(chunk)
            folder.rename(out)


def checkpoint_summary(folder, bundle, maximum, deadline, log, *, run_child=child):
    result=run_child([MODEL/'train_trick_modal.py','summary','--run-dir',folder],log,deadline)
    history=load(folder/'validation.json')
    best=max(history,key=lambda h:(h['validation']['strict_f1'],h['validation']['event_f1']))
    durations=result['epoch_seconds']
    if (result['bundle']!=bundle or result['config']['width']!=WIDTH or
            result['config']['step_us']!=2000 or not 1<=result['epochs']<=maximum or
            [h['epoch'] for h in history]!=list(range(1,result['epochs']+1)) or
            result['chosen_epoch']!=best['epoch'] or len(durations)!=result['epochs'] or
            any(not math.isfinite(s) or s<=0 for s in durations)):
        raise ValueError('unverified or mismatched validation-selected checkpoint')
    return result


def run(args, *, client_factory=ModalStatus, run_child=child):
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/'handoff.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _run(args,out,client_factory,run_child)


def _run(args,out,client_factory,run_child):
    if not math.isfinite(args.budget) or not 0<args.budget<=20:
        raise ValueError('explicit approved budget of at most $20 required')
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',args.run):
        raise ValueError('simple unique run name required')
    campaigns=[(p.resolve(),r.resolve()) for p,r in args.campaign]
    ledger=args.ledger.resolve()
    identity=dict(campaigns=[[str(p),str(r),file_hash(p)] for p,r in campaigns],
                  run=args.run,budget=args.budget,ledger=str(ledger),deadline=args.deadline)
    state_path=out/'handoff.json'
    state=load(state_path) if state_path.exists() else dict(identity=identity,attempts=[])
    if state['identity']!=identity:
        raise ValueError('handoff directory belongs to another corpus, ledger, run or deadline')
    def save(**values):
        state.update(values)
        save_atomic(state_path,state)
    def stop(reason):
        save(status='stopped',reason=reason)
        print(reason,flush=True)
        return state
    if state.get('status')=='complete':
        chosen=out/state['selected']
        latest=state['attempts'][-1]
        if file_hash(chosen)!=latest['checkpoint_sha256']['best.pt']:
            raise ValueError('saved validation-selected checkpoint changed')
        return state
    previous=None
    while True:
        actual=progress(campaigns)
        n=sum(actual.values())
        if n!=previous:
            print(f'admitted clips: {n}/{TOTAL}',flush=True)
            save(status='waiting',admitted=n)
            previous=n
        if dict(actual)==EXPECTED:
            break
        if not args.wait or time.time()>=args.deadline:
            return stop('full 600-clip admission not present; no Modal access')
        time.sleep(min(args.poll_seconds,max(0,args.deadline-time.time())))
    if time.time()>=args.deadline:
        # A previously verified full handoff can have an owned pending job after
        # a launcher restart. Cancel only that recorded job. New starts never
        # instantiate Modal at this point.
        if state.get('uploaded') and state['attempts']:
            last=state['attempts'][-1]
            if last.get('job_id') and not last.get('summary'):
                client=client_factory()
                if client.status(last['job_id']) not in TERMINAL:
                    client.cancel(last['job_id'])
        return stop('absolute deadline expired; no new Modal launch')

    original,compact=out/'full-bundle',out/'compact-bundle'
    if not state.get('full_bundle'):
        if original.exists():
            raise RuntimeError('unrecorded full bundle; reconcile locally before continuing')
        cmd=[OPS/'assemble_timed_pico_corpus.py','--out',original,'--full']
        for pair in campaigns:
            cmd.extend(['--campaign',*pair])
        coverage=run_child(cmd,out/'assemble.json',args.deadline)
        check_coverage(coverage)
        save(full_bundle=coverage['bundle_sha256'],status='assembled')
    coverage=load(original/'coverage.json')
    check_coverage(coverage)
    full_check=run_child([MODEL/'timed_teacher.py','check',original/'bundle.json',
                          '--width',WIDTH,'--require-trainable'],out/'full-check.json',args.deadline)
    if full_check['bundle']!=state['full_bundle']:
        raise ValueError('assembled bundle changed')
    if not state.get('compact_bundle'):
        if compact.exists():
            raise RuntimeError('unrecorded compact bundle; reconcile locally before continuing')
        result=run_child([MODEL/'timed_teacher.py','compact',original/'bundle.json','--out',compact],
                         out/'compact.json',args.deadline)
        if result['compact_of']!=full_check['bundle'] or result['episodes']!=TOTAL:
            raise ValueError('compact bundle lost original identity or admitted clips')
        save(compact_bundle=result['bundle'],status='compacted')
    compact_check=run_child([MODEL/'timed_teacher.py','check',compact/'bundle.json',
                             '--width',WIDTH,'--require-trainable'],out/'compact-check.json',args.deadline)
    check_preflight(full_check,compact_check)
    bundle=compact_check['bundle']
    if bundle!=state['compact_bundle'] or load(compact/'bundle.json')['compact_of']!=full_check['bundle']:
        raise ValueError('compact bundle differs from verified original')

    if not state.get('uploaded'):
        if runtime_cap(ledger,args.budget,args.deadline,args.benchmark_seconds)<60:
            return stop('insufficient budget/time for benchmark; no Modal access')
        # The full assembler and both exact local checks precede this first Modal call.
        if state.get('upload_started'):
            raise RuntimeError('ambiguous interrupted upload; verify the exact remote bundle before proceeding')
        save(status='uploading',upload_started=True)
        uploaded=run_child([MODEL/'train_trick_modal.py','upload','--timed-bundle',compact],
                           out/'upload.json',args.deadline)
        if uploaded['bundle_hash']!=bundle:
            raise ValueError('upload returned a different bundle')
        save(uploaded=bundle,status='uploaded')
    elif state['uploaded']!=bundle:
        raise ValueError('uploaded bundle identity differs')
    client=client_factory()
    if not state['attempts']:
        client.require_new_run(args.run)

    def phase(name,seconds,epochs,resume):
        path=out/f'{name}-job.json'
        matches=[a for a in state['attempts'] if a['phase']==name]
        if matches:
            attempt,=matches
            if not path.exists():
                raise RuntimeError('ambiguous launch intent without a job ID; never launch twice')
        else:
            attempt=dict(phase=name,seconds=seconds,epochs=epochs,resume=resume)
            if path.exists():
                raise RuntimeError('unexpected existing training job file')
            state['attempts'].append(attempt)
            save(status=f'{name}-launch-intent')
            cmd=[MODEL/'train_trick_modal.py','train','--timed','--bundle-hash',bundle,
                 '--run',args.run,'--base-channels',WIDTH,'--epochs',epochs,
                 '--approved-budget-usd',args.budget,'--max-seconds',seconds,
                 '--budget-ledger',ledger,'--job-file',path,'--deadline-epoch',args.deadline]
            if resume:
                cmd.append('--resume')
            run_child(cmd,out/f'{name}-launch.json',args.deadline)
        job=load(path)
        expected=dict(run=args.run,bundle_hash=bundle,recipe=dict(epochs=attempt['epochs'],base_channels=WIDTH),
                      seconds=attempt['seconds'],resume=attempt['resume'])
        if job['timed_launch']!=expected:
            raise ValueError('saved Modal job belongs to another training launch')
        attempt['job_id']=job['job_id']
        save(status=f'{name}-running')
        if attempt.get('summary'):
            folder=out/f'{name}-checkpoint'
            if any(file_hash(folder/f)!=d for f,d in attempt['checkpoint_sha256'].items()):
                raise ValueError('saved verified checkpoint changed')
            return attempt['summary']
        while True:
            status=client.status(attempt['job_id'])
            if status!=attempt.get('job_status'):
                attempt['job_status']=status
                save(status=f'{name}-{status.lower()}')
                print(f'{name}: {status}',flush=True)
            if status in TERMINAL:
                break
            if time.time()>=args.deadline:
                client.cancel(attempt['job_id'])
                stop(f'{name} cancelled at absolute deadline')
                return None
            time.sleep(min(args.poll_seconds,max(0,args.deadline-time.time())))
        if status not in {'SUCCESS','TIMEOUT','TERMINATED'}:
            return None
        folder=out/f'{name}-checkpoint'
        if not folder.exists():
            try:
                client.fetch(args.run,folder)
            except FileNotFoundError:
                if status != 'SUCCESS':
                    return None
                raise
        result=checkpoint_summary(folder,bundle,attempt['epochs'],args.deadline,out/f'{name}-summary.json',run_child=run_child)
        if status=='SUCCESS' and result['epochs']!=attempt['epochs']:
            raise ValueError('successful Modal job did not commit its requested epochs')
        attempt['summary']=result
        attempt['checkpoint_sha256']={f:file_hash(folder/f) for f in ('best.pt','latest.pt','validation.json')}
        save(status=f'{name}-verified')
        return result

    if not state['attempts']:
        seconds=runtime_cap(ledger,args.budget,args.deadline,args.benchmark_seconds)
        if seconds<60:
            return stop('insufficient approved time or budget after upload')
    else:
        seconds=state['attempts'][0]['seconds']
    benchmark=phase('benchmark',seconds,2,False)
    if not benchmark:
        return stop('benchmark ended without a verified checkpoint; no further launch')
    # Use a conservative measured duration, including validation, instead of the
    # historical older model's epoch speed. Never launch fewer than one feasible epoch.
    main_matches=[a for a in state['attempts'] if a['phase']=='main']
    if main_matches:
        main_seconds,epochs=main_matches[0]['seconds'],main_matches[0]['epochs']
    else:
        main_seconds=runtime_cap(ledger,args.budget,args.deadline,args.main_seconds)
        extra=math.floor(max(0,main_seconds-120)/(1.15*max(benchmark['epoch_seconds'])))
        epochs=min(args.max_epochs,benchmark['epochs']+extra)
        if main_seconds<60 or epochs<=benchmark['epochs']:
            save(status='complete',selected='benchmark-checkpoint/best.pt',
                 reason='no further epoch fits the approved time/budget',summary=benchmark)
            return state
    main=phase('main',main_seconds,epochs,True)
    if not main:
        return stop('main ended without verified output; benchmark checkpoint retained')
    save(status='complete',selected='main-checkpoint/best.pt',summary=main)
    return state


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,nargs=2,action='append',required=True,
                   metavar=('MANIFEST','RUN_DIRECTORY'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--run',required=True)
    p.add_argument('--ledger',type=Path,required=True,help='shared cumulative Modal budget ledger')
    p.add_argument('--budget',type=float,required=True)
    p.add_argument('--deadline',type=utc_deadline,required=True)
    p.add_argument('--wait',action='store_true',help='wait locally for all exact quotas')
    p.add_argument('--poll-seconds',type=float,default=30)
    p.add_argument('--benchmark-seconds',type=int,default=4500)
    p.add_argument('--main-seconds',type=int,default=36000)
    p.add_argument('--max-epochs',type=int,default=60)
    args=p.parse_args(argv)
    if not 1<=args.poll_seconds<=60 or not 60<=args.benchmark_seconds<=4500 or not 60<=args.main_seconds<=43200 or args.max_epochs<2:
        p.error('bounded polling/caps and at least two benchmark epochs required')
    result=run(args)
    print(json.dumps(result,indent=2),flush=True)
    return 0 if result['status']=='complete' else 1


if __name__=='__main__':
    sys.exit(main())
