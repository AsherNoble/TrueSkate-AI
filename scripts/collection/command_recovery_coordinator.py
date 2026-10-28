"""Finite one-park capture/retrieve/admit loop; the recording rig never runs admission.

Every batch closes phone sessions before laptop admission. At most four unverified
recordings exist. Originals stay on the rig; laptop copies are removed only after
hash verification and return of all derived clips and admission metadata.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
HOST='training-server@training-server'
REMOTE=Path('/Users/training-server/trueskate-evidence/M1-COMMAND-RECOVERY-20261027')
PYTHON='/Users/training-server/trueskate-ai-runtime/.venv/bin/python'


def ssh(args,**kwargs):
    return subprocess.run(['tailscale','ssh',HOST,shlex.join(map(str,args))],check=True,**kwargs)


def remote_python(code, *, stage=None):
    if stage:code="import sys;sys.path.insert(0,"+repr(str(Path(stage)/"src"))+");"+code
    result=ssh([PYTHON,'-c',code],capture_output=True,text=True)
    return json.loads(result.stdout)


def transfer_from(paths,local):
    command=['tailscale','ssh',HOST,shlex.join(['tar','-cf','-','-C',str(REMOTE),*paths])]
    with subprocess.Popen(command,stdout=subprocess.PIPE) as source:
        subprocess.run(['tar','-xf','-','-C',str(local)],stdin=source.stdout,check=True)
        source.stdout.close()
        if source.wait():raise RuntimeError('rig retrieval failed')


def transfer_to(paths,local):
    with subprocess.Popen(['tar','-cf','-','-C',str(local),*paths],stdout=subprocess.PIPE) as source:
        ssh(['tar','-xf','-','-C',REMOTE],stdin=source.stdout)
        source.stdout.close()
        if source.wait():raise RuntimeError('admission upload failed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--park',required=True)
    p.add_argument('--ready-note',required=True)
    p.add_argument('--stage',required=True)
    p.add_argument('--source-commit',required=True)
    p.add_argument('--start-batch',type=int,default=1)
    p.add_argument('--max-batches',type=int,default=20)
    p.add_argument('--admit-existing',action='store_true')
    p.add_argument('--admit-jobs',type=int,choices=(1,2),default=2)
    p.add_argument('--existing-batch')
    args=p.parse_args()
    from trueskate_ai.model1.trick.campaign import COLLECTION_PARKS as PARKS
    from trueskate_ai.model1.trick.admission import _admit_one
    if args.park not in PARKS or not 1<=args.max_batches<=20 or not args.evidence.is_absolute():
        p.error('exact approved park, absolute evidence and 1–20 finite batches required')
    args.evidence.mkdir(parents=True,exist_ok=True)
    for number in range(args.start_batch,args.start_batch+args.max_batches):
        batch=args.existing_batch if args.admit_existing and number==args.start_batch and args.existing_batch else f'p{PARKS.index(args.park)}-{number:03}'
        began=time.monotonic()
        if not (args.admit_existing and number==args.start_batch):
            command=[PYTHON,Path(args.stage)/'scripts/collection/command_recovery_batch.py',
                '--assignment',REMOTE/'assignment.json','--corpus',REMOTE/'corpus',
                '--park',args.park,'--ready-note',args.ready_note,'--batch',batch,
                '--rig-ledger',REMOTE/'rig-budget.json','--source-commit',args.source_commit]
            result=ssh(command,capture_output=True,text=True)
            (args.evidence/(batch+'-capture.log')).write_text(result.stdout+result.stderr)
            if 'PARK_QUOTA_READY' in result.stdout:
                print('PARK_QUOTA_READY',args.park,flush=True);return
        pending=remote_python(f"import json;from pathlib import Path;root=Path({str(REMOTE)!r});print(json.dumps([str(p.parent.relative_to(root)) for p in (root/'corpus').glob('*/recordings/*/execution.json') if not (p.parent/'admission.json').exists()]))")
        if len(pending)>4 or not pending:raise RuntimeError('unexpected unverified backlog; inspect before continuing')
        retrieved=time.monotonic();transfer_from(pending,args.evidence);retrieval_s=time.monotonic()-retrieved
        # A resumed batch reuses laptop admissions that were never returned to the rig.
        fresh=[p for p in pending if not (args.evidence/p/'admission.json').exists()]
        with ProcessPoolExecutor(max_workers=args.admit_jobs) as pool:
            admitted=dict(zip(fresh,pool.map(_admit_one,[str(args.evidence/p) for p in fresh])))
        results=[admitted.get(p) or (Path(p).name,json.loads((args.evidence/p/'admission.json').read_text())) for p in pending]
        derived=[];admissions=[];expected={};originals={}
        for name,result in zip(pending,results):
            folder=args.evidence/name
            for child in folder.glob('run-*'):
                derived.append(str(child.relative_to(args.evidence)))
                for file in child.rglob('*'):
                    if file.is_file():expected[str(file.relative_to(args.evidence))]=hashlib.sha256(file.read_bytes()).hexdigest()
            admissions.append(str((folder/'admission.json').relative_to(args.evidence)))
            if (folder/'original.mov').exists():  # A failed recorder stop leaves no original; admission records it.
                originals[str((folder/'original.mov').relative_to(args.evidence))]=hashlib.sha256((folder/'original.mov').read_bytes()).hexdigest()
        returned=time.monotonic()
        if derived:transfer_to(derived,args.evidence)
        remote_python(f"import json,hashlib;from pathlib import Path;root=Path({str(REMOTE)!r});expected={expected!r};assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in expected.items());print(json.dumps({{'derived_verified':len(expected)}}))")
        transfer_to(admissions,args.evidence)  # Backlog is verified only after all derived files exist.
        remote_python(f"import json,hashlib;from pathlib import Path;root=Path({str(REMOTE)!r});expected={originals!r};assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in expected.items());print(json.dumps({{'originals_verified':len(expected)}}))")
        for name in originals:(args.evidence/name).unlink()  # Verified duplicate only; rig original retained.
        return_s=time.monotonic()-returned
        failed=[name for name,result in zip(pending,results)
                if not result[1]['accepted'] and not result[1].get('continue_after_diagnosis')]
        summary=dict(batch=batch,park=args.park,recordings=len(pending),
                     admitted=sum(len(r[1]['admitted']) for r in results),failed=failed,
                     retrieval_s=retrieval_s,return_s=return_s,total_wall_s=time.monotonic()-began)
        (args.evidence/(batch+'-processing.json')).write_text(json.dumps(summary,indent=2))
        # Settle phone-active capture + transfers; off-rig admission is separately visible in total wall time.
        remote_python(f"import json;from pathlib import Path;from trueskate_ai.model1.trick.campaign import RigLedger;root=Path({str(REMOTE)!r});status=json.loads((root/'batches'/{batch!r}/'status.json').read_text());seconds=status['active_capture_s']+{retrieval_s+return_s!r};ledger=RigLedger(root/'rig-budget.json');phones=sorted({{s['device'] for s in status['targets']}});[(ledger.settle({batch!r}+'-'+p,seconds,receipt={str(args.evidence/(batch+'-processing.json'))!r})) for p in phones];print(json.dumps({{'active_seconds_charged_each':seconds}}))",stage=args.stage)
        print(json.dumps(summary),flush=True)
        if failed:raise RuntimeError('recording admission failed; diagnose retained originals before continuing')
    print('FINITE_BATCH_LIMIT_REACHED',args.park,flush=True)


if __name__=='__main__':main()
