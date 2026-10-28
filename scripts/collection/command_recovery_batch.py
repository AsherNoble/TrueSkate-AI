"""A finite preassigned corpus batch, at most two unverified recordings per phone.

The laptop must return admission.json before the next batch. Park switches require
an operator readiness statement, after all owned sessions have closed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assignment',type=Path,required=True)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--park',required=True)
    p.add_argument('--ready-note',required=True)
    p.add_argument('--batch',required=True)
    p.add_argument('--rig-ledger',type=Path,required=True)
    p.add_argument('--parent',type=Path,default=Path('/Users/training-server/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording'))
    p.add_argument('--env-file',type=Path,default=Path('/Users/training-server/trueskate-ai/.env'))
    p.add_argument('--source-commit',required=True)
    args=p.parse_args()
    from trueskate_ai.model1.trick.campaign import RigLedger,COLLECTION_PARKS as PARKS,sample_campaign_run
    from trueskate_ai.model1.trick.live import require_rig,collect
    from trueskate_ai.model1.trick.ownership import lease,device_resource
    from trueskate_ai.model1.trick.schedule import plan_minute
    require_rig()
    if args.park not in PARKS or not args.ready_note.strip():p.error('exact approved park and operator readiness required')
    assignment=json.loads(args.assignment.read_text())
    targets=[]
    for phone in ('iPhone_XR','iPhone_XR2'):
        candidates=[s for s in assignment['sessions'] if s['device']==phone and s['park']==args.park]
        unfinished=[]
        for s in candidates:
            folder=args.corpus/s['root']; accepted=0
            for recording in (folder/'recordings').glob('m*'):
                if not (recording/'admission.json').exists():
                    raise ValueError('unverified backlog exists; return laptop admission before capture')
                admission=json.loads((recording/'admission.json').read_text())
                if admission.get('accepted') is not True and not admission.get('continue_after_diagnosis'):
                    raise ValueError('failed recording admission requires diagnosis before more capture')
                accepted+=len(admission.get('admitted',[]))
            if accepted<s['quota']:unfinished.append(s)
        targets.extend(unfinished[:2])
    if not targets:print('PARK_QUOTA_READY',flush=True);return
    # Exactly one new minute per session, <=2 minutes/phone; top-ups stay in the same split/session.
    ledger=RigLedger(args.rig_ledger);processes=[];streams=[]
    out=args.corpus.parent/'batches'/args.batch;out.mkdir(parents=True,exist_ok=False)
    for phone in sorted({s['device'] for s in targets}):ledger.reserve(args.batch+'-'+phone,phone,600)
    began=time.monotonic()
    try:
        with lease(args.parent,owner='M1-COMMAND-RECOVERY-20261027 collection') as token:
            for phone,port in (('iPhone_XR',14723),('iPhone_XR2',14726)):
                if not any(s['device']==phone for s in targets):continue
                import socket
                with socket.socket() as sock:sock.bind(('127.0.0.1',port))
                log=(out/(phone+'-appium.log')).open('w');streams.append(log)
                process=subprocess.Popen(['/usr/local/bin/appium','--address','127.0.0.1','--port',str(port),
                    '--allow-insecure','*:session_discovery'],stdout=log,stderr=subprocess.STDOUT);processes.append(process)
                for _ in range(60):
                    if process.poll() is not None:raise RuntimeError('owned Appium exited')
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{port}/status',timeout=1):break
                    except OSError:time.sleep(.25)
                else:raise RuntimeError('owned Appium startup timeout')
            def capture_phone(phone):
                with device_resource(args.parent,token,phone):
                    for s in [s for s in targets if s['device']==phone]:
                        folder=args.corpus/s['root'];folder.mkdir(parents=True,exist_ok=True)
                        (folder/'session.json').write_text(json.dumps(s,indent=2))
                        collect(folder,minutes=1,env_file=args.env_file,appium_port=14723 if phone=='iPhone_XR' else 14726,
                            ready_note=args.ready_note,settings_note=assignment['settings_note'],park=args.park,device=phone,
                            revision='ae50404aac12d9f8c41f6c3fa8776e97975eaef5' if phone=='iPhone_XR' else 'unversioned',
                            source_commit=args.source_commit,first_run=s['first_run'],
                            planner=lambda n:plan_minute(n,sampler=sample_campaign_run))
                return phone
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs=[pool.submit(capture_phone,phone) for phone in sorted({s['device'] for s in targets})]
                for job in jobs:print('CAPTURE_DONE',job.result(),flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        for stream in streams:stream.close()
        # Keep the conservative 600 s charged until laptop retrieval/admission is returned.
        (out/'status.json').write_text(json.dumps(dict(active_capture_s=time.monotonic()-began,
            targets=targets,awaiting_laptop_admission=True,owned_appium_stopped=True),indent=2))


if __name__=='__main__':main()
