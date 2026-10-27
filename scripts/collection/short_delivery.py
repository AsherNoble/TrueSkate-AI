"""Bounded two-phone diagnostic with owned, loopback-only Appium transports.

Healthy WDA and existing Appium services are never restarted. The temporary
Appium processes expose session discovery only on loopback, and die in finally.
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
    p.add_argument('mode',choices=('video','helper','retrieve','pilot'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--env-file',type=Path,default=Path('/Users/training-server/trueskate-ai/.env'))
    p.add_argument('--parent',type=Path,default=Path('/Users/training-server/trueskate-ai-runtime/tmp/RIG-BUSY-curved-recording'))
    p.add_argument('--helper-receipt',type=Path)
    p.add_argument('--ready-note')
    p.add_argument('--rig-ledger',type=Path)
    p.add_argument('--minutes',type=int,default=3)
    p.add_argument('--devices',nargs='+',choices=('iPhone_XR','iPhone_XR2'),default=['iPhone_XR','iPhone_XR2'])
    args=p.parse_args()
    from trueskate_ai.model1.trick.live import require_rig
    from trueskate_ai.model1.trick.ownership import lease
    from trueskate_ai.research.short_delivery.helper import dispatch,retrieve
    from trueskate_ai.research.short_delivery.video import capture
    require_rig()
    if args.mode in ('video','pilot') and not args.ready_note: p.error('operator Inbound confirmation required')
    targets=[(phone,port) for phone,port in (('iPhone_XR',14723),('iPhone_XR2',14726)) if phone in args.devices]
    bundle=None
    if args.mode not in ('video','pilot'):
        if not args.helper_receipt: p.error('verified helper receipt required')
        receipt=json.loads(args.helper_receipt.read_text())
        if receipt.get('verified') is not True: p.error('signature verification required')
        bundle=receipt['bundle']
    if args.mode=='retrieve':
        for phone,_ in targets:
            print(json.dumps(retrieve(args.root/phone,env_file=args.env_file,device=phone,bundle=bundle)),flush=True)
        return
    if args.mode=='pilot' and not 1<=args.minutes<=3:p.error('pilot is bounded to 1–3 minutes per phone')
    args.root.mkdir(parents=True,exist_ok=False)
    processes=[]; streams=[]
    began=time.monotonic()
    from trueskate_ai.model1.trick.campaign import RigLedger
    rig=RigLedger(args.rig_ledger or args.root.parent/'rig-budget.json')
    cap=1800 if args.mode=='helper' else 600 if args.mode=='pilot' else 300
    for phone,_ in targets: rig.reserve(args.root.name+'-'+phone,phone,cap)
    try:
        with lease(args.parent,owner='M1-COMMAND-RECOVERY-20261027') as token:
            for phone,port in targets:
                # Refuse to reuse or kill an occupied port.
                import socket
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1',port))
                log=(args.root/(phone+'-appium.log')).open('w');streams.append(log)
                process=subprocess.Popen(['/usr/local/bin/appium','--address','127.0.0.1','--port',str(port),
                    '--allow-insecure','*:session_discovery'],stdout=log,stderr=subprocess.STDOUT)
                processes.append(process)
                for _ in range(60):
                    if process.poll() is not None: raise RuntimeError('owned Appium failed; inspect log')
                    try:
                        with urllib.request.urlopen(f'http://127.0.0.1:{port}/status',timeout=1): break
                    except OSError: time.sleep(.25)
                else: raise RuntimeError('owned Appium startup timeout')
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs=[]
                for phone,port in targets:
                    kwargs=dict(root=args.root/phone,device=phone,parent=args.parent,token=token,
                                env_file=args.env_file,appium_port=port)
                    if args.mode=='pilot':
                        def pilot(root,device,parent,token,env_file,appium_port):
                            from trueskate_ai.model1.trick.ownership import device_resource
                            from trueskate_ai.model1.trick.live import collect
                            from trueskate_ai.model1.trick.schedule import plan_minute
                            from trueskate_ai.model1.trick.campaign import sample_campaign_run
                            # Explicit measured revisions; never rebuild the healthy unversioned XR2 WDA.
                            revision='ae50404aac12d9f8c41f6c3fa8776e97975eaef5' if device=='iPhone_XR' else 'unversioned'
                            with device_resource(parent,token,device):
                                collect(root,minutes=args.minutes,env_file=env_file,appium_port=appium_port,
                                    ready_note=args.ready_note,settings_note='Operator confirmed intended gameplay settings',
                                    park='Skatepark: Inbound',device=device,revision=revision,
                                    source_commit='command-recovery-pilot',first_run=1000000 if device=='iPhone_XR' else 1100000,
                                    planner=lambda n:plan_minute(n,sampler=sample_campaign_run))
                            (root/'DIAGNOSTIC-NOT-TRAINING').write_text('Throughput pilot; excluded from main corpus.\n')
                            return str(root)
                        jobs.append(pool.submit(pilot,**kwargs))
                    else:
                        if args.mode=='video': kwargs['ready_note']=args.ready_note
                        else: kwargs['bundle']=bundle
                        jobs.append(pool.submit(capture if args.mode=='video' else dispatch,**kwargs))
                errors=[]
                for job in jobs:
                    try: print(job.result(),flush=True)
                    except Exception as exc: errors.append(str(exc))
                if errors: raise RuntimeError('; '.join(errors))
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired: process.kill();process.wait()
        for stream in streams: stream.close()
        elapsed=time.monotonic()-began
        if elapsed<=cap:
            for phone,_ in targets: rig.settle(args.root.name+'-'+phone,elapsed,receipt=str(args.root/'runtime.json'))
        (args.root/'runtime.json').write_text(json.dumps(dict(mode=args.mode,wall_s=time.monotonic()-began,
            temporary_appium_stopped=all(p.poll() is not None for p in processes)),indent=2))


if __name__=='__main__':main()
