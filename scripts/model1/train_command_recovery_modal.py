"""Train the endpoint candidate within the aggregate campaign ledger, resumably.

Requires completed delivery/video diagnostics and a balanced campaign manifest.
Uses the existing MVP checkpoint on the models volume; never overwrites it.
"""
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))


def execute(args):
    from trueskate_ai.model1.trick.campaign import Ledger, USD_PER_SECOND
    if (not re.fullmatch('[A-Za-z0-9_-]+',args.run) or not re.fullmatch('[a-f0-9]{64}',args.bundle)
            or not 60<=args.seconds<=48000):
        raise ValueError('simple run, exact bundle and 60–48000 second cap required')
    initial=PurePosixPath(args.initialize)
    for path in filter(None,(args.initialize,args.legacy)):
        if PurePosixPath(path).is_absolute() or '..' in PurePosixPath(path).parts:
            raise ValueError('initialization and comparison teachers must be relative models-volume paths')
    gate=json.loads(args.delivery_gate.read_text())
    if set(gate)!= {'iPhone_XR','iPhone_XR2'} or any(gate[d].get('diagnose_before_bulk') != [] for d in gate):
        raise ValueError('both native delivery diagnostics must clear before main training')
    video=json.loads(args.video_gate.read_text())
    if video.get('calibrated') is not True or video.get('review_complete') is not True:
        raise ValueError('calibrated game diagnostic and retained complete operator review required')
    # Reservation survives failures, startup, preemption and disconnected clients.
    ledger=Ledger(args.ledger)
    ledger.reserve(args.attempt,'main',args.seconds*USD_PER_SECOND)
    ledger.reserve(args.attempt+'-startup','overhead',.4)
    import modal
    app=modal.App('trueskate-command-recovery-train')
    image=(modal.Image.debian_slim(python_version='3.11').apt_install('ffmpeg','libglib2.0-0')
        .pip_install('torch==2.12.0','opencv-python-headless==4.13.0.92','numpy==2.4.6','scipy==1.17.1','pillow==12.2.0')
        .env({'PYTHONPATH':'/root/src','CUBLAS_WORKSPACE_CONFIG':':4096:8'})
        .add_local_dir(str(ROOT/'src/trueskate_ai'),remote_path='/root/src/trueskate_ai'))
    data=modal.Volume.from_name('trueskate-trick-model1');models=modal.Volume.from_name('trueskate-models')
    @app.function(image=image,gpu='L4',cpu=(4,4),memory=(65536,65536),timeout=args.seconds,
                  serialized=True,retries=0,max_containers=1,scaledown_window=2,volumes={'/data':data,'/models':models})
    def worker(bundle_hash,run,initial,resume,batch_size,epochs,legacy):
        import torch
        from collections import Counter
        from trueskate_ai.model1.trick.campaign import PARKS
        from trueskate_ai.model1.trick.dataset import load_bundle
        from trueskate_ai.model1.trick.training import Recipe,train
        bundle=Path('/data')/bundle_hash;_,manifest=load_bundle(bundle)
        rows=[r for r in manifest['samples'] if r.get('campaign')]
        expected=manifest.get('campaign_total',0);parks=manifest.get('parks',PARKS)
        cells=Counter((r['park'],r['device'],r['split']) for r in rows)
        if (expected<2000 or len(rows)!=expected or set(r['park'] for r in rows)!=set(parks)
                or len(cells)!=6*len(parks) or any(cells[(park,phone,split)]!=expected//(2*len(parks))*fraction
                for park in parks for phone in ('iPhone_XR','iPhone_XR2')
                for split,fraction in (('train',.7),('validation',.15),('test',.15)))):
            raise ValueError('equal usable park/device/split quotas required; shortfall blocks training')
        if 'L4' not in torch.cuda.get_device_name(): raise RuntimeError('L4 required')
        torch.set_num_threads(4)
        out=Path('/models/command-recovery')/run
        pointer=train(bundle,out,device='cuda',resume=resume,
            recipe=Recipe(epochs=epochs,batch_size=batch_size,accumulation=4//batch_size,lr=3e-4,
                          weight_decay=.01,seed=0,endpoints=True),initialize=Path('/models')/initial,
            on_commit=models.commit)
        from trueskate_ai.model1.trick.selection import compare,test_selected_once
        if not (out/'comparison.json').exists():
            compare(bundle,out,legacy=Path('/models')/(legacy or initial),candidate=out/pointer['best_checkpoint'],device='cuda')
            models.commit()
        if not (out/'new-test-exposure.json').exists():
            test_selected_once(bundle,out,device='cuda',on_exposure=models.commit);models.commit()
        return dict(training=pointer,comparison=json.loads((out/'comparison.json').read_text())['decision'],
                    test_complete=(out/'new-test-results.json').exists())
    # Detached: an hours-long run must survive laptop sleep or a dropped connection.
    with modal.enable_output(),app.run(detach=True):
        return worker.remote(args.bundle,args.run,str(initial),args.resume,args.batch_size,args.epochs,args.legacy)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','bundle','attempt','initialize'):p.add_argument('--'+name,required=True)
    for name in ('delivery-gate','video-gate','ledger'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--seconds',type=int,required=True)
    p.add_argument('--batch-size',type=int,choices=(2,4),default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--legacy',help='models-volume teacher the candidate is compared with (default: --initialize)')
    p.add_argument('--epochs',type=int,choices=(15,60),default=60)  # 15: the user-approved Workshop fine-tune
    print(json.dumps(execute(p.parse_args()),indent=2))
