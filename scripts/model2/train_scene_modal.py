"""Bounded Modal training for the scene policy. Shares one conservative US$10 sprint ledger.

Uses the repository's existing L4 image/rate pins. No job starts until local
loader checks and an aggregate reservation succeed. Reservations are not refunded
automatically, including failed jobs; inspect billing before adjusting a ledger.
"""
from pathlib import Path
import argparse
import json
import math
import os
import re

from trueskate_ai.model2.scene.data import EpisodeDataset, read_json, write_json
from trueskate_ai.model1.curved.cloud import RATES
from trueskate_ai.model2.scene.policy import CHECKPOINT_SCHEMA, ACTION_CHECKPOINT_SCHEMA, PLAN_CHECKPOINT_SCHEMA

ROOT=Path(__file__).resolve().parents[2]
CAP_USD=10.


def reserve(root, run, seconds, *, max_runs=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",run) or type(seconds) is not int or not 60<=seconds<=3600:
        raise ValueError("simple run id and 60–3600 second hard cap required")
    root=Path(root)
    cost=seconds*(RATES['gpu_l4_s']+4*RATES['cpu_core_s']+16*RATES['memory_gib_s'])+.5
    ledger=root/'cloud-budget.json'
    previous=read_json(ledger) if ledger.exists() else dict(cap_usd=CAP_USD,reservations=[])
    if previous['cap_usd']!=CAP_USD:raise ValueError('sprint cap must remain US$10')
    if max_runs is not None and len(previous['reservations'])>=max_runs:
        raise ValueError('approved training-run allowance exhausted')
    if any(r['run']==run for r in previous['reservations']):raise ValueError('run already reserved; no implicit retry')
    total=sum(r['reserved_usd'] for r in previous['reservations'])+cost
    if not math.isfinite(total) or total>CAP_USD:raise ValueError('aggregate sprint reservation exceeds US$10')
    previous['reservations'].append(dict(run=run,max_seconds=seconds,reserved_usd=cost,rates_as_of=RATES['as_of']))
    write_json(ledger,previous)
    return previous


def execute(args):
    if not args.sprint_root.is_absolute():raise ValueError('absolute sprint evidence root required')
    continuous_lr=getattr(args,'continuous_lr',3e-4)
    if continuous_lr not in (3e-4,3e-5):raise ValueError('approved continuous learning rate required')
    schema=read_json(args.dataset).get('schema')
    timed=schema=='scene_dataset_v3'
    gated=schema=='scene_dataset_v2'
    if timed and (type(args.max_seconds) is not int or not 60<=args.max_seconds<=1800):
        raise ValueError('timed policy jobs have a hard cap of 1800 seconds')
    # Fully exercise both loaders before starting a paid job or uploading.
    for split in ('train','validation'):
        dataset=EpisodeDataset(args.dataset,split)
        if timed and {r['kind'] for r in dataset.rows}!={'pause','gesture'}:
            raise ValueError('both planning kinds required before paid training')
        for i in range(len(dataset)):dataset[i]
    args.sprint_root.mkdir(parents=True,exist_ok=True)
    lock=args.sprint_root/'cloud-budget.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.close(fd)
    try:
        ledger_path=args.sprint_root/'cloud-budget.json'
        prior=read_json(ledger_path).get('reservations',[]) if ledger_path.exists() else []
        if timed:
            if not prior and continuous_lr!=3e-4: raise ValueError('first timed run uses 3e-4')
            if prior and continuous_lr!=3e-5: raise ValueError('second timed run lowers continuous learning rates to 3e-5')
            if prior and not getattr(args,'second_run_reason',None): raise ValueError('second timed run needs diagnostic justification')
            if prior and prior[0].get('dataset')!=str(args.dataset.resolve()):
                raise ValueError('second timed run must use the same dataset')
        ledger=reserve(args.sprint_root,args.run,args.max_seconds,max_runs=2 if gated or timed else None)
        if timed:
            ledger['reservations'][-1].update(continuous_lr=continuous_lr,dataset=str(args.dataset.resolve()),
                justification=getattr(args,'second_run_reason',None))
            write_json(ledger_path,ledger)
        import modal
        volume=modal.Volume.from_name('trueskate-models')
        namespace=(PLAN_CHECKPOINT_SCHEMA if timed else ACTION_CHECKPOINT_SCHEMA if gated else CHECKPOINT_SCHEMA).replace('_','-')
        prefix=f'/{namespace}/{args.run}'
        with volume.batch_upload(force=False) as upload:
            upload.put_file(str(args.dataset),prefix+'/data/dataset.json')
            for row in dataset.manifest['episodes']:
                upload.put_file(str(args.dataset.parent/row['observation']),prefix+'/data/'+row['observation'])
        app=modal.App('trueskate-scene-policy')
        image=(modal.Image.debian_slim(python_version='3.11').apt_install('ffmpeg','libglib2.0-0')
               .pip_install('torch==2.12.0','opencv-python-headless==4.13.0.92','numpy==2.4.6',
                            'scipy==1.17.1','pillow==12.2.0')
               .env({'PYTHONPATH':'/root/src'})
               .add_local_dir(str(ROOT/'src/trueskate_ai'),remote_path='/root/src/trueskate_ai'))
        @app.function(image=image,gpu='L4',cpu=(4,4),memory=(16384,16384),timeout=args.max_seconds,
                      retries=0,max_containers=1,scaledown_window=2,volumes={'/models':volume},serialized=True)
        def worker(run,seconds,small,namespace,continuous_lr):
            import torch
            from trueskate_ai.model2.scene.training import fit
            torch.set_num_threads(4)
            if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name():raise RuntimeError('expected L4')
            base=Path('/models')/namespace/run
            try:
                return fit(base/'data/dataset.json',base/'training',device='cuda',small=small,
                           max_seconds=max(1,seconds-60),continuous_lr=continuous_lr,on_commit=volume.commit)
            finally:volume.commit()
        with app.run():result=worker.remote(args.run,args.max_seconds,True if timed else args.small,namespace,continuous_lr)
        write_json(args.sprint_root/f'{args.run}-result.json',dict(history=result[0],diagnostics=result[1]))
        print(f"Reservation total: ${sum(r['reserved_usd'] for r in ledger['reservations']):.2f}; fetch {namespace}/{args.run}/training from trueskate-models")
    finally:lock.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--sprint-root',type=Path,required=True)
    p.add_argument('--run',required=True);p.add_argument('--max-seconds',type=int,default=1800)
    p.add_argument('--small',action='store_true');p.add_argument('--continuous-lr',type=float,choices=(3e-4,3e-5),default=3e-4)
    p.add_argument('--second-run-reason')
    execute(p.parse_args())


if __name__=='__main__':main()
