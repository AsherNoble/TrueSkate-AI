"""Re-score endpoint teachers on NEW validation at several decoder fit tolerances.

Runs the network once per clip and decodes the same outputs at each tolerance.
Validation only: the test split is never loaded. Charged to the campaign ledger.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
TOLERANCES=(.01,.015,.02,.03)


def execute(args):
    from trueskate_ai.model1.trick.campaign import Ledger
    Ledger(args.ledger).reserve(args.attempt,'overhead',.3)
    import modal
    app=modal.App('trueskate-command-recovery-fit')
    image=(modal.Image.debian_slim(python_version='3.11').apt_install('ffmpeg','libglib2.0-0')
        .pip_install('torch==2.12.0','opencv-python-headless==4.13.0.92','numpy==2.4.6','scipy==1.17.1','pillow==12.2.0')
        .env({'PYTHONPATH':'/root/src'})
        .add_local_dir(str(ROOT/'src/trueskate_ai'),remote_path='/root/src/trueskate_ai'))
    data=modal.Volume.from_name('trueskate-trick-model1');models=modal.Volume.from_name('trueskate-models')
    @app.function(image=image,gpu='L4',cpu=(4,4),memory=(32768,32768),timeout=2400,serialized=True,
                  retries=0,max_containers=1,scaledown_window=2,volumes={'/data':data,'/models':models})
    def worker(bundle_hash,run,checkpoints,name):
        import torch
        from torch.utils.data import DataLoader
        from trueskate_ai.model1.trick.dataset import TrickDataset
        from trueskate_ai.model1.trick.decoder import decode, score_clip
        from trueskate_ai.model1.trick.training import load_model, summarize, duration_bin
        out=Path('/models/command-recovery')/run
        dataset=TrickDataset(Path('/data')/bundle_hash,'validation',campaign_only=True)
        results={}
        for checkpoint in checkpoints:
          model=load_model(Path('/models')/checkpoint,device='cuda');model.eval()
          rows={t:[] for t in TOLERANCES}
          with torch.no_grad():
              for batch in DataLoader(dataset,batch_size=4,shuffle=False,num_workers=0):
                  pred=model(batch['video'].to('cuda'),batch['times'].to('cuda'))
                  values={k:v.float().cpu().numpy() for k,v in pred.items() if k!='heatmap'}
                  for i,index in enumerate(batch['index'].tolist()):
                      row=dataset.rows[index]
                      for t in TOLERANCES:
                          gestures=decode(values['xy'][i],values['contact'][i],values['down'][i],values['up'][i],
                                          batch['times'][i].numpy(),down_xy=values['down_xy'][i],up_xy=values['up_xy'][i],fit_tolerance=t)
                          score=score_clip(gestures, dataset.meta[index], require_compiler_validity=True)
                          for s in score['strokes']:s['duration_bin']=duration_bin(s['duration_ms'])
                          rows[t].append(dict(id=row['id'],device=row['device'],park=row.get('park','unknown'),
                                              recording=row['recording'],run=row['run'],prediction=gestures,**score))
          results[checkpoint]={f'{t:g}':summarize(rows[t]) for t in TOLERANCES}
        (out/name).write_text(json.dumps(results,indent=1));models.commit()
        return results
    with modal.enable_output(),app.run():
        return worker.remote(args.bundle,args.run,args.checkpoint,args.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','bundle','attempt'):p.add_argument('--'+name,required=True)
    p.add_argument('--ledger',type=Path,required=True)
    p.add_argument('--checkpoint',action='append',required=True,help='models-volume path; repeatable')
    p.add_argument('--name',default='fit-threshold-validation.json')
    for checkpoint,result in execute(p.parse_args()).items():
      for t,s in result.items():
        print(checkpoint,t,json.dumps({k:s[k] for k in ('gesture_pass_0.02','gesture_pass_0.05','clip_pass_0.02','equal_park_pass_0.02','compiler_validity','timing_pass','count_accuracy')}))
